"""
main.py
=======

CLI entry point for the Exumo Importer Discovery Engine.

    python main.py --product "Ceramic Tiles" --country "Germany" --top-n 10

Pipeline
--------
    1. DISCOVER   search_agent  : query expansion -> DuckDuckGo -> domain candidates
    2. ENRICH     scraper       : fetch home/about/contact/product pages, pull contacts
    3. EVALUATE   extractor     : Claude structured output -> criterion sub-scores
    4. RANK       extractor     : fixed-weight scoring, ceilings, dedupe, top-N
    5. REPORT     main          : rich table + JSON / CSV export

Stages 2 and 3 run in a thread pool. Every stage degrades gracefully so that one
bad domain never takes down a run.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from extractor import (
    CRITERIA_WEIGHTS,
    ExtractionError,
    ImporterExtractor,
    ImporterRecord,
    rank_and_dedupe,
)
from scraper import SiteEvidence, SiteScraper
from search_agent import Candidate, discover_candidates

try:  # optional convenience: load ANTHROPIC_API_KEY from a local .env
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# Windows terminals often default to cp1252, which blows up on non-ASCII company
# names such as "Fliesen Mueller" or "Ithalat A.S.". Force UTF-8 before rich attaches.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "") and _stream.encoding.lower() not in ("utf-8", "utf8"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:  # pragma: no cover - non-reconfigurable stream
            pass

console = Console()
app = typer.Typer(
    add_completion=False,
    help="Discover and rank the most relevant importer companies for an Indian exporter.",
)


# --------------------------------------------------------------------------------------
# Stage helpers
# --------------------------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )
    # httpx logs every request at INFO, which is far too chatty for this pipeline.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _stage_discover(
    product: str, country: str, *, max_queries: int, results_per_query: int,
    region: str, max_candidates: int, extra_queries: list[str],
) -> tuple[list[Candidate], list[str]]:
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]1/4 Discovering[/] {task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("running search queries...", total=max_queries)

        def on_query(idx: int, total: int, query: str, n_hits: int) -> None:
            progress.update(
                task, completed=idx, total=total,
                description=f"{query[:52]!r} -> {n_hits} hits",
            )

        return discover_candidates(
            product,
            country,
            max_queries=max_queries,
            results_per_query=results_per_query,
            region=region,
            max_candidates=max_candidates,
            extra_queries=extra_queries,
            progress_cb=on_query,
        )


def _stage_scrape(
    candidates: list[Candidate], *, workers: int, max_pages: int,
    respect_robots: bool, timeout: float,
) -> dict[str, SiteEvidence]:
    evidence: dict[str, SiteEvidence] = {}
    # httpx.Client is thread-safe, so one scraper is shared across the pool.
    with SiteScraper(
        max_pages=max_pages, respect_robots=respect_robots, timeout=timeout
    ) as scraper, Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]2/4 Scraping[/] {task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("fetching candidate websites...", total=len(candidates))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(scraper.scrape, cand.domain): cand for cand in candidates
            }
            for future in as_completed(futures):
                cand = futures[future]
                try:
                    evidence[cand.domain] = future.result()
                except Exception as exc:  # defensive: scrape() is already fail-soft
                    logging.warning("scrape crashed for %s: %s", cand.domain, exc)
                    evidence[cand.domain] = SiteEvidence(
                        domain=cand.domain, error=f"unexpected scraper error: {exc}"
                    )
                progress.update(task, advance=1, description=cand.domain)
    return evidence


def _stage_evaluate(
    candidates: list[Candidate],
    evidence: dict[str, SiteEvidence],
    product: str,
    country: str,
    *,
    extractor: ImporterExtractor,
    workers: int,
) -> tuple[list[ImporterRecord], list[tuple[str, str]]]:
    records: list[ImporterRecord] = []
    failures: list[tuple[str, str]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]3/4 Evaluating[/] {task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("scoring with Claude...", total=len(candidates))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    extractor.evaluate,
                    cand,
                    evidence.get(cand.domain, SiteEvidence(domain=cand.domain, error="not scraped")),
                    product,
                    country,
                ): cand
                for cand in candidates
            }
            for future in as_completed(futures):
                cand = futures[future]
                try:
                    records.append(future.result())
                except ExtractionError as exc:
                    failures.append((cand.domain, str(exc)))
                except Exception as exc:  # pragma: no cover - defensive
                    failures.append((cand.domain, f"unexpected error: {exc}"))
                progress.update(task, advance=1, description=cand.domain)

    return records, failures


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------


def _score_style(score: int) -> str:
    if score >= 75:
        return "bold green"
    if score >= 55:
        return "yellow"
    return "red"


def _render_table(records: list[ImporterRecord], product: str, country: str) -> None:
    table = Table(
        title=f"Top {len(records)} importer prospects: {product} to {country}",
        show_lines=True,
        header_style="bold magenta",
        title_style="bold white",
    )
    table.add_column("#", justify="right", width=3)
    table.add_column("Company", style="bold cyan", max_width=26)
    table.add_column("Website", style="blue", max_width=28, overflow="fold")
    table.add_column("Score", justify="center", width=6)
    table.add_column("Match reason", max_width=48)
    table.add_column("Email", max_width=26, overflow="fold")
    table.add_column("Phone", max_width=18)
    table.add_column("LinkedIn", max_width=22, overflow="fold")
    table.add_column("Src", justify="center", width=4)

    for idx, rec in enumerate(records, start=1):
        table.add_row(
            str(idx),
            rec.company_name,
            rec.website,
            f"[{_score_style(rec.relevance_score)}]{rec.relevance_score}[/]",
            rec.match_reason,
            rec.contact_email,
            rec.contact_phone,
            rec.contact_linkedin,
            str(len(rec.sources_used)),
        )
    console.print(table)


def _build_payload(
    records: list[ImporterRecord],
    product: str,
    country: str,
    queries: list[str],
    stats: dict[str, int],
    model: str,
    backend: str,
) -> dict:
    return {
        "run": {
            "product": product,
            "target_country": country,
            "exporter_origin": "India",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "llm_backend": backend,
            "model": model,
            "scoring_weights": CRITERIA_WEIGHTS,
            "queries_executed": queries,
            "stats": stats,
        },
        "importers": [
            {
                "company_name": r.company_name,
                "website": r.website,
                "relevance_score": r.relevance_score,
                "match_reason": r.match_reason,
                "contact_email": r.contact_email,
                "contact_phone": r.contact_phone,
                "contact_linkedin": r.contact_linkedin,
                "sources_used": r.sources_used,
                "company_type": r.company_type,
                "confidence": r.confidence,
                "score_breakdown": r.score_breakdown,
                "evidence_quote": r.evidence_quote,
                "notes": r.notes,
            }
            for r in records
        ],
    }


def _write_csv(records: list[ImporterRecord], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "Company Name", "Website URL", "Relevance Score", "Match Reason",
                "Contact Email", "Contact Phone", "Contact LinkedIn", "Sources Used",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r.company_name, r.website, r.relevance_score, r.match_reason,
                    r.contact_email, r.contact_phone, r.contact_linkedin,
                    " | ".join(r.sources_used),
                ]
            )


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


@app.command()
def discover(
    product: str = typer.Option(..., "--product", "-p", help='e.g. "Ceramic Tiles"'),
    country: str = typer.Option(..., "--country", "-c", help='Target market, e.g. "Germany"'),
    top_n: int = typer.Option(10, "--top-n", "-n", min=1, max=50, help="Importers to return."),
    max_candidates: int = typer.Option(
        24, "--max-candidates", min=1, max=100,
        help="Domains carried into the scrape and LLM stages (cost/recall dial).",
    ),
    max_queries: int = typer.Option(14, "--max-queries", min=1, max=30),
    results_per_query: int = typer.Option(12, "--results-per-query", min=1, max=30),
    region: str = typer.Option(
        "auto", "--region",
        help='Search locale. "auto" derives it from --country; or pass e.g. "de-de", "uk-en".',
    ),
    max_pages: int = typer.Option(4, "--max-pages", min=1, max=8, help="Pages per website."),
    workers: int = typer.Option(6, "--workers", "-w", min=1, max=16),
    backend: str = typer.Option(
        "auto", "--backend",
        help=(
            "LLM backend: 'claude-cli' (headless Claude Code, no API key), 'anthropic' "
            "(API key), 'groq' (free key), or 'auto' to pick the first that is usable."
        ),
    ),
    model: str = typer.Option(
        None, "--model", help="Model id for the chosen backend (default: the backend's own)."
    ),
    query_expansion: bool = typer.Option(
        True, "--query-expansion/--no-query-expansion",
        help="Use one Claude call to localise search terms into the target market's language.",
    ),
    respect_robots: bool = typer.Option(
        True, "--respect-robots/--ignore-robots", help="Honour robots.txt (default: yes)."
    ),
    timeout: float = typer.Option(15.0, "--timeout", help="Per-request HTTP timeout (s)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write JSON results here."),
    csv_output: Optional[Path] = typer.Option(None, "--csv", help="Write CSV results here."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
) -> None:
    """Discover and rank the top N most relevant importers for a product/country pair."""
    _configure_logging(verbose)

    console.print(
        Panel.fit(
            f"[bold]Product[/]  {product}\n"
            f"[bold]Market[/]   {country}\n"
            f"[bold]Return[/]   top {top_n} of up to {max_candidates} candidates",
            title="[bold cyan]Exumo Importer Discovery Engine[/]",
            border_style="cyan",
        )
    )

    # Fail fast on credentials before spending time on search + scraping.
    try:
        extractor = ImporterExtractor(backend=backend, model=model)
    except ExtractionError as exc:
        console.print(f"[bold red]No LLM backend available:[/] {exc}")
        raise typer.Exit(code=2)
    console.print(f"[dim]LLM backend: {extractor.backend_name} ({extractor.model})[/]")

    # A backend that spawns a process per call cannot take much parallelism.
    eval_workers = min(workers, extractor.backend.max_parallelism)

    # 0. Localise the search vocabulary (one cheap LLM call; non-fatal on failure)
    extra_queries: list[str] = []
    if query_expansion:
        try:
            with console.status("[bold blue]0/4 Localising search vocabulary...[/]"):
                extra_queries = extractor.expand_queries(product, country)
            preview = "; ".join(extra_queries[:3])
            console.print(f"  [green]✓[/] {len(extra_queries)} local-language queries: {preview}")
        except ExtractionError as exc:
            console.print(f"  [yellow]![/] query expansion unavailable ({exc}); using built-in terms")

    # 1. Discover
    candidates, queries = _stage_discover(
        product, country,
        max_queries=max_queries, results_per_query=results_per_query,
        region=region, max_candidates=max_candidates, extra_queries=extra_queries,
    )
    if not candidates:
        console.print(
            "[bold red]No candidate domains found.[/] DuckDuckGo may be rate-limiting this "
            "IP. Wait a minute and retry, or lower --max-queries."
        )
        raise typer.Exit(code=1)
    console.print(f"  [green]✓[/] {len(candidates)} candidate domains from {len(queries)} queries")

    # 2. Scrape
    evidence = _stage_scrape(
        candidates, workers=workers, max_pages=max_pages,
        respect_robots=respect_robots, timeout=timeout,
    )
    scraped_ok = sum(1 for e in evidence.values() if e.ok)
    pages = sum(len(e.pages) for e in evidence.values())
    console.print(
        f"  [green]✓[/] scraped {scraped_ok}/{len(candidates)} sites ({pages} pages); "
        f"{len(candidates) - scraped_ok} unreachable or blocked"
    )

    # 3. Evaluate
    records, failures = _stage_evaluate(
        candidates, evidence, product, country, extractor=extractor, workers=eval_workers
    )
    console.print(f"  [green]✓[/] evaluated {len(records)} candidates")
    if failures:
        console.print(f"  [yellow]![/] {len(failures)} evaluation failures (see --verbose)")
        for domain, reason in failures[:5]:
            logging.warning("evaluation failed for %s: %s", domain, reason)

    if not records:
        console.print("[bold red]No candidate could be evaluated.[/] Check API key and network.")
        raise typer.Exit(code=1)

    # 4. Rank
    ranked = rank_and_dedupe(records, top_n)
    console.print(f"  [green]✓[/] ranked and de-duplicated → top {len(ranked)}\n")

    # 5. Report
    _render_table(ranked, product, country)

    stats = {
        "queries_executed": len(queries),
        "candidate_domains": len(candidates),
        "sites_scraped_ok": scraped_ok,
        "pages_scraped": pages,
        "candidates_evaluated": len(records),
        "evaluation_failures": len(failures),
        "returned": len(ranked),
    }
    payload = _build_payload(
        ranked, product, country, queries, stats, extractor.model, extractor.backend_name
    )

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[green]JSON written to[/] {output}")
    if csv_output:
        csv_output.parent.mkdir(parents=True, exist_ok=True)
        _write_csv(ranked, csv_output)
        console.print(f"[green]CSV written to[/] {csv_output}")
    if not output and not csv_output:
        console.print("[dim]Tip: add --output results.json or --csv results.csv to save.[/]")


if __name__ == "__main__":
    try:
        app()
    except KeyboardInterrupt:  # pragma: no cover
        console.print("\n[yellow]Interrupted.[/]")
        sys.exit(130)
