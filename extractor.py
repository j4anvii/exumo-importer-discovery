"""
extractor.py
============

The judgement layer. Turns raw page text into a structured, scored importer record
using Claude with Pydantic-validated structured output.

Why the LLM only scores *components*
------------------------------------
The model is asked for five independent 0-100 sub-scores plus grounded evidence.
The final 0-100 relevance score is computed **in Python** from a fixed weight vector.

That split matters:

* Consistency. A model asked for "a score out of 100" drifts between runs and
  between candidates. Asking "how well does the buyer-role criterion hold?" is a
  narrower, better-calibrated question.
* Auditability. Every point in the final score traces to a named criterion,
  so a sales team can argue with the ranking instead of trusting a black box.
* Tunability. Re-weighting for a different exporter persona is a one-line
  change, not a prompt rewrite.

Anti-hallucination measures
---------------------------
* Contacts are extracted deterministically by ``scraper.py``; the model may only
  *select* from that verified list, never invent one.
* The model must quote a short verbatim ``evidence_quote`` from the page text.
* Explicit "return N/A rather than guess" instruction, plus a
  ``no_website_content`` degradation path with a hard score ceiling.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import shutil
import subprocess
import threading
import time
from typing import Literal, Sequence

import httpx
from pydantic import BaseModel, Field

from scraper import SiteEvidence
from search_agent import Candidate

try:
    # Load .env here as well as in main.py, so this module works standalone
    # (tests, notebooks, another entry point) rather than only via the CLI.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional dependency
    pass

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

#: Pinned for the CLI backend. Without it the CLI chooses per call and can route
#: to a smaller model, which makes scores inconsistent across a single run.
DEFAULT_CLI_MODEL = os.getenv("CLAUDE_CLI_MODEL", "claude-sonnet-5")

#: Longest single sleep inside a retry. Token windows refill about once a minute,
#: so anything beyond this is an outlier hint not worth honouring literally.
MAX_RETRY_WAIT_SECONDS = 70.0

# --------------------------------------------------------------------------------------
# Ranking methodology (single source of truth; the README documents these numbers)
# --------------------------------------------------------------------------------------

CRITERIA_WEIGHTS: dict[str, float] = {
    "buyer_role_fit": 0.35,      # Is this a buyer/importer/distributor, not a rival exporter?
    "product_match": 0.30,       # Does it actually trade this product category?
    "market_fit": 0.15,          # Is it operating in / serving the target country?
    "evidence_quality": 0.10,    # How verifiable is the above from its own site?
    "contactability": 0.10,      # Can an exporter actually reach a decision maker?
}

# Ceilings applied after the weighted sum. A lead we could not verify must never
# outrank one we could, no matter how promising the search snippet looked.
CEILING_NOT_IMPORTER = 35        # model judged it is not a buyer-side company
CEILING_NO_WEBSITE_CONTENT = 55  # site unreachable/blocked; snippet-only judgement
CEILING_NO_CONTACT = 88          # no email, phone or LinkedIn found anywhere


# --------------------------------------------------------------------------------------
# Structured-output schema
# --------------------------------------------------------------------------------------


class CriterionScores(BaseModel):
    """Independent 0-100 judgements. The final score is derived from these."""

    buyer_role_fit: int = Field(
        description=(
            "0-100. How strongly does the evidence show this company BUYS/IMPORTS/"
            "DISTRIBUTES goods rather than only manufacturing or exporting them? "
            "90-100 = explicitly describes itself as an importer/wholesale distributor. "
            "50-70 = retailer or trader that likely sources abroad but does not say so. "
            "0-20 = manufacturer, exporter, directory, agency, media site, or unrelated."
        )
    )
    product_match: int = Field(
        description=(
            "0-100. How close is the traded product range to the exporter's product? "
            "90-100 = the exact product category is named on the site. "
            "60-80 = clearly adjacent category in the same buying department. "
            "0-20 = unrelated product world."
        )
    )
    market_fit: int = Field(
        description=(
            "0-100. Evidence the company operates in, or distributes into, the target "
            "country: local address, local domain/language, stated coverage. "
            "0-20 = clearly based elsewhere with no stated presence in the market."
        )
    )
    evidence_quality: int = Field(
        description=(
            "0-100. How verifiable are the claims above from the supplied page text? "
            "90-100 = explicit self-description on an About/Company page. "
            "40-60 = inferred from product listings or navigation. "
            "0-20 = thin, boilerplate, parked or template content."
        )
    )
    contactability: int = Field(
        description=(
            "0-100. How actionable is outreach? 90-100 = role-based or named business "
            "email plus phone. 50-70 = one usable channel (email OR phone OR LinkedIn). "
            "0-20 = contact form only or nothing at all."
        )
    )


class ImporterEvaluation(BaseModel):
    """What Claude returns for a single candidate domain."""

    company_name: str = Field(
        description=(
            "Official legal or trading name as it appears on the site (keep suffixes "
            "such as GmbH, B.V., S.p.A., Ltd). If unknown, use the domain name."
        )
    )
    company_type: Literal[
        "importer",
        "wholesale_distributor",
        "retailer",
        "manufacturer",
        "exporter",
        "trading_agent",
        "marketplace_or_directory",
        "other",
        "unknown",
    ] = Field(description="Best single classification of the company's primary role.")
    is_relevant_importer: bool = Field(
        description=(
            "True only if this is a plausible BUYER for the exporter's product in the "
            "target market. False for manufacturers with no import arm, competitors, "
            "directories, marketplaces, agencies, news sites and unrelated businesses."
        )
    )
    scores: CriterionScores
    match_reason: str = Field(
        description=(
            "MAXIMUM 3 sentences and 60 words total. Specific and evidence-led, written "
            "for an Indian exporter: "
            "what the company does, why it is a credible buyer for THIS product in THIS "
            "country, and the single strongest caveat. Never generic filler."
        )
    )
    evidence_quote: str = Field(
        description=(
            "A short verbatim quote (max 200 chars) copied EXACTLY from the supplied "
            "page text that justifies the buyer-role judgement. Empty string if the "
            "page text contains no such statement."
        )
    )
    contact_email: str = Field(
        description=(
            "Best business email chosen ONLY from the verified candidate list provided. "
            "Prefer sales@/info@/purchasing@/import@ on the company's own domain. "
            "Use exactly 'N/A' if the list is empty or none is appropriate."
        )
    )
    contact_phone: str = Field(
        description=(
            "Best business phone chosen ONLY from the verified candidate list provided, "
            "in international format where possible. Use exactly 'N/A' if none."
        )
    )
    contact_linkedin: str = Field(
        description=(
            "Company LinkedIn URL chosen ONLY from the verified candidate list provided. "
            "Use exactly 'N/A' if none."
        )
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Your confidence in this assessment given the evidence available."
    )


class QueryExpansion(BaseModel):
    """Local-market search vocabulary for the discovery stage."""

    local_product_terms: list[str] = Field(
        description=(
            "1-4 ways the product is actually named in the target market's dominant "
            "business language, including the common trade term if it differs from a "
            "literal translation. Use the local script/diacritics."
        )
    )
    local_buyer_terms: list[str] = Field(
        description=(
            "2-4 local-language words for importer / wholesale distributor / trading "
            "company, as a buyer in that market would describe itself."
        )
    )
    search_queries: list[str] = Field(
        description=(
            "4-8 ready-to-run web search queries, in the local language, that would "
            "surface actual importing/distributing companies' own websites in this "
            "market. No quotes around the whole query, no boolean operators, no "
            "queries aimed at directories, marketplaces or market-research reports."
        )
    )


class ImporterRecord(BaseModel):
    """Final, ranked output row. This is the deliverable schema."""

    company_name: str
    website: str
    relevance_score: int
    match_reason: str
    contact_email: str
    contact_phone: str
    contact_linkedin: str
    sources_used: list[str]

    # Diagnostics (kept out of the CLI table, present in the JSON export)
    company_type: str = "unknown"
    confidence: str = "low"
    score_breakdown: dict[str, int] = Field(default_factory=dict)
    evidence_quote: str = ""
    notes: str = ""


# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior trade-intelligence analyst at an export-facilitation firm. Your job is \
to qualify foreign companies as potential BUYERS for an Indian exporter entering a new \
market, and to score them against a fixed rubric.

You will receive: the exporter's product, the target country, one candidate company's \
domain, the search-engine evidence that surfaced it, text scraped from its own website, \
and a list of contact details that were extracted deterministically from those pages.

## What a good match looks like
The exporter wants BUYERS, not competitors and not lead-generation noise. Rank highest:
importers, import-and-wholesale distributors, and trading companies that source \
internationally and sell into the target country. Rank low: manufacturers with no import \
arm, other exporters, B2B directories and marketplaces, freight forwarders, customs \
brokers, consultancies, news/blog sites, and companies in an unrelated product world.
A local retail chain or specialist retailer can still be a valid buyer, but score its \
buyer_role_fit lower than a declared importer unless it states that it imports directly.

## How to score
Score each of the five criteria independently on 0-100 using the definitions given in \
the output schema. Do NOT compute an overall score; the system computes it from your \
sub-scores using fixed weights. Use the full range: a mediocre lead should receive \
mediocre sub-scores, not a polite 70.

## Evidence discipline (the hard requirement)
- Base every judgement ONLY on the supplied text. Do not use outside knowledge about the \
  company, and do not infer facts the text does not support.
- NEVER invent an email address, phone number or LinkedIn URL. Choose only from the \
  verified candidate list supplied. If the list is empty, return exactly "N/A".
- `evidence_quote` must be copied verbatim from the supplied page text. If nothing in the \
  text supports the buyer-role judgement, return an empty string and lower \
  `evidence_quality` accordingly.
- If website text is missing or unusable, say so plainly in `match_reason`, set \
  `evidence_quality` low, and mark `confidence` as "low". Do not compensate with optimism.
- `match_reason` must be specific to this company. Reject template phrasing such as \
  "a leading company in its field". An exporter must be able to act on it.
"""

QUERY_EXPANSION_SYSTEM = """\
You are a trade-research assistant. Given a product and a target export market, produce \
the local-language search vocabulary that would surface real IMPORTING and DISTRIBUTING \
companies in that market.

Rules:
- Write in the dominant business language of the target country. If that language is \
  English, still vary the phrasing (trade terms, industry jargon, buyer-side wording).
- Use the term the trade actually uses, not a literal dictionary translation.
- Target companies' own websites. Do NOT produce queries aimed at directories, \
  marketplaces, trade-data vendors or market-research reports.
- Do NOT include the exporter's country, and do not use quotes or boolean operators.
"""

_USER_TEMPLATE = """\
# Exporter brief
Product to export : {product}
Target country    : {country}
Exporter origin   : India

# Candidate
Domain            : {domain}
Site title        : {site_title}

# Search-engine evidence (how this candidate was discovered)
Matched {n_queries} of the discovery queries:
{queries}

Result titles and snippets:
{snippets}

# Verified contact candidates (extracted by regex from the pages below)
Emails   : {emails}
Phones   : {phones}
LinkedIn : {linkedin}

# Website text scraped from the company's own pages
{page_status}
{page_text}

# Task
Evaluate this candidate against the rubric and return the structured object.
"""


def _format_block(values: Sequence[str], empty: str = "(none found)") -> str:
    return ", ".join(values) if values else empty


def build_user_prompt(
    candidate: Candidate, evidence: SiteEvidence, product: str, country: str,
    *, text_budget: int = 14_000,
) -> str:
    snippets = "\n".join(
        f"- [{hit.title[:120]}] {hit.snippet[:280]}" for hit in candidate.hits[:6]
    ) or "(no snippets captured)"
    queries = "\n".join(f"- {q}" for q in candidate.matched_queries[:8]) or "- (none)"

    if evidence.ok:
        page_status = f"Pages fetched: {', '.join(evidence.page_urls)}"
        page_text = evidence.combined_text(budget=text_budget)
    else:
        page_status = (
            f"NO WEBSITE TEXT AVAILABLE. Reason: {evidence.error or 'unknown'}. "
            "Judge from search evidence only and keep evidence_quality low."
        )
        page_text = "(empty)"

    return _USER_TEMPLATE.format(
        product=product,
        country=country,
        domain=candidate.domain,
        site_title=evidence.site_title or candidate.best_title or "(unknown)",
        n_queries=len(candidate.matched_queries),
        queries=queries,
        snippets=snippets,
        emails=_format_block(evidence.emails),
        phones=_format_block(evidence.phones),
        linkedin=_format_block(evidence.linkedin_urls),
        page_status=page_status,
        page_text=page_text,
    )


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------


def _clamp(value: int, low: int = 0, high: int = 100) -> int:
    return max(low, min(high, int(value)))


def compute_relevance_score(
    evaluation: ImporterEvaluation, evidence: SiteEvidence
) -> tuple[int, dict[str, int], list[str]]:
    """
    Apply the fixed weight vector, then the ceilings.

    Returns ``(final_score, breakdown, notes)`` where ``notes`` explains any ceiling
    that was applied, so a low score is never mysterious.
    """
    breakdown = {
        name: _clamp(getattr(evaluation.scores, name)) for name in CRITERIA_WEIGHTS
    }
    raw = sum(breakdown[name] * weight for name, weight in CRITERIA_WEIGHTS.items())
    score = _clamp(round(raw))
    notes: list[str] = []

    if not evaluation.is_relevant_importer and score > CEILING_NOT_IMPORTER:
        score = CEILING_NOT_IMPORTER
        notes.append("capped: not judged a buyer-side company")

    if not evidence.ok and score > CEILING_NO_WEBSITE_CONTENT:
        score = CEILING_NO_WEBSITE_CONTENT
        notes.append("capped: website content unavailable")

    has_contact = bool(evidence.emails or evidence.phones or evidence.linkedin_urls)
    if not has_contact and score > CEILING_NO_CONTACT:
        score = CEILING_NO_CONTACT
        notes.append("capped: no contact channel found")

    if evaluation.confidence == "low":
        score = _clamp(round(score * 0.92))
        notes.append("adjusted: low model confidence")

    return score, breakdown, notes


_NA_VALUES = {"", "n/a", "na", "none", "null", "unknown", "not available", "-"}


def _digits_tail(value: str) -> str:
    """Last 9 digits, enough to match a number across national and international spellings."""
    digits = re.sub(r"\D", "", value)
    return digits[-9:] if len(digits) >= 9 else digits


def _normalise_contact(value: str, allowed: Sequence[str]) -> str:
    """
    Reject anything the model returned that is not in the verified list.

    Matching is deliberately tolerant of *reformatting* while still rejecting
    *invention*: models routinely rewrite "07071 / 151-151" as "+49 7071 151-151",
    which is the same line and must not be discarded as a hallucination.
    """
    cleaned = (value or "").strip()
    if cleaned.lower() in _NA_VALUES:
        return "N/A"
    lowered = cleaned.lower()
    for candidate in allowed:
        if candidate.lower() == lowered or candidate.lower() in lowered:
            return candidate
    tail = _digits_tail(cleaned)
    if len(tail) >= 7:
        for candidate in allowed:
            if _digits_tail(candidate) == tail:
                return candidate  # same number, different formatting
    # Hallucination guard: not in the verified list -> discard.
    logger.debug("discarding unverified contact value: %r", cleaned)
    return "N/A"


def _fallback_contact(chosen: str, allowed: Sequence[str]) -> str:
    """If the model returned N/A but we do have a verified value, use the best one."""
    return chosen if chosen != "N/A" else (allowed[0] if allowed else "N/A")


# --------------------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------------------
#
# The pipeline needs exactly one capability from a model: "given a system prompt and a
# user prompt, return an object matching this Pydantic schema". Three backends provide
# it, so the tool runs whether or not the operator holds an Anthropic API key:
#
#   claude-cli  Headless Claude Code (`claude -p`), authenticated by the operator's
#               existing Claude subscription. No API key, so this is the default.
#               Slower (a process per call) and JSON is prompted rather than
#               schema-enforced, but it reads the full evidence bundle.
#   anthropic   Anthropic API + native structured output (messages.parse).
#               Fastest and fully parallel where a funded key exists.
#   groq        Groq's OpenAI-compatible endpoint. Free key, very fast, JSON mode.
#               Useful when throughput matters more than model parity.
#
# Only the transport differs. Prompts, schemas, scoring and ceilings are shared, so
# switching backends never changes the ranking methodology.


class ExtractionError(RuntimeError):
    """Raised when a candidate could not be evaluated; the pipeline skips it."""


def _json_instructions(schema: type[BaseModel]) -> str:
    """Schema contract appended to the system prompt for non-native backends."""
    return (
        "\n\n## Output format\n"
        "Respond with ONE JSON object and absolutely nothing else: no prose, no "
        "explanation, no markdown code fences. It must validate against this JSON Schema:\n"
        f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
    )


def _strict_json_schema(schema: type[BaseModel]) -> dict:
    """
    Convert a Pydantic schema into the strict form providers require for enforced
    structured output: every object closed with ``additionalProperties: false`` and
    every property listed as required. Inlines ``$defs``/``$ref`` because several
    providers reject references.
    """
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node):
        if isinstance(node, list):
            return [resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            return resolve(defs.get(ref_name, {}))
        out = {k: resolve(v) for k, v in node.items()}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"].keys())
        return out

    return resolve(raw)


def _extract_json_object(raw: str) -> str:
    """Pull the first complete top-level JSON object out of a model's reply."""
    text = raw.strip()
    if text.startswith("```"):  # strip ```json ... ``` fences
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    start = text.find("{")
    if start == -1:
        raise ExtractionError(f"no JSON object in model reply: {raw[:200]!r}")
    depth, in_string, escaped = 0, False, False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise ExtractionError(f"unterminated JSON object in model reply: {raw[:200]!r}")


def _validate(raw: str, schema: type[BaseModel]) -> BaseModel:
    payload = _extract_json_object(raw)
    try:
        return schema.model_validate_json(payload)
    except Exception as exc:
        raise ExtractionError(f"reply did not match {schema.__name__}: {exc}") from exc


class LLMBackend:
    """Interface: turn (system, user, schema) into a validated Pydantic object."""

    name: str = "base"
    model: str = ""
    #: Backends that spawn a process per call cannot take much parallelism.
    max_parallelism: int = 8
    #: Characters of scraped page text to include per evaluation prompt. Lower it
    #: for backends on tight tokens-per-minute quotas.
    prompt_text_budget: int = 14_000
    #: Hard cap on requested output tokens. Providers that bill *reserved* output
    #: against a rate limit (Groq) make an over-generous max_tokens expensive.
    max_output_tokens: int | None = None

    def generate(
        self, system: str, user: str, schema: type[BaseModel], *, max_tokens: int
    ) -> BaseModel:  # pragma: no cover - interface
        raise NotImplementedError

    def probe(self) -> None:
        """
        Cheap liveness check run at startup.

        Credentials that are present but unusable (an expired CLI login, a revoked
        key) would otherwise only surface after minutes of search and scraping.
        Default: nothing to check beyond construction.
        """
        return None


class AnthropicAPIBackend(LLMBackend):
    """Anthropic API with native structured output. The reference path."""

    name = "anthropic"

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ExtractionError(
                "The `anthropic` package is not installed. Run: pip install -r requirements.txt"
            ) from exc

        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise ExtractionError(
                "ANTHROPIC_API_KEY is not set. Either export it, or run with "
                "--backend claude-cli (uses your Claude Code login) / --backend groq."
            )
        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=key, max_retries=0)  # retries handled upstream
        self.model = model or DEFAULT_MODEL

    def probe(self) -> None:
        """One 1-token call. Catches valid-but-unusable keys (no credits, revoked)."""
        try:
            self.client.messages.create(
                model=self.model,
                max_tokens=1,
                messages=[{"role": "user", "content": "ok"}],
            )
        except Exception as exc:
            message = str(exc)
            if "credit balance is too low" in message:
                raise ExtractionError(
                    "the Anthropic API key is valid but the account has no credits. "
                    "Add credits at console.anthropic.com/settings/billing, or use "
                    "--backend claude-cli / --backend groq."
                ) from exc
            if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                raise ExtractionError(f"the Anthropic API key was rejected: {message[:160]}") from exc
            # Transient trouble (rate limit, 5xx, blip): let real calls retry instead.
            logger.debug("anthropic probe inconclusive: %s", exc)

    def generate(self, system, user, schema, *, max_tokens):
        anthropic = self._anthropic
        try:
            response = self.client.messages.parse(
                model=self.model,
                max_tokens=max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": system,
                        # Rubric is identical for every candidate -> cache the prefix.
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": user}],
                output_format=schema,
            )
        except anthropic.APIStatusError as exc:
            # Re-raise transient failures untouched so the retry loop can see their type.
            if exc.status_code == 429 or exc.status_code >= 500:
                raise
            if "credit balance is too low" in str(exc):
                raise ExtractionError(
                    "Anthropic account has no credits. Add credits, or switch to "
                    "--backend claude-cli / --backend groq."
                ) from exc
            raise ExtractionError(f"API error {exc.status_code}: {exc}") from exc

        if response.stop_reason == "refusal":
            raise ExtractionError("model declined to evaluate this candidate")
        if response.parsed_output is None:
            raise ExtractionError("model returned no parsable structured output")
        return response.parsed_output


class ClaudeCLIBackend(LLMBackend):
    """
    Headless Claude Code (`claude -p`) as an LLM transport, with no API key required.

    Uses the operator's existing Claude Code login, so it draws on their Claude
    subscription quota rather than API credits. Trade-offs versus the API backend:
    a process spawn per call (seconds, not milliseconds), limited parallelism, and
    JSON that is prompted rather than schema-enforced, hence the validate-and-repair
    retry in ``ImporterExtractor``.
    """

    name = "claude-cli"
    max_parallelism = 3

    def __init__(self, *, model: str | None = None, timeout: float = 240.0) -> None:
        executable = shutil.which("claude")
        if not executable:
            raise ExtractionError(
                "The `claude` CLI is not on PATH. Install Claude Code "
                "(https://claude.com/product/claude-code), or use --backend groq."
            )
        self.executable = executable
        self.model = model or DEFAULT_CLI_MODEL
        self.timeout = timeout

    def probe(self) -> None:
        """One trivial round-trip, purely to confirm the CLI is logged in."""
        try:
            completed = subprocess.run(
                [self.executable, "-p", "--output-format", "json", "--max-turns", "1",
                 "--allowed-tools", ""],
                input="Reply with the single word: ok",
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=90,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise ExtractionError(f"claude CLI is not responding: {exc}") from exc

        try:
            envelope = json.loads((completed.stdout or "").strip() or "{}")
        except json.JSONDecodeError:
            return  # unexpected shape, but the CLI answered, so let real calls decide
        if envelope.get("is_error"):
            detail = str(envelope.get("result", ""))
            if "not logged in" in detail.lower() or "/login" in detail.lower():
                raise ExtractionError(
                    "the claude CLI is installed but not logged in. Open a terminal, run "
                    "`claude`, complete /login, then re-run this tool."
                )
            raise ExtractionError(f"claude CLI is unusable: {detail[:160]}")

    def generate(self, system, user, schema, *, max_tokens):
        command = [
            self.executable,
            "-p",
            "--output-format", "json",
            "--max-turns", "1",
            # This is a pure text-in/JSON-out call: no file access, no tool use.
            "--allowed-tools", "",
            "--append-system-prompt", system + _json_instructions(schema),
        ]
        if self.model:
            command += ["--model", self.model]

        try:
            completed = subprocess.run(
                command,
                input=user,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise ExtractionError(f"claude CLI timed out after {self.timeout:.0f}s") from exc
        except OSError as exc:
            raise ExtractionError(f"could not run the claude CLI: {exc}") from exc

        stdout = (completed.stdout or "").strip()
        if not stdout:
            stderr = (completed.stderr or "").strip()[:300]
            raise ExtractionError(f"claude CLI returned nothing (exit {completed.returncode}): {stderr}")

        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError:
            # Older/plain output modes return the reply directly.
            return _validate(stdout, schema)

        # The CLI picks the model itself unless --model was passed. Capture whichever
        # one answered so the run's audit trail names it.
        if not self.model:
            used = envelope.get("modelUsage")
            if isinstance(used, dict) and used:
                self.model = next(iter(used))

        result = str(envelope.get("result", ""))
        if envelope.get("is_error"):
            if "not logged in" in result.lower() or "/login" in result.lower():
                raise ExtractionError(
                    "the claude CLI is not logged in. Run `claude` in a terminal, complete "
                    "/login, then re-run. (This session's own auth is not inherited by "
                    "subprocesses.)"
                )
            raise ExtractionError(f"claude CLI error: {result[:200]}")
        return _validate(result, schema)


class GroqBackend(LLMBackend):
    """
    Groq's OpenAI-compatible chat endpoint. Free API key, very fast.

    Uses JSON mode plus an in-prompt schema contract. Off-brief (the assignment names
    Claude), so it exists as a throughput fallback rather than the default.
    """

    name = "groq"
    # The free tier caps tokens-per-minute (12k), not requests, and one evaluation is
    # ~2.5k tokens, roughly four per minute. Bursting even two concurrent calls drains
    # the window in seconds and then every request 429s, so this backend runs serially
    # and paces itself from the quota headers instead (see _respect_quota).
    max_parallelism = 1
    prompt_text_budget = 5_000
    # Groq charges *reserved* max_tokens against the 12k/min budget, so asking for
    # 2000 output tokens costs the same as 2000 generated. The evaluation object
    # serialises to ~500 tokens; 900 is ample and cuts per-call cost by a third.
    max_output_tokens = 900
    #: Pause when fewer than this many tokens remain in the current window.
    TOKEN_FLOOR = 3_000
    #: ~1.3k prompt + 900 reserved output = ~2.2k billed per call, so 12k/min allows
    #: roughly five. Spacing to that rate avoids 429s rather than recovering from them.
    MIN_REQUEST_INTERVAL = 12.0
    ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
    DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

    def __init__(self, *, model: str | None = None, api_key: str | None = None) -> None:
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise ExtractionError(
                "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
                "and export it, or use --backend claude-cli."
            )
        self.api_key = key
        self.model = model or os.getenv("GROQ_MODEL") or self.DEFAULT_GROQ_MODEL
        self._client = httpx.Client(timeout=90.0)
        self._last_request_at = 0.0
        self._pace_lock = threading.Lock()
        #: Flipped off permanently if the model rejects json_schema mode.
        self._enforced = True

    @staticmethod
    def _parse_reset(value: str | None) -> float:
        """Groq reports resets in forms like "11.58s" or "1m26.4s". Return seconds."""
        if not value:
            return 0.0
        match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", value.strip())
        if not match:
            return 0.0
        minutes, seconds = match.groups()
        return float(minutes or 0) * 60 + float(seconds or 0)

    def _respect_quota(self, response: httpx.Response) -> None:
        """
        Sleep out the remainder of the window when the token budget runs low.

        Reacting to 429s after the fact wastes a whole request and its retries; the
        response headers say exactly how much budget is left, so pausing pre-emptively
        keeps a long run flowing instead of collapsing into backoff.
        """
        remaining = response.headers.get("x-ratelimit-remaining-tokens")
        if remaining is None:
            return
        try:
            remaining_tokens = float(remaining)
        except ValueError:
            return
        if remaining_tokens >= self.TOKEN_FLOOR:
            return
        wait = self._parse_reset(response.headers.get("x-ratelimit-reset-tokens"))
        if wait > 0:
            logger.info(
                "groq token budget low (%.0f left); pausing %.1fs for the window to reset",
                remaining_tokens, wait,
            )
            time.sleep(min(wait + 1.0, 70.0))

    def _pace(self) -> None:
        """Space requests to the sustainable rate before sending, not after being told."""
        with self._pace_lock:
            gap = time.monotonic() - self._last_request_at
            if self._last_request_at and gap < self.MIN_REQUEST_INTERVAL:
                time.sleep(self.MIN_REQUEST_INTERVAL - gap)
            self._last_request_at = time.monotonic()

    def _payload(self, system, user, schema, max_tokens, *, enforced: bool) -> dict:
        if enforced:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": _strict_json_schema(schema),
                    "strict": True,
                },
            }
            # The schema is enforced server-side, so don't spend prompt tokens on it.
            system_content = system
        else:
            response_format = {"type": "json_object"}
            system_content = system + _json_instructions(schema)
        return {
            "model": self.model,
            "max_tokens": max_tokens,
            "response_format": response_format,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user},
            ],
        }

    def generate(self, system, user, schema, *, max_tokens):
        self._pace()
        headers = {"Authorization": f"Bearer {self.api_key}"}
        # Prefer server-enforced schemas: prompted JSON mode returns well-formed JSON
        # that silently omits required fields, which then fails validation per candidate.
        response = self._client.post(
            self.ENDPOINT, headers=headers,
            json=self._payload(system, user, schema, max_tokens, enforced=self._enforced),
        )
        if response.status_code == 400 and self._enforced:
            logger.info("model %s rejected json_schema; falling back to JSON mode", self.model)
            self._enforced = False
            response = self._client.post(
                self.ENDPOINT, headers=headers,
                json=self._payload(system, user, schema, max_tokens, enforced=False),
            )
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            raise _TransientBackendError(
                f"groq rate limit (retry-after={retry_after or 'unset'})",
                retry_after=float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else None,
            )
        if response.status_code >= 500:
            raise _TransientBackendError(f"groq server error {response.status_code}")
        if response.status_code >= 400:
            raise ExtractionError(f"groq error {response.status_code}: {response.text[:200]}")
        self._respect_quota(response)
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise ExtractionError(f"unexpected groq response shape: {exc}") from exc
        return _validate(content, schema)


class _TransientBackendError(RuntimeError):
    """Retryable backend failure (rate limit, 5xx), optionally carrying a wait hint."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def resolve_backend(name: str = "auto", *, model: str | None = None) -> LLMBackend:
    """
    Build a backend by name, or auto-detect one.

    Auto-detection prefers the option most people can actually run: the Claude CLI
    needs no API key and no billing setup, only a one-time ``/login``. A direct
    Anthropic key comes next (faster and fully parallel where one exists), then Groq.
    """
    name = (name or "auto").strip().lower()

    def _ready(backend: LLMBackend) -> LLMBackend:
        backend.probe()
        return backend

    if name == "anthropic":
        return _ready(AnthropicAPIBackend(model=model))
    if name in ("claude-cli", "cli", "claude_code", "claude-code"):
        return _ready(ClaudeCLIBackend(model=model))
    if name == "groq":
        return _ready(GroqBackend(model=model))
    if name != "auto":
        raise ExtractionError(
            f"unknown backend {name!r}; choose from: anthropic, claude-cli, groq, auto"
        )

    attempts: list[str] = []
    for factory in (ClaudeCLIBackend, AnthropicAPIBackend, GroqBackend):
        try:
            return _ready(factory(model=model))  # type: ignore[call-arg]
        except ExtractionError as exc:
            attempts.append(f"  - {factory.name}: {exc}")
    raise ExtractionError(
        "no usable LLM backend found.\n" + "\n".join(attempts) +
        "\n\nPick one: export ANTHROPIC_API_KEY, or run `claude` once and /login, "
        "or export a free GROQ_API_KEY."
    )


class ImporterExtractor:
    """
    Backend-agnostic evaluation client.

    Owns retry/backoff and the JSON-repair loop so every backend gets the same
    resilience, and the rest of the pipeline never sees transport details.
    """

    def __init__(
        self,
        *,
        backend: LLMBackend | str = "auto",
        model: str | None = None,
        max_tokens: int = 2_000,
        max_retries: int = 5,
    ) -> None:
        self.backend = (
            backend if isinstance(backend, LLMBackend) else resolve_backend(backend, model=model)
        )
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    @property
    def model(self) -> str:
        return self.backend.model or self.backend.name

    @property
    def backend_name(self) -> str:
        return self.backend.name

    # -- internals ---------------------------------------------------------------

    def _call(
        self,
        system: str,
        user_prompt: str,
        schema: type[BaseModel],
        *,
        max_tokens: int | None = None,
    ):
        """Call the backend for a structured object, retrying transient failures."""
        last_error: Exception | None = None
        budget = max_tokens or self.max_tokens
        if self.backend.max_output_tokens:
            budget = min(budget, self.backend.max_output_tokens)

        for attempt in range(self.max_retries):
            try:
                return self.backend.generate(system, user_prompt, schema, max_tokens=budget)
            except ExtractionError as exc:
                message = str(exc).lower()
                # Configuration problems will never fix themselves, so fail immediately.
                if any(k in message for k in (
                    "not logged in", "not set", "not on path", "unknown backend",
                    "no credits", "was rejected",
                )):
                    raise
                last_error = exc
                logger.debug("attempt %s/%s failed: %s", attempt + 1, self.max_retries, exc)
                time.sleep(1.0 * (attempt + 1))
            except _TransientBackendError as exc:
                last_error = exc
                # Token windows refill continuously (Groq resets ~every minute), so a
                # bounded wait recovers the call. Cap the sleep rather than trusting an
                # outlier retry-after, and rely on the attempt budget to give up.
                delay = exc.retry_after if exc.retry_after else 2.0 * (2**attempt)
                time.sleep(min(delay + random.random(), MAX_RETRY_WAIT_SECONDS))
            except Exception as exc:
                # Anthropic SDK rate-limit / connection / 5xx errors land here.
                last_error = exc
                if type(exc).__name__ in ("RateLimitError", "APIConnectionError", "APIStatusError"):
                    delay = 2.0 * (2**attempt) + random.random()
                    logger.warning(
                        "transient API error (%s), retry %s/%s in %.1fs",
                        type(exc).__name__, attempt + 1, self.max_retries, delay,
                    )
                    time.sleep(delay)
                else:
                    logger.warning("evaluation attempt %s failed: %s", attempt + 1, exc)
                    time.sleep(1.5 * (attempt + 1))

        raise ExtractionError(f"giving up after {self.max_retries} attempts: {last_error}")

    # -- public API --------------------------------------------------------------

    def expand_queries(self, product: str, country: str, *, limit: int = 6) -> list[str]:
        """
        One cheap call that translates the exporter's product and buyer vocabulary
        into the target market's language.

        This gives the biggest single accuracy gain in the pipeline:
        an English-only search for "Ceramic Tiles importer Germany" mostly returns
        Indian/Chinese suppliers doing SEO, whereas "Fliesen Importeur Großhandel"
        returns actual German buyers. Failure here is non-fatal, and discovery falls
        back to its built-in local-term table.
        """
        expansion: QueryExpansion = self._call(
            QUERY_EXPANSION_SYSTEM,
            f"Product to export: {product}\nTarget market: {country}\n"
            f"Exporter is based in India and is looking for buyers, not competitors.",
            QueryExpansion,
            max_tokens=1_000,
        )
        queries = [q.strip() for q in expansion.search_queries if q and q.strip()]
        # Belt and braces: also cross the local product terms with local buyer terms.
        for product_term in expansion.local_product_terms[:2]:
            for buyer_term in expansion.local_buyer_terms[:2]:
                queries.append(f"{product_term} {buyer_term}")
        logger.info("query expansion produced %s queries", len(queries))
        return queries[:limit]

    def evaluate(
        self, candidate: Candidate, evidence: SiteEvidence, product: str, country: str
    ) -> ImporterRecord:
        """Evaluate one candidate and return a fully scored record."""
        prompt = build_user_prompt(
            candidate, evidence, product, country,
            text_budget=self.backend.prompt_text_budget,
        )
        evaluation: ImporterEvaluation = self._call(SYSTEM_PROMPT, prompt, ImporterEvaluation)

        score, breakdown, notes = compute_relevance_score(evaluation, evidence)

        email = _fallback_contact(
            _normalise_contact(evaluation.contact_email, evidence.emails), evidence.emails
        )
        phone = _fallback_contact(
            _normalise_contact(evaluation.contact_phone, evidence.phones), evidence.phones
        )
        linkedin = _fallback_contact(
            _normalise_contact(evaluation.contact_linkedin, evidence.linkedin_urls),
            evidence.linkedin_urls,
        )

        sources = _dedupe_urls(
            [evidence.final_url or candidate.homepage, *evidence.page_urls, *candidate.source_urls]
        )
        if evidence.error:
            notes.append(f"scrape: {evidence.error}")

        name = evaluation.company_name.strip() or candidate.domain
        return ImporterRecord(
            company_name=name,
            website=evidence.final_url or candidate.homepage,
            relevance_score=score,
            match_reason=evaluation.match_reason.strip(),
            contact_email=email,
            contact_phone=phone,
            contact_linkedin=linkedin,
            sources_used=sources,
            company_type=evaluation.company_type,
            confidence=evaluation.confidence,
            score_breakdown=breakdown,
            evidence_quote=evaluation.evidence_quote.strip()[:200],
            notes="; ".join(notes),
        )


def _dedupe_urls(urls: Sequence[str], limit: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        if not url:
            continue
        key = url.rstrip("/").lower()
        if key not in seen:
            seen.add(key)
            out.append(url)
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------------------
# Post-processing
# --------------------------------------------------------------------------------------

_NAME_NOISE_RE = re.compile(
    r"\b(gmbh|ag|kg|ohg|bv|b\.v\.|nv|sarl|sas|sa|srl|spa|s\.p\.a\.|ltd|limited|llc|inc|"
    r"corp|co|company|plc|aps|ab|oy|as|group|holding|international|trading)\b\.?",
    re.I,
)


def _name_key(name: str) -> str:
    key = _NAME_NOISE_RE.sub(" ", name.lower())
    return re.sub(r"[^a-z0-9]+", "", key)


def rank_and_dedupe(records: Sequence[ImporterRecord], top_n: int) -> list[ImporterRecord]:
    """Sort by score, collapse duplicate companies, and return the top N."""
    ordered = sorted(
        records,
        key=lambda r: (r.relevance_score, r.score_breakdown.get("evidence_quality", 0)),
        reverse=True,
    )
    seen_names: set[str] = set()
    seen_hosts: set[str] = set()
    unique: list[ImporterRecord] = []

    for record in ordered:
        name_key = _name_key(record.company_name)
        host = record.website.split("//")[-1].split("/")[0].removeprefix("www.").lower()
        if (name_key and name_key in seen_names) or (host and host in seen_hosts):
            continue
        seen_names.add(name_key)
        seen_hosts.add(host)
        unique.append(record)
        if len(unique) >= top_n:
            break
    return unique


__all__ = (
    "AnthropicAPIBackend",
    "CRITERIA_WEIGHTS",
    "ClaudeCLIBackend",
    "CriterionScores",
    "ExtractionError",
    "GroqBackend",
    "LLMBackend",
    "ImporterEvaluation",
    "ImporterExtractor",
    "ImporterRecord",
    "QueryExpansion",
    "build_user_prompt",
    "compute_relevance_score",
    "rank_and_dedupe",
    "resolve_backend",
)
