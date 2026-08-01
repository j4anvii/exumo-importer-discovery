"""
search_agent.py
===============

Zero-key web discovery layer for the Exumo Importer Discovery Engine.

Responsibilities
----------------
1. Expand a ``(product, target_country)`` pair into a diversified set of buyer-intent
   search queries (English + local-language trade vocabulary where known).
2. Execute those queries against DuckDuckGo without any API key, using whichever
   backend is available (``ddgs`` -> ``duckduckgo_search`` -> raw HTML endpoint).
3. Aggregate raw hits into *domain-level candidates*, filtering out marketplaces,
   directories, social networks and other non-company noise.
4. Pre-rank candidates with a cheap, deterministic signal score so that the
   expensive stages (scraping + LLM evaluation) only run on the strongest leads.

Design note
-----------
No LLM is used here. Search is noisy and cheap; the LLM is reserved for the
judgement-heavy step (extraction + relevance scoring). Keeping this layer
deterministic makes the pipeline reproducible and debuggable.
"""

from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence
from urllib.parse import parse_qs, unquote, urlparse

import httpx

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Domain handling
# --------------------------------------------------------------------------------------

# Compact public-suffix subset. Avoids a network-fetching dependency (tldextract)
# while still resolving the common multi-label ccTLDs seen in trade data.
_MULTI_LABEL_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "ltd.uk", "plc.uk",
        "com.au", "net.au", "org.au", "co.nz", "com.br", "com.ar", "com.mx",
        "com.tr", "com.cn", "com.hk", "com.tw", "com.sg", "com.my", "com.ph",
        "co.jp", "or.jp", "ne.jp", "co.kr", "co.in", "net.in", "org.in",
        "co.za", "com.sa", "com.eg", "com.ng", "com.pk", "com.bd", "com.vn",
        "com.ua", "com.pl", "com.es", "com.pt", "com.gr", "com.co", "com.pe",
        "co.il", "com.qa", "com.kw", "com.bh", "com.om", "co.id", "com.ec",
    }
)

# Domains that are *sources of evidence* but never *candidate companies*.
_NON_COMPANY_DOMAINS: frozenset[str] = frozenset(
    {
        # Global marketplaces / B2B directories
        "alibaba.com", "aliexpress.com", "made-in-china.com", "globalsources.com",
        "indiamart.com", "tradeindia.com", "exportersindia.com", "go4worldbusiness.com",
        "europages.co.uk", "europages.com", "europages.de", "kompass.com",
        "yellowpages.com", "yelp.com", "thomasnet.com", "ec21.com", "tradekey.com",
        "dhgate.com", "amazon.com", "amazon.de", "ebay.com", "etsy.com",
        "wlw.de", "industrystock.com", "exportgenius.in", "volza.com", "panjiva.com",
        "importgenius.com", "zauba.com", "tradeatlas.com", "trademo.com", "seair.co.in",
        "connect2india.com", "eworldtrade.com", "b2bmap.com", "manta.com",
        # Buyer-list / lead-gen aggregators that rank well but sell data, not goods
        "exportbusinessmart.com", "globaltradeplaza.com", "accio.com", "importkey.com",
        "tradewheel.com", "exportersindia.co", "bizvibe.com", "importinfo.com",
        "eximpedia.app", "cybex.in", "infodriveindia.com", "tradeford.com",
        "exportworldwide.com", "b2brazil.com", "opportunity.com", "tendersinfo.com",
        "exporthub.com", "esources.co.uk", "tileswale.com", "wholesalecentral.com",
        "turkishexporter.net", "izmex.com", "turkishexporter.com.tr", "morbitiles.org",
        "sourcifychina.com", "foshanpage.com", "sohoinchina.com", "regionaldirectory.us",
        "b2bhint.com", "kompany.com", "opencorporates.com", "dnb.com", "bloomberg.net",
        # Market-research publishers: they rank for "<product> <country> market"
        "6wresearch.com", "expertmarketresearch.com", "imarcgroup.com",
        "grandviewresearch.com", "mordorintelligence.com", "marketsandmarkets.com",
        "researchandmarkets.com", "fortunebusinessinsights.com", "technavio.com",
        "reportlinker.com", "marketresearch.com", "futuremarketinsights.com",
        # Institutions / trade bodies (useful context, never a buyer)
        "europa.eu", "trade.gov", "wto.org", "oecd.org", "worldbank.org",
        "un.org", "unctad.org", "cbi.eu", "intracen.org", "ihs.com",
        # Social / video / code
        "linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
        "youtube.com", "tiktok.com", "pinterest.com", "reddit.com", "quora.com",
        "medium.com", "github.com", "issuu.com", "slideshare.net", "scribd.com",
        # Reference / news / aggregators
        "wikipedia.org", "wikimedia.org", "britannica.com", "statista.com",
        "bloomberg.com", "reuters.com", "forbes.com", "businesswire.com",
        "prnewswire.com", "crunchbase.com", "glassdoor.com", "indeed.com",
        "tripadvisor.com", "researchgate.net", "academia.edu", "archive.org",
        # Infra / CDNs / tooling
        "google.com", "googleusercontent.com", "bing.com", "duckduckgo.com",
        "cloudflare.com", "wordpress.com", "blogspot.com", "wixsite.com",
        "sites.google.com", "notion.site", "substack.com", "gstatic.com",
    }
)

# Suffix-matched noise (any subdomain of these, plus institutional TLD patterns).
_NON_COMPANY_SUFFIXES: tuple[str, ...] = (
    ".gov", ".gov.uk", ".edu", ".ac.uk", ".edu.au", ".mil", ".int",
)

_BINARY_PATH_RE = re.compile(r"\.(pdf|docx?|xlsx?|pptx?|zip|rar|jpe?g|png|gif|mp4|csv)$", re.I)


def registered_domain(url_or_host: str) -> str:
    """Return the registrable domain (``www.acme.co.uk/x`` -> ``acme.co.uk``)."""
    host = url_or_host.strip().lower()
    if "://" in host:
        host = urlparse(host).netloc
    host = host.split("@")[-1].split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = [p for p in host.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    last_two = ".".join(parts[-2:])
    if last_two in _MULTI_LABEL_SUFFIXES and len(parts) >= 3:
        return ".".join(parts[-3:])
    return last_two


def is_company_domain(domain: str) -> bool:
    """Heuristic: could this domain plausibly be an operating company website?"""
    if not domain or "." not in domain:
        return False
    if domain in _NON_COMPANY_DOMAINS:
        return False
    if any(domain.endswith(sfx) for sfx in _NON_COMPANY_SUFFIXES):
        return False
    # Catch regional variants of blocked brands, e.g. europages.it, amazon.co.uk.
    root = domain.split(".")[0]
    blocked_roots = {d.split(".")[0] for d in _NON_COMPANY_DOMAINS}
    if root in blocked_roots:
        return False
    return True


# --------------------------------------------------------------------------------------
# Query expansion
# --------------------------------------------------------------------------------------

# Buyer-side role vocabulary. Deliberately excludes "manufacturer"/"producer" as the
# primary intent, because an exporter is looking for *buyers*, not competitors.
_ROLE_TERMS: tuple[str, ...] = (
    "importer",
    "importers",
    "wholesale distributor",
    "wholesaler",
    "trading company import",
    "B2B supplier import",
    "sourcing buyer",
)

# Local-language trade vocabulary meaningfully lifts recall in non-English markets.
# How importing companies name themselves in each market. Searching the legal-entity
# pattern finds buyers that never rank for "<product> importer".
_TRADE_ENTITY_TERMS: dict[str, tuple[str, ...]] = {
    "germany": ("Import Export GmbH", "Handelsgesellschaft mbH", "Vertriebs GmbH"),
    "austria": ("Import Export GmbH", "Handelsgesellschaft"),
    "switzerland": ("Import AG", "Handels AG"),
    "france": ("import export SARL", "société de négoce"),
    "netherlands": ("import export BV", "handelsonderneming BV"),
    "belgium": ("import export BVBA", "handelsonderneming"),
    "spain": ("importaciones SL", "comercial SL"),
    "mexico": ("importaciones SA de CV", "comercializadora"),
    "italy": ("import export Srl", "commerciale Srl"),
    "portugal": ("importacao Lda", "comercio Lda"),
    "brazil": ("importadora Ltda", "comercial importadora"),
    "poland": ("import eksport sp z oo", "hurtownia"),
    "turkey": ("ithalat ihracat Ltd Sti", "dis ticaret"),
    "japan": ("輸入商社", "貿易株式会社"),
    "united arab emirates": ("Trading LLC", "General Trading LLC"),
    "saudi arabia": ("Trading Est", "import company"),
    "united kingdom": ("Import Export Ltd", "Trading Ltd"),
    "united states": ("Importing Inc", "Trading Company LLC"),
    "sweden": ("import AB", "handels AB"),
    "denmark": ("import ApS", "handel ApS"),
}

_LOCAL_TERMS: dict[str, tuple[str, ...]] = {
    "germany": ("Importeur", "Großhändler", "Handelsgesellschaft Import"),
    "austria": ("Importeur", "Großhändler"),
    "switzerland": ("Importeur", "Grossist"),
    "france": ("importateur", "grossiste", "négociant import"),
    "belgium": ("importeur", "groothandel", "importateur"),
    "netherlands": ("importeur", "groothandel", "handelsonderneming"),
    "spain": ("importador", "mayorista", "distribuidor importador"),
    "mexico": ("importador", "mayorista"),
    "italy": ("importatore", "grossista", "distributore import"),
    "portugal": ("importador", "grossista"),
    "brazil": ("importador", "distribuidor atacadista"),
    "poland": ("importer", "hurtownia"),
    "turkey": ("ithalatçı", "toptancı"),
    "japan": ("輸入商社", "卸売"),
    "south korea": ("수입업체", "도매"),
    "united arab emirates": ("importer", "trading LLC"),
    "saudi arabia": ("importer", "trading est"),
    "sweden": ("importör", "grossist"),
    "denmark": ("importør", "grossist"),
    "norway": ("importør", "grossist"),
    "finland": ("maahantuoja", "tukkukauppa"),
    "czech republic": ("dovozce", "velkoobchod"),
    "russia": ("импортер", "оптовый поставщик"),
}


# Search-engine locale per target market. Querying from inside the market surfaces
# local-language company sites that a global ("us-en") search buries.
_COUNTRY_REGIONS: dict[str, str] = {
    "germany": "de-de", "austria": "at-de", "switzerland": "ch-de",
    "france": "fr-fr", "belgium": "be-nl", "netherlands": "nl-nl",
    "spain": "es-es", "italy": "it-it", "portugal": "pt-pt", "poland": "pl-pl",
    "czech republic": "cz-cs", "sweden": "se-sv", "denmark": "dk-da",
    "norway": "no-no", "finland": "fi-fi", "ireland": "ie-en",
    "united kingdom": "uk-en", "uk": "uk-en", "greece": "gr-el",
    "turkey": "tr-tr", "russia": "ru-ru", "romania": "ro-ro", "hungary": "hu-hu",
    "united states": "us-en", "usa": "us-en", "canada": "ca-en", "mexico": "mx-es",
    "brazil": "br-pt", "argentina": "ar-es", "chile": "cl-es", "colombia": "co-es",
    "australia": "au-en", "new zealand": "nz-en", "japan": "jp-jp",
    "south korea": "kr-kr", "singapore": "sg-en", "malaysia": "my-en",
    "indonesia": "id-id", "thailand": "th-th", "vietnam": "vn-vi",
    "philippines": "ph-en", "china": "cn-zh", "united arab emirates": "ae-en",
    "uae": "ae-en", "saudi arabia": "xa-ar", "israel": "il-en",
    "south africa": "za-en", "egypt": "eg-ar", "nigeria": "ng-en",
}


def region_for_country(country: str, fallback: str = "us-en") -> str:
    """Map a target country to a DuckDuckGo/ddgs locale code."""
    return _COUNTRY_REGIONS.get(country.strip().lower(), fallback)


def build_queries(
    product: str,
    country: str,
    *,
    max_queries: int = 14,
    extra_queries: Sequence[str] = (),
) -> list[str]:
    """
    Expand a product/country pair into diversified buyer-intent search queries.

    Ordering is load-bearing: ``max_queries`` truncates the tail, so the highest-yield
    queries (explicit importer intent, then local-language trade vocabulary) come
    first and the speculative probes come last. ``extra_queries``, typically
    model-generated local-language phrasings, are interleaved near the top.
    """
    product = product.strip()
    country = country.strip()
    local_terms = _LOCAL_TERMS.get(country.lower(), ())

    tier_1 = [  # explicit buyer intent, English
        f'"{product}" importer {country}',
        f'"{product}" wholesale distributor {country}',
        f'"{product}" importers {country}',
    ]
    tier_2 = list(extra_queries)  # LLM-expanded local-language phrasings
    tier_3 = [f"{product} {term} {country}" for term in local_terms] + [
        # Region is already localised, so the bare local term is a distinct probe.
        f"{product} {term}" for term in local_terms[:2]
    ]
    # Legal-entity patterns: the highest-precision way to reach actual trading houses.
    entity_terms = _TRADE_ENTITY_TERMS.get(country.lower(), ("Import Export company",))
    tier_3b = [f"{product} {entity}" for entity in entity_terms[:3]]
    tier_4 = [f'"{product}" {role} {country}' for role in _ROLE_TERMS[3:]]
    tier_5 = [  # speculative probes that surface company pages over listicles
        f"{product} importer {country} contact email",
        f"{product} distributor {country} about us company",
        f"{product} wholesale supplier {country} trade buyer",
        f"{country} companies importing {product} from India",
    ]

    seen: set[str] = set()
    unique: list[str] = []
    for query in (*tier_1, *tier_2, *tier_3b, *tier_3, *tier_4, *tier_5):
        query = query.strip()
        key = query.lower()
        if query and key not in seen:
            seen.add(key)
            unique.append(query)
    return unique[:max_queries]


# --------------------------------------------------------------------------------------
# Search result / candidate models
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class SearchHit:
    """A single raw search-engine result."""

    title: str
    url: str
    snippet: str
    query: str
    rank: int


@dataclass(slots=True)
class Candidate:
    """A domain-level candidate aggregated from one or more search hits."""

    domain: str
    hits: list[SearchHit] = field(default_factory=list)
    signal_score: float = 0.0

    @property
    def homepage(self) -> str:
        return f"https://{self.domain}"

    @property
    def best_title(self) -> str:
        return max((h.title for h in self.hits), key=len, default=self.domain)

    @property
    def snippets(self) -> list[str]:
        return [h.snippet for h in self.hits if h.snippet]

    @property
    def source_urls(self) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for h in self.hits:
            if h.url not in seen:
                seen.add(h.url)
                out.append(h.url)
        return out

    @property
    def matched_queries(self) -> list[str]:
        return sorted({h.query for h in self.hits})


# --------------------------------------------------------------------------------------
# Search backends
# --------------------------------------------------------------------------------------

_USER_AGENTS: tuple[str, ...] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) "
    "Version/17.4 Safari/605.1.15",
)


def _load_ddg_client():
    """Return a DDGS class from whichever package is installed, else ``None``."""
    try:  # maintained package
        from ddgs import DDGS  # type: ignore

        return DDGS
    except ImportError:
        pass
    try:  # legacy package name
        from duckduckgo_search import DDGS  # type: ignore

        return DDGS
    except ImportError:
        return None


def _search_via_library(query: str, max_results: int, region: str) -> list[dict]:
    ddgs_cls = _load_ddg_client()
    if ddgs_cls is None:
        return []
    with ddgs_cls(timeout=20) as ddgs:
        try:
            results = ddgs.text(query, region=region, safesearch="off", max_results=max_results)
        except TypeError:
            # Older signatures use `keywords=` and may not accept `region`.
            results = ddgs.text(keywords=query, max_results=max_results)
        return list(results or [])


def _search_via_html(query: str, max_results: int, client: httpx.Client) -> list[dict]:
    """Fallback: DuckDuckGo's keyless HTML endpoint, parsed with BeautifulSoup."""
    from bs4 import BeautifulSoup  # imported lazily; scraper.py owns the hard dependency

    resp = client.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={"User-Agent": random.choice(_USER_AGENTS)},
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    out: list[dict] = []
    for node in soup.select("div.result")[: max_results * 2]:
        link = node.select_one("a.result__a")
        if not link or not link.get("href"):
            continue
        href = link["href"]
        # DDG wraps outbound links in /l/?uddg=<encoded-url>
        if "uddg=" in href:
            qs = parse_qs(urlparse(href).query)
            href = unquote(qs.get("uddg", [href])[0])
        snippet_node = node.select_one(".result__snippet")
        out.append(
            {
                "title": link.get_text(" ", strip=True),
                "href": href,
                "body": snippet_node.get_text(" ", strip=True) if snippet_node else "",
            }
        )
        if len(out) >= max_results:
            break
    return out


def run_search(
    query: str,
    *,
    max_results: int = 12,
    region: str = "us-en",
    client: httpx.Client | None = None,
    retries: int = 2,
) -> list[SearchHit]:
    """Execute one query with backend fallback and polite retry/backoff."""
    owns_client = client is None
    client = client or httpx.Client(timeout=20.0, follow_redirects=True)
    raw: list[dict] = []
    try:
        for attempt in range(retries + 1):
            try:
                raw = _search_via_library(query, max_results, region)
                if raw:
                    break
                raw = _search_via_html(query, max_results, client)
                if raw:
                    break
            except Exception as exc:  # rate limits, transient network, parser drift
                logger.debug("search attempt %s failed for %r: %s", attempt + 1, query, exc)
                if attempt == retries:
                    logger.warning("search failed for %r: %s", query, exc)
                    return []
            time.sleep(1.5 * (attempt + 1) + random.random())
    finally:
        if owns_client:
            client.close()

    hits: list[SearchHit] = []
    for rank, item in enumerate(raw, start=1):
        url = (item.get("href") or item.get("url") or "").strip()
        if not url or not url.startswith("http") or _BINARY_PATH_RE.search(urlparse(url).path):
            continue
        hits.append(
            SearchHit(
                title=(item.get("title") or "").strip(),
                url=url,
                snippet=(item.get("body") or item.get("snippet") or "").strip(),
                query=query,
                rank=rank,
            )
        )
    return hits


# --------------------------------------------------------------------------------------
# Aggregation + pre-ranking
# --------------------------------------------------------------------------------------

_BUYER_KEYWORDS: tuple[str, ...] = (
    "importer", "import", "importeur", "importador", "importatore", "importör",
    "distributor", "distribution", "wholesale", "wholesaler", "großhändler",
    "grosshandel", "groothandel", "mayorista", "grossista", "trading", "trade",
    "supplier", "b2b", "procurement", "sourcing", "buyer",
)

# Phrases that mark supplier-side pages or listicles rather than real buyers.
_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    # Supplier-side self-description (i.e. the exporter's competitors)
    "manufacturer in", "manufacturer &", "manufacturer,", "exporter from",
    "indian exporter", "exporter in", "leading exporter", "exporter & supplier",
    "manufacturer and exporter", "we export", "oem", "factory direct",
    # Listicles, directories and lead-gen
    "top 10", "top 20", "list of", "buyers and importers in", "directory",
    "marketplace", "b2b portal", "suppliers list", "wholesale suppliers",
    "rfq", "get quotes", "post your requirement", "verified buyers",
    # Trade-data and market-research publishers
    "import data", "export data", "customs data", "hs code", "shipment records",
    "market size", "market share", "market report", "market outlook",
    "industry report", "market insights", "cagr", "forecast period",
    # Irrelevant page types
    "job", "career", "vacancy", "press release", "blog post",
)

# The exporter is Indian, so Indian (and typical rival-supplier) domains are almost
# always competitors rather than buyers. Penalised, not banned, since an Indian-owned
# distributor registered in the target market is still possible.
_SUPPLIER_SIDE_TLDS: frozenset[str] = frozenset({"in", "cn", "pk", "bd", "vn"})

# ccTLD expected for a company genuinely operating in the target market.
_COUNTRY_TLDS: dict[str, str] = {
    "germany": "de", "austria": "at", "switzerland": "ch", "france": "fr",
    "belgium": "be", "netherlands": "nl", "spain": "es", "italy": "it",
    "portugal": "pt", "poland": "pl", "czech republic": "cz", "sweden": "se",
    "denmark": "dk", "norway": "no", "finland": "fi", "ireland": "ie",
    "united kingdom": "uk", "uk": "uk", "greece": "gr", "turkey": "tr",
    "russia": "ru", "ukraine": "ua", "romania": "ro", "hungary": "hu",
    "united states": "us", "usa": "us", "canada": "ca", "mexico": "mx",
    "brazil": "br", "argentina": "ar", "chile": "cl", "colombia": "co",
    "peru": "pe", "australia": "au", "new zealand": "nz", "japan": "jp",
    "south korea": "kr", "singapore": "sg", "malaysia": "my", "indonesia": "id",
    "thailand": "th", "vietnam": "vn", "philippines": "ph", "china": "cn",
    "united arab emirates": "ae", "uae": "ae", "saudi arabia": "sa",
    "qatar": "qa", "kuwait": "kw", "oman": "om", "bahrain": "bh",
    "israel": "il", "egypt": "eg", "south africa": "za", "nigeria": "ng",
    "kenya": "ke", "morocco": "ma",
}


def _signal_score(candidate: Candidate, product: str, country: str) -> float:
    """Cheap deterministic pre-score used to budget the expensive pipeline stages."""
    score = 0.0
    # Breadth: appearing under several distinct queries is a strong relevance signal.
    score += 12.0 * min(len(candidate.matched_queries), 5)
    # Depth: high search positions.
    score += sum(max(0.0, 8.0 - 0.6 * h.rank) for h in candidate.hits[:8])

    blob = " ".join([candidate.best_title, *candidate.snippets, candidate.domain]).lower()
    score += 6.0 * sum(1 for kw in _BUYER_KEYWORDS if kw in blob)
    score -= 12.0 * sum(1 for kw in _NEGATIVE_KEYWORDS if kw in blob)

    for token in re.findall(r"[a-z]{4,}", product.lower()):
        if token in blob:
            score += 8.0
    if country.lower() in blob:
        score += 6.0

    # A trading role in the domain name is a strong, cheap buyer signal
    # ("fliesen-import.de", "xyz-handelsgesellschaft.de", "abc-trading.nl").
    domain_root = candidate.domain.rsplit(".", 1)[0]
    if any(t in domain_root for t in (
        "import", "handel", "vertrieb", "trading", "distrib", "grosshandel",
        "groothandel", "mayorista", "ithalat", "wholesale", "commerc",
    )):
        score += 20.0

    # Geography of the domain itself: the single cheapest buyer-vs-competitor signal.
    tld = candidate.domain.rsplit(".", 1)[-1]
    expected = _COUNTRY_TLDS.get(country.lower())
    if expected and tld == expected:
        score += 18.0
    elif tld in _SUPPLIER_SIDE_TLDS and tld != expected:
        score -= 25.0
    elif len(tld) == 2:
        score += 2.0  # some other ccTLD: weakly positive, could be a regional group
    return round(score, 2)


def aggregate_candidates(
    hits: Iterable[SearchHit], product: str, country: str
) -> list[Candidate]:
    """Group hits by registrable domain, drop non-company noise, and pre-rank."""
    by_domain: dict[str, Candidate] = {}
    for hit in hits:
        domain = registered_domain(hit.url)
        if not is_company_domain(domain):
            continue
        by_domain.setdefault(domain, Candidate(domain=domain)).hits.append(hit)

    candidates = list(by_domain.values())
    for cand in candidates:
        cand.signal_score = _signal_score(cand, product, country)
    candidates.sort(key=lambda c: c.signal_score, reverse=True)
    return candidates


def discover_candidates(
    product: str,
    country: str,
    *,
    max_queries: int = 14,
    results_per_query: int = 12,
    region: str = "auto",
    max_candidates: int = 30,
    extra_queries: Sequence[str] = (),
    progress_cb=None,
) -> tuple[list[Candidate], list[str]]:
    """
    Full discovery pass.

    ``region="auto"`` resolves the search locale from the target country, which
    materially improves recall of local-language importer sites.

    Returns
    -------
    (candidates, queries)
        ``candidates`` is pre-ranked and truncated to ``max_candidates``;
        ``queries`` is the exact query set executed (recorded for auditability).
    """
    if region == "auto":
        region = region_for_country(country)
    queries = build_queries(
        product, country, max_queries=max_queries, extra_queries=extra_queries
    )
    all_hits: list[SearchHit] = []

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for idx, query in enumerate(queries, start=1):
            hits = run_search(
                query, max_results=results_per_query, region=region, client=client
            )
            all_hits.extend(hits)
            if progress_cb:
                progress_cb(idx, len(queries), query, len(hits))
            # Politeness: DuckDuckGo throttles aggressively on bursts.
            time.sleep(0.8 + random.random() * 0.7)

    candidates = aggregate_candidates(all_hits, product, country)
    logger.info(
        "discovery: %s queries -> %s hits -> %s company domains",
        len(queries), len(all_hits), len(candidates),
    )
    return candidates[:max_candidates], queries


__all__: Sequence[str] = (
    "Candidate",
    "SearchHit",
    "aggregate_candidates",
    "build_queries",
    "discover_candidates",
    "is_company_domain",
    "region_for_country",
    "registered_domain",
    "run_search",
)
