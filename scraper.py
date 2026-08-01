"""
scraper.py
==========

Evidence-collection layer: given a candidate domain, fetch a small, high-value set
of pages (home / contact / about / products) and return cleaned text plus
contact channels extracted with precision-first rules.

Design principles
-----------------
* Fail soft, never crash the run. Blocked sites, parked domains, TLS errors,
  timeouts and robots.txt disallows all resolve to an empty ``SiteEvidence`` with a
  populated ``error`` field. The pipeline keeps going.
* Be a good citizen. robots.txt is honoured by default, requests are spaced out,
  and only a handful of pages per domain are fetched.
* Precision over recall on contacts. A wrong phone number is worse than a missing
  one, because an exporter acts on these. So ``mailto:`` and ``tel:`` links come
  first, bare regex over body text only counts when anchored by a phone label or an
  international prefix, and email TLDs are validated. This is what stops product
  dimensions ("40 50 82 98 114") being reported as a sales line.
* Give the model structure, not soup. Boilerplate is stripped, text is budgeted,
  and every page is labelled with its role so the model can weight an About page
  above a product grid.
"""

from __future__ import annotations

import logging
import re
import time
import urllib.robotparser as robotparser
from dataclasses import dataclass, field
from typing import Iterable, Sequence
from urllib.parse import unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36 ExumoImporterDiscovery/1.0"
)

# --------------------------------------------------------------------------------------
# Contact patterns
# --------------------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}")

# Common anti-scrape obfuscation: "sales (at) acme (dot) com"
OBFUSCATED_EMAIL_RE = re.compile(
    r"([A-Za-z0-9._%+\-]{2,})\s*(?:\(|\[)?\s*(?:at)\s*(?:\)|\])?\s*"
    r"([A-Za-z0-9.\-]{2,})\s*(?:\(|\[)?\s*(?:dot)\s*(?:\)|\])?\s*([A-Za-z]{2,24})",
    re.I,
)

# A phone number only counts if a phone label precedes it...
PHONE_CONTEXT_RE = re.compile(
    r"(?:tel|telephone|telefon|telefoon|téléphone|teléfono|telefono|phone|fon|"
    r"mobil|mobile|handy|hotline|call us|contact number|whatsapp)"
    r"[\s.: /]*((?:\+|00)?\d[\d\s().\-]{6,20}\d)",
    re.I,
)
# ...or it is unambiguously international.
INTL_PHONE_RE = re.compile(r"(?:\+|\b00)\d[\d\s().\-]{6,20}\d")

LINKEDIN_RE = re.compile(
    r"https?://(?:[a-z]{2,3}\.)?linkedin\.com/(?:company|in|school)/[A-Za-z0-9\-_%.]+", re.I
)

# TLDs an email address may plausibly end in. Anything else is almost certainly a
# regex artefact from running text, such as "preis@z.bei" inside German copy.
_VALID_EMAIL_TLDS: frozenset[str] = frozenset(
    """com net org info biz edu gov mil int co io ai app dev online site shop store
    biz name pro eu asia
    de at ch fr be nl lu it es pt ie uk gb dk se no fi is pl cz sk hu ro bg gr hr si
    lt lv ee ru ua by tr rs ba mk al md ge am az kz uz
    us ca mx br ar cl pe co ve uy py bo ec cr pa gt do cu
    cn jp kr tw hk sg my id th vn ph in pk bd lk np kh la mm
    au nz fj pg
    ae sa qa kw om bh jo lb il ir iq ye sy
    za ng ke gh eg ma tn dz et tz ug zm zw sn ci cm
    """.split()
)

_EMAIL_JUNK_LOCALS = frozenset({"example", "email", "your", "name", "user", "someone", "test"})

# System-generated mailboxes that are technically valid but useless to a salesperson:
# Microsoft tenant routing addresses, and GUID-style local parts left behind by
# form builders and email-obfuscation scripts.
_EMAIL_MACHINE_DOMAINS = (".onmicrosoft.com", ".sentry.io", ".mail.protection.outlook.com")
_GUID_LOCAL_RE = re.compile(r"^[a-z]?[0-9a-f]{16,}$", re.I)

# Right-to-left pages wrap phone numbers in bidi control characters and pad them
# with non-breaking spaces. Both are invisible, survive a naive strip(), and would
# be copied into a CSV or a click-to-call link as broken text.
_INVISIBLE_RE = re.compile(r"[​-‏‪-‮⁦-⁩؜﻿]")


def _strip_invisible(value: str) -> str:
    return _INVISIBLE_RE.sub("", value).replace(" ", " ")
_EMAIL_JUNK_DOMAINS = (
    "example.com", "sentry.io", "wixpress.com", "domain.com", "email.com",
    "yourcompany.com", "sentry-cdn.com", "schema.org", "w3.org", "googleapis.com",
    "your-domain.com", "mydomain.com", "site.com",
)

# --------------------------------------------------------------------------------------
# Page discovery
# --------------------------------------------------------------------------------------

# Pages worth spending a request on, in fetch-priority order. Hints are matched against
# whole URL path segments, and anchor text as words. Substring matching produced
# false positives such as "/trockenbauprofile" being read as a company profile page.
_PAGE_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "contact",
        ("contact", "contacts", "contact-us", "contactus", "kontakt", "kontakte",
         "contacto", "contatti", "contactez-nous", "contact-nous", "impressum",
         "imprint", "legal-notice", "mentions-legales", "get-in-touch", "reach-us",
         "iletisim", "kontakty", "contacte"),
    ),
    (
        "about",
        ("about", "about-us", "aboutus", "company", "company-profile", "unternehmen",
         "ueber-uns", "über-uns", "wir-ueber-uns", "chi-siamo", "quienes-somos",
         "sobre-nosotros", "qui-sommes-nous", "a-propos", "over-ons", "who-we-are",
         "our-company", "our-story", "empresa", "azienda", "firma", "hakkimizda"),
    ),
    (
        "products",
        ("products", "product", "produkte", "produits", "productos", "prodotti",
         "sortiment", "range", "catalog", "catalogue", "katalog", "brands", "marken",
         "assortment", "collections", "solutions"),
    ),
    (
        "imports",
        ("import", "imports", "wholesale", "grosshandel", "großhandel", "groothandel",
         "distribution", "distributors", "trade", "b2b", "partner", "partners",
         "suppliers", "sourcing", "services", "business"),
    ),
)

_SKIP_LINK_RE = re.compile(
    r"(login|signin|sign-in|register|cart|warenkorb|checkout|account|konto|privacy|"
    r"datenschutz|cookie|terms|agb|careers?|jobs?|stellenangebote|blog/\d|wp-admin|"
    r"feed|rss|\.pdf$|\.jpe?g$|\.png$|\.zip$)",
    re.I,
)

_WORD_SPLIT_RE = re.compile(r"[^a-z0-9äöüßàâçéèêëîïôûùñáíóúãõ]+")


# --------------------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class PageContent:
    url: str
    kind: str  # home | contact | about | products | imports
    title: str
    text: str


@dataclass(slots=True)
class SiteEvidence:
    """Everything the scraper could learn about one candidate domain."""

    domain: str
    final_url: str = ""
    pages: list[PageContent] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    linkedin_urls: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return bool(self.pages)

    @property
    def page_urls(self) -> list[str]:
        return [p.url for p in self.pages]

    @property
    def site_title(self) -> str:
        return self.pages[0].title if self.pages else ""

    def combined_text(self, budget: int = 14_000) -> str:
        """Concatenate page text with role headers, capped to a token-friendly budget."""
        chunks: list[str] = []
        remaining = budget
        for page in self.pages:
            if remaining <= 0:
                break
            header = f"\n\n===== [{page.kind.upper()}] {page.url} =====\n"
            body = page.text[: max(0, remaining - len(header))]
            chunks.append(header + body)
            remaining -= len(header) + len(body)
        return "".join(chunks).strip()


# --------------------------------------------------------------------------------------
# Contact extraction
# --------------------------------------------------------------------------------------


def _clean_email(raw: str, site_domain: str = "") -> str | None:
    email = _strip_invisible(raw).strip().strip(".,;:<>()[]'\"").lower()
    if not email or email.count("@") != 1 or len(email) > 80 or ".." in email:
        return None
    local, _, domain = email.partition("@")
    if len(local) < 2 or "." not in domain:
        return None
    if local in _EMAIL_JUNK_LOCALS:
        return None
    if any(domain.endswith(junk) for junk in _EMAIL_JUNK_DOMAINS):
        return None
    if any(domain.endswith(junk) for junk in _EMAIL_MACHINE_DOMAINS):
        return None
    # A hex blob for a local part is a machine mailbox, not a person or a department.
    if _GUID_LOCAL_RE.match(local.replace("-", "")):
        return None
    tld = domain.rsplit(".", 1)[-1]
    # Accept unusual TLDs only when the address is on the company's own domain.
    if tld not in _VALID_EMAIL_TLDS and not (site_domain and domain.endswith(site_domain)):
        return None
    return email


def _clean_phone(raw: str) -> str | None:
    """Keep only strings that plausibly are dialable numbers."""
    candidate = re.sub(r"\s{2,}", " ", _strip_invisible(raw).strip().strip(".,;:-/"))
    # Sources sometimes concatenate a literal "+" with an already-prefixed number,
    # yielding "++4915…". Collapse to a single leading plus.
    candidate = re.sub(r"^\++", "+", candidate)
    digits = re.sub(r"\D", "", candidate)
    if not 8 <= len(digits) <= 15:
        return None
    if candidate.count("/") > 1 or candidate.count("(") > 1:
        return None
    # Dimension lists and part numbers: many short groups, no dialling prefix.
    groups = [g for g in re.split(r"[\s.\-]+", candidate) if g]
    if len(groups) > 5 and not candidate.startswith(("+", "00")):
        return None
    if re.search(r"(19|20)\d{2}\s*[-–]\s*(19|20)\d{2}", candidate):
        return None
    return candidate


def _dedupe(values: Iterable[str], limit: int, key_fn=None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        key = key_fn(value) if key_fn else re.sub(r"\s+", "", value.lower())
        if key and key not in seen:
            seen.add(key)
            out.append(value)
        if len(out) >= limit:
            break
    return out


def _phone_key(phone: str) -> str:
    """Collapse formatting *and* national/international spellings of one number."""
    digits = re.sub(r"\D", "", phone)
    # "+492452963555" and "02452963555" are the same line: drop the country code
    # heuristically by keeping the last 9 significant digits.
    return digits[-9:] if len(digits) > 9 else digits


def extract_contacts(
    soup: BeautifulSoup, text: str, site_domain: str = ""
) -> tuple[list[str], list[str], list[str]]:
    """
    Pull emails, phones and LinkedIn URLs from one parsed page.

    Ordering matters: explicit ``mailto:``/``tel:`` links are emitted first so the
    downstream "pick the best contact" step sees the highest-confidence values first.
    """
    emails: list[str] = []
    phones: list[str] = []
    linkedin: list[str] = []

    # 1. Explicit links, the highest-precision source.
    for anchor in soup.find_all("a", href=True):
        href = unquote(anchor["href"].strip())
        low = href.lower()
        if low.startswith("mailto:"):
            cleaned = _clean_email(low[7:].split("?")[0], site_domain)
            if cleaned:
                emails.append(cleaned)
        elif low.startswith("tel:"):
            cleaned = _clean_phone(href[4:])
            if cleaned:
                phones.append(cleaned)
        elif "linkedin.com/" in low:
            linkedin.extend(LINKEDIN_RE.findall(urljoin("https://", href)))

    html = str(soup)

    # 2. Body text and markup regex: medium precision, so validated harder.
    for match in EMAIL_RE.findall(html):
        cleaned = _clean_email(match, site_domain)
        if cleaned:
            emails.append(cleaned)
    for local, domain, tld in OBFUSCATED_EMAIL_RE.findall(text):
        cleaned = _clean_email(f"{local}@{domain}.{tld}", site_domain)
        if cleaned:
            emails.append(cleaned)

    # 3. Phones only when labelled or internationally formatted (see module docstring).
    for match in PHONE_CONTEXT_RE.findall(text) + INTL_PHONE_RE.findall(text):
        cleaned = _clean_phone(match)
        if cleaned:
            phones.append(cleaned)

    linkedin.extend(LINKEDIN_RE.findall(html))

    return _dedupe(emails, 12), _dedupe(phones, 8, _phone_key), _dedupe(linkedin, 5)


def _visible_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form", "template"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s{2,}", " ", text)


# --------------------------------------------------------------------------------------
# Link classification
# --------------------------------------------------------------------------------------


def _segment_matches(segment: str, hint: str) -> bool:
    segment = segment.rsplit(".", 1)[0] if "." in segment else segment
    return segment == hint or segment.startswith((f"{hint}-", f"{hint}_"))


def _classify_link(path: str, label: str) -> str | None:
    """Return the page-kind for a link, or None. Segment/word matching only."""
    segments = [s.lower() for s in unquote(path).split("/") if s]
    label_words = {w for w in _WORD_SPLIT_RE.split(label.lower()) if w}
    label_flat = re.sub(r"[\s_]+", "-", label.strip().lower())

    for kind, hints in _PAGE_HINTS:
        for hint in hints:
            if any(_segment_matches(seg, hint) for seg in segments):
                return kind
            if hint == label_flat or ("-" not in hint and hint in label_words):
                return kind
    return None


def _discover_links(soup: BeautifulSoup, base_url: str, host: str) -> dict[str, str]:
    """Map page-kind -> best internal URL (shallowest match wins), one per kind."""
    found: dict[str, tuple[int, str]] = {}
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        absolute = urljoin(base_url, href).split("#")[0]
        parsed = urlparse(absolute)
        if parsed.scheme not in ("http", "https") or host not in parsed.netloc.lower():
            continue
        if _SKIP_LINK_RE.search(absolute):
            continue
        kind = _classify_link(parsed.path, anchor.get_text(" ", strip=True))
        if not kind:
            continue
        # Prefer the shallowest match: "/ueber-uns" beats "/ueber-uns/service/x".
        depth = len([seg for seg in parsed.path.split("/") if seg])
        if kind not in found or depth < found[kind][0]:
            found[kind] = (depth, absolute)
    return {kind: url for kind, (_depth, url) in found.items()}


# --------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------


class RobotsCache:
    """Per-host robots.txt cache. Fails open (allow) when robots.txt is unreachable."""

    def __init__(self, user_agent: str = DEFAULT_USER_AGENT) -> None:
        self.user_agent = user_agent
        self._cache: dict[str, robotparser.RobotFileParser | None] = {}

    def allowed(self, url: str, client: httpx.Client) -> bool:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._cache:
            parser: robotparser.RobotFileParser | None = None
            try:
                resp = client.get(f"{origin}/robots.txt", timeout=8.0)
                if resp.status_code == 200 and len(resp.text) < 500_000:
                    parser = robotparser.RobotFileParser()
                    parser.parse(resp.text.splitlines())
            except Exception:
                parser = None  # unreachable robots.txt -> assume allowed
            self._cache[origin] = parser
        parser = self._cache[origin]
        if parser is None:
            return True
        try:
            return parser.can_fetch(self.user_agent, url)
        except Exception:
            return True


class SiteScraper:
    """
    Fetches and parses a bounded set of pages per candidate domain.

    Safe to share across threads: ``httpx.Client`` is thread-safe and the robots
    cache only ever does idempotent dict writes.
    """

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        max_pages: int = 4,
        respect_robots: bool = True,
        user_agent: str = DEFAULT_USER_AGENT,
        per_page_chars: int = 6_000,
        request_delay: float = 0.6,
    ) -> None:
        self.max_pages = max(1, max_pages)
        self.respect_robots = respect_robots
        self.per_page_chars = per_page_chars
        self.request_delay = request_delay
        self.robots = RobotsCache(user_agent)
        self._client = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                "Accept-Language": "en-US,en;q=0.9,de;q=0.6,fr;q=0.6,es;q=0.6",
            },
        )

    # -- lifecycle ---------------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "SiteScraper":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # -- internals ---------------------------------------------------------------

    def _get(self, url: str) -> httpx.Response | None:
        if self.respect_robots and not self.robots.allowed(url, self._client):
            logger.debug("robots.txt disallows %s", url)
            return None
        try:
            resp = self._client.get(url)
        except httpx.HTTPError as exc:
            logger.debug("fetch failed %s: %s", url, exc)
            return None
        if resp.status_code >= 400:
            logger.debug("fetch %s -> HTTP %s", url, resp.status_code)
            return None
        ctype = resp.headers.get("content-type", "").lower()
        if "html" not in ctype and "xml" not in ctype:
            return None
        if len(resp.content) > 4_000_000:  # guard against pathological pages
            return None
        return resp

    def _parse_page(
        self, resp: httpx.Response, kind: str
    ) -> tuple[PageContent, BeautifulSoup]:
        soup = BeautifulSoup(resp.text, "lxml")
        title = soup.title.get_text(strip=True) if soup.title else ""
        # Keep a pristine copy for link discovery; _visible_text mutates the tree.
        link_soup = BeautifulSoup(resp.text, "lxml")
        text = _visible_text(soup)[: self.per_page_chars]
        return PageContent(url=str(resp.url), kind=kind, title=title, text=text), link_soup

    # -- public API --------------------------------------------------------------

    def scrape(self, domain: str) -> SiteEvidence:
        """Scrape one domain. Never raises; failures are reported on the result."""
        evidence = SiteEvidence(domain=domain)

        home_resp = None
        for scheme in ("https", "http"):
            home_resp = self._get(f"{scheme}://{domain}")
            if home_resp is not None:
                break
        if home_resp is None:
            evidence.error = "homepage unreachable (blocked, offline, or robots-disallowed)"
            return evidence

        evidence.final_url = str(home_resp.url)
        home_page, home_soup = self._parse_page(home_resp, "home")
        evidence.pages.append(home_page)

        all_emails, all_phones, all_linkedin = extract_contacts(
            home_soup, home_page.text, domain
        )
        all_emails, all_phones, all_linkedin = list(all_emails), list(all_phones), list(all_linkedin)

        host = urlparse(evidence.final_url).netloc.lower().removeprefix("www.")
        links = _discover_links(home_soup, evidence.final_url, host)

        # Fetch in priority order: contact first (best contact yield), then about, etc.
        for kind, _hints in _PAGE_HINTS:
            if len(evidence.pages) >= self.max_pages:
                break
            url = links.get(kind)
            if not url or url in evidence.page_urls:
                continue
            time.sleep(self.request_delay)
            resp = self._get(url)
            if resp is None:
                continue
            page, soup = self._parse_page(resp, kind)
            if not page.text:
                continue
            evidence.pages.append(page)
            e, p, l = extract_contacts(soup, page.text, domain)
            all_emails.extend(e)
            all_phones.extend(p)
            all_linkedin.extend(l)

        evidence.emails = _dedupe(all_emails, 12)
        evidence.phones = _dedupe(all_phones, 8, _phone_key)
        evidence.linkedin_urls = _dedupe(all_linkedin, 5)

        # Prefer addresses on the company's own domain, then role-based inboxes,
        # they are far stronger leads than a personal gmail on a contact form.
        root = domain.split(".")[0]
        role_prefixes = ("sales", "info", "import", "purchas", "einkauf", "office", "contact")
        evidence.emails.sort(
            key=lambda e: (
                root not in e.split("@")[-1],
                not e.split("@")[0].startswith(role_prefixes),
            )
        )
        return evidence


def scrape_domain(domain: str, **kwargs) -> SiteEvidence:
    """Convenience one-shot wrapper (creates and disposes its own client)."""
    with SiteScraper(**kwargs) as scraper:
        return scraper.scrape(domain)


__all__: Sequence[str] = (
    "PageContent",
    "RobotsCache",
    "SiteEvidence",
    "SiteScraper",
    "extract_contacts",
    "scrape_domain",
)
