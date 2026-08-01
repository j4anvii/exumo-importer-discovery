# Importer Discovery Engine

Finds and ranks the N most relevant importer companies for an Indian exporter entering a foreign
market, starting from just a product name and a target country.

```bash
python main.py --product "Ceramic Tiles" --country "Germany" --top-n 10
```

Each result carries: Company Name, Website URL, Relevance Score (0-100), Match Reason, Contact
Email, Contact Phone, Contact LinkedIn, and Sources Used.

---

## 1. The problem this actually solves

Searching for `"Ceramic Tiles importer Germany"` does not return German importers. I ran that query
early on and got, roughly in this order:

1. Indian and Chinese tile manufacturers doing SEO against the phrase "importer Germany"
2. B2B directories (Alibaba, IndiaMART, ExportHub) selling lead lists
3. Trade-data vendors (Volza, ImportGenius) selling customs records
4. Market research publishers ("Germany Ceramic Tiles Market Size 2026-2032")

Every one of those is a competitor, a middleman, or a report. None of them is a buyer. The first
genuinely German distributor showed up below rank 10.

So the hard part is not calling a search API. The hard part is precision: pulling a small number of
real buyers out of a large volume of well optimised noise. The architecture below is built around
that single problem.

---

## 2. Architecture

```
  product + country
         |
         v
+----------------------+   1 LLM call
| 0. QUERY EXPANSION   |<-------------  translates the product and buyer vocabulary
|    extractor.py      |                into the target market's trade language
+----------+-----------+
           v
+----------------------+
| 1. DISCOVER          |   DuckDuckGo (no API key) x N localised queries
|    search_agent.py   |   group hits by registrable domain
|                      |   drop directories, marketplaces, research, social
|                      |   deterministic pre-rank on cheap signals
+----------+-----------+
           v  top ~20 domains
+----------------------+
| 2. ENRICH            |   fetch home + contact + about + product pages
|    scraper.py        |   robots.txt honoured, thread pool, fails soft
|                      |   returns cleaned text + verified emails/phones/LinkedIn
+----------+-----------+
           v  evidence bundle
+----------------------+   1 LLM call per candidate
| 3. EVALUATE          |   Pydantic-validated structured output:
|    extractor.py      |   5 independent criterion sub-scores + grounded reasoning
+----------+-----------+
           v
+----------------------+
| 4. RANK              |   fixed weight vector, ceilings, dedupe, top-N
|    extractor.py      |
+----------+-----------+
           v
     table + JSON + CSV   (main.py)
```

| File | Responsibility |
|---|---|
| `main.py` | CLI, stage orchestration, thread pools, progress, rendering, export |
| `search_agent.py` | Query building, keyless search with backend fallback, domain aggregation, noise filtering, pre-ranking |
| `scraper.py` | Bounded polite crawling, boilerplate stripping, contact extraction |
| `extractor.py` | Prompts, Pydantic schemas, LLM backends, scoring, ceilings, dedupe |

---

## 3. Design decisions

### 3.1 The model scores criteria, Python computes the score

The model never returns "this company is an 82". It returns five independent 0-100 judgements
(`buyer_role_fit`, `product_match`, `market_fit`, `evidence_quality`, `contactability`), and the
final number is a fixed weighted sum computed in `compute_relevance_score()`.

Three reasons for splitting it this way:

* Consistency. Asking an LLM to "score this out of 100" produces drift between candidates and
  between runs. Asking "how strongly does the evidence show this company buys rather than
  manufactures?" is a narrower question and the answers are much more stable.
* Auditability. Every point in the final score traces back to a named criterion, and the full
  breakdown ships in the JSON output. A sales team can argue with the ranking on specific grounds
  instead of just distrusting it.
* Tunability. Re-weighting for a different exporter profile is a one-line dict change rather than a
  prompt rewrite.

### 3.2 Search stays deterministic, judgement goes to the model

`search_agent.py` makes no LLM calls in its core path. Search results are noisy and free, so that
stage optimises for recall using rules that are debuggable and reproducible. All the precision work
happens during evaluation, where the model reads the company's own website.

The one exception is the optional query expansion call described below, which is a translation
task rather than a judgement task, and falls back to a built-in term table if it fails.

### 3.3 Query localisation

An English query returns English-language SEO pages. A German query returns German companies.
Before searching, one LLM call turns "Ceramic Tiles" plus "Germany" into local trade vocabulary
such as `Fliesen Importeur Großhandel` or `Keramikfliesen Distributor`, and those queries run
against a locale-matched search region (`de-de`, derived automatically from `--country`).

In testing this produced German, Arabic and Dutch query sets from the same code path, including
script changes. Disable it with `--no-query-expansion` and discovery falls back to a static
local-term table covering about 25 markets.

### 3.4 Legal-entity name patterns

This turned out to be the highest-precision discovery signal in the whole pipeline.

Importers put their role in their registered company name, not in their meta tags. Manufacturers
are the ones optimising for the word "importer". So alongside the obvious queries, the tool searches
for local legal-entity patterns: `Import Export GmbH`, `Handelsgesellschaft mbH`, `Vertriebs GmbH`
for Germany, `General Trading LLC` for the UAE, `importadora Ltda` for Brazil, and so on for about
20 markets.

Adding those patterns took the Ceramic Tiles to Germany run from one genuine buyer in twenty
candidates to three genuine buyers in the top three.

### 3.5 Cheap pre-ranking protects the expensive stages

Scraping and LLM evaluation cost time and money. Search results do not. A deterministic signal
score (query breadth, search position, buyer-vocabulary hits, product-token hits, domain geography)
orders candidates so `--max-candidates` spends its budget on the strongest leads.

The most useful single signal is the domain itself. A `.de` domain on a German market search scores
+18, while `.in`, `.cn` and `.pk` domains score -25, because for an Indian exporter an Indian domain
is almost always a competitor. It is a penalty rather than a ban, since an Indian-owned distributor
registered in the target market would be an excellent lead. A trading word in the domain
(`fliesen-import.de`, `xyz-handelsgesellschaft.de`) adds another +20.

### 3.6 Contacts are extracted by code, then selected by the model

The model is never asked to produce an email address. It picks one from a verified list that
`scraper.py` pulled off the actual pages, and `_normalise_contact()` discards anything the model
returns that is not in that list. A hallucinated `ceo@company.com` cannot reach the output.

Matching is tolerant of reformatting but not of invention. Models routinely rewrite
`07071 / 151-151` as `+49 7071 151-151`, which is the same line and should not be thrown away, so
comparison falls back to matching trailing digits.

Extraction itself is precision-first, because an exporter acts on these values:

* `mailto:` and `tel:` links are read first, since they are unambiguous
* a bare number in body text only counts if a phone label precedes it (`Tel`, `Telefon`, `Hotline`)
  or it is unambiguously international (`+`, `00`)
* email TLDs are validated against a known list, unless the address sits on the company's own domain

Before those rules were in place the scraper reported a tile size chart (`40 50 82 98 114`) as a
sales line, and `preis@z.bei` as an email address. Both are filtered now.

### 3.7 Pluggable LLM backend

The pipeline needs one capability from a model: given a system prompt and a user prompt, return an
object matching a Pydantic schema. That is expressed as a small `LLMBackend` interface with three
implementations, chosen with `--backend`:

| Backend | Auth | Structured output | Notes |
|---|---|---|---|
| `anthropic` | `ANTHROPIC_API_KEY` | Native, via `messages.parse` | Reference path, fastest, fully parallel |
| `claude-cli` | Existing Claude Code login, no key | Prompted JSON, validated and repaired | Slower, one process per call |
| `groq` | Free `GROQ_API_KEY` | Enforced `json_schema` | Very fast, tight free-tier quotas |

Only the transport differs. Prompts, schemas, weights and ceilings are shared, so switching backends
changes the judgement quality but never the ranking methodology.

Two details that mattered in practice:

* Each backend has a `probe()` that runs at startup and does one trivial round trip. An expired CLI
  login or a key with no credits otherwise only surfaces after several minutes of search and
  scraping. Configuration errors are also excluded from the retry loop, so a missing login fails
  once instead of three times per candidate.
* Parallelism is a property of the backend, not a user setting. `claude-cli` spawns a process per
  call and is capped at 3 concurrent; `groq` is capped at 1 and paces itself against its own quota
  headers. `--workers` is an upper bound.

### 3.8 Model choice

The brief suggested `claude-3-5-sonnet`, which was retired on 2025-10-28 and now returns 404. The
Anthropic backend defaults to `claude-sonnet-5` instead, overridable with `--model` or
`$ANTHROPIC_MODEL`. The rubric system prompt is identical for every candidate and is sent with
`cache_control`, so on that backend it is billed once per run rather than once per candidate.

### 3.9 Failing soft

About a third of candidate sites are unreachable in practice: Cloudflare challenges, dead domains,
TLS errors, robots.txt disallows. Every one of those resolves to an empty evidence bundle with a
populated `error` field. The candidate is still evaluated from search evidence alone, and its score
is capped at 55 so an unverifiable lead can never outrank a verified one. A single bad domain never
takes down a run.

### 3.10 Politeness and legality

Public pages only. `robots.txt` is honoured by default, `--ignore-robots` exists but is not the
default, the User-Agent is descriptive, at most 4 pages are fetched per domain, and requests are
spaced out. No logins, no paywall circumvention, no CAPTCHA handling.

The contact details collected are business contact points the companies publish themselves. B2B
outreach into the EU still carries GDPR obligations on the sender, which are outside the scope of
this tool.

---

## 4. Data sources

| Source | Used for | Access |
|---|---|---|
| DuckDuckGo, via `ddgs` (which fans out across DDG, Google, Brave, Yahoo, Mojeek) | Candidate discovery | No key |
| DuckDuckGo HTML endpoint | Fallback when the library backend is rate limited | No key |
| Candidate companies' own websites | Identity, role, product range, market, contacts | Public pages |
| LLM API (Anthropic, Claude CLI or Groq) | Query localisation, extraction, scoring | See setup |

Deliberately excluded as candidates, though still useful as discovery paths: Alibaba, IndiaMART,
ExportHub, Europages, Kompass, ThomasNet and similar directories; Volza, ImportGenius, Panjiva and
other customs-data vendors; market research publishers; social networks; and institutional domains.
The full list is `_NON_COMPANY_DOMAINS` in `search_agent.py`.

Not used: paid customs and bill-of-lading databases. They are the highest quality importer signal
available commercially and the obvious next step, but the brief called for zero-key sources.

---

## 5. Ranking methodology

### 5.1 Weighted criteria

| Criterion | Weight | Question it answers |
|---|---:|---|
| `buyer_role_fit` | 35% | Does this company buy, import or distribute, rather than only manufacture or export? |
| `product_match` | 30% | Does its actual traded range cover this product category? |
| `market_fit` | 15% | Does it operate in, or distribute into, the target country? |
| `evidence_quality` | 10% | How verifiable is all of the above from its own website? |
| `contactability` | 10% | Can the exporter actually reach a decision maker? |

```
score = sum(criterion_score * weight)     # 0-100
```

`buyer_role_fit` and `product_match` carry 65% between them because they cover the two ways this
task fails in practice: returning a competitor, or returning a company in the wrong product world.

### 5.2 Ceilings

Applied after the weighted sum, so a confident-sounding but unverifiable lead cannot climb:

| Condition | Effect |
|---|---|
| Model judged it is not a buyer-side company | capped at 35 |
| Website unreachable, judged on search evidence alone | capped at 55 |
| No email, phone or LinkedIn found anywhere | capped at 88 |
| Model reported low confidence | multiplied by 0.92 |

Every applied ceiling is recorded in the record's `notes` field, so a low score is never a mystery.

This is the part that does the real work. In the Germany run, Marazzi Group scored
`product_match: 100` and was still held at 35 because `buyer_role_fit` was 0. A perfect product
match that is not a buyer should never outrank an actual buyer.

### 5.3 Reading the bands

| Score | Meaning |
|---|---|
| 80-100 | Verified importer or distributor in the right category and market, with a working contact channel. Contact these first. |
| 60-79 | Credible buyer with a gap: adjacent product range, thin evidence, or weak contact details. Worth qualifying. |
| 40-59 | Plausible but unverified, usually because the site could not be read. |
| under 40 | Not a buyer. Manufacturer, exporter, directory, or unrelated business. Kept in the JSON for transparency. |

### 5.4 Deduplication

Results are de-duplicated on both host and normalised company name. Legal-form suffixes (GmbH,
B.V., S.p.A., Ltd) and punctuation are stripped first, so "Acme GmbH" and "ACME Handels GmbH" on
the same host collapse to the higher-scoring record.

---

## 6. Assumptions

1. The exporter is Indian and wants buyers. This is encoded throughout: supplier-side domains are
   penalised, and the prompt explicitly ranks manufacturers and fellow exporters as poor matches.
2. Accuracy beats volume. The brief says so, and the ceilings enforce it. The tool would rather
   return 6 verified leads than 10 with 4 guesses, so `--top-n 10` can legitimately return fewer.
3. A company's own website is the best available evidence. A claim like "we import" on an About
   page is treated as authoritative. Shipment records are not checked, so a company could be
   describing itself aspirationally.
4. Public search reflects real market presence. Importers with no web footprint are invisible to
   this approach. That is a real recall limit, not a bug.
5. Search results are not deterministic. `ddgs` rotates backends, so two runs of the same query
   return overlapping but not identical candidate sets. Rankings are stable in character rather
   than in exact composition.
6. English plus one local language is enough coverage for a first pass. Multi-language markets like
   Belgium, Switzerland and Canada are covered in one language only.
7. Contacts are business contact points. No attempt is made to find named individuals' details.

---

## 7. Setup

Requires Python 3.10 or newer, and one of: an Anthropic API key, a logged-in Claude Code CLI, or a
free Groq key.

```bash
git clone https://github.com/j4anvii/exumo-importer-discovery.git
cd exumo-importer-discovery

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Then pick one backend.

**Option A, Anthropic API.** The reference path: native structured output, fastest, fully parallel.

```bash
export ANTHROPIC_API_KEY="sk-ant-..."        # macOS/Linux
setx ANTHROPIC_API_KEY "sk-ant-..."          # Windows, then open a new shell
```

**Option B, Claude Code CLI.** No API key needed if you already have Claude Code. Log in once:

```bash
claude          # type /login, complete the browser flow, then exit
python main.py -p "Ceramic Tiles" -c "Germany" --backend claude-cli
```

A terminal `/login` is required even if you use Claude Code elsewhere, because a spawned subprocess
does not inherit another session's auth.

**Option C, Groq.** Free key at [console.groq.com/keys](https://console.groq.com/keys), no card
required.

```bash
export GROQ_API_KEY="gsk_..."
python main.py -p "Ceramic Tiles" -c "Germany" --backend groq
```

Any of these can go in a `.env` file next to `main.py` instead. See `.env.example`.

### CLI reference

| Option | Default | Purpose |
|---|---|---|
| `-p, --product` | required | Product to export, for example `"Ceramic Tiles"` |
| `-c, --country` | required | Target market, for example `"Germany"` |
| `-n, --top-n` | 10 | Importers to return |
| `--max-candidates` | 24 | Domains carried into scraping and evaluation. The main cost/recall dial. |
| `--max-queries` | 14 | Search queries executed |
| `--results-per-query` | 12 | Results requested per query |
| `--region` | auto | Search locale, derived from `--country` unless set |
| `--max-pages` | 4 | Pages fetched per website |
| `-w, --workers` | 6 | Thread pool size, capped per backend |
| `--backend` | auto | `anthropic`, `claude-cli`, `groq`, or `auto` |
| `--model` | backend default | Model id for the chosen backend |
| `--query-expansion / --no-query-expansion` | on | Search term localisation |
| `--respect-robots / --ignore-robots` | respect | robots.txt handling |
| `--timeout` | 15.0 | Per-request HTTP timeout in seconds |
| `-o, --output` | none | Write full JSON results, including score breakdowns |
| `--csv` | none | Write the deliverable schema as CSV |
| `-v, --verbose` | off | Debug logging |

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No candidate domains found` | Search backend is rate limiting this IP. Wait a minute, or lower `--max-queries`. |
| Many sites unreachable or blocked | Normal, around 30%. Bot protection. Those candidates are still evaluated from search evidence and capped at 55. |
| `No LLM backend available` | None of the three is configured. The message lists what each one needs. |
| `key is valid but the account has no credits` | Caught at startup by the probe, so `auto` falls through instead of failing per candidate. |
| `the claude CLI is installed but not logged in` | Run `claude` in a terminal, complete `/login`, exit, re-run. |
| Fewer results than `--top-n` | By design, see assumption 2. Raise `--max-candidates` to widen the funnel. |

---

## 8. Sample results

Three product and country combinations. Full JSON with per-criterion breakdowns, evidence quotes
and the exact queries executed, plus CSV, are committed under `samples/`.

```bash
python main.py -p "Ceramic Tiles"    -c "Germany"              -n 8 -o samples/ceramic-tiles-germany.json        --csv samples/ceramic-tiles-germany.csv
python main.py -p "Basmati Rice"     -c "United Arab Emirates" -n 8 -o samples/basmati-rice-uae.json             --csv samples/basmati-rice-uae.csv
python main.py -p "Cotton Bed Linen" -c "Netherlands"          -n 8 -o samples/cotton-bed-linen-netherlands.json --csv samples/cotton-bed-linen-netherlands.csv
```

These runs used `--backend groq`. Each JSON records its own backend and model, and the three
samples were not all judged by the same model, because free-tier daily token caps forced a switch
partway through. Scores are comparable within a file rather than across files.

### 8.1 Ceramic Tiles to Germany

`openai/gpt-oss-120b`, 11 of 12 candidates evaluated.

| # | Score | Type | Company | Email | Phone |
|---|---|---|---|---|---|
| 1 | 91 | wholesale_distributor | Bayerischer Fliesenhandel GmbH | `einkauf@bay-fh.de` | +49 89 5470750 |
| 2 | 89 | wholesale_distributor | Fliesenhandel Schittek GmbH | `info@fliesenhandel-schittek.de` | +49 40 7458850 |
| 3 | 78 | wholesale_distributor | Ceramics-Vertrieb | `info@ceramics-vertrieb.de` | +49 7163 5355682 |
| 4 | 58 | wholesale_distributor | Koczwara Vertriebs-GmbH | N/A | N/A |
| 5 | 51 | retailer | TilesGranit | N/A | N/A |
| 6 | 35 | manufacturer | GAIL Ceramics International GmbH | `sales@gail.de` | +49 641 46092929 |
| 7 | 35 | manufacturer | Skytouch Ceramic Pvt. Ltd. | `info@skytouchceramic.com` | +91 7046690666 |
| 8 | 35 | exporter | Ceroto Tiles | `export@cerototiles.in` | +91 9586310209 |

The top result's contact is `einkauf@`, which is German for purchasing. Rows 7 and 8 are Indian
tile exporters, which is to say the searching exporter's own competitors, correctly classified and
capped.

### 8.2 Basmati Rice to United Arab Emirates

`openai/gpt-oss-120b`, 11 of 12 evaluated.

| # | Score | Type | Company | Email | Phone |
|---|---|---|---|---|---|
| 1 | 94 | importer | Al Saqar General Trading Establishment | `saqartrd@eim.ae` | +971 2 6777792 |
| 2 | 91 | importer | Khadem Sons General Trading CO | `hkhadim@emirates.net.ae` | N/A |
| 3 | 86 | wholesale_distributor | Vasavi Aged Rice L.L.C | `sales@vasavirice.ae` | +971 55 8456050 |
| 4 | 51 | retailer | Noon | N/A | N/A |
| 5-8 | 35 | exporter | AHK Rice (PK), Alstoe India Exports, Ewebblers, DMS Trading | | |

Query expansion generated Arabic here (`مستورد الأرز بسمتي الإمارات`), and the UAE legal-entity
pattern put two genuine importers in the top two positions. All four Indian and Pakistani rice
exporters that reached evaluation were capped at 35.

### 8.3 Cotton Bed Linen to Netherlands

`openai/gpt-oss-20b`, 5 of 10 evaluated.

| # | Score | Type | Company | Email |
|---|---|---|---|---|
| 1 | 92 | wholesale_distributor | Ranatex | `info@ranatex.nl` |
| 2 | 80 | retailer | IKEA | N/A |
| 3 | 51 | retailer | Swiss Sense | N/A |
| 4 | 32 | retailer | frenchbedroom.co.uk | N/A |
| 5 | 4 | unknown | coco-mat.com | N/A |

This is the weakest of the three runs and it shows the failure mode honestly. By the time it ran,
both stronger models had hit their daily token caps, so it fell back to `gpt-oss-20b` and lost half
the funnel to throttling. The surviving ranking is still ordered sensibly, with a Dutch textile
wholesaler above two furniture retailers above an out-of-market UK site, but with half the
candidates missing it is thinner than the first two runs.

### 8.4 What the samples show

* The competitor filter is the feature that matters. Across all three markets, every supplier-side
  company that reached evaluation was classified correctly and capped, including one with a perfect
  product match.
* Legal-entity queries are the strongest discovery signal. `Fliesenhandel`, `Vertriebs-GmbH`,
  `General Trading Establishment`: importers put their role in their registered name.
* Localisation adapts per market, producing German, Arabic and Dutch query sets from one code path.

---

## 9. Limitations and what I would build next

Known limits:

* Importers with a weak web presence are invisible to search-only discovery.
* Self-description is taken at face value. A company claiming to import is not checked against
  shipment data.
* Bot protection blocks roughly a third of candidate sites. Those leads are scored conservatively
  rather than dropped, which trades some precision for recall.
* Contacts are company-level (`info@`, `sales@`) rather than a named procurement decision maker.
* One local language per market.
* Free-tier LLM quotas were the binding constraint on the sample runs, not the design. Generating
  the three sample sets consumed 300,000 free Groq tokens across two models in a day. Groq bills
  reserved `max_tokens` against that budget, so the Groq backend caps requested output at 900
  tokens, trims the evidence budget to 5,000 characters, and paces itself to about 5 calls per
  minute. The Anthropic backend has none of those constraints and reads the full 14,000 character
  evidence bundle.

Next steps, in order of expected value:

1. Cross-check candidates against customs and bill-of-lading records to confirm they actually
   import this HS code. That turns a claim into a fact and would justify its own scoring criterion.
2. Persist domain-level verdicts so repeat runs skip re-evaluation, and so a human "good lead" or
   "bad lead" signal can be captured.
3. Build a calibration set of 50 hand-labelled companies across 5 markets, then measure
   precision@10 and tune the weight vector against ground truth instead of intuition.
4. Enrich with named procurement contacts through a compliant data provider.
5. Map the free-text product to an HS code and use it to drive both queries and product matching.
