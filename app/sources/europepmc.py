"""
Europe PMC client: search → manifest records, and fetching the text a record allows.

Manifest records hold identifiers and metadata only (no abstract or body text), so the manifest
can be committed to a public repo. Text is fetched at ingest time into data/ (not tracked):
- access "fulltext": in the PMC Open Access subset under a Creative Commons licence → JATS XML
- access "abstract": everything else → abstract only

REST docs: https://europepmc.org/RestfulWebService
"""
import time

import requests

BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
USER_AGENT = "alzheimers-rag (research corpus builder)"
PAGE_SIZE = 100          # Europe PMC maximum for resultType=core is 1000; 100 keeps responses small
REQUEST_DELAY = 0.2      # seconds between requests; Europe PMC asks clients to be polite
RETRIES = 3
TIMEOUT = 30

# Publication types that mark a record's integrity status (PubMed vocabulary, as Europe PMC returns it)
RETRACTED_TYPE = "Retracted Publication"
RETRACTION_NOTICE_TYPE = "Retraction of Publication"
CONCERN_COMMENT = "Expression of concern in"
RETRACTION_COMMENT = "Retraction in"


class EuropePMCError(RuntimeError):
    pass


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def _get(session: requests.Session, url: str, params: dict | None = None) -> requests.Response:
    """GET with retries on network errors, 429 and 5xx; raises EuropePMCError after the last try."""
    last = None
    for attempt in range(RETRIES):
        try:
            r = session.get(url, params=params, timeout=TIMEOUT)
            if r.status_code == 404:
                return r
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            last = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            last = str(e)
        time.sleep(REQUEST_DELAY * 5 * (2 ** attempt))
    raise EuropePMCError(f"GET {url} failed after {RETRIES} tries: {last}")


def search(query: str, max_results: int, session: requests.Session | None = None, sort: str | None = None):
    """Yield raw 'core' result dicts for a Europe PMC query, paging with cursorMark.

    sort: e.g. "CITED desc" or "P_PDATE_D desc"; None = Europe PMC relevance order.
    """
    session = session or _session()
    cursor, seen = "*", 0
    while seen < max_results:
        params = {
            "query": query, "format": "json", "resultType": "core",
            "pageSize": min(PAGE_SIZE, max_results - seen), "cursorMark": cursor,
        }
        if sort:
            params["sort"] = sort
        data = _get(session, f"{BASE}/search", params).json()
        results = data.get("resultList", {}).get("result", [])
        if not results:
            return
        for r in results:
            yield r
            seen += 1
            if seen >= max_results:
                return
        nxt = data.get("nextCursorMark")
        if not nxt or nxt == cursor:
            return
        cursor = nxt
        time.sleep(REQUEST_DELAY)


# ── Normalising results into manifest records ────────────────

def _norm_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    doi = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
    return doi or None


def doc_id_for(doi: str | None, pmid: str | None, pmcid: str | None, other: str | None = None) -> str:
    """Preferred stable ID: DOI, then PMID, then PMCID, then the source's own ID."""
    if doi:
        return f"doi:{doi}"
    if pmid:
        return f"pmid:{pmid}"
    if pmcid:
        return f"pmcid:{pmcid}"
    if other:
        return f"epmc:{other}"
    raise ValueError("record has no identifier")


def is_open_licence(licence: str | None) -> bool:
    """Creative Commons licences (CC0, BY, BY-SA, BY-NC, ...) permit text mining and quoting excerpts."""
    return bool(licence) and licence.strip().lower().startswith("cc")


def integrity_status(pub_types: list[str], comments: list[dict]) -> str:
    """Retraction status as PubMed records it: 'retracted', 'expression_of_concern', 'notice', or 'ok'.

    'notice' is the retraction notice itself (a record *about* a retraction, not a retracted paper).
    Phase 2 cross-checks this against Crossref / Retraction Watch.
    """
    types = set(pub_types)
    comment_types = {c.get("type") for c in comments}
    if RETRACTED_TYPE in types or RETRACTION_COMMENT in comment_types:
        return "retracted"
    if RETRACTION_NOTICE_TYPE in types:
        return "notice"
    if CONCERN_COMMENT in comment_types:
        return "expression_of_concern"
    return "ok"


def to_record(r: dict, retrieved: str) -> dict:
    """Manifest record from a Europe PMC 'core' result: identifiers and metadata, no text."""
    doi, pmid, pmcid = _norm_doi(r.get("doi")), r.get("pmid"), r.get("pmcid")
    pub_types = (r.get("pubTypeList") or {}).get("pubType", [])
    if isinstance(pub_types, str):
        pub_types = [pub_types]
    mesh = [
        h["descriptorName"] for h in (r.get("meshHeadingList") or {}).get("meshHeading", [])
        if h.get("descriptorName")
    ]
    comments = [
        {"type": c.get("type"), "source": c.get("source"), "id": c.get("id")}
        for c in (r.get("commentCorrectionList") or {}).get("commentCorrection", [])
    ]
    licence = (r.get("license") or "").strip().lower() or None
    fulltext = bool(pmcid) and r.get("isOpenAccess") == "Y" and is_open_licence(licence)
    journal = ((r.get("journalInfo") or {}).get("journal") or {}).get("title")
    return {
        "doc_id": doc_id_for(doi, pmid, pmcid, r.get("id")),
        "doi": doi,
        "pmid": pmid,
        "pmcid": pmcid,
        "source": r.get("source"),
        "epmc_id": r.get("id"),
        "title": (r.get("title") or "").strip(),
        "year": int(r["pubYear"]) if str(r.get("pubYear", "")).isdigit() else None,
        "journal": journal,
        "pub_types": pub_types,
        "mesh": mesh,
        "licence": licence,
        "access": "fulltext" if fulltext else "abstract",
        "has_abstract": bool(r.get("abstractText")),
        "integrity": integrity_status(pub_types, comments),
        "comment_corrections": comments,
        "cited_by": r.get("citedByCount"),
        "retrieved": retrieved,
    }


# ── Fetching text ────────────────────────────────────────────

def fetch_fulltext_xml(pmcid: str, session: requests.Session | None = None) -> str | None:
    """JATS XML for an open-access PMC article, or None if Europe PMC has no full text for it."""
    r = _get(session or _session(), f"{BASE}/{pmcid}/fullTextXML")
    return None if r.status_code == 404 or not r.text.strip() else r.text


def fetch_abstract(record: dict, session: requests.Session | None = None) -> str | None:
    """Abstract text for a manifest record (looked up by its Europe PMC source and ID)."""
    src, ext_id = record.get("source"), record.get("epmc_id")
    if not src or not ext_id:
        return None
    params = {"query": f"EXT_ID:{ext_id} AND SRC:{src}", "format": "json", "resultType": "core", "pageSize": 1}
    results = _get(session or _session(), f"{BASE}/search", params).json().get("resultList", {}).get("result", [])
    return (results[0].get("abstractText") or None) if results else None
