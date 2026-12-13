"""
Retraction awareness: integrity status for every paper in the corpus, kept apart from the frozen corpus.

Two independent sources, cross-checked:
- Crossref `updated-by`: retraction / expression-of-concern / correction notices, from publishers and from the
  Retraction Watch database (Crossref acquired it; https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/)
- PubMed, via Europe PMC: publication type "Retracted Publication" and "Retraction in" / "Expression of concern in"
  comment links (captured per manifest record, refreshed here)

Status is written to corpus/integrity.jsonl (ids, status, notice DOIs; committed). Frozen manifests never change,
but papers get retracted after they are ingested, so this file is re-checked on a schedule and read at load time:
no re-ingest needed.

    python -m app.retractions check [--manifest M ...]   # refresh corpus/integrity.jsonl
    python -m app.retractions citations              # flag papers citing retracted work (no down-weighting)
    python -m app.retractions show                   # papers that are not "ok" or that cite retracted work

Statuses, most severe first: retracted > expression_of_concern > corrected > ok.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

import requests

from app.sources import europepmc
from app.utils import PROJECT_ROOT, doc_id_from_filename, get_pdf_paths

INTEGRITY_PATH = os.path.join(PROJECT_ROOT, "corpus", "integrity.jsonl")
# Known integrity cases (Lesné Aβ*56, simufilam/PTI-125) kept out of the frozen corpus; the retraction eval adds
# them to the index in memory. Their status is whatever the sources say, never hard-coded.
CASES_MANIFEST = os.path.join(PROJECT_ROOT, "corpus", "integrity_cases.jsonl")
CROSSREF = "https://api.crossref.org/works"
USER_AGENT = "alzheimers-rag (research corpus integrity check)"
CROSSREF_BATCH = 40          # DOIs per filter query (keeps the URL short)
REQUEST_DELAY = 0.5
TIMEOUT = 60

STATUS_ORDER = ("ok", "corrected", "expression_of_concern", "retracted")
# Crossref update types (https://api.crossref.org/types is not exhaustive; these are the ones seen in practice)
RETRACTION_TYPES = {"retraction", "withdrawal", "removal"}
CONCERN_TYPES = {"expression_of_concern", "partial_retraction"}
CORRECTION_TYPES = {"correction", "erratum", "corrigendum", "clarification", "addendum"}


def _worst(*statuses: str) -> str:
    return max(statuses, key=STATUS_ORDER.index)


def crossref_status(updates: list[dict]) -> tuple[str, list[dict]]:
    """Status and notices from a work's Crossref `updated-by` list.

    Notices are deduplicated by (type, notice DOI): publisher and Retraction Watch often report the same one.
    """
    status, notices, seen = "ok", [], set()
    for u in updates:
        t = (u.get("type") or "").lower()
        if t in RETRACTION_TYPES:
            s = "retracted"
        elif t in CONCERN_TYPES:
            s = "expression_of_concern"
        elif t in CORRECTION_TYPES:
            s = "corrected"
        else:
            continue
        status = _worst(status, s)
        key = (t, (u.get("DOI") or "").lower())
        date = "-".join(f"{p:02d}" for p in ((u.get("updated") or {}).get("date-parts") or [[]])[0]) or None
        if key in seen:
            next(n for n in notices if (n["type"], n["doi"]) == key)["sources"].append(u.get("source"))
            continue
        seen.add(key)
        notices.append({"type": t, "doi": key[1] or None, "date": date, "sources": [u.get("source")]})
    return status, notices


def combine(doc_id: str, doi: str | None, crossref: tuple[str, list[dict]] | None, pubmed: str | None,
            since: str, pmid: str | None = None) -> dict:
    """One integrity record. The worse of the two sources wins; disagreement is recorded, not hidden.

    crossref=None means the DOI was not checked (no DOI); pubmed=None means no PubMed record.
    PubMed's 'notice' (a record that *is* a retraction notice) counts as ok for the paper itself.
    """
    cr_status, notices = crossref if crossref else ("ok", [])
    pm_status = {"retracted": "retracted", "expression_of_concern": "expression_of_concern"}.get(pubmed or "", "ok")
    sources = []
    if crossref is not None:
        sources.append("crossref")
        if any("retraction-watch" in n["sources"] for n in notices):
            sources.append("retraction-watch")
    if pubmed is not None:
        sources.append("pubmed")
    agree = None
    if crossref is not None and pubmed is not None:
        agree = (cr_status == "retracted") == (pm_status == "retracted")
    return {
        "doc_id": doc_id, "doi": doi, "pmid": pmid, "status": _worst(cr_status, pm_status),
        "crossref_status": cr_status if crossref is not None else None,
        "pubmed_status": pm_status if pubmed is not None else None,
        "agree_on_retraction": agree, "notices": notices, "sources": sources,
        "since": since,              # first check that saw this status; unchanged records keep it, so the file
                                     # only changes when a status does
        "verified": bool(sources),   # False: neither Crossref nor PubMed knows the paper; "ok" is unconfirmed
    }


def notice_url(record: dict) -> str | None:
    """Link to the most severe notice (retraction first), for showing users why a paper was excluded."""
    ranked = sorted(record.get("notices", []), key=lambda n: (n["type"] not in RETRACTION_TYPES,
                                                              n["type"] not in CONCERN_TYPES))
    return f"https://doi.org/{ranked[0]['doi']}" if ranked and ranked[0].get("doi") else None


# ── Fetching ─────────────────────────────────────────────────

def fetch_crossref(dois: list[str], session: requests.Session | None = None, log=print) -> dict[str, list[dict]]:
    """{doi (lowercase): updated-by list} for every DOI Crossref knows. Missing DOIs are absent."""
    session = session or requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    out: dict[str, list[dict]] = {}
    for i in range(0, len(dois), CROSSREF_BATCH):
        batch = dois[i:i + CROSSREF_BATCH]
        params = {"filter": ",".join(f"doi:{d}" for d in batch), "select": "DOI,updated-by", "rows": len(batch)}
        for attempt in range(3):
            try:
                r = session.get(CROSSREF, params=params, timeout=TIMEOUT)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(REQUEST_DELAY * 4 * (2 ** attempt))
        else:
            log(f"  ⚠ Crossref batch {i // CROSSREF_BATCH + 1} failed; those DOIs stay unchecked")
            continue
        for item in r.json()["message"]["items"]:
            out[item["DOI"].lower()] = item.get("updated-by", [])
        time.sleep(REQUEST_DELAY)
    return out


def fetch_pubmed(pmids: list[str], session=None) -> dict[str, str]:
    """{pmid: PubMed integrity status} via Europe PMC, 100 PMIDs per query."""
    out = {}
    for i in range(0, len(pmids), 100):
        batch = pmids[i:i + 100]
        query = "SRC:MED AND (" + " OR ".join(f"EXT_ID:{p}" for p in batch) + ")"
        for r in europepmc.search(query, len(batch), session=session):
            types = (r.get("pubTypeList") or {}).get("pubType", [])
            comments = (r.get("commentCorrectionList") or {}).get("commentCorrection", [])
            out[r.get("pmid") or r.get("id")] = europepmc.integrity_status(
                [types] if isinstance(types, str) else types, comments)
    return out


def corpus_papers(manifests: list[str] | str | None, previous: dict[str, dict] | None = None) -> list[dict]:
    """[{doc_id, doi, pmid}] for the PDFs in data/ (if present), every manifest record, and every paper already
    in the overlay (so a run without data/, e.g. in CI, still re-checks the PDFs by DOI)."""
    from app.corpus import load_manifest

    papers = {}
    try:
        pdfs = get_pdf_paths()
    except FileNotFoundError:
        pdfs = []
    for path in pdfs:
        d = doc_id_from_filename(path)
        papers[d] = {"doc_id": d, "doi": d[4:] if d.startswith("doi:") else None, "pmid": None}
    if isinstance(manifests, str):
        manifests = [manifests]
    for manifest in manifests or []:
        for r in load_manifest(manifest):
            papers.setdefault(r["doc_id"], {"doc_id": r["doc_id"], "doi": r.get("doi"), "pmid": r.get("pmid")})
    for d, r in (previous or {}).items():
        papers.setdefault(d, {"doc_id": d, "doi": r.get("doi"),
                              "pmid": r.get("pmid") or (d[5:] if d.startswith("pmid:") else None)})
    return sorted(papers.values(), key=lambda p: p["doc_id"])


def check(papers: list[dict], log=print, previous: dict[str, dict] | None = None) -> list[dict]:
    today = dt.date.today().isoformat()
    previous = previous or {}
    dois = sorted({p["doi"].lower() for p in papers if p.get("doi")})
    pmids = sorted({p["pmid"] for p in papers if p.get("pmid")})
    log(f"Crossref: {len(dois)} DOIs; PubMed (Europe PMC): {len(pmids)} PMIDs")
    cr = fetch_crossref(dois, log=log)
    pm = fetch_pubmed(pmids)
    records = []
    for p in papers:
        doi = (p.get("doi") or "").lower() or None
        crossref = crossref_status(cr[doi]) if doi and doi in cr else None
        rec = combine(p["doc_id"], doi, crossref, pm.get(p["pmid"]) if p.get("pmid") else None, today, p.get("pmid"))
        prev = previous.get(p["doc_id"])
        if prev and prev.get("status") == rec["status"] and prev.get("since"):
            rec["since"] = prev["since"]
        for field in CITATION_FIELDS:   # computed by `citations`, which is heavier; keep until it runs again
            if prev and field in prev:
                rec[field] = prev[field]
        records.append(rec)
    return records


# ── Citations of retracted work ──────────────────────────────
#
# A flag, never a down-weight: many papers cite retracted work to criticise or fail to replicate it. What matters
# most is citing it *after* the retraction, which is recorded per citation.

RW_URL = "https://api.labs.crossref.org/data/retractionwatch"   # full Retraction Watch database (CSV, ~70 MB)
RW_PATH = os.path.join(PROJECT_ROOT, "processed", "retraction_watch.csv")
RW_MAX_AGE_DAYS = 7
REFS_CACHE = os.path.join(PROJECT_ROOT, "processed", "references_cache.json")
CITATION_FIELDS = ("cites_retracted", "references_checked")
EPMC_REST = "https://www.ebi.ac.uk/europepmc/webservices/rest"


def download_retraction_watch(path: str = RW_PATH, refresh: bool = False, log=print) -> str:
    fresh = os.path.exists(path) and (time.time() - os.path.getmtime(path)) < RW_MAX_AGE_DAYS * 86400
    if fresh and not refresh:
        return path
    log("Downloading the Retraction Watch database from Crossref ...")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with requests.get(RW_URL, headers={"User-Agent": USER_AGENT}, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(path + ".tmp", "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    os.replace(path + ".tmp", path)
    return path


def _rw_date(s: str) -> str | None:
    """'6/24/2024 0:00' → '2024-06-24'."""
    try:
        return dt.datetime.strptime(s.split()[0], "%m/%d/%Y").date().isoformat()
    except (ValueError, IndexError):
        return None


def load_retraction_watch(path: str = RW_PATH) -> tuple[dict[str, dict], dict[str, dict]]:
    """({pmid: retraction}, {doi: retraction}) for papers whose latest Retraction Watch entry is a retraction.

    A later reinstatement cancels a retraction. Expressions of concern and corrections are not included here.
    """
    import csv

    csv.field_size_limit(10 ** 8)
    by_paper: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            pmid = (row.get("OriginalPaperPubMedID") or "").strip()
            doi = (row.get("OriginalPaperDOI") or "").strip().lower()
            key = pmid if pmid not in ("", "0") else (f"doi:{doi}" if doi not in ("", "unavailable") else None)
            if key:
                by_paper.setdefault(key, []).append({
                    "nature": row.get("RetractionNature"), "date": _rw_date(row.get("RetractionDate", "")),
                    "notice_doi": (row.get("RetractionDOI") or "").strip().lower() or None,
                    "pmid": pmid if pmid not in ("", "0") else None,
                    "doi": doi if doi not in ("", "unavailable") else None, "title": row.get("Title"),
                })
    by_pmid, by_doi = {}, {}
    for entries in by_paper.values():
        entries.sort(key=lambda e: e["date"] or "")
        if not any(e["nature"] == "Retraction" for e in entries) or entries[-1]["nature"] == "Reinstatement":
            continue
        ret = next(e for e in entries if e["nature"] == "Retraction")
        rec = {k: ret[k] for k in ("pmid", "doi", "title", "date", "notice_doi")}
        if rec["pmid"]:
            by_pmid[rec["pmid"]] = rec
        if rec["doi"]:
            by_doi[rec["doi"]] = rec
    return by_pmid, by_doi


def _load_refs_cache() -> dict:
    if os.path.exists(REFS_CACHE):
        with open(REFS_CACHE, encoding="utf-8") as f:
            return json.load(f)
    return {"references": {}, "pmid_doi": {}}


def _save_refs_cache(cache: dict) -> None:
    os.makedirs(os.path.dirname(REFS_CACHE), exist_ok=True)
    with open(REFS_CACHE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(REFS_CACHE + ".tmp", REFS_CACHE)


def fetch_references(pmid: str, session: requests.Session) -> list[str] | None:
    """PMIDs cited by a PubMed paper (Europe PMC reference list), or None if unavailable."""
    out, page = [], 1
    while True:
        try:
            r = session.get(f"{EPMC_REST}/MED/{pmid}/references",
                            params={"format": "json", "pageSize": 1000, "page": page}, timeout=TIMEOUT)
        except requests.RequestException:
            return None
        if r.status_code != 200:
            return None
        data = r.json()
        refs = (data.get("referenceList") or {}).get("reference", [])
        out += [x["id"] for x in refs if x.get("source") == "MED" and x.get("id")]
        if len(refs) < 1000:
            return out
        page += 1


def resolve_dois(pmids: list[str], session) -> dict[str, str | None]:
    """{pmid: doi or None} via Europe PMC (100 per query)."""
    out: dict[str, str | None] = {p: None for p in pmids}
    for i in range(0, len(pmids), 100):
        batch = pmids[i:i + 100]
        params = {"query": "SRC:MED AND (" + " OR ".join(f"EXT_ID:{p}" for p in batch) + ")",
                  "format": "json", "resultType": "lite", "pageSize": 100}
        try:
            r = session.get(f"{EPMC_REST}/search", params=params, timeout=TIMEOUT)
            items = r.json().get("resultList", {}).get("result", []) if r.status_code == 200 else []
        except (requests.RequestException, ValueError):
            items = []
        for it in items:
            if it.get("pmid") in out:
                out[it["pmid"]] = (it.get("doi") or "").lower() or None
        time.sleep(0.1)
    return out


def cited_retractions(cited: list[str], pmid_doi: dict[str, str | None], by_pmid: dict, by_doi: dict,
                      citing_year: int | None, overlay_retracted: dict[str, dict] | None = None) -> list[dict]:
    """Retracted works among a paper's cited PMIDs, matched by PMID, then by DOI; one entry per work.

    after_retraction: True if the citing paper's publication year is later than the retraction year, False if
    earlier, None if the same year or unknown (can't tell which came first).
    """
    out, seen = [], set()
    for pmid in cited:
        doi = pmid_doi.get(pmid)
        rec = by_pmid.get(pmid) or (by_doi.get(doi) if doi else None) \
            or (overlay_retracted or {}).get(pmid) or ((overlay_retracted or {}).get(doi) if doi else None)
        if not rec or pmid in seen:
            continue
        seen.add(pmid)
        year = int(rec["date"][:4]) if rec.get("date") else None
        after = None
        if citing_year and year and citing_year != year:
            after = citing_year > year
        out.append({"pmid": pmid, "doi": rec.get("doi") or doi, "title": rec.get("title"),
                    "retracted": rec.get("date"), "notice": rec.get("notice_doi"), "after_retraction": after})
    return out


def check_citations(records: list[dict], years: dict[str, int | None], refresh_rw: bool = False,
                    log=print) -> list[dict]:
    """Add cites_retracted / references_checked to every overlay record with a PMID (in place; returns records)."""
    by_pmid, by_doi = load_retraction_watch(download_retraction_watch(refresh=refresh_rw, log=log))
    # Our own overlay is a second source for cited works (e.g. a retraction known to Crossref but not RW)
    overlay_retracted = {}
    for r in records:
        if r["status"] == "retracted":
            rec = {"pmid": r.get("pmid"), "doi": r.get("doi"), "title": None, "date": None,
                   "notice_doi": (notice_url(r) or "").replace("https://doi.org/", "") or None}
            for key in (r.get("pmid"), r.get("doi")):
                if key:
                    overlay_retracted[key] = rec
    log(f"Retraction Watch: {len(by_pmid)} retracted papers with a PMID, {len(by_doi)} with a DOI")

    cache = _load_refs_cache()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    todo = [r["pmid"] for r in records if r.get("pmid") and r["pmid"] not in cache["references"]]
    log(f"Reference lists: {len(todo)} to fetch, {len(cache['references'])} cached")
    for i, pmid in enumerate(todo, 1):
        refs = fetch_references(pmid, session)
        if refs is not None:
            cache["references"][pmid] = refs
        if i % 50 == 0:
            log(f"  {i}/{len(todo)}")
            _save_refs_cache(cache)
        time.sleep(0.1)
    cited_all = sorted({c for refs in cache["references"].values() for c in refs})
    unresolved = [c for c in cited_all if c not in cache["pmid_doi"] and c not in by_pmid]
    log(f"Cited works: {len(cited_all)}; resolving {len(unresolved)} PMIDs to DOIs")
    cache["pmid_doi"].update(resolve_dois(unresolved, session))
    _save_refs_cache(cache)

    for r in records:
        refs = cache["references"].get(r.get("pmid") or "")
        r["references_checked"] = refs is not None
        r["cites_retracted"] = cited_retractions(refs, cache["pmid_doi"], by_pmid, by_doi,
                                                 years.get(r["doc_id"]), overlay_retracted) if refs else []
    return records


# ── Overlay I/O ──────────────────────────────────────────────

def load_integrity(path: str = INTEGRITY_PATH) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["doc_id"]: r for r in (json.loads(line) for line in f if line.strip())}


def save_integrity(records: list[dict], path: str = INTEGRITY_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in sorted(records, key=lambda r: r["doc_id"]):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def apply_integrity(chunks: list[dict], overlay: dict[str, dict]) -> None:
    """Set each chunk's integrity status (and notice link) from the overlay, in place."""
    for c in chunks:
        rec = overlay.get(c.get("doc_id"))
        if rec:
            c["integrity"] = rec["status"]
            c["integrity_notice"] = notice_url(rec)
            c["cites_retracted"] = rec.get("cites_retracted", [])


# ── CLI ──────────────────────────────────────────────────────

def cmd_check(args) -> None:
    previous = load_integrity()
    records = check(corpus_papers(args.manifest, previous), previous=previous)
    changed = [r for r in records if previous.get(r["doc_id"], {}).get("status", "ok") != r["status"]]
    save_integrity(records)
    counts = {s: sum(r["status"] == s for r in records) for s in STATUS_ORDER}
    print(f"{os.path.relpath(INTEGRITY_PATH, PROJECT_ROOT)}: {len(records)} papers {counts}")
    unchecked = sum(not r["verified"] for r in records)
    disagree = [r for r in records if r["agree_on_retraction"] is False]
    print(f"  unchecked (no DOI found in Crossref and no PubMed record): {unchecked}")
    for r in disagree:
        print(f"  ⚠ sources disagree on retraction: {r['doc_id']} (Crossref {r['crossref_status']}, "
              f"PubMed {r['pubmed_status']})")
    for r in changed:
        print(f"  status changed: {r['doc_id']} {previous.get(r['doc_id'], {}).get('status', 'new')} → {r['status']}")


def cmd_citations(args) -> None:
    from app.corpus import load_manifest

    records = list(load_integrity().values())
    if not records:
        raise SystemExit("No overlay yet: run python -m app.retractions check first")
    years = {}
    for m in args.manifest:
        for r in load_manifest(m):
            years[r["doc_id"]] = r.get("year")
    check_citations(records, years, refresh_rw=args.refresh)
    save_integrity(records)
    citing = [r for r in records if r["cites_retracted"]]
    after = [r for r in citing if any(c["after_retraction"] for c in r["cites_retracted"])]
    print(f"{sum(r['references_checked'] for r in records)}/{len(records)} papers had reference lists; "
          f"{len(citing)} cite at least one retracted paper, {len(after)} cite one after it was retracted")


def cmd_show(args) -> None:
    for r in load_integrity().values():
        if r["status"] != "ok":
            print(f"{r['status']:22s} {r['doc_id']}  sources={r['sources']}  notice={notice_url(r)}")
        elif not r.get("verified", True):
            print(f"{'unverified':22s} {r['doc_id']}  (not found in Crossref or PubMed)")
        if r.get("cites_retracted"):
            after = sum(bool(c["after_retraction"]) for c in r["cites_retracted"])
            print(f"{'cites retracted':22s} {r['doc_id']}  {len(r['cites_retracted'])} retracted work(s), "
                  f"{after} cited after retraction")


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    index_meta = os.path.join(PROJECT_ROOT, "processed", "index_meta.json")   # not imported: keeps CI light

    default_manifests = [CASES_MANIFEST] if os.path.exists(CASES_MANIFEST) else []
    if os.path.exists(index_meta):
        with open(index_meta, encoding="utf-8") as f:
            m = json.load(f).get("manifest")
        if m:
            default_manifests.insert(0, os.path.join(PROJECT_ROOT, m))
    ap = argparse.ArgumentParser(description="Retraction status for every paper in the corpus.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="refresh corpus/integrity.jsonl from Crossref + PubMed")
    c.add_argument("--manifest", action="append", default=None,
                   help="manifest(s) to check besides data/ PDFs and papers already in the overlay; repeatable "
                        "(default: the index's manifest + corpus/integrity_cases.jsonl)")
    c.set_defaults(fn=cmd_check)
    ci = sub.add_parser("citations", help="flag papers that cite retracted work (Retraction Watch + reference lists)")
    ci.add_argument("--manifest", action="append", default=None, help="manifest(s) for publication years")
    ci.add_argument("--refresh", action="store_true", help="re-download the Retraction Watch database now")
    ci.set_defaults(fn=cmd_citations)
    sub.add_parser("show", help="list papers that are not ok").set_defaults(fn=cmd_show)
    args = ap.parse_args(argv)
    if getattr(args, "manifest", 0) is None:
        args.manifest = default_manifests
    args.fn(args)


if __name__ == "__main__":
    main()
