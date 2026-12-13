"""
Corpus manifest: which papers are in the corpus, what we may fetch for each, and their integrity status.

The manifest (corpus/*.jsonl, one record per line, committed) holds identifiers and metadata only.
Text is fetched into data/epmc/ (not tracked) and turned into chunks by `python -m app.ingest`.

Usage:
    python -m app.corpus build --query '<Europe PMC query>' --max 400 [--query ... --max ...]
                               [--sort "CITED desc"] [--manifest corpus/live.jsonl]
    (build merges into the manifest, so several runs with different queries/sorts make one corpus)
    python -m app.corpus fetch  [--manifest corpus/live.jsonl]     # download allowed text into data/epmc/
    python -m app.corpus stats  [--manifest corpus/live.jsonl]
    python -m app.corpus freeze --name v2 [--manifest corpus/live.jsonl]   # → corpus/v2.jsonl, never overwritten

Reported numbers always come from a frozen manifest; the live one may grow (see PLAN.md).
"""
import argparse
import collections
import datetime as dt
import hashlib
import html
import json
import os
import re
import shutil
import sys
import time

from app.sources import europepmc
from app.utils import DATA_DIR, PROJECT_ROOT

CORPUS_DIR = os.path.join(PROJECT_ROOT, "corpus")
LIVE_MANIFEST = os.path.join(CORPUS_DIR, "live.jsonl")
TEXT_DIR = os.path.join(DATA_DIR, "epmc")

# Default scope: English research and reviews about Alzheimer's with an abstract, PubMed/PMC-indexed.
DEFAULT_QUERY = (
    'TITLE_ABS:"alzheimer*" AND (SRC:MED OR SRC:PMC) AND LANG:eng AND HAS_ABSTRACT:y '
    "AND PUB_YEAR:[2018 TO 2026]"
)
# Record types that are not research content: notices, errata, comments, and conference-abstract
# supplements (one record = hundreds of meeting abstracts). PubMed and JATS spellings both occur.
EXCLUDED_PUB_TYPES = {
    "Retraction of Publication", "Published Erratum", "Comment", "Editorial", "News", "Letter",
    "Expression of Concern", "Congress", "Conference Proceedings", "Introductory Journal Article",
    "abstract", "meeting-abstract", "correction", "retraction", "editorial", "letter", "news",
    "book-review", "product-review", "expression-of-concern", "obituary", "announcement",
}
ID_FIELDS = ("doi", "pmid", "pmcid")


# ── Manifest I/O ─────────────────────────────────────────────

def load_manifest(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_manifest(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in sorted(records, key=lambda r: r["doc_id"]):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def content_sha(path: str) -> str:
    """Short sha256 of a text file with line endings normalised, so a Windows (CRLF) checkout
    hashes the same as Linux."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()[:12]


manifest_sha = content_sha


def merge_records(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], int, int]:
    """Merge incoming records into existing ones; a record matching any identifier is the same paper.

    Metadata is refreshed from the newer record (integrity status can change), the first-seen date and
    doc_id are kept so labels stay valid. Returns (records, added, updated).
    """
    records = [dict(r) for r in existing]
    by_id: dict[tuple[str, str], int] = {}

    def index(i: int, r: dict):
        for f in ID_FIELDS:
            if r.get(f):
                by_id[(f, str(r[f]).lower())] = i

    for i, r in enumerate(records):
        index(i, r)

    added = updated = 0
    for new in incoming:
        match = next((by_id[(f, str(new[f]).lower())] for f in ID_FIELDS
                      if new.get(f) and (f, str(new[f]).lower()) in by_id), None)
        if match is None:
            new = {**new, "added": new.get("added") or new["retrieved"]}
            records.append(new)
            index(len(records) - 1, new)
            added += 1
        else:
            old = records[match]
            merged = {**old, **{k: v for k, v in new.items() if v not in (None, "", [])}}
            merged["doc_id"], merged["added"] = old["doc_id"], old.get("added") or old.get("retrieved")
            records[match] = merged
            index(match, merged)
            updated += 1
    return records, added, updated


def is_ingestible(record: dict) -> bool:
    """Research content with text we may use (an abstract at least)."""
    if set(record.get("pub_types", [])) & EXCLUDED_PUB_TYPES:
        return False
    return record.get("access") == "fulltext" or record.get("has_abstract", False)


# ── Text cache ───────────────────────────────────────────────

def _safe(doc_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", doc_id)


def text_paths(record: dict, text_dir: str = TEXT_DIR) -> tuple[str, str]:
    base = os.path.join(text_dir, _safe(record["doc_id"]))
    return base + ".xml", base + ".abstract.txt"


_TAG = re.compile(r"<[^>]+>")


def clean_abstract(raw: str) -> str:
    """Europe PMC abstracts carry inline HTML (<h4>, <b>, <sup>); keep the text."""
    return re.sub(r"\s+", " ", html.unescape(_TAG.sub(" ", raw))).strip()


def fetch_texts(records: list[dict], text_dir: str = TEXT_DIR, session=None, log=print) -> collections.Counter:
    """Download what each record allows, skipping anything already cached. Full text falls back to the
    abstract when Europe PMC has no XML for an open-access record."""
    os.makedirs(text_dir, exist_ok=True)
    session = session or europepmc._session()
    counts: collections.Counter = collections.Counter()
    for i, r in enumerate(records, 1):
        xml_path, abs_path = text_paths(r, text_dir)
        if os.path.exists(xml_path) or os.path.exists(abs_path):
            counts["cached"] += 1
            continue
        try:
            if r.get("access") == "fulltext" and r.get("pmcid"):
                try:
                    xml = europepmc.fetch_fulltext_xml(r["pmcid"], session)
                    reason = "fulltext_missing"
                except europepmc.EuropePMCError as e:  # some articles 500 persistently; the abstract still works
                    log(f"  ⚠ {r['doc_id']}: full text failed ({e}); using the abstract")
                    xml, reason = None, "fulltext_error"
                if xml:
                    with open(xml_path, "w", encoding="utf-8") as f:
                        f.write(xml)
                    counts["fulltext"] += 1
                    continue
                counts[reason] += 1
            abstract = europepmc.fetch_abstract(r, session)
            if abstract:
                with open(abs_path, "w", encoding="utf-8") as f:
                    f.write(clean_abstract(abstract))
                counts["abstract"] += 1
            else:
                counts["no_text"] += 1
        except europepmc.EuropePMCError as e:
            log(f"  ⚠ {r['doc_id']}: {e}")
            counts["error"] += 1
        finally:
            time.sleep(europepmc.REQUEST_DELAY)
        if i % 25 == 0:
            log(f"  {i}/{len(records)} {dict(counts)}")
    return counts


# ── CLI ──────────────────────────────────────────────────────

def cmd_build(args) -> None:
    queries = args.query or [DEFAULT_QUERY]
    maxes = args.max or [400]
    if len(maxes) == 1 and len(queries) > 1:
        maxes = maxes * len(queries)
    if len(maxes) != len(queries):
        raise SystemExit("give one --max per --query (or a single --max for all)")

    today = dt.date.today().isoformat()
    incoming, skipped = [], collections.Counter()
    for q, n in zip(queries, maxes, strict=True):
        print(f"Searching Europe PMC (max {n}): {q}")
        for raw in europepmc.search(q, n, sort=args.sort):
            try:
                rec = europepmc.to_record(raw, today)
            except ValueError:
                skipped["no_identifier"] += 1
                continue
            if not is_ingestible(rec):
                skipped["not_research_or_no_text"] += 1
                continue
            incoming.append(rec)

    records, added, updated = merge_records(load_manifest(args.manifest), incoming)
    save_manifest(records, args.manifest)
    print(f"{args.manifest}: {len(records)} records (+{added} new, {updated} refreshed); skipped {dict(skipped)}")


def cmd_fetch(args) -> None:
    records = load_manifest(args.manifest)
    print(f"Fetching text for {len(records)} records into {TEXT_DIR}")
    print(dict(fetch_texts(records)))


def cmd_stats(args) -> None:
    records = load_manifest(args.manifest)
    print(f"{args.manifest}: {len(records)} records, sha256 {manifest_sha(args.manifest)}")
    for field in ("access", "integrity", "source", "licence"):
        print(f"  {field}: {dict(collections.Counter(r.get(field) for r in records).most_common())}")
    years = collections.Counter(r.get("year") for r in records)
    print(f"  year: {dict(sorted(years.items(), key=lambda kv: kv[0] or 0))}")
    types = collections.Counter(t for r in records for t in r.get("pub_types", []))
    print(f"  pub_types (top 8): {dict(types.most_common(8))}")
    cached = sum(any(os.path.exists(p) for p in text_paths(r)) for r in records)
    print(f"  text cached locally: {cached}/{len(records)}")


def cmd_freeze(args) -> None:
    dest = os.path.join(CORPUS_DIR, f"{args.name}.jsonl")
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists; frozen manifests are never overwritten")
    shutil.copyfile(args.manifest, dest)
    print(f"Froze {args.manifest} → {dest} ({len(load_manifest(dest))} records, sha256 {manifest_sha(dest)})")


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Build, fetch and freeze the corpus manifest.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="search Europe PMC and merge results into the manifest")
    b.add_argument("--query", action="append", help=f"Europe PMC query (repeatable). Default: {DEFAULT_QUERY}")
    b.add_argument("--max", action="append", type=int, help="max results per query (repeatable; default 400)")
    b.add_argument("--sort", default=None, help='Europe PMC sort, e.g. "CITED desc" (default: relevance)')
    for name, fn in (("fetch", cmd_fetch), ("stats", cmd_stats)):
        sub.add_parser(name).set_defaults(fn=fn)
    f = sub.add_parser("freeze", help="copy the manifest to corpus/<name>.jsonl")
    f.add_argument("--name", required=True)
    b.set_defaults(fn=cmd_build)
    f.set_defaults(fn=cmd_freeze)
    for p in sub.choices.values():
        p.add_argument("--manifest", default=LIVE_MANIFEST)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
