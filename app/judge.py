"""
Pooled relevance judging (TREC-style) for the labelled retrieval set.

Hand labels name the papers a question was written from. In a 448-paper corpus other papers answer
the same questions, so a correct retrieval scores as a miss. Pooling fixes that: every ablation variant
retrieves its top 10 for every question, the distinct papers are pooled, and a person grades each
(question, paper) pair once. Judged papers graded 2 count as correct in every later evaluation.

    python -m app.judge pool [--depth 5]  # run all variants, write processed/judge_pool.json (unjudged pairs only)
    python -m app.judge serve    # judging page on http://127.0.0.1:8001 (blind: no variant names, shuffled)
    python -m app.judge status   # how much of every variant's top 10 is judged

Grades: 2 = answers the question (counts as correct), 1 = related but does not answer, 0 = not relevant.
Verdicts are appended to judgments/v2.jsonl (ids and grades only; committed). The pool holds paper excerpts
and stays in processed/ (not tracked). Re-run `pool` after adding questions or variants: only pairs nobody
has judged yet are added.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

from app.evaluate import DEEP_K, EVAL_QUERIES_PATH, JUDGMENTS_PATH, load_judgments, load_labelled_queries
from app.utils import PROJECT_ROOT, doc_id_of

POOL_PATH = os.path.join(PROJECT_ROOT, "processed", "judge_pool.json")
STATIC_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "judge.html")
MAX_EXCERPTS = 3
EXCERPT_CHARS = 1200
GRADES = (0, 1, 2)


# ── Pool ─────────────────────────────────────────────────────

def _order_key(qid: str, doc_id: str) -> str:
    """Deterministic shuffle within a question, so position does not reveal which system ranked a paper first."""
    return hashlib.sha1(f"{qid}|{doc_id}".encode()).hexdigest()


def paper_links(meta: dict) -> list[dict]:
    links = []
    if meta.get("doi"):
        links.append({"label": "DOI", "url": f"https://doi.org/{meta['doi']}"})
    if meta.get("pmcid"):
        links.append({"label": "Europe PMC full text", "url": f"https://europepmc.org/article/PMC/{meta['pmcid']}"})
    elif meta.get("pmid"):
        links.append({"label": "Europe PMC", "url": f"https://europepmc.org/article/MED/{meta['pmid']}"})
    return links


def _doc_meta(chunks: list[dict], manifest: list[dict]) -> dict[str, dict]:
    """Title, year, access, integrity and identifiers per doc_id, from the manifest and the chunks."""
    meta: dict[str, dict] = {}
    for c in chunks:
        d = doc_id_of(c)
        m = meta.setdefault(d, {"title": c.get("title") or c["paper"], "year": c.get("year"),
                                "access": c.get("access"), "integrity": c.get("integrity", "ok")})
        if d.startswith("doi:"):
            m.setdefault("doi", d[4:])
    for r in manifest:
        if r["doc_id"] in meta:
            meta[r["doc_id"]].update({k: r.get(k) for k in ("doi", "pmid", "pmcid", "journal", "year", "integrity")})
    return meta


def build_pool(queries: list[dict], searchers: dict, judged: dict, meta: dict[str, dict], k: int = DEEP_K,
               source_chunks=None) -> dict:
    """Unjudged (question, paper) pairs from every searcher's top-k chunks.

    Hand-labelled papers are skipped (already verified). Each item keeps up to MAX_EXCERPTS distinct chunks,
    best-ranked first, and which variants retrieved it ("retrieved_by", for analysis only; the page hides it).

    A drafted question's source paper ("drafted_from") is always added, even when no system retrieved it,
    so every draft gets its intended answer judged; source_chunks(question, doc_id) supplies its excerpts.
    Such items have an empty retrieved_by and look the same as the rest on the judging page.
    """
    items = []
    stats = {"questions": len(queries), "pairs_retrieved": 0, "already_judged": 0, "hand_labelled": 0,
             "source_added": 0}
    for q in queries:
        found: dict[str, dict] = {}
        for name, searcher in searchers.items():
            for rank, h in enumerate(searcher(q["q"], k)[:k], 1):
                d = doc_id_of(h)
                entry = found.setdefault(d, {"retrieved_by": {}, "chunks": {}})
                entry["retrieved_by"].setdefault(name, rank)
                prev = entry["chunks"].get(h["text"])
                if prev is None or rank < prev["rank"]:
                    entry["chunks"][h["text"]] = {"rank": rank, "section": h.get("section")}
        stats["pairs_retrieved"] += len(found)
        for d in q.get("drafted_from", []):
            if d not in found and source_chunks is not None:
                found[d] = {"retrieved_by": {}, "chunks": {
                    c["text"]: {"rank": k + 1 + i, "section": c.get("section")}
                    for i, c in enumerate(source_chunks(q["q"], d)[:MAX_EXCERPTS])
                }}
                stats["source_added"] += 1
        for d, entry in found.items():
            if d in q.get("hand_labels", []):
                stats["hand_labelled"] += 1
                continue
            if (q["id"], d) in judged:
                stats["already_judged"] += 1
                continue
            excerpts = sorted(entry["chunks"].items(), key=lambda kv: kv[1]["rank"])[:MAX_EXCERPTS]
            m = meta.get(d, {})
            items.append({
                "qid": q["id"], "q": q["q"], "level": q.get("level"), "doc_id": d,
                "title": m.get("title") or d, "year": m.get("year"), "journal": m.get("journal"),
                "access": m.get("access"), "integrity": m.get("integrity", "ok"), "links": paper_links(m),
                "excerpts": [{"section": info["section"], "text": text[:EXCERPT_CHARS]} for text, info in excerpts],
                "retrieved_by": entry["retrieved_by"],
            })
    items.sort(key=lambda it: (it["qid"], _order_key(it["qid"], it["doc_id"])))
    stats["to_judge"] = len(items)
    return {"stats": stats, "items": items}


def _source_chunk_finder(model, index, chunks: list[dict]):
    """source_chunks(question, doc_id): that paper's chunks, most similar to the question first (bge cosine)."""
    import numpy as np

    from app.retrieve import _encode_query

    rows: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        rows.setdefault(doc_id_of(c), []).append(i)

    def find(question: str, doc_id: str) -> list[dict]:
        ids = rows.get(doc_id, [])
        if not ids:
            return []
        q = _encode_query(question, model)[0]
        scores = np.array([index.reconstruct(i) @ q for i in ids])
        return [chunks[ids[j]] for j in np.argsort(scores)[::-1]]
    return find


def cmd_pool(args) -> None:
    from app.ablation import VARIANTS, build_searchers
    from app.corpus import load_manifest
    from app.ingest import INDEX_META_PATH
    from app.retrieve import load_retriever

    model, index, chunks = load_retriever()
    with open(INDEX_META_PATH, encoding="utf-8") as f:
        manifest_path = json.load(f).get("manifest")
    manifest = load_manifest(os.path.join(PROJECT_ROOT, manifest_path)) if manifest_path else []
    queries = load_labelled_queries(args.questions, include_unlabelled=True)
    searchers = build_searchers(VARIANTS, chunks, model, index)
    pool = build_pool(queries, searchers, load_judgments(), _doc_meta(chunks, manifest), k=args.depth,
                      source_chunks=_source_chunk_finder(model, index, chunks))
    pool["corpus_manifest"] = manifest_path
    pool["depth"] = args.depth
    pool["created"] = dt.datetime.now().isoformat(timespec="seconds")
    os.makedirs(os.path.dirname(POOL_PATH), exist_ok=True)
    with open(POOL_PATH, "w", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, indent=1)
    print(f"Pool: {pool['stats']} → {os.path.relpath(POOL_PATH, PROJECT_ROOT)}")
    print("Next: python -m app.judge serve")


# ── Judgments ────────────────────────────────────────────────

def append_judgment(qid: str, doc_id: str, grade: int, note: str = "", q: str = "",
                    path: str = JUDGMENTS_PATH) -> dict:
    if grade not in GRADES:
        raise ValueError(f"grade must be one of {GRADES}")
    j = {"qid": qid, "doc_id": doc_id, "grade": grade, "note": note.strip(), "q": q,
         "judged_at": dt.datetime.now().isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(j, ensure_ascii=False, sort_keys=True) + "\n")
    return j


def judged_coverage(pool_items: list[dict], judged: dict) -> dict:
    """Share of each variant's pooled pairs that are judged (hand-labelled pairs are not in the pool)."""
    per: dict[str, list[int]] = {}
    for it in pool_items:
        done = (it["qid"], it["doc_id"]) in judged
        for name in it["retrieved_by"]:
            c = per.setdefault(name, [0, 0])
            c[0] += done
            c[1] += 1
    return {name: {"judged": a, "pooled": b} for name, (a, b) in sorted(per.items())}


def cmd_status(args) -> None:
    judged = load_judgments()
    grades = [j["grade"] for j in judged.values()]
    print(f"{os.path.relpath(JUDGMENTS_PATH, PROJECT_ROOT)}: {len(judged)} judged pairs "
          f"(grade 2: {grades.count(2)}, 1: {grades.count(1)}, 0: {grades.count(0)})")
    if not os.path.exists(POOL_PATH):
        print("No pool yet: python -m app.judge pool")
        return
    with open(POOL_PATH, encoding="utf-8") as f:
        pool = json.load(f)
    items = pool["items"]
    left = sum((it["qid"], it["doc_id"]) not in judged for it in items)
    print(f"Pool ({pool.get('created')}, {pool.get('corpus_manifest')}, depth {pool.get('depth', DEEP_K)}): "
          f"{len(items)} pairs, {left} left to judge")
    for name, c in judged_coverage(items, judged).items():
        print(f"  {name:24s} {c['judged']}/{c['pooled']} judged")


# ── Judging page ─────────────────────────────────────────────

def create_app(pool_path: str = POOL_PATH, judgments_path: str = JUDGMENTS_PATH):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from pydantic import BaseModel, Field

    class Verdict(BaseModel):
        qid: str
        doc_id: str
        grade: int = Field(ge=0, le=2)
        note: str = Field(default="", max_length=2000)

    app = FastAPI(title="Relevance judging", docs_url=None, redoc_url=None)

    def load_pool() -> dict:
        if not os.path.exists(pool_path):
            raise HTTPException(404, "No pool: run python -m app.judge pool")
        with open(pool_path, encoding="utf-8") as f:
            return json.load(f)

    @app.get("/")
    def page():
        return FileResponse(STATIC_PAGE)

    @app.get("/api/pool")
    def pool():
        p = load_pool()
        judged = load_judgments(judgments_path)
        items = [
            {k: v for k, v in it.items() if k != "retrieved_by"}   # blind: no system names
            | {"judgment": ({"grade": j["grade"], "note": j.get("note", "")}
                            if (j := judged.get((it["qid"], it["doc_id"]))) else None)}
            for it in p["items"]
        ]
        return {"created": p.get("created"), "corpus_manifest": p.get("corpus_manifest"), "items": items}

    @app.post("/api/judge")
    def judge(v: Verdict):
        item = next((it for it in load_pool()["items"] if it["qid"] == v.qid and it["doc_id"] == v.doc_id), None)
        if item is None:
            raise HTTPException(404, "pair not in the pool")
        append_judgment(v.qid, v.doc_id, v.grade, v.note, item["q"], judgments_path)
        return {"ok": True}

    return app


def cmd_serve(args) -> None:
    import uvicorn
    print(f"Judging page: http://{args.host}:{args.port}  (Ctrl+C to stop; every verdict is saved immediately)")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Pooled relevance judging for the labelled retrieval set.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool", help="pool every variant's top 10 into processed/judge_pool.json")
    p.add_argument("--questions", default=EVAL_QUERIES_PATH)
    p.add_argument("--depth", type=int, default=DEEP_K,
                   help=f"pool each variant's top N chunks (default {DEEP_K}). 5 covers hit@5/MRR@5; "
                        f"re-pool at {DEEP_K} later to add the rest for nDCG@{DEEP_K}/recall@{DEEP_K}")
    p.set_defaults(fn=cmd_pool)
    s = sub.add_parser("serve", help="local judging page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8001)
    s.set_defaults(fn=cmd_serve)
    sub.add_parser("status", help="judging progress and per-variant coverage").set_defaults(fn=cmd_status)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
