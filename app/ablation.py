"""
Retrieval ablation: re-run every variant on the labelled set, with bootstrap CIs and paired tests
against the adopted pipeline. Rebuilds the "How retrieval choices were made" table in
tests/eval_results.md from code instead of by hand.

Usage:
    python -m app.ablation                 # all variants → tests/ablation_results_<corpus>.md (+ .json)
    python -m app.ablation --split test    # only questions with "split": "test"
    python -m app.ablation --only bge-hybrid,minilm-dense

Needs processed/chunks.json (python -m app.ingest). Embedding models and the cross-encoder are
loaded from the HuggingFace cache (downloaded on first use). No Ollama.

Notes on fairness:
- Every variant runs on the same chunks; MiniLM gets its own in-memory FAISS index.
- The 0.55 relevance floor was set on the bge-small cosine scale. MiniLM scores sit lower, so
  MiniLM variants run with no floor; otherwise the floor, not the model, would decide the result.
- Labels and the floor were tuned on this same set, so these numbers favour the adopted variant.
  Held-out ("test") questions are the fix (see PLAN.md, phase 1).
"""
import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, replace

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.evaluate import (
    EVAL_QUERIES_PATH,
    JUDGMENTS_PATH,
    METRIC_LABELS,
    METRICS,
    eval_labelled_retrieval,
    load_judgments,
    load_labelled_queries,
)
from app.ingest import EMBED_MODEL, HF_TOKEN, INDEX_META_PATH, QUERY_INSTRUCTION
from app.retrieve import RetrievalConfig, load_retriever, search
from app.stats import paired_bootstrap
from app.utils import PROJECT_ROOT, doc_id_of

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OLD_PREFIX = "Alzheimer's disease research: "
BASELINE = "bge-hybrid"

RESULTS_DIR = os.path.join(PROJECT_ROOT, "tests")


def results_name(corpus: dict) -> str:
    """Output name per corpus, so runs on different corpora never overwrite each other:
    '13papers' for PDFs only, '<manifest stem><papers>' (e.g. 'live448', 'v2-460') with a manifest."""
    if corpus.get("manifest"):
        stem = os.path.splitext(os.path.basename(corpus["manifest"]))[0]
        return f"{stem}{'-' if stem[-1:].isdigit() else ''}{corpus['papers']}"
    return f"{corpus['papers']}papers"


@dataclass(frozen=True)
class Variant:
    name: str
    label: str
    embed_model: str
    config: RetrievalConfig
    cross_encoder: bool = False


_MINILM_CFG = RetrievalConfig(query_instruction="", min_score=0.0)
_BGE_CFG = RetrievalConfig(query_instruction=QUERY_INSTRUCTION)

VARIANTS = [
    Variant("minilm-dense", "MiniLM, dense, old prefix", MINILM,
            replace(_MINILM_CFG, hybrid=False, query_prefix=OLD_PREFIX)),
    Variant("minilm-hybrid", "MiniLM + BM25, old prefix", MINILM,
            replace(_MINILM_CFG, query_prefix=OLD_PREFIX)),
    Variant("minilm-dense-ce", "MiniLM, dense + cross-encoder, old prefix", MINILM,
            replace(_MINILM_CFG, hybrid=False, query_prefix=OLD_PREFIX), cross_encoder=True),
    Variant("minilm-hybrid-ce", "MiniLM + BM25 + cross-encoder, old prefix", MINILM,
            replace(_MINILM_CFG, query_prefix=OLD_PREFIX), cross_encoder=True),
    Variant("minilm-dense-noprefix", "MiniLM, dense, no prefix", MINILM,
            replace(_MINILM_CFG, hybrid=False)),
    Variant("bge-dense-prefix", "bge-small, dense, old prefix", EMBED_MODEL,
            replace(_BGE_CFG, hybrid=False, query_prefix=OLD_PREFIX)),
    Variant("bge-hybrid-prefix", "bge-small + BM25, old prefix", EMBED_MODEL,
            replace(_BGE_CFG, query_prefix=OLD_PREFIX)),
    Variant("bge-dense", "bge-small, dense, no prefix", EMBED_MODEL,
            replace(_BGE_CFG, hybrid=False)),
    Variant(BASELINE, "bge-small + BM25, no prefix (adopted)", EMBED_MODEL, _BGE_CFG),
]


def _file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def corpus_fingerprint(chunks: list[dict]) -> dict:
    """Identifies the corpus a result was measured on: papers, chunk count, and a hash of the chunk text."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(doc_id_of(c).encode())
        h.update(c["text"].encode())
    return {"papers": len({doc_id_of(c) for c in chunks}), "chunks": len(chunks), "sha256": h.hexdigest()[:12]}


def _index_manifest() -> dict:
    """Which manifest the index was built from (python -m app.ingest --manifest), if any."""
    with open(INDEX_META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    return {"manifest": meta.get("manifest"), "manifest_sha256": meta.get("manifest_sha256")}


def _build_index(model, chunks: list[dict]) -> faiss.Index:
    emb = model.encode([c["text"] for c in chunks], batch_size=32, convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index


def build_searchers(variants: list[Variant], chunks: list[dict], bge_model, bge_index) -> dict:
    """{variant name: search(query, k) -> results}, sharing models and indexes between variants."""
    models = {EMBED_MODEL: (bge_model, bge_index)}
    cross_encoder = None
    searchers = {}
    for v in variants:
        if v.embed_model not in models:
            print(f"Building in-memory index with {v.embed_model} ...")
            m = SentenceTransformer(v.embed_model, token=HF_TOKEN)
            models[v.embed_model] = (m, _build_index(m, chunks))
        cfg = v.config
        if v.cross_encoder:
            cross_encoder = cross_encoder or CrossEncoder(CROSS_ENCODER, token=HF_TOKEN)
            cfg = replace(cfg, reranker=cross_encoder)
        model, index = models[v.embed_model]

        def searcher(q, k, _m=model, _i=index, _cfg=cfg):
            return search(q, _m, _i, chunks, k=k, config=_cfg)

        searchers[v.name] = searcher
    return searchers


def run(variants: list[Variant], split: str | None = None) -> dict:
    bge_model, bge_index, chunks = load_retriever()
    queries = load_labelled_queries(split=split)
    if not queries:
        raise SystemExit(f"No labelled questions for split={split!r}")

    results = {}
    for name, searcher in build_searchers(variants, chunks, bge_model, bge_index).items():
        print(f"Running {name} ...")
        results[name] = eval_labelled_retrieval(
            None, None, chunks, search_fn=lambda q, _m, _i, _c, k, _s=searcher: _s(q, k), verbose=False,
            queries=queries)

    judgments = os.path.exists(JUDGMENTS_PATH)
    return {
        "corpus": {**corpus_fingerprint(chunks), **_index_manifest()},
        "eval_set": {"path": os.path.relpath(EVAL_QUERIES_PATH, PROJECT_ROOT).replace(os.sep, "/"),
                     "sha256": _file_sha(EVAL_QUERIES_PATH), "split": split or "all", "questions": len(queries),
                     "judgments_sha256": _file_sha(JUDGMENTS_PATH) if judgments else None,
                     "judgments": len(load_judgments()) if judgments else 0},
        "variants": variants,
        "results": results,
    }


def _paired(results: dict, name: str, metric: str, level: str):
    def vals(n):
        return [r[metric] for r in results[n]["per_query"] if level == "all" or r["level"] == level]
    return paired_bootstrap(vals(name), vals(BASELINE))


def render_markdown(out: dict) -> str:
    res = out["results"]
    levels = [lv for lv in ("all", "easy", "hard") if lv in res[next(iter(res))]["by_level"]]
    c, e = out["corpus"], out["eval_set"]
    lines = [
        "# Retrieval ablation",
        "",
        "Generated by `python -m app.ablation`; do not edit by hand.",
        "",
        f"- Corpus: {c['papers']} papers, {c['chunks']} chunks (sha256 {c['sha256']}); "
        + (f"manifest `{c['manifest']}` (sha256 {c['manifest_sha256']}) + PDFs in data/" if c.get("manifest")
           else "PDFs in data/ only"),
        f"- Labelled set: `{e['path']}` (sha256 {e['sha256']}), split `{e['split']}`, {e['questions']} questions; "
        + (f"{e['judgments']} pooled judgments (sha256 {e['judgments_sha256']})" if e.get("judgments")
           else "no pooled judgments (labels name the original 13 papers only)"),
        "- Values: mean [95% bootstrap CI], resampling questions (10,000 resamples, seed 0)",
        f"- Δ columns: paired bootstrap against `{BASELINE}` (difference [95% CI], two-sided p, "
        "and how many questions the two systems score differently)",
        "",
    ]
    for level in levels:
        n = res[BASELINE]["by_level"][level]["total"]
        lines += [f"## {level} (n={n})", "",
                  "| Variant | " + " | ".join(METRIC_LABELS[m] for m in METRICS) + f" | ΔMRR@5 vs {BASELINE} |",
                  "|---|" + "---|" * (len(METRICS) + 1)]
        for v in out["variants"]:
            s = res[v.name]["by_level"][level]
            cells = [s[f"{m}_ci"].fmt() for m in METRICS]
            if v.name == BASELINE:
                delta = "baseline"
            else:
                d = _paired(res, v.name, "rr", level)
                delta = f"{d.fmt()} ({d.n_differ} differ)"
            name = f"**{v.label}**" if v.name == BASELINE else v.label
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {delta} |")
        lines.append("")
    return "\n".join(lines)


def _to_json(out: dict) -> dict:
    def est(x):
        return {"mean": x.mean, "lo": x.lo, "hi": x.hi}

    variants = []
    for v in out["variants"]:
        r = out["results"][v.name]
        variants.append({
            "name": v.name, "label": v.label, "embed_model": v.embed_model,
            "hybrid": v.config.hybrid, "query_prefix": v.config.query_prefix,
            "min_score": v.config.min_score, "cross_encoder": CROSS_ENCODER if v.cross_encoder else None,
            "by_level": {lv: {k: (est(x) if k.endswith("_ci") else x) for k, x in s.items()}
                         for lv, s in r["by_level"].items()},
            "per_query": r["per_query"],
        })
    return {"corpus": out["corpus"], "eval_set": out["eval_set"], "variants": variants}


def main(argv: list[str] | None = None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default=None, help='only questions with this "split" value (e.g. dev, test)')
    ap.add_argument("--name", default=None, help="output suffix (default: derived from the corpus, e.g. live448)")
    ap.add_argument("--only", default=None, help="comma-separated variant names (baseline is always included)")
    args = ap.parse_args(argv)

    variants = VARIANTS
    if args.only:
        wanted = set(args.only.split(",")) | {BASELINE}
        unknown = wanted - {v.name for v in VARIANTS}
        if unknown:
            raise SystemExit(f"Unknown variants: {sorted(unknown)}; choose from {[v.name for v in VARIANTS]}")
        variants = [v for v in VARIANTS if v.name in wanted]

    out = run(variants, split=args.split)
    name = args.name or results_name(out["corpus"]) + (f"-{args.split}" if args.split else "")
    md_path = os.path.join(RESULTS_DIR, f"ablation_results_{name}.md")
    json_path = os.path.join(RESULTS_DIR, f"ablation_results_{name}.json")
    md = render_markdown(out)
    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(_to_json(out), f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("\n" + md)
    print(f"Wrote {os.path.relpath(md_path, PROJECT_ROOT)} and {os.path.relpath(json_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
