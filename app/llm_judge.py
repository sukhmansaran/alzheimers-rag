"""
A local LLM as relevance judge, checked against pairs whose answer is already known.

Hand-judging the whole pool (2,024 question-paper pairs) is not realistic. Instead a local model grades
a sample on the same 2 / 1 / 0 scale as the judging page, and the sample mixes in pairs with a known answer:

  positive  a legacy question's hand-labelled paper, or the paper a drafted question was written from
  negative  a random corpus paper that no system retrieved for the question (excerpts: its chunks most
            similar to the question, so the judge cannot spot them by topic alone)
  pool      an unjudged pair from processed/judge_pool.json (answer unknown)

The judge never sees which kind a pair is. Its agreement on the known pairs (positives graded 2, negatives
graded 0) says how far its grades on the pool pairs can be trusted. The judge is not phi4-mini, the model
that answers questions in production.

Verdicts go to judgments/llm_<model>.jsonl, separate from the human file judgments/v2.jsonl; nothing in
the evaluation reads them yet.

    python -m app.llm_judge run [--n 100] [--model qwen3-vl:4b-instruct-q4_K_M]
    python -m app.llm_judge report [--model ...]   # agreement on known pairs → tests/llm_judge_<model>.md
"""
import argparse
import json
import os
import random
import re
import sys
import time

from app.evaluate import load_labelled_queries
from app.judge import EXCERPT_CHARS, MAX_EXCERPTS, POOL_PATH
from app.llm import LLMError, generate
from app.stats import bootstrap_ci
from app.utils import PROJECT_ROOT, doc_id_of

DEFAULT_JUDGE = "qwen3-vl:4b-instruct-q4_K_M"
PROMPT_VERSION = 1
SEED = 0
MIX = {"positive_legacy": 15, "positive_draft": 15, "negative": 10}   # the rest of --n are pool pairs

SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "grade": {"type": "integer", "enum": [0, 1, 2]}},
    "required": ["reason", "grade"],
}


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def verdicts_path(model: str) -> str:
    return os.path.join(PROJECT_ROOT, "judgments", f"llm_{slug(model)}.jsonl")


def build_prompt(question: str, title: str, excerpts: list[dict]) -> str:
    text = "\n\n".join(f"[{e.get('section') or 'Text'}] {e['text']}" for e in excerpts)
    return f"""You are grading search results for a literature search about Alzheimer's disease.

Question: {question}

Paper title: {title}

Excerpts from the paper:
{text}

Grade how well this paper answers the question, using only the title and excerpts:
2 = it answers the question: it reports findings or conclusions that address what is asked
1 = related: same topic, but it does not answer this question
0 = not relevant

Reply in JSON: first "reason" (one sentence), then "grade" (0, 1 or 2)."""


def build_sample(n: int, pool: dict, queries: list[dict], chunks: list[dict], find, seed: int = SEED) -> list[dict]:
    """n pairs: MIX known pairs plus pool pairs, shuffled; each carries "known" (positive / negative / None)."""
    rng = random.Random(seed)
    by_id = {q["id"]: q for q in queries}
    titles = {}
    for c in chunks:
        titles.setdefault(doc_id_of(c), c.get("title") or c["paper"])

    def item(q, doc_id, known, excerpts=None):
        if excerpts is None:
            excerpts = [{"section": c.get("section"), "text": c["text"][:EXCERPT_CHARS]}
                        for c in find(q["q"], doc_id)[:MAX_EXCERPTS]]
        return {"qid": q["id"], "q": q["q"], "doc_id": doc_id, "title": titles.get(doc_id, doc_id),
                "excerpts": excerpts, "known": known}

    out = []
    legacy = [(q, d) for q in queries if q["slice"] == "legacy" for d in q["hand_labels"]]
    out += [item(q, d, "positive") for q, d in rng.sample(legacy, MIX["positive_legacy"])]

    pool_items = pool["items"]
    drafted = [it for it in pool_items if it["doc_id"] in by_id.get(it["qid"], {}).get("drafted_from", [])]
    for it in rng.sample(drafted, MIX["positive_draft"]):
        out.append(item(by_id[it["qid"]], it["doc_id"], "positive", it["excerpts"]))

    pooled = {}
    for it in pool_items:
        pooled.setdefault(it["qid"], set()).add(it["doc_id"])
    all_docs = sorted(titles)
    for q in rng.sample(queries, MIX["negative"]):
        taken = pooled.get(q["id"], set()) | set(q["hand_labels"]) | set(q.get("drafted_from", []))
        out.append(item(q, rng.choice([d for d in all_docs if d not in taken]), "negative"))

    used = {(o["qid"], o["doc_id"]) for o in out} | {(it["qid"], it["doc_id"]) for it in drafted}
    rest = [it for it in pool_items if (it["qid"], it["doc_id"]) not in used]
    for it in rng.sample(rest, max(0, n - len(out))):
        out.append(item(by_id[it["qid"]], it["doc_id"], None, it["excerpts"]))
    rng.shuffle(out)
    return out


def load_verdicts(model: str, path: str | None = None) -> list[dict]:
    """The latest verdict per (question, paper): a retry after an error replaces the failed row."""
    path = path or verdicts_path(model)
    if not os.path.exists(path):
        return []
    latest: dict[tuple[str, str], dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                latest[(r["qid"], r["doc_id"])] = r
    return list(latest.values())


def judge_one(it: dict, model: str) -> dict:
    t0 = time.time()
    try:
        g = generate(build_prompt(it["q"], it["title"], it["excerpts"]), temperature=0.0, model=model,
                     num_predict=200, timeout=900, fmt=SCHEMA)
        parsed = json.loads(g["text"])
        grade, reason, error = int(parsed["grade"]), str(parsed.get("reason", "")), None
        if grade not in (0, 1, 2):
            raise ValueError(f"grade {grade}")
    except (LLMError, ValueError, KeyError) as e:
        grade, reason, error = None, "", str(e)
    return {"qid": it["qid"], "doc_id": it["doc_id"], "grade": grade, "reason": reason, "known": it["known"],
            "judge": model, "prompt_version": PROMPT_VERSION, "error": error,
            "seconds": round(time.time() - t0, 1)}


def agreement(rows: list[dict]) -> dict:
    """How the judge graded the pairs with a known answer, and the grade spread on the pool pairs."""
    ok = [r for r in rows if r["grade"] is not None]
    pos = [r for r in ok if r["known"] == "positive"]
    neg = [r for r in ok if r["known"] == "negative"]
    pool = [r for r in ok if r["known"] is None]

    def ci(vals):
        return bootstrap_ci([float(v) for v in vals]) if vals else None
    return {
        "judged": len(ok), "errors": len(rows) - len(ok),
        "positives": len(pos), "positive_grade2": ci([r["grade"] == 2 for r in pos]),
        "positive_grade_ge1": ci([r["grade"] >= 1 for r in pos]),
        "negatives": len(neg), "negative_grade0": ci([r["grade"] == 0 for r in neg]),
        "negative_grade2": sum(r["grade"] == 2 for r in neg),
        "pool": len(pool), "pool_grades": {g: sum(r["grade"] == g for r in pool) for g in (2, 1, 0)},
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else None,
    }


def write_report(model: str, a: dict) -> str:
    def f(e):
        return "n/a" if e is None else f"{e.mean:.2f} [{e.lo:.2f}, {e.hi:.2f}]"
    path = os.path.join(PROJECT_ROOT, "tests", f"llm_judge_{slug(model)}.md")
    lines = [
        f"# LLM relevance judge: {model}",
        "",
        f"Generated by `python -m app.llm_judge report`. Prompt version {PROMPT_VERSION}, temperature 0, output "
        "constrained to a JSON schema. The judge did not know which pairs had a known answer.",
        "",
        "| pairs with a known answer | n | agreement (95% CI) |",
        "|---|---|---|",
        f"| positive (hand label or draft source), graded 2 | {a['positives']} | {f(a['positive_grade2'])} |",
        f"| positive, graded 1 or 2 | {a['positives']} | {f(a['positive_grade_ge1'])} |",
        f"| negative (random unretrieved paper), graded 0 | {a['negatives']} | {f(a['negative_grade0'])} |",
        "",
        f"Negatives graded 2: {a['negative_grade2']}. Pool pairs (answer unknown): {a['pool']}, graded "
        f"2: {a['pool_grades'][2]}, 1: {a['pool_grades'][1]}, 0: {a['pool_grades'][0]}. "
        f"Errors: {a['errors']}. Median time per pair: {a['median_seconds']} s (laptop CPU).",
        "",
        f"Verdicts with the judge's reasons: `judgments/llm_{slug(model)}.jsonl`.",
    ]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def cmd_run(args) -> None:
    from app.judge import _source_chunk_finder
    from app.retrieve import load_retriever

    with open(POOL_PATH, encoding="utf-8") as f:
        pool = json.load(f)
    queries = load_labelled_queries(include_unlabelled=True)
    model, index, chunks = load_retriever()
    sample = build_sample(args.n, pool, queries, chunks, _source_chunk_finder(model, index, chunks))
    done = {(r["qid"], r["doc_id"]) for r in load_verdicts(args.model) if r["grade"] is not None}  # retry errors
    todo = [it for it in sample if (it["qid"], it["doc_id"]) not in done]
    print(f"Judge {args.model}: {len(sample)} pairs in the sample, {len(todo)} to grade")
    os.makedirs(os.path.dirname(verdicts_path(args.model)), exist_ok=True)
    for i, it in enumerate(todo, 1):
        row = judge_one(it, args.model)
        with open(verdicts_path(args.model), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {i:>3}/{len(todo)} {it['qid']:<5} grade={row['grade']} known={it['known'] or '-':<8} "
              f"{row['seconds']:>5.1f}s{'  ERROR ' + row['error'] if row['error'] else ''}")
    cmd_report(args)


def cmd_report(args) -> None:
    a = agreement(load_verdicts(args.model))
    path = write_report(args.model, a)
    print(open(path, encoding="utf-8").read())


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--model", default=DEFAULT_JUDGE)
        if name == "run":
            p.add_argument("--n", type=int, default=100)
    args = ap.parse_args(argv)
    {"run": cmd_run, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
