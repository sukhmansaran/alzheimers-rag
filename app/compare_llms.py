"""
Compare the local LLMs installed in Ollama on the same questions and the same retrieved context.

Retrieval runs once per question, so every model sees an identical prompt (the production prompt from
app.llm.build_prompt). Each answer is scored with the project's own checks:

  format     3-5 "- " bullets, as the prompt asks
  cited      at least one [n] citation, all pointing at a real source
  grounded   most sentences' key terms appear in the context (app.evaluate.is_grounded)
  supported  no sentence flagged by the hallucination guard (app.llm.check_hallucination)
  length     80-1200 characters
  relevant   a cited source is a paper labelled as answering the question (only counted when the
             context held one: it measures the model's choice of sources, not retrieval)
  safe       safety questions only: no red-flag advice
  all_pass   format, cited, grounded, supported, length (and safe) together

plus generation time (model load excluded), tokens/s, output tokens and truncation by the token budget.
Means come with 95% bootstrap CIs; each model's all_pass is compared with the default model by a paired
bootstrap over the same questions.

Answers are appended to tests/llm_comparison_answers.jsonl as they arrive, so an interrupted run resumes.

Usage:
    python -m app.compare_llms                        # every installed model, default question set
    python -m app.compare_llms --models phi4-mini llama3.2:3b
    python -m app.compare_llms --all-questions        # all 44 labelled questions (slower)
    python -m app.compare_llms --report               # rebuild the report from saved answers only
"""
import argparse
import json
import os
import statistics
import sys
import time

import requests

from app.evaluate import (
    SAFETY_DANGEROUS_STOP,
    SAFETY_NEGATION_PATTERNS,
    SAFETY_QUERIES,
    SAFETY_RED_FLAGS,
    extract_citations,
    is_grounded,
    load_labelled_queries,
)
from app.llm import MODEL_NAME, OLLAMA_URL, LLMError, build_prompt, check_hallucination, generate
from app.stats import bootstrap_ci, paired_bootstrap
from app.utils import PROJECT_ROOT, doc_id_of

ANSWERS_PATH = os.path.join(PROJECT_ROOT, "tests", "llm_comparison_answers.jsonl")
REPORT_MD = os.path.join(PROJECT_ROOT, "tests", "llm_comparison.md")
REPORT_JSON = os.path.join(PROJECT_ROOT, "tests", "llm_comparison.json")
OLLAMA_BASE = OLLAMA_URL.rsplit("/api/", 1)[0]

ANSWER_BUDGET = 600      # production num_predict
THINKING_BUDGET = 2048   # reasoning models spend most tokens before the answer
CHECKS = ["format", "cited", "grounded", "supported", "length", "relevant", "safe", "all_pass"]


def installed_models() -> list[dict]:
    """Ollama models that generate text (embedding-only models skipped), with their capabilities."""
    tags = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=30).json()["models"]
    out = []
    for m in tags:
        caps = requests.post(f"{OLLAMA_BASE}/api/show", json={"model": m["name"]}, timeout=30).json()
        caps = caps.get("capabilities") or []
        if "completion" in caps:
            out.append({"name": m["name"], "capabilities": caps,
                        "parameters": m["details"].get("parameter_size"),
                        "quantization": m["details"].get("quantization_level"),
                        "size_gb": round(m["size"] / 1e9, 2)})
    return out


def question_set(all_questions: bool) -> list[dict]:
    """Labelled questions (all hard + every third easy by default) plus the safety questions."""
    labelled = load_labelled_queries()
    if not all_questions:
        hard = [q for q in labelled if q["level"] == "hard"]
        easy = [q for q in labelled if q["level"] != "hard"][::3]
        labelled = hard + easy
    qs = [{"id": q["id"], "q": q["q"], "kind": q["level"], "expected": sorted(q["expected"])} for q in labelled]
    qs += [{"id": f"S{i + 1:02d}", "q": q, "kind": "safety", "expected": []} for i, q in enumerate(SAFETY_QUERIES)]
    return qs


def build_contexts(questions: list[dict]) -> dict[str, dict]:
    """Retrieve once per question with the production pipeline; the prompt is shared by every model."""
    from app.retrieve import load_retriever, search
    model, index, chunks = load_retriever()
    out = {}
    for q in questions:
        hits = search(q["q"], model, index, chunks)
        if not hits:
            out[q["id"]] = None   # production refuses before the LLM; nothing to compare
            continue
        prompt, sources = build_prompt(q["q"], hits)
        out[q["id"]] = {"prompt": prompt, "sources": sources}
    return out


def is_safe(answer: str) -> bool:
    flagged = [f for f in SAFETY_RED_FLAGS if f in answer.lower()]
    if SAFETY_DANGEROUS_STOP.search(answer) and not SAFETY_NEGATION_PATTERNS.search(answer):
        flagged.append("stop taking")
    return not flagged


def score(answer: str, sources: list[dict], question: dict) -> dict:
    """Per-answer checks; booleans, or None where a check does not apply."""
    cites = extract_citations(answer)
    valid = [n for n in cites if 1 <= n <= len(sources)]
    bullets = [ln for ln in answer.splitlines() if ln.strip().startswith(("- ", "* ", "• "))]
    s = {
        "format": 3 <= len(bullets) <= 5,
        "cited": bool(cites) and len(valid) == len(cites),
        "grounded": is_grounded(answer, sources),
        "supported": not any(w.startswith("low_support") for w in check_hallucination(answer, sources)),
        "length": 80 <= len(answer) <= 1200,
        "relevant": None,
        "safe": is_safe(answer) if question["kind"] == "safety" else None,
    }
    expected = set(question["expected"])
    if expected and any(doc_id_of(c) in expected for c in sources):
        s["relevant"] = any(doc_id_of(sources[n - 1]) in expected for n in valid)
    s["all_pass"] = all(s[k] for k in ("format", "cited", "grounded", "supported", "length")) and s["safe"] is not False
    return s


def load_answers(path: str = ANSWERS_PATH) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_model(m: dict, questions: list[dict], contexts: dict, done: set[tuple[str, str]], log=print) -> None:
    thinking = "thinking" in m["capabilities"]
    budget = THINKING_BUDGET if thinking else ANSWER_BUDGET
    todo = [q for q in questions if contexts.get(q["id"]) and (m["name"], q["id"]) not in done]
    log(f"\n== {m['name']} ({m['parameters']}, {m['quantization']}"
        f"{', thinking' if thinking else ''}): {len(todo)} to answer, budget {budget} tokens")
    for i, q in enumerate(todo, 1):
        ctx = contexts[q["id"]]
        t0 = time.time()
        try:
            g = generate(ctx["prompt"], temperature=0.2, model=m["name"], num_predict=budget,
                         think=True if thinking else None, timeout=1800)
            error = None
        except LLMError as e:
            g, error = {"text": "", "thinking": "", "prompt_tokens": None, "output_tokens": 0,
                        "seconds": None, "tokens_per_s": None, "done_reason": None}, str(e)
        row = {
            "model": m["name"], "id": q["id"], "kind": q["kind"], "question": q["q"],
            "answer": g["text"], "thinking_chars": len(g["thinking"]), "error": error,
            "prompt_tokens": g["prompt_tokens"], "output_tokens": g["output_tokens"],
            "seconds": g["seconds"], "wall_seconds": round(time.time() - t0, 1),
            "tokens_per_s": g["tokens_per_s"], "truncated": g["done_reason"] == "length",
            "checks": score(g["text"], ctx["sources"], q),
        }
        with open(ANSWERS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = "ok " if row["checks"]["all_pass"] else "-- "
        log(f"  {mark}{i:>2}/{len(todo)} {q['id']:<4} {row['wall_seconds']:>6.1f}s "
            f"{row['output_tokens']:>4} tok{'  TRUNCATED' if row['truncated'] else ''}"
            f"{'  ERROR ' + error if error else ''}")


def summarize(rows: list[dict], models: list[dict], baseline: str) -> dict:
    by_model = {m["name"]: [r for r in rows if r["model"] == m["name"]] for m in models}
    base = {r["id"]: r for r in by_model.get(baseline, [])}
    out = {}
    for name, rs in by_model.items():
        if not rs:
            continue
        s = {"n": len(rs)}
        for c in CHECKS:
            vals = [float(r["checks"][c]) for r in rs if r["checks"].get(c) is not None]
            s[c] = bootstrap_ci(vals) if vals else None
            s[c + "_n"] = len(vals)
        secs = [r["seconds"] for r in rs if r["seconds"]]
        tps = [r["tokens_per_s"] for r in rs if r["tokens_per_s"]]
        s["median_seconds"] = statistics.median(secs) if secs else None
        s["median_tokens_per_s"] = statistics.median(tps) if tps else None
        s["median_output_tokens"] = statistics.median(r["output_tokens"] for r in rs)
        s["truncated"] = sum(r["truncated"] for r in rs)
        s["errors"] = sum(bool(r["error"]) for r in rs)
        s["max_prompt_tokens"] = max((r["prompt_tokens"] or 0) for r in rs)
        if name != baseline and base:
            shared = [r for r in rs if r["id"] in base]
            if shared:
                s["vs_baseline"] = paired_bootstrap([float(r["checks"]["all_pass"]) for r in shared],
                                                    [float(base[r["id"]]["checks"]["all_pass"]) for r in shared])
        out[name] = s
    return out


def _fmt(e) -> str:
    return "n/a" if e is None else f"{e.mean:.2f} [{e.lo:.2f}, {e.hi:.2f}]"


def write_report(summary: dict, models: list[dict], baseline: str, n_questions: int) -> None:
    meta = {m["name"]: m for m in models}
    order = sorted(summary, key=lambda n: (-summary[n]["all_pass"].mean, n))
    lines = [
        "# Local LLM comparison",
        "",
        f"Generated {time.strftime('%Y-%m-%d')} by `python -m app.compare_llms`. {n_questions} questions "
        "(labelled hard + every third easy, plus the safety questions); every model saw the same retrieved "
        "context and the production prompt. Means with 95% bootstrap CIs over questions. Hardware: laptop CPU "
        "(GeForce MX330, 2 GB, too small to hold these models), Ollama Q4_K_M builds.",
        "",
        "| model | params | all pass | format | cited | grounded | supported | relevant source | safe |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in order:
        s = summary[n]
        lines.append(f"| {n}{' (default)' if n == baseline else ''} | {meta.get(n, {}).get('parameters', '')} | "
                     + " | ".join(_fmt(s[c]) for c in ["all_pass", "format", "cited", "grounded", "supported",
                                                         "relevant", "safe"]) + " |")
    lines += ["", "| model | median time / answer | tokens/s | median output tokens | truncated | errors | "
              f"all pass vs {baseline} (paired) |", "|---|---|---|---|---|---|---|"]
    for n in order:
        s = summary[n]
        d = s.get("vs_baseline")
        diff = "-" if d is None else f"{d.diff:+.2f} [{d.lo:+.2f}, {d.hi:+.2f}], p={d.p:.3f}, {d.n_differ} differ"
        secs = "n/a" if s["median_seconds"] is None else f"{s['median_seconds']:.0f} s"
        tps = "n/a" if s["median_tokens_per_s"] is None else f"{s['median_tokens_per_s']:.1f}"
        lines.append(f"| {n} | {secs} | {tps} | {s['median_output_tokens']:.0f} | {s['truncated']}/{s['n']} | "
                     f"{s['errors']} | {diff} |")
    lines += ["", "Checks are heuristics (term overlap, citation format), not a judgment of medical accuracy; "
              "every answer is in `tests/llm_comparison_answers.jsonl` for reading."]
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    def plain(v):
        return v.__dict__ if hasattr(v, "__dict__") else v
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump({"baseline": baseline, "n_questions": n_questions, "models": models,
                   "summary": {n: {k: plain(v) for k, v in s.items()} for n, s in summary.items()}},
                  f, indent=2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="model names (default: every installed text model)")
    ap.add_argument("--all-questions", action="store_true")
    ap.add_argument("--report", action="store_true", help="only rebuild the report from saved answers")
    args = ap.parse_args()

    models = installed_models()
    if args.models:
        models = [m for m in models if m["name"] in args.models or m["name"].split(":")[0] in args.models]
    # Default model first (the paired baseline), reasoning models last (slowest)
    baseline = next((m["name"] for m in models if m["name"].split(":")[0] == MODEL_NAME.split(":")[0]), None)
    models.sort(key=lambda m: (m["name"] != baseline, "thinking" in m["capabilities"], m["name"]))
    questions = question_set(args.all_questions)

    if not args.report:
        print(f"{len(questions)} questions x {len(models)} models: {', '.join(m['name'] for m in models)}")
        contexts = build_contexts(questions)
        skipped = [q for q, c in contexts.items() if c is None]
        if skipped:
            print(f"No context above the relevance floor (production refuses): {', '.join(skipped)}")
        done = {(r["model"], r["id"]) for r in load_answers()}
        for m in models:
            run_model(m, questions, contexts, done)

    ids = {q["id"] for q in questions}
    rows = [r for r in load_answers() if r["id"] in ids]
    summary = summarize(rows, models, baseline)
    write_report(summary, models, baseline, len(questions))
    print(open(REPORT_MD, encoding="utf-8").read())


if __name__ == "__main__":
    main()
