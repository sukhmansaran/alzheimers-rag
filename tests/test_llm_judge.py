"""Sampling and agreement in app.llm_judge (no Ollama required)."""
import collections

from app.llm_judge import MIX, agreement, build_prompt, build_sample


def _setup():
    queries = [{"id": f"L{i:02d}", "q": f"legacy question {i}", "slice": "legacy", "hand_labels": [f"doc:h{i}"]}
               for i in range(20)]
    queries += [{"id": f"V{i:03d}", "q": f"draft question {i}", "slice": "v2", "hand_labels": [],
                 "drafted_from": [f"doc:d{i}"]} for i in range(20)]
    docs = [f"doc:h{i}" for i in range(20)] + [f"doc:d{i}" for i in range(20)] + [f"doc:x{i}" for i in range(40)]
    chunks = [{"doc_id": d, "paper": d, "text": f"text of {d}", "section": "Results"} for d in docs]
    pool = {"items": [{"qid": f"V{i:03d}", "doc_id": f"doc:d{i}", "excerpts": [{"text": "src"}]} for i in range(20)]
            + [{"qid": f"L{i:02d}", "doc_id": f"doc:x{j}", "excerpts": [{"text": "pool"}]}
               for i in range(20) for j in range(5)]}

    def find(question, doc_id):
        return [c for c in chunks if c["doc_id"] == doc_id]
    return pool, queries, chunks, find


def test_sample_mixes_known_pairs_without_duplicates_and_is_deterministic():
    pool, queries, chunks, find = _setup()
    s = build_sample(60, pool, queries, chunks, find)
    kinds = collections.Counter(x["known"] for x in s)
    assert kinds["positive"] == MIX["positive_legacy"] + MIX["positive_draft"]
    assert kinds["negative"] == MIX["negative"] and kinds[None] == 60 - sum(MIX.values())
    assert len({(x["qid"], x["doc_id"]) for x in s}) == 60
    assert [x["doc_id"] for x in s] == [x["doc_id"] for x in build_sample(60, pool, queries, chunks, find)]


def test_negatives_are_never_labelled_pooled_or_source_papers():
    pool, queries, chunks, find = _setup()
    pooled = {(it["qid"], it["doc_id"]) for it in pool["items"]}
    by_id = {q["id"]: q for q in queries}
    for x in build_sample(60, pool, queries, chunks, find):
        if x["known"] == "negative":
            q = by_id[x["qid"]]
            assert (x["qid"], x["doc_id"]) not in pooled
            assert x["doc_id"] not in q["hand_labels"] + q.get("drafted_from", [])


def test_prompt_does_not_reveal_the_pair_kind():
    p = build_prompt("q?", "Title", [{"section": "Results", "text": "finding"}])
    assert "known" not in p and "positive" not in p and "[Results] finding" in p


def test_agreement_counts_known_pairs_and_ignores_errors():
    rows = [{"grade": 2, "known": "positive", "seconds": 1}, {"grade": 1, "known": "positive", "seconds": 1},
            {"grade": 0, "known": "negative", "seconds": 1}, {"grade": None, "known": None, "seconds": 1},
            {"grade": 2, "known": None, "seconds": 1}]
    a = agreement(rows)
    assert a["errors"] == 1 and a["positive_grade2"].mean == 0.5 and a["positive_grade_ge1"].mean == 1.0
    assert a["negative_grade0"].mean == 1.0 and a["pool_grades"] == {2: 1, 1: 0, 0: 0}


def test_a_retry_replaces_the_failed_verdict(tmp_path):
    import json

    from app.llm_judge import load_verdicts
    path = tmp_path / "v.jsonl"
    rows = [{"qid": "L01", "doc_id": "d", "grade": None, "error": "unreachable"},
            {"qid": "L02", "doc_id": "d", "grade": 0, "error": None},
            {"qid": "L01", "doc_id": "d", "grade": 2, "error": None}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    got = {r["qid"]: r["grade"] for r in load_verdicts("m", str(path))}
    assert got == {"L01": 2, "L02": 0}
