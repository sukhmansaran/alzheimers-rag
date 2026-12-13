"""Labelled-retrieval scoring: per-query metrics, label loading, doc IDs."""
import json

import pytest

from app.evaluate import load_labelled_queries, score_ranking, summarize
from app.utils import doc_id_from_filename, doc_id_of


@pytest.mark.parametrize("name, expected", [
    ("2026.03.09.710594v1.full.pdf", "doi:10.1101/2026.03.09.710594"),
    ("2025.08.31.25334781v2.full.pdf", "doi:10.1101/2025.08.31.25334781"),
    ("data/2025.08.31.25334781.pdf", "doi:10.1101/2025.08.31.25334781"),
    ("some review.pdf", "file:some review"),
])
def test_doc_id_from_filename(name, expected):
    assert doc_id_from_filename(name) == expected


def test_doc_id_of_prefers_stored_id():
    assert doc_id_of({"paper": "x.pdf", "doc_id": "pmid:1"}) == "pmid:1"
    assert doc_id_of({"paper": "x.pdf"}) == "file:x"


def test_score_ranking_first_hit_rank_and_rr():
    r = score_ranking(["a", "a", "b", "c"], {"b"})
    assert (r["rank"], r["hit"], r["rr"]) == (3, 1.0, pytest.approx(1 / 3))


def test_score_ranking_miss_in_top5_can_still_count_for_recall_at_10():
    got = ["a", "a", "b", "b", "c", "d", "e"]
    r = score_ranking(got, {"e"})
    assert r["rank"] is None and r["hit"] == 0.0 and r["rr"] == 0.0
    assert r["recall"] == 1.0
    assert 0 < r["ndcg"] < 1


def test_score_ranking_ndcg_counts_distinct_papers():
    # Two chunks from the same expected paper are one relevant paper at position 1: perfect.
    assert score_ranking(["a", "a", "b"], {"a"})["ndcg"] == pytest.approx(1.0)
    r = score_ranking(["a", "x", "b"], {"a", "b"})
    assert r["recall"] == 1.0 and r["ndcg"] < 1.0


def test_summarize_groups_by_level():
    rows = [
        {"level": "easy", "hit": 1.0, "rr": 1.0, "ndcg": 1.0, "recall": 1.0},
        {"level": "hard", "hit": 0.0, "rr": 0.0, "ndcg": 0.0, "recall": 0.0},
    ]
    s = summarize(rows)
    assert s["all"]["rr"] == 0.5 and s["easy"]["total"] == 1 and s["hard"]["hits"] == 0
    assert s["all"]["rr_ci"].lo <= 0.5 <= s["all"]["rr_ci"].hi


def test_load_labelled_queries_resolves_keys_and_filters_split(tmp_path):
    p = tmp_path / "q.json"
    p.write_text(json.dumps({
        "papers": {"A": "doi:10.1101/1", "B": "pmid:2"},
        "queries": [
            {"q": "one", "expected": ["A"], "level": "hard", "split": "dev"},
            {"q": "two", "expected": ["A", "B"], "split": "test"},
        ],
    }), encoding="utf-8")
    allq = load_labelled_queries(str(p))
    assert allq[1]["expected"] == ["doi:10.1101/1", "pmid:2"] and allq[1]["level"] == "easy"
    assert [q["q"] for q in load_labelled_queries(str(p), split="test")] == ["two"]


def test_shipped_labels_all_resolve_to_doc_ids():
    qs = load_labelled_queries()
    assert len(qs) >= 44
    assert all(e.startswith(("doi:", "pmid:", "pmcid:", "file:")) for q in qs for e in q["expected"])


def test_ablation_results_name_is_per_corpus():
    from app.ablation import results_name
    assert results_name({"papers": 13, "manifest": None}) == "13papers"
    assert results_name({"papers": 448, "manifest": "corpus/live.jsonl"}) == "live448"
    assert results_name({"papers": 460, "manifest": "corpus/v2.jsonl"}) == "v2-460"
