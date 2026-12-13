"""Pooled judging: pool construction, judgment storage, label merging, and the (blind) judging API."""
import json

import pytest
from fastapi.testclient import TestClient

from app.evaluate import load_judgments, load_labelled_queries
from app.judge import append_judgment, build_pool, create_app, judged_coverage, paper_links


def _hit(doc_id, text, section="Results"):
    return {"doc_id": doc_id, "paper": doc_id, "text": text, "section": section}


QUERIES = [{"id": "L01", "q": "Does X help?", "level": "hard", "hand_labels": ["doi:labelled"]}]
SEARCHERS = {
    "sysA": lambda q, k: [_hit("doi:labelled", "a1"), _hit("pmid:1", "p1"), _hit("pmid:1", "p1b"), _hit("pmid:2", "q")],
    "sysB": lambda q, k: [_hit("pmid:1", "p1b"), _hit("pmid:3", "r")],
}
META = {"pmid:1": {"title": "Paper one", "pmid": "1"}}


def test_build_pool_unions_systems_and_skips_labelled_and_judged():
    pool = build_pool(QUERIES, SEARCHERS, judged={("L01", "pmid:2"): {"grade": 0}}, meta=META)
    docs = {it["doc_id"]: it for it in pool["items"]}
    assert set(docs) == {"pmid:1", "pmid:3"}
    assert pool["stats"] == {"questions": 1, "pairs_retrieved": 4, "already_judged": 1, "hand_labelled": 1,
                             "source_added": 0, "to_judge": 2}
    p1 = docs["pmid:1"]
    assert p1["retrieved_by"] == {"sysA": 2, "sysB": 1}
    # distinct excerpts, best rank first ("p1b" was rank 1 for sysB)
    assert [e["text"] for e in p1["excerpts"]] == ["p1b", "p1"]
    assert p1["title"] == "Paper one" and p1["links"][0]["url"].endswith("/MED/1")


def test_build_pool_order_is_deterministic():
    a = build_pool(QUERIES, SEARCHERS, {}, META)["items"]
    b = build_pool(QUERIES, dict(reversed(list(SEARCHERS.items()))), {}, META)["items"]
    assert [x["doc_id"] for x in a] == [x["doc_id"] for x in b]


def test_paper_links_prefers_pmc_full_text():
    links = paper_links({"doi": "10.1/x", "pmcid": "PMC9", "pmid": "9"})
    assert [link["url"] for link in links] == ["https://doi.org/10.1/x", "https://europepmc.org/article/PMC/PMC9"]


def test_append_judgment_last_verdict_wins(tmp_path):
    p = str(tmp_path / "j.jsonl")
    append_judgment("L01", "pmid:1", 2, path=p)
    append_judgment("L01", "pmid:1", 0, note=" changed my mind ", path=p)
    j = load_judgments(p)
    assert j[("L01", "pmid:1")]["grade"] == 0 and j[("L01", "pmid:1")]["note"] == "changed my mind"
    with pytest.raises(ValueError):
        append_judgment("L01", "pmid:1", 3, path=p)


def test_judgments_extend_and_override_hand_labels(tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps({"papers": {"A": "doi:a"}, "queries": [
        {"id": "L01", "q": "one", "expected": ["A"]},
        {"id": "L02", "q": "two", "expected": ["A"]},
        {"id": "V01", "q": "new, unlabelled", "expected": []},
    ]}), encoding="utf-8")
    j = str(tmp_path / "j.jsonl")
    append_judgment("L01", "pmid:5", 2, path=j)     # judged correct → added
    append_judgment("L01", "pmid:6", 1, path=j)     # related only → not added
    append_judgment("L02", "doi:a", 0, path=j)      # hand label overturned → L02 left with nothing
    qs = {x["id"]: x for x in load_labelled_queries(str(q), judgments_path=j)}
    assert qs["L01"]["expected"] == ["doi:a", "pmid:5"]
    assert set(qs) == {"L01"}
    all_qs = load_labelled_queries(str(q), judgments_path=j, include_unlabelled=True)
    assert {x["id"] for x in all_qs} == {"L01", "L02", "V01"}


def test_judged_coverage_counts_per_system():
    pool = build_pool(QUERIES, SEARCHERS, {}, META)["items"]
    cov = judged_coverage(pool, {("L01", "pmid:1"): {"grade": 2}})
    assert cov == {"sysA": {"judged": 1, "pooled": 2}, "sysB": {"judged": 1, "pooled": 2}}


def test_judging_api_is_blind_and_saves(tmp_path):
    pool_path, j_path = tmp_path / "pool.json", str(tmp_path / "j.jsonl")
    pool_path.write_text(json.dumps(build_pool(QUERIES, SEARCHERS, {}, META)), encoding="utf-8")
    client = TestClient(create_app(str(pool_path), j_path))

    assert "Relevance judging" in client.get("/").text
    items = client.get("/api/pool").json()["items"]
    assert items and all("retrieved_by" not in it for it in items)
    assert "sysA" not in json.dumps(items)

    r = client.post("/api/judge", json={"qid": "L01", "doc_id": "pmid:1", "grade": 2, "note": "yes"})
    assert r.status_code == 200
    assert load_judgments(j_path)[("L01", "pmid:1")]["q"] == "Does X help?"
    after = {it["doc_id"]: it["judgment"] for it in client.get("/api/pool").json()["items"]}
    assert after["pmid:1"] == {"grade": 2, "note": "yes"} and after["pmid:3"] is None

    assert client.post("/api/judge", json={"qid": "L01", "doc_id": "pmid:999", "grade": 2}).status_code == 404
    assert client.post("/api/judge", json={"qid": "L01", "doc_id": "pmid:1", "grade": 5}).status_code == 422


def test_judging_api_without_pool(tmp_path):
    client = TestClient(create_app(str(tmp_path / "none.json"), str(tmp_path / "j.jsonl")))
    assert client.get("/api/pool").status_code == 404


def test_build_pool_adds_unretrieved_source_paper_of_a_draft():
    q = [{"id": "V001", "q": "Draft?", "hand_labels": [], "drafted_from": ["pmid:77", "pmid:1"]}]
    src = {"pmid:77": [_hit("pmid:77", "best"), _hit("pmid:77", "second")]}
    pool = build_pool(q, SEARCHERS, {}, META, source_chunks=lambda question, d: src[d])
    docs = {it["doc_id"]: it for it in pool["items"]}
    assert pool["stats"]["source_added"] == 1                 # pmid:1 was retrieved anyway
    assert docs["pmid:77"]["retrieved_by"] == {}
    assert [e["text"] for e in docs["pmid:77"]["excerpts"]] == ["best", "second"]
