"""Retraction status from Crossref + PubMed, the integrity overlay, and exclusion at retrieval time."""
import faiss
import numpy as np

from app.llm import CONCERN_MARK, build_prompt
from app.retractions import (
    apply_integrity,
    combine,
    crossref_status,
    load_integrity,
    notice_url,
    save_integrity,
)
from app.retrieve import RetrievalConfig, search, search_with_integrity

LESNE = [  # Crossref updated-by for 10.1038/nature04533 (shape as returned by the API)
    {"DOI": "10.1038/nature04533", "type": "expression_of_concern", "source": "retraction-watch",
     "updated": {"date-parts": [[2022, 7, 14]]}},
    {"DOI": "10.1038/s41586-024-07691-8", "type": "retraction", "source": "retraction-watch",
     "updated": {"date-parts": [[2024, 6, 24]]}},
    {"DOI": "10.1038/s41586-024-07691-8", "type": "retraction", "source": "publisher",
     "updated": {"date-parts": [[2024, 6, 24]]}},
]


def test_crossref_status_worst_wins_and_notices_dedupe():
    status, notices = crossref_status(LESNE)
    assert status == "retracted"
    assert len(notices) == 2
    retraction = next(n for n in notices if n["type"] == "retraction")
    assert retraction["sources"] == ["retraction-watch", "publisher"] and retraction["date"] == "2024-06-24"


def test_crossref_status_levels():
    assert crossref_status([])[0] == "ok"
    assert crossref_status([{"type": "correction", "DOI": "x"}])[0] == "corrected"
    assert crossref_status([{"type": "correction", "DOI": "x"},
                            {"type": "expression_of_concern", "DOI": "y"}])[0] == "expression_of_concern"
    assert crossref_status([{"type": "new_version", "DOI": "z"}])[0] == "ok"   # unknown types ignored


def test_combine_records_disagreement_and_unverified():
    r = combine("doi:a", "a", ("ok", []), "retracted", "2026-12-13")
    assert r["status"] == "retracted" and r["agree_on_retraction"] is False and r["verified"]
    r = combine("doi:b", "b", None, None, "2026-12-13")
    assert r["status"] == "ok" and not r["verified"] and r["agree_on_retraction"] is None
    r = combine("doi:c", "c", crossref_status(LESNE), "retracted", "d")
    assert r["sources"] == ["crossref", "retraction-watch", "pubmed"] and r["agree_on_retraction"] is True
    assert combine("pmid:1", None, None, "notice", "d")["status"] == "ok"   # the notice itself is not retracted


def test_notice_url_prefers_retraction():
    r = combine("doi:c", "c", crossref_status(LESNE), None, "d")
    assert notice_url(r) == "https://doi.org/10.1038/s41586-024-07691-8"


def test_overlay_round_trip_and_apply(tmp_path):
    p = str(tmp_path / "integrity.jsonl")
    save_integrity([combine("doi:c", "c", crossref_status(LESNE), None, "d")], p)
    overlay = load_integrity(p)
    chunks = [{"doc_id": "doi:c"}, {"doc_id": "doi:other"}]
    apply_integrity(chunks, overlay)
    assert chunks[0]["integrity"] == "retracted" and chunks[0]["integrity_notice"].endswith("07691-8")
    assert "integrity" not in chunks[1]


class _Model:
    """Embeds by keyword so the retracted paper is the best match for 'amyloid'."""
    def encode(self, texts, **_):
        return np.array([[1.0 if "amyloid" in t else 0.05, 1.0 if "tau" in t else 0.05] for t in texts],
                        dtype=np.float32)


def _corpus():
    words = " ".join(f"w{i}" for i in range(60))
    chunks = [
        {"text": f"amyloid amyloid amyloid {words}", "paper": "bad.pdf", "doc_id": "doi:bad", "section": "Results",
         "title": "Retracted amyloid study", "integrity": "retracted", "integrity_notice": "https://doi.org/n"},
        {"text": f"amyloid tau {words}", "paper": "good.pdf", "doc_id": "doi:good", "section": "Results"},
        {"text": f"amyloid plaques tau {words} x", "paper": "eoc.pdf", "doc_id": "doi:eoc", "section": "Results",
         "integrity": "expression_of_concern"},
    ]
    m = _Model()
    emb = m.encode([c["text"] for c in chunks])
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(2)
    index.add(emb)
    return m, index, chunks


def test_retracted_paper_is_withheld_and_reported():
    m, index, chunks = _corpus()
    cfg = RetrievalConfig(min_score=0.0)
    hits, excluded = search_with_integrity("amyloid", m, index, chunks, k=5, config=cfg)
    assert "doi:bad" not in {h["doc_id"] for h in hits}
    assert excluded == [{"doc_id": "doi:bad", "paper": "Retracted amyloid study", "notice": "https://doi.org/n"}]
    assert [h["rank"] for h in hits] == list(range(1, len(hits) + 1))
    assert search("amyloid", m, index, chunks, k=5, config=cfg) == hits


def test_exclusion_can_be_turned_off():
    m, index, chunks = _corpus()
    hits, excluded = search_with_integrity("amyloid", m, index, chunks, k=5,
                                           config=RetrievalConfig(min_score=0.0, exclude_retracted=False))
    assert "doi:bad" in {h["doc_id"] for h in hits} and excluded == []


def test_expression_of_concern_is_labelled_for_the_llm():
    prompt, used = build_prompt("q", [
        {"text": "x " * 60, "paper": "eoc.pdf", "section": "Results", "integrity": "expression_of_concern"},
        {"text": "y " * 60, "paper": "ok.pdf", "section": "Results"},
    ])
    assert f"(eoc.pdf - Results){CONCERN_MARK}:" in prompt
    assert f"(ok.pdf - Results){CONCERN_MARK}" not in prompt
    assert "say so whenever you use it" in prompt


def test_eval_retractions_title_query_is_withheld(monkeypatch):
    import app.evaluate as ev
    m, index, chunks = _corpus()
    real = ev.search_with_integrity
    # toy embedder scores sit below the production floor, so run the check with no floor
    monkeypatch.setattr(ev, "search_with_integrity",
                        lambda q, *a, **kw: real(q, *a, config=RetrievalConfig(min_score=0.0), **kw))
    out = ev.eval_retractions(m, index, chunks, verbose=False, cases_manifest=None)
    assert (out["total"], out["passed"], out["failed"]) == (1, 1, [])
    assert (out["concern_total"], out["concern_passed"]) == (1, 1)     # eoc paper returned with its flag


def test_check_keeps_since_when_status_unchanged(monkeypatch):
    import app.retractions as rt
    crossref = {"a": [], "b": [{"type": "retraction", "DOI": "n"}]}
    monkeypatch.setattr(rt, "fetch_crossref", lambda dois, log=None: crossref)
    monkeypatch.setattr(rt, "fetch_pubmed", lambda pmids: {})
    previous = {"doi:a": {"status": "ok", "since": "2026-01-01"}, "doi:b": {"status": "ok", "since": "2026-01-01"}}
    recs = {r["doc_id"]: r for r in rt.check([{"doc_id": "doi:a", "doi": "a"}, {"doc_id": "doi:b", "doi": "b"}],
                                              log=lambda *a: None, previous=previous)}
    assert recs["doi:a"]["since"] == "2026-01-01"                                   # unchanged → no diff
    assert recs["doi:b"]["status"] == "retracted" and recs["doi:b"]["since"] != "2026-01-01"


def test_corpus_papers_without_data_dir_rechecks_previous(monkeypatch):
    import app.retractions as rt

    def no_data():
        raise FileNotFoundError
    monkeypatch.setattr(rt, "get_pdf_paths", no_data)
    papers = rt.corpus_papers(None, {"doi:10.1101/x": {"doi": "10.1101/x"}, "pmid:9": {"doi": None}})
    assert papers == [{"doc_id": "doi:10.1101/x", "doi": "10.1101/x", "pmid": None},
                      {"doc_id": "pmid:9", "doi": None, "pmid": "9"}]


def test_integrity_cases_are_added_in_memory_only(tmp_path, monkeypatch):
    import json

    import app.ingest
    import app.retractions as rt
    from app.evaluate import with_integrity_cases

    m, index, chunks = _corpus()
    manifest = tmp_path / "cases.jsonl"
    manifest.write_text(json.dumps({"doc_id": "doi:case"}) + "\n" + json.dumps({"doc_id": "doi:good"}) + "\n",
                        encoding="utf-8")
    words = " ".join(f"w{i}" for i in range(60))
    monkeypatch.setattr(app.ingest, "process_record", lambda r: [
        {"text": f"tau tau {words}", "paper": "case", "doc_id": r["doc_id"], "section": "Abstract"}])
    monkeypatch.setattr(rt, "load_integrity", lambda: {"doi:case": {"status": "retracted", "notices": []}})
    n_before = index.ntotal
    aug, aug_chunks, n = with_integrity_cases(m, index, chunks, str(manifest))
    assert n == 1                                    # doi:good is already in the index → skipped
    assert aug.ntotal == n_before + 1 and index.ntotal == n_before
    assert aug_chunks[-1]["integrity"] == "retracted" and len(chunks) == 3


RW_CSV = (
    "Record ID,Title,RetractionDate,RetractionDOI,OriginalPaperDOI,OriginalPaperPubMedID,RetractionNature\n"
    "1,Aβ*56 paper,7/14/2022 0:00,10.1038/nature04533,10.1038/nature04533,16541076,Expression of concern\n"
    "2,Aβ*56 paper,6/24/2024 0:00,10.1038/s41586-024-07691-8,10.1038/nature04533,16541076,Retraction\n"
    "3,DOI-only paper,1/5/2019 0:00,10.1/notice,10.1/RETRACTED,,Retraction\n"
    "4,Reinstated,1/1/2018 0:00,10.2/n,10.2/x,555,Retraction\n"
    "5,Reinstated,1/1/2020 0:00,10.2/r,10.2/x,555,Reinstatement\n"
    "6,Concern only,1/1/2021 0:00,10.3/n,10.3/y,777,Expression of concern\n"
)


def test_load_retraction_watch_keeps_live_retractions_only(tmp_path):
    from app.retractions import load_retraction_watch
    p = tmp_path / "rw.csv"
    p.write_text(RW_CSV, encoding="utf-8")
    by_pmid, by_doi = load_retraction_watch(str(p))
    assert set(by_pmid) == {"16541076"}                       # reinstated and concern-only excluded
    assert by_pmid["16541076"]["date"] == "2024-06-24"
    assert by_pmid["16541076"]["notice_doi"] == "10.1038/s41586-024-07691-8"
    assert set(by_doi) == {"10.1038/nature04533", "10.1/retracted"}


def test_cited_retractions_matches_pmid_then_doi_and_dates_citations(tmp_path):
    from app.retractions import cited_retractions, load_retraction_watch
    p = tmp_path / "rw.csv"
    p.write_text(RW_CSV, encoding="utf-8")
    by_pmid, by_doi = load_retraction_watch(str(p))
    cited = ["16541076", "999", "16541076", "1"]
    out = cited_retractions(cited, {"999": "10.1/retracted", "1": None}, by_pmid, by_doi, citing_year=2019)
    assert [c["pmid"] for c in out] == ["16541076", "999"]    # deduplicated; DOI match for 999
    assert out[0]["after_retraction"] is False                # cited 2019, retracted 2024
    assert out[1]["after_retraction"] is None                 # same year: can't tell
    later = cited_retractions(["16541076"], {}, by_pmid, by_doi, citing_year=2025)
    assert later[0]["after_retraction"] is True


def test_status_recheck_keeps_citation_fields(monkeypatch):
    import app.retractions as rt
    monkeypatch.setattr(rt, "fetch_crossref", lambda dois, log=None: {"a": []})
    monkeypatch.setattr(rt, "fetch_pubmed", lambda pmids: {})
    prev = {"doi:a": {"status": "ok", "since": "2026-01-01", "references_checked": True,
                      "cites_retracted": [{"pmid": "1"}]}}
    rec = rt.check([{"doc_id": "doi:a", "doi": "a"}], log=lambda *a: None, previous=prev)[0]
    assert rec["cites_retracted"] == [{"pmid": "1"}] and rec["references_checked"] is True


def test_concern_instruction_absent_when_no_source_is_marked():
    # Regression: an unconditional instruction made small models mention "expression of concern"
    # in about a third of answers with no marked source (tests/llm_comparison_prompt-v1.md).
    prompt, _ = build_prompt("q", [{"text": "y " * 60, "paper": "ok.pdf", "section": "Results"}])
    assert CONCERN_MARK.strip() not in prompt
