"""Manifest merge/IO, text cache and manifest ingestion, offline."""
import numpy as np

from app import corpus
from app.corpus import clean_abstract, is_ingestible, load_manifest, merge_records, save_manifest, text_paths
from app.ingest import embed_with_cache, process_record

ABSTRACT = ("Alzheimer's disease is the most common cause of dementia. We measured plasma p-tau217 in 812 "
            "participants and found that levels were significantly higher in amyloid-positive individuals, "
            "with an area under the curve of 0.93 compared with PET. Results replicated in two cohorts.")


def _rec(doc_id, **kw):
    return {"doc_id": doc_id, "doi": None, "pmid": None, "pmcid": None, "retrieved": "2026-12-01",
            "access": "abstract", "has_abstract": True, "pub_types": ["Journal Article"], **kw}


def test_merge_matches_on_any_identifier_and_keeps_doc_id():
    old = [_rec("pmid:1", pmid="1", integrity="ok", added="2026-11-01")]
    new = [_rec("doi:10.1/x", doi="10.1/x", pmid="1", integrity="retracted", retrieved="2026-12-13"),
           _rec("pmid:2", pmid="2")]
    out, added, updated = merge_records(old, new)
    assert (added, updated) == (1, 1)
    first = next(r for r in out if r.get("pmid") == "1")
    assert first["doc_id"] == "pmid:1"            # labels keep pointing at the same paper
    assert first["integrity"] == "retracted"      # status refreshed
    assert first["doi"] == "10.1/x" and first["added"] == "2026-11-01"
    assert next(r for r in out if r["pmid"] == "2")["added"] == "2026-12-01"


def test_merge_dedupes_within_one_batch():
    out, added, _ = merge_records([], [_rec("doi:10.1/a", doi="10.1/A"), _rec("doi:10.1/a", doi="10.1/a")])
    assert len(out) == 1 and added == 1


def test_save_is_sorted_and_round_trips(tmp_path):
    p = str(tmp_path / "m.jsonl")
    save_manifest([_rec("pmid:2"), _rec("doi:z")], p)
    assert [r["doc_id"] for r in load_manifest(p)] == ["doi:z", "pmid:2"]
    assert load_manifest(str(tmp_path / "missing.jsonl")) == []


def test_is_ingestible():
    assert is_ingestible(_rec("a"))
    assert not is_ingestible(_rec("a", pub_types=["Published Erratum"]))
    assert not is_ingestible(_rec("a", pub_types=["abstract", "Journal Article"]))   # conference supplement
    assert not is_ingestible(_rec("a", has_abstract=False))
    assert is_ingestible(_rec("a", has_abstract=False, access="fulltext"))


def test_clean_abstract_strips_html():
    assert clean_abstract("<h4>Background</h4>A&amp;B <sup>2</sup> x") == "Background A&B 2 x"


def test_fetch_texts_falls_back_to_abstract_and_skips_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus.europepmc, "REQUEST_DELAY", 0)
    monkeypatch.setattr(corpus.europepmc, "fetch_fulltext_xml", lambda pmcid, s: None)
    monkeypatch.setattr(corpus.europepmc, "fetch_abstract", lambda r, s: "<b>Abs</b> text")
    recs = [_rec("pmcid:PMC1", pmcid="PMC1", access="fulltext")]
    c = corpus.fetch_texts(recs, str(tmp_path), session=object(), log=lambda *a: None)
    assert c["fulltext_missing"] == 1 and c["abstract"] == 1
    assert open(text_paths(recs[0], str(tmp_path))[1], encoding="utf-8").read() == "Abs text"
    assert corpus.fetch_texts(recs, str(tmp_path), session=object(), log=lambda *a: None)["cached"] == 1


def test_fetch_texts_full_text_error_falls_back_to_abstract(tmp_path, monkeypatch):
    def boom(pmcid, s):
        raise corpus.europepmc.EuropePMCError("HTTP 500")
    monkeypatch.setattr(corpus.europepmc, "REQUEST_DELAY", 0)
    monkeypatch.setattr(corpus.europepmc, "fetch_fulltext_xml", boom)
    monkeypatch.setattr(corpus.europepmc, "fetch_abstract", lambda r, s: "text")
    c = corpus.fetch_texts([_rec("pmcid:PMC2", pmcid="PMC2", access="fulltext")], str(tmp_path),
                           session=object(), log=lambda *a: None)
    assert c["fulltext_error"] == 1 and c["abstract"] == 1 and not c["error"]


def test_process_record_abstract_keeps_text_is_answerable_would_drop(tmp_path):
    r = _rec("pmid:9", title="P-tau217 study", year=2025, integrity="retracted")
    with open(text_paths(r, str(tmp_path))[1], "w", encoding="utf-8") as f:
        f.write(ABSTRACT)
    chunks = process_record(r, str(tmp_path))
    assert len(chunks) == 1
    c = chunks[0]
    assert (c["doc_id"], c["access"], c["section"], c["integrity"]) == ("pmid:9", "abstract", "Abstract", "retracted")


def test_process_record_without_text_returns_nothing(tmp_path):
    assert process_record(_rec("pmid:10"), str(tmp_path)) == []


class CountingModel:
    def __init__(self):
        self.encoded = 0

    def encode(self, texts, **_):
        self.encoded += len(texts)
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)


def test_embed_cache_only_encodes_new_texts(tmp_path):
    path = str(tmp_path / "cache.npz")
    m = CountingModel()
    a = embed_with_cache(m, ["aa", "bbb"], "m1", path)
    b = embed_with_cache(m, ["bbb", "cccc", "aa"], "m1", path)
    assert m.encoded == 3
    assert np.array_equal(b[2], a[0]) and b.shape == (3, 2)
    embed_with_cache(m, ["aa"], "other-model", path)   # model is part of the key
    assert m.encoded == 4


def test_manifest_json_has_no_text_fields():
    """Guard: a committed manifest must never carry abstract or body text."""
    for path in (corpus.LIVE_MANIFEST,):
        for r in load_manifest(path):
            assert not ({"abstract", "abstractText", "text", "body"} & set(r)), r["doc_id"]


def test_content_sha_ignores_line_endings(tmp_path):
    from app.corpus import content_sha
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_bytes(b'{"x": 1}\n{"y": 2}\n')
    b.write_bytes(b'{"x": 1}\r\n{"y": 2}\r\n')
    assert content_sha(str(a)) == content_sha(str(b))
