"""Europe PMC normalisation and JATS parsing, offline (no network)."""
import pytest

from app.sources import europepmc
from app.sources.europepmc import doc_id_for, integrity_status, is_open_licence, to_record
from app.sources.jats import parse_jats


def _core(**kw):
    base = {
        "id": "38914864", "source": "MED", "pmid": "38914864", "doi": "10.1038/ABC.123",
        "title": " A title ", "pubYear": "2024", "isOpenAccess": "N",
        "pubTypeList": {"pubType": ["Journal Article"]},
        "journalInfo": {"journal": {"title": "Nature"}}, "abstractText": "Some abstract.",
        "citedByCount": 5,
    }
    return {**base, **kw}


def test_doc_id_prefers_doi_then_pmid_then_pmcid():
    assert doc_id_for("10.1/x", "1", "PMC2") == "doi:10.1/x"
    assert doc_id_for(None, "1", "PMC2") == "pmid:1"
    assert doc_id_for(None, None, "PMC2") == "pmcid:PMC2"
    with pytest.raises(ValueError):
        doc_id_for(None, None, None)


@pytest.mark.parametrize("lic, ok", [("cc by", True), ("CC0", True), ("cc by-nc-nd", True),
                                     (None, False), ("", False), ("other", False)])
def test_open_licence(lic, ok):
    assert is_open_licence(lic) is ok


def test_to_record_abstract_only_without_text():
    r = to_record(_core(meshHeadingList={"meshHeading": [{"descriptorName": "Alzheimer Disease"}]}), "2026-12-13")
    assert r["doc_id"] == "doi:10.1038/abc.123"   # DOIs are case-insensitive → lowercased
    assert r["access"] == "abstract" and r["has_abstract"] is True
    assert r["title"] == "A title" and r["year"] == 2024 and r["journal"] == "Nature"
    assert r["mesh"] == ["Alzheimer Disease"] and r["integrity"] == "ok"
    assert "abstractText" not in r and "Some abstract." not in str(r)   # no text in the manifest


def test_to_record_fulltext_needs_pmcid_open_access_and_cc_licence():
    assert to_record(_core(pmcid="PMC1", isOpenAccess="Y", license="cc by"), "d")["access"] == "fulltext"
    assert to_record(_core(pmcid="PMC1", isOpenAccess="Y", license=None), "d")["access"] == "abstract"
    assert to_record(_core(pmcid=None, isOpenAccess="Y", license="cc by"), "d")["access"] == "abstract"


def test_integrity_status_from_pubmed_markers():
    assert integrity_status(["Retracted Publication", "Journal Article"], []) == "retracted"
    assert integrity_status(["Journal Article"], [{"type": "Retraction in"}]) == "retracted"
    assert integrity_status(["Retraction of Publication"], []) == "notice"
    assert integrity_status(["Journal Article"], [{"type": "Expression of concern in"}]) == "expression_of_concern"
    assert integrity_status(["Journal Article"], [{"type": "Comment in"}]) == "ok"


def test_search_pages_with_cursor_and_stops_at_max(monkeypatch):
    pages = {
        "*": {"resultList": {"result": [{"id": "1"}, {"id": "2"}]}, "nextCursorMark": "c2"},
        "c2": {"resultList": {"result": [{"id": "3"}, {"id": "4"}]}, "nextCursorMark": "c3"},
    }

    class Resp:
        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    monkeypatch.setattr(europepmc, "_get", lambda s, url, params=None: Resp(pages[params["cursorMark"]]))
    monkeypatch.setattr(europepmc, "REQUEST_DELAY", 0)
    assert [r["id"] for r in europepmc.search("q", 3, session=object())] == ["1", "2", "3"]


JATS = """<?xml version="1.0"?>
<!DOCTYPE article PUBLIC "-//NLM//DTD JATS (Z39.96) Journal Archiving and Interchange DTD v1.3//EN" "x.dtd">
<article xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:mml="http://www.w3.org/1998/Math/MathML">
<front><article-meta>
  <title-group><article-title>Plasma <italic>p-tau217</italic> study</article-title></title-group>
  <abstract><p>Plasma p-tau217 predicted amyloid status <xref ref-type="bibr" rid="b1">[1]</xref>.</p></abstract>
  <abstract abstract-type="graphical"><p>Graphical abstract text.</p></abstract>
</article-meta></front>
<body>
  <p>Loose paragraph before any section.</p>
  <sec sec-type="intro"><title>1. Introduction</title>
    <p>Tau tangles spread (<xref rid="b2">2</xref>, <xref rid="b3">3</xref>).</p></sec>
  <sec><title>Results</title>
    <p>Accuracy was high.</p>
    <sec><title>Cohort A</title>
      <p>AUC was 0.93 <inline-formula><mml:math><mml:mi>x</mml:mi></mml:math></inline-formula> overall.</p></sec>
    <fig id="f1"><caption><p>Figure caption text.</p></caption></fig>
    <table-wrap><table><tr><td>cell text</td></tr></table></table-wrap>
  </sec>
  <sec sec-type="data-availability"><title>Data availability</title><p>On request.</p></sec>
</body>
<back><ref-list><ref><mixed-citation>Smith J. 2020.</mixed-citation></ref></ref-list></back>
</article>"""


def test_parse_jats_sections_and_noise_removal():
    d = parse_jats(JATS)
    assert d["title"] == "Plasma p-tau217 study"
    secs = {s["section"]: s["text"] for s in d["sections"]}
    assert list(secs) == ["Abstract", "Introduction", "Results", "Body"]
    assert secs["Abstract"] == "Plasma p-tau217 predicted amyloid status ."
    assert secs["Introduction"] == "Tau tangles spread ."
    # Nested section folds into its top-level label; figure, table, formula and references dropped
    assert secs["Results"] == "Accuracy was high. AUC was 0.93 overall."
    assert "caption" not in str(secs) and "cell text" not in str(secs) and "Smith" not in str(secs)
    assert "On request" not in str(secs) and "Graphical" not in str(secs)


def test_parse_jats_rejects_non_article():
    with pytest.raises(ValueError):
        parse_jats("<html><body/></html>")
    with pytest.raises(ValueError):
        parse_jats("<article><unclosed></article>")
