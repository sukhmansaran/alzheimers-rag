"""
JATS XML (PMC / Europe PMC full text) → labelled sections.

PDF ingestion has to guess headings from layout; JATS marks them, so sections come straight from
<sec><title>. Kept: abstract and body paragraphs. Dropped: citations (<xref>), tables, figures,
formulas, footnotes and back matter (references, acknowledgements, ...), which the PDF path
filters heuristically.

Nested sections inherit their top-level section's label ("Results" for "Results > Cohort"),
so section weights at retrieval time apply the same way as for PDFs.
"""
import re
import xml.etree.ElementTree as ET

from app.utils import normalize_section

# Elements whose own text is dropped (their tail text, the prose after them, is kept)
_SKIP = {
    "xref", "table-wrap", "table", "fig", "disp-formula", "inline-formula", "math", "fn", "fn-group",
    "supplementary-material", "graphic", "inline-graphic", "media", "label", "ref-list", "object-id",
}
_SKIP_SECTION_TYPES = {"supplementary-material", "COI-statement", "data-availability", "ethics-statement"}
_EMPTY_BRACKETS = re.compile(r"\(\s*[,;–\-\s]*\)|\[\s*[,;–\-\s]*\]")
_WS = re.compile(r"\s+")


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text(el) -> str:
    """Text of an element, skipping citation/figure/table children but keeping the prose around them."""
    parts = [el.text or ""]
    for child in el:
        if _local(child.tag) not in _SKIP:
            parts.append(_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(s: str) -> str:
    s = _EMPTY_BRACKETS.sub("", s)          # "(, )" left behind by dropped citations
    return _WS.sub(" ", s).strip()


def _paragraphs(el) -> list[str]:
    """All <p> text under el, excluding paragraphs inside skipped containers (figure captions etc.)."""
    out = []

    def walk(node):
        for child in node:
            name = _local(child.tag)
            if name in _SKIP or name == "title":
                continue
            if name == "p":
                t = _clean(_text(child))
                if t:
                    out.append(t)
            else:
                walk(child)
    walk(el)
    return out


def parse_jats(xml: str) -> dict:
    """Return {"title", "sections": [{"section", "text"}]} for a JATS article.

    Raises ValueError for XML that is not a JATS article.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise ValueError(f"not well-formed XML: {e}") from e
    if _local(root.tag) != "article":
        raise ValueError(f"expected <article>, got <{_local(root.tag)}>")

    title_el = root.find(".//front/article-meta/title-group/article-title")
    title = _clean(_text(title_el)) if title_el is not None else ""

    sections = []
    for abstract in root.findall(".//front/article-meta/abstract"):
        if abstract.get("abstract-type") in {"graphical", "teaser", "toc"}:
            continue
        text = " ".join(_paragraphs(abstract))
        if text:
            sections.append({"section": "Abstract", "text": text})

    body = root.find("body")
    if body is not None:
        loose = []  # paragraphs directly under <body>, outside any <sec>
        for child in body:
            name = _local(child.tag)
            if name == "sec":
                if child.get("sec-type") in _SKIP_SECTION_TYPES:
                    continue
                t = child.find("title")
                label = normalize_section(_clean(_text(t))) if t is not None and _text(t).strip() else "Body"
                text = " ".join(_paragraphs(child))
                if text:
                    sections.append({"section": label, "text": text})
            elif name == "p":
                t = _clean(_text(child))
                if t:
                    loose.append(t)
        if loose:
            sections.append({"section": "Body", "text": " ".join(loose)})

    return {"title": title, "sections": sections}
