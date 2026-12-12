import os
import re

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# ── Regex and cleaning ────────────────────────────────────────

_CITATION_NOISE = re.compile(r"\[\d+(?:[,\-–]\s*\d+)*\]")
_EXTRA_WHITESPACE = re.compile(r"\s+")

_HEADING_PATTERN = re.compile(
    r"\n\s*(\d{0,2}\.?\s*(?:Introduction|Background|Methods?|Methodology|"
    r"Materials?\s*(?:and|&)\s*Methods?|Results?|Discussion|"
    r"Conclusion|Conclusions|Abstract|Limitations|"
    r"Future\s*Directions?|Literature\s*Review|Review|"
    r"References|Acknowledgments?))\s*\n",
    re.IGNORECASE,
)

_FALLBACK_HEADING = re.compile(r"\n\s*([A-Z][A-Za-z ]{3,40})\s*\n")


def normalize_section(name: str) -> str:
    """Normalize section names to consistent labels."""
    name = name.lower().strip()
    name = re.sub(r"^\d+\.?\s*", "", name)

    if "method" in name or "material" in name:
        return "Methods"
    if "result" in name:
        return "Results"
    if "discussion" in name:
        return "Discussion"
    if "intro" in name or "background" in name:
        return "Introduction"
    if "conclusion" in name:
        return "Conclusion"
    if "abstract" in name:
        return "Abstract"
    if "reference" in name:
        return "References"
    if "acknowledg" in name:
        return "Acknowledgments"
    if "limitation" in name:
        return "Limitations"
    if "review" in name:
        return "Review"
    return name.title()


# Curly quotes and dashes → ASCII, so "Alzheimer’s" matches a typed "Alzheimer's"
_PUNCT_NORMALIZE = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "−": "-",
})


def clean_text(text: str) -> str:
    """Normalize whitespace, strip citations, fix broken PDF text."""
    text = text.translate(_PUNCT_NORMALIZE)
    text = _CITATION_NOISE.sub("", text)
    text = text.replace("-\n", "")
    text = text.replace("\n", " ")
    # Re-split words merged by PDF extraction ("diseaseThe") without breaking
    # scientific mixed-case terms like ApoE, mRNA, McKhann, PiB.
    text = re.sub(r"([a-z]{3,})([A-Z][a-z])", r"\1 \2", text)
    text = _EXTRA_WHITESPACE.sub(" ", text)
    return text.strip()


# ── Page layout noise (preprint banners, line numbers) ────────

_PREPRINT_BANNER = re.compile(
    # medRxiv writes "International license ." (space before the period)
    r"(?:bio|med)Rxiv preprint doi:.{0,600}?(?:without permission\s*\.|International license\s*\.)",
    re.DOTALL,
)
_LEADING_LINE_NUMBER = re.compile(r"^\s*\d{1,4}\s+(?=\S)")
_TRAILING_LINE_NUMBER = re.compile(r"\s+\d{1,4}\s*$")
_NUMBER_ONLY_LINE = re.compile(r"^\s*\d{1,4}\s*$")
LINE_NUMBERED_RATIO = 0.5  # fraction of lines that must carry a number to treat the PDF as line-numbered


def strip_layout_noise(text: str) -> str:
    """Remove per-page preprint banners, margin line numbers, and page-number lines.

    Must run on raw extracted text (before section detection), since headings like
    "Results 270" are otherwise missed and banners make chunks look like references.
    Line numbers are only stripped when most lines carry them, so ordinary PDFs whose
    lines happen to end in a number are left alone.
    """
    text = _PREPRINT_BANNER.sub("", text)
    lines = [ln for ln in text.split("\n") if not _NUMBER_ONLY_LINE.match(ln)]
    content = [ln for ln in lines if ln.strip()] or [""]

    for pattern in (_TRAILING_LINE_NUMBER, _LEADING_LINE_NUMBER):
        if sum(bool(pattern.search(ln)) for ln in content) / len(content) > LINE_NUMBERED_RATIO:
            lines = [pattern.sub("", ln) for ln in lines]

    return "\n".join(lines)


# ── Section detection ─────────────────────────────────────────

def detect_sections(text: str) -> list[dict]:
    """Split text into sections based on academic headings with fallback."""
    matches = list(_HEADING_PATTERN.finditer(text))

    if not matches:
        matches = list(_FALLBACK_HEADING.finditer(text))

    if not matches:
        return [{"section": "Full Text", "text": text.strip()}]

    sections = []

    pre = text[: matches[0].start()].strip()
    if pre and len(pre.split()) > 50:
        sections.append({"section": "Preamble", "text": pre})

    for i, m in enumerate(matches):
        heading = normalize_section(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        if body and len(body.split()) > 50:
            sections.append({"section": heading, "text": body})

    return sections


# ── Chunking with section weighting ───────────────────────────

SECTION_WEIGHTS = {
    "Abstract": 1.5,
    "Introduction": 1.2,
    "Methods": 1.0,
    "Results": 2.0,
    "Discussion": 1.5,
    "Conclusion": 1.3,
    "Review": 1.2,
    "Preamble": 0.8,
}


def chunk_text_weighted(
    text: str, section: str, base_size: int = 400, overlap: int = 80,
) -> list[dict]:
    """Chunk text by word count with overlap and section weight."""
    weight = SECTION_WEIGHTS.get(section, 1.0)
    words = text.split()

    if len(words) <= base_size:
        return [{"section": section, "weight": weight, "text": text.strip()}]

    # Bigger chunks for dense sections
    chunk_size = base_size
    if section in ("Results", "Discussion"):
        chunk_size = int(base_size * 1.5)

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if end < len(words):
            for j in range(end, min(end + 30, len(words))):
                if words[j].endswith((".", "?", "!")):
                    chunk = " ".join(words[start : j + 1])
                    end = j + 1
                    break

        chunks.append({
            "section": section,
            "weight": weight,
            "text": chunk.strip(),
        })

        start = end - overlap if end < len(words) else end

    return chunks


# ── Content quality filters ───────────────────────────────────

REFERENCE_PATTERNS = [
    r"\bdoi\b", r"\bet al\b", r"\bpubmed\b", r"\bjournal\b",
    r"\bvolume\b", r"\bissue\b", r"\bpages?\b", r"\bhttps?://", r"\bwww\.",
]


def is_reference_noise(text: str) -> bool:
    """Detect reference/bibliography garbage."""
    text_lower = text.lower()
    if sum(1 for p in REFERENCE_PATTERNS if re.search(p, text_lower)) >= 2:
        return True
    digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
    return digit_ratio > 0.25


def is_bad_chunk(text: str) -> bool:
    """Kill weak / useless chunks."""
    words = text.split()
    if len(words) < 30:  # lowered — keep small but valuable chunks
        return True
    if len(words) > 800:
        return True
    if text.count(";") > 10:
        return True
    return False


def is_answerable(text: str) -> bool:
    """Keep only chunks with concrete, answerable content."""
    text_lower = text.lower()

    WEAK_PATTERNS = [
        "is a progressive disease", "is a major cause",
        "characterized by memory loss", "growing rapidly",
        "is the most common",
    ]
    if any(w in text_lower for w in WEAK_PATTERNS):
        return False

    STRONG_SIGNALS = [
        "biomarker", "risk factor", "associated with",
        "increased risk", "decreased risk",
        "diagnosis", "diagnostic", "measured",
        "predict", "indicator", "linked to",
        "caused by", "results in", "defined as",
        "treatment", "therapy", "clinical trial",
        "amyloid", "tau", "cognitive", "neurodegeneration",
        "imaging", "csf", "plasma", "apoe",
        "demonstrated", "showed", "found that", "reported",
        "significant", "compared", "levels of",
    ]
    return any(s in text_lower for s in STRONG_SIGNALS)


# ── Helpers ───────────────────────────────────────────────────

def get_pdf_paths(data_dir: str = DATA_DIR) -> list[str]:
    """Return sorted list of PDF file paths."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir} — create it and add PDFs")
    return sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.lower().endswith(".pdf")
    )


# bioRxiv/medRxiv download names: 2026.03.09.710594v1.full.pdf → DOI 10.1101/2026.03.09.710594
_PREPRINT_NAME = re.compile(r"^(\d{4}\.\d{2}\.\d{2}\.\d{6,8})(?:v\d+)?(?:\.full)?\.pdf$", re.IGNORECASE)


def doc_id_from_filename(filename: str) -> str:
    """Stable paper ID from a file name, independent of version suffix and file layout.

    Preprints get their DOI ("doi:10.1101/..."); anything else falls back to "file:<stem>".
    Labels in eval_queries.json and retrieval results are keyed on this ID.
    """
    name = os.path.basename(filename)
    m = _PREPRINT_NAME.match(name)
    if m:
        return f"doi:10.1101/{m.group(1)}"
    return f"file:{os.path.splitext(name)[0]}"


def doc_id_of(chunk: dict) -> str:
    """A chunk's paper ID; chunks from indexes built before doc_id existed derive it from the file name."""
    return chunk.get("doc_id") or doc_id_from_filename(chunk["paper"])
