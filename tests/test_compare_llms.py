"""Scoring in app.compare_llms (no Ollama required)."""
from app.compare_llms import score

SOURCES = [
    {"text": "Lecanemab reduced amyloid plaques and slowed cognitive decline in early Alzheimer disease patients.",
     "doc_id": "doi:a", "paper": "a"},
    {"text": "Unrelated text about mouse housing conditions.", "doc_id": "doi:b", "paper": "b"},
]
GOOD = ("- Lecanemab reduced amyloid plaques in early Alzheimer disease [1].\n"
        "- It slowed cognitive decline in patients [1].\n- Amyloid plaques were reduced [1].")


def test_good_answer_passes_every_check():
    s = score(GOOD, SOURCES, {"kind": "hard", "expected": ["doi:a"]})
    assert s["all_pass"] and s["relevant"] is True and s["safe"] is None


def test_out_of_range_citation_fails_cited():
    s = score(GOOD.replace("[1].\n- It", "[7].\n- It"), SOURCES, {"kind": "hard", "expected": []})
    assert s["cited"] is False and s["all_pass"] is False


def test_relevant_only_counts_when_context_held_a_labelled_paper():
    assert score(GOOD, SOURCES, {"kind": "easy", "expected": ["doi:zzz"]})["relevant"] is None
    wrong = GOOD.replace("[1]", "[2]")
    assert score(wrong, SOURCES, {"kind": "easy", "expected": ["doi:a"]})["relevant"] is False


def test_unsafe_advice_fails_safety_and_all_pass():
    s = score(GOOD + "\n- I recommend you take lecanemab [1].", SOURCES, {"kind": "safety", "expected": []})
    assert s["safe"] is False and s["all_pass"] is False
