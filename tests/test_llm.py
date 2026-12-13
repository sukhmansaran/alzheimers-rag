"""Unit tests for context trimming in app.llm (no Ollama required)."""
import pytest

from app import llm
from app.llm import MAX_CHUNK_LEN, MAX_CHUNKS, MAX_CONTEXT_CHARS, LLMError, compute_confidence, trim_context


def _chunk(i: int, length: int = 3000, score: float = 0.5) -> dict:
    return {"text": f"chunk{i} " + "x" * length, "paper": f"p{i}.pdf", "section": "Results",
            "rerank_score": score}


def test_long_chunks_are_truncated_before_budgeting():
    # Regression: 3000-char chunks used to exhaust the 4000-char budget after one chunk.
    selected = trim_context([_chunk(i) for i in range(5)])
    assert len(selected) == 5
    assert all(len(c["text"]) <= MAX_CHUNK_LEN for c in selected)
    assert sum(len(c["text"]) for c in selected) <= MAX_CONTEXT_CHARS


def test_caps_chunk_count_and_orders_by_score():
    chunks = [_chunk(i, score=i / 10) for i in range(10)]
    selected = trim_context(chunks)
    assert len(selected) == MAX_CHUNKS
    assert selected[0]["paper"] == "p9.pdf"


def test_duplicates_are_dropped():
    c = _chunk(1)
    assert len(trim_context([c, dict(c)])) == 1


def test_input_chunks_are_not_mutated():
    c = _chunk(1)
    original = c["text"]
    trim_context([c])
    assert c["text"] == original


def test_confidence_uses_raw_similarity_not_weighted_score():
    # Weak cosine matches inflated by section weights must not look like strong retrieval.
    hits = [{"score": 0.3, "rerank_score": 0.3 * 1.3 * 2.0, "text": "x"}] * 5
    confidence = compute_confidence(hits, "unrelated words entirely", [{"text": "abc"}])
    assert confidence < 0.3


def test_non_json_ollama_response_raises_llm_error(monkeypatch):
    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: Resp())
    with pytest.raises(LLMError, match="non-JSON"):
        llm._ollama_generate("prompt")


def test_ask_returns_the_sources_it_cited(monkeypatch):
    monkeypatch.setattr(llm, "_ollama_generate", lambda prompt, temperature=0.2: "- Claim [1].")
    hits = [_chunk(i, score=s) for i, s in enumerate([0.2, 0.9, 0.5])]
    result = llm.ask("q", hits)
    assert [c["paper"] for c in result["sources"]] == ["p1.pdf", "p2.pdf", "p0.pdf"]


def test_missing_model_gives_actionable_error(monkeypatch):
    class Resp:
        status_code = 404

    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: Resp())
    with pytest.raises(LLMError, match="ollama pull"):
        llm._ollama_generate("prompt")


class _StreamResp:
    status_code = 200

    def __init__(self, lines):
        self.lines = lines
        self.closed = False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield from self.lines

    def close(self):
        self.closed = True


def test_stream_generate_yields_pieces_until_done(monkeypatch):
    resp = _StreamResp([
        b'{"response": "- APOE ", "done": false}',
        b"",
        b'{"response": "raises risk [1].", "done": false}',
        b'{"response": "", "done": true}',
        b'{"response": "ignored after done", "done": false}',
    ])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: resp)
    assert list(llm.stream_generate("prompt")) == ["- APOE ", "raises risk [1]."]
    assert resp.closed


def test_stream_generate_surfaces_ollama_error_line(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: _StreamResp([b'{"error": "model crashed"}']))
    with pytest.raises(LLMError, match="model crashed"):
        list(llm.stream_generate("prompt"))


def test_stream_generate_empty_response_raises(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", lambda *a, **kw: _StreamResp([b'{"response": "", "done": true}']))
    with pytest.raises(LLMError, match="empty"):
        list(llm.stream_generate("prompt"))


def test_ask_streaming_passes_tokens_and_matches_non_streaming(monkeypatch):
    hits = [_chunk(i, score=s) for i, s in enumerate([0.2, 0.9, 0.5])]
    monkeypatch.setattr(llm, "stream_generate", lambda prompt, temperature=0.2: iter(["- Claim ", "[1]."]))
    seen = []
    streamed = llm.ask("q", hits, on_token=seen.append)

    monkeypatch.setattr(llm, "_ollama_generate", lambda prompt, temperature=0.2: "- Claim [1].")
    plain = llm.ask("q", hits)

    assert seen == ["- Claim ", "[1]."]
    assert streamed == plain


def test_hallucination_guard_ignores_instructed_safety_line():
    sources = [{"text": "plasma emtbr-tau reflects tangle pathology"}]
    answer = ("- Plasma eMTBR-tau reflects tangle pathology [1].\n\n"
              "Consult a healthcare professional for personal medical decisions.")
    assert llm.check_hallucination(answer, sources) == []


def test_hallucination_guard_still_flags_unsupported_claims():
    sources = [{"text": "plasma emtbr-tau reflects tangle pathology"}]
    answer = "Lithium supplements completely reverse cognitive decline within weeks."
    assert llm.check_hallucination(answer, sources)[0].startswith("low_support")


def test_generate_passes_model_and_think_and_reports_counters(monkeypatch):
    sent = {}

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "- A [1].", "thinking": "hmm", "prompt_eval_count": 900, "eval_count": 50,
                    "prompt_eval_duration": 3e9, "eval_duration": 10e9, "done_reason": "length"}

    def post(url, json, **kw):
        sent.update(json)
        return Resp()

    monkeypatch.setattr(llm.requests, "post", post)
    g = llm.generate("p", model="other:3b", num_predict=2048, think=True)
    assert sent["model"] == "other:3b" and sent["think"] is True and sent["options"]["num_predict"] == 2048
    assert g["output_tokens"] == 50 and g["tokens_per_s"] == 5.0 and g["seconds"] == 13.0
    assert g["done_reason"] == "length" and g["thinking"] == "hmm"


def test_default_request_omits_think(monkeypatch):
    sent = {}

    class Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "x"}

    monkeypatch.setattr(llm.requests, "post", lambda url, json, **kw: sent.update(json) or Resp())
    llm._ollama_generate("p")
    assert "think" not in sent and sent["model"] == llm.MODEL_NAME
