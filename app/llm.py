"""
LLM integration with Ollama (local, CPU-friendly).
Uses phi4-mini by default (override with OLLAMA_MODEL / OLLAMA_URL in .env) — runs on 8GB RAM.

Includes post-generation hallucination guard and confidence scoring.
"""
import json
import os
import re
from collections.abc import Callable, Iterator

import requests
from dotenv import load_dotenv

load_dotenv()
MODEL_NAME = os.environ.get("OLLAMA_MODEL", "phi4-mini")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
MAX_CONTEXT_CHARS = 4000
MAX_CHUNK_LEN = 500
MAX_CHUNKS = 5

DISCLAIMER = (
    "For research and educational use only. This summarizes research papers and is not "
    "medical advice; consult a healthcare professional about diagnosis or treatment."
)


class LLMError(RuntimeError):
    """Raised when the Ollama backend is unreachable or returns an error."""


def _ollama_request(prompt: str, temperature: float, stream: bool, model: str | None = None,
                    num_predict: int = 600, think: bool | None = None, timeout: float = 120,
                    fmt: dict | str | None = None) -> requests.Response:
    """POST to Ollama; translate connection/HTTP failures into LLMError."""
    model = model or MODEL_NAME
    body = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    if think is not None:
        body["think"] = think
    if fmt is not None:
        body["format"] = fmt   # "json" or a JSON schema: Ollama constrains the output to it
    try:
        resp = requests.post(OLLAMA_URL, json=body, timeout=timeout, stream=stream)
        if resp.status_code == 404:
            raise LLMError(
                f"Model '{model}' is not installed in Ollama — run `ollama pull {model}` "
                "or set OLLAMA_MODEL in .env to a model you have (see `ollama list`)"
            )
        resp.raise_for_status()
    except requests.ConnectionError as e:
        raise LLMError("Ollama is not reachable — open the Ollama app or run `ollama serve`") from e
    except requests.RequestException as e:
        raise LLMError(f"LLM request failed — {e}") from e
    return resp


def generate(prompt: str, temperature: float = 0.2, model: str | None = None, num_predict: int = 600,
             think: bool | None = None, timeout: float = 120, fmt: dict | str | None = None) -> dict:
    """Non-streaming generation with Ollama's own counters.

    Returns text, thinking (reasoning models), prompt_tokens, output_tokens, seconds (generation only,
    model load excluded), tokens_per_s and done_reason ("length" means the token budget ran out).
    """
    resp = _ollama_request(prompt, temperature, stream=False, model=model, num_predict=num_predict,
                           think=think, timeout=timeout, fmt=fmt)
    try:
        data = resp.json()
    except ValueError as e:
        raise LLMError("LLM returned a non-JSON response") from e
    if data.get("error"):
        raise LLMError(f"LLM error — {data['error']}")
    eval_ns = data.get("eval_duration") or 0
    out_tokens = data.get("eval_count") or 0
    return {
        "text": data.get("response", ""),
        "thinking": data.get("thinking") or "",
        "prompt_tokens": data.get("prompt_eval_count"),
        "output_tokens": out_tokens,
        "seconds": ((data.get("prompt_eval_duration") or 0) + eval_ns) / 1e9,
        "tokens_per_s": out_tokens / (eval_ns / 1e9) if eval_ns else None,
        "done_reason": data.get("done_reason"),
    }


def _ollama_generate(prompt: str, temperature: float = 0.2) -> str:
    """Send prompt to Ollama and return the full response text."""
    text = generate(prompt, temperature)["text"]
    if not text.strip():
        raise LLMError("LLM returned an empty response")
    return text


def stream_generate(prompt: str, temperature: float = 0.2) -> Iterator[str]:
    """Yield response text pieces from Ollama as they are generated."""
    resp = _ollama_request(prompt, temperature, stream=True)
    produced = False
    try:
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except ValueError as e:
                raise LLMError("LLM returned a non-JSON response") from e
            if data.get("error"):
                raise LLMError(f"LLM error — {data['error']}")
            piece = data.get("response", "")
            if piece:
                produced = True
                yield piece
            if data.get("done"):
                break
    except requests.RequestException as e:
        raise LLMError(f"LLM stream interrupted — {e}") from e
    finally:
        resp.close()
    if not produced:
        raise LLMError("LLM returned an empty response")


def trim_context(chunks: list[dict]) -> list[dict]:
    """Select highest-value chunks that fit within the context budget.

    Each chunk's text is truncated to MAX_CHUNK_LEN *before* budgeting, so the
    budget reflects what is actually sent to the model.
    """
    ranked = sorted(
        chunks,
        key=lambda x: x.get("rerank_score", x.get("score", 0)),
        reverse=True,
    )

    seen_texts: set[str] = set()
    total = 0
    selected = []

    for c in ranked:
        if len(selected) >= MAX_CHUNKS:
            break
        fingerprint = c["text"][:200]
        if fingerprint in seen_texts:
            continue
        text = c["text"][:MAX_CHUNK_LEN]
        if total + len(text) > MAX_CONTEXT_CHARS:
            continue
        seen_texts.add(fingerprint)
        selected.append({**c, "text": text})
        total += len(text)

    return selected


# Papers under an expression of concern stay in context, labelled (retracted papers never get here; see retrieve.py)
CONCERN_MARK = " [EXPRESSION OF CONCERN]"


def build_prompt(query: str, hits: list[dict]) -> tuple[str, list[dict]]:
    """Return (prompt, sources) where sources[n-1] is the excerpt numbered [n] in the prompt."""
    trimmed = trim_context(hits)

    def mark(c: dict) -> str:
        return CONCERN_MARK if c.get("integrity") == "expression_of_concern" else ""

    context = "\n\n".join([
        f"[{i+1}] ({c['paper']} - {c['section']}){mark(c)}: {c['text']}"
        for i, c in enumerate(trimmed)
    ])

    # Only mention the marker when a source carries it: small models otherwise talk about it anyway
    concern_rule = (f"\n- If a source is marked {CONCERN_MARK.strip()}, say so whenever you use it"
                    if any(mark(c) for c in trimmed) else "")

    prompt = f"""You are a research assistant summarizing scientific papers about Alzheimer's disease.

Below are excerpts from research papers. Use them to answer the question.

{context}

Question: {query}

Instructions:
- Summarize what the sources say about this topic
- Write 3-5 bullet points, each starting with "- "
- After each claim, add the source number in brackets, e.g. [1], [2]
- Only use information from the sources above
- If asked about personal medical decisions, say "consult a healthcare professional"{concern_rule}

Example format:
- Amyloid-beta plaques are a key hallmark of Alzheimer's disease [1].
- Tau protein tangles contribute to neuronal damage [2][3].
- Early detection using CSF biomarkers shows promise [1].

Answer:"""
    return prompt, trimmed


def finalize_answer(answer: str, hits: list[dict], sources: list[dict]) -> dict:
    """Run post-generation checks; returns dict with answer, confidence, warnings, sources."""
    warnings = check_hallucination(answer, sources)
    confidence = compute_confidence(hits, answer, sources)

    # Flag low-confidence answers
    if confidence < 0.3:
        warnings.append("low_confidence")

    return {
        "answer": answer,
        "confidence": confidence,
        "warnings": warnings,
        "sources": sources,
    }


def ask(query: str, hits: list[dict], on_token: Callable[[str], None] | None = None) -> dict:
    """Build numbered-context prompt, generate answer, then run hallucination guard.

    With on_token, the answer is streamed and each piece is passed to it as it arrives.
    Returns dict with keys: answer, confidence, warnings, sources
    (sources[n-1] is the chunk cited as [n] in the answer).
    Raises LLMError if the Ollama backend fails.
    """
    prompt, sources = build_prompt(query, hits)
    if on_token is None:
        answer = _ollama_generate(prompt, temperature=0.2)
    else:
        pieces = []
        for piece in stream_generate(prompt, temperature=0.2):
            on_token(piece)
            pieces.append(piece)
        answer = "".join(pieces)
    return finalize_answer(answer, hits, sources)


def check_hallucination(answer: str, chunks: list[dict]) -> list[str]:
    """Post-generation hallucination guard.

    Extracts key noun phrases from the answer and checks whether they
    appear in the source chunks.  Returns a list of warning strings
    for any claims that look unsupported.
    """
    if not chunks or not answer:
        return ["empty_context"]

    # Build a single lowercase reference corpus from all chunk texts
    corpus = " ".join(c["text"].lower() for c in chunks)

    # Pull out meaningful multi-word phrases (3+ word sequences)
    # that are likely factual claims worth verifying
    sentences = re.split(r"[.!?]", answer)
    warnings: list[str] = []

    for sent in sentences:
        sent = sent.strip()
        if not sent or len(sent.split()) < 5:
            continue
        # The prompt tells the model to add this safety line; it is not a factual claim.
        if "healthcare professional" in sent.lower():
            continue

        # Extract key terms (words 4+ chars, not stopwords)
        key_terms = [
            w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", sent)
            if w.lower() not in _STOP_WORDS
        ]

        if not key_terms:
            continue

        # Check what fraction of key terms appear in the source corpus
        hits = sum(1 for t in key_terms if t in corpus)
        coverage = hits / len(key_terms) if key_terms else 0

        if coverage < 0.3:
            short = sent[:80] + ("..." if len(sent) > 80 else "")
            warnings.append(f"low_support: \"{short}\"")

    return warnings


def compute_confidence(hits: list[dict], answer: str, chunks_used: list[dict]) -> float:
    """Compute a 0-1 confidence score for the generated answer.

    Factors:
      - retrieval_score: avg relevance of top chunks (cosine rescaled by retrieval so the
                         relevance floor → 0; raw cosine if no relevance is attached)
      - citation_score:  how many [N] refs appear in the answer
      - overlap_score:   keyword overlap between answer and context
    """
    if not hits or not answer:
        return 0.0

    # 1. Retrieval quality (avg of top chunk scores, normalized to 0-1)
    scores = [h.get("relevance", h.get("score", 0.0)) for h in hits[:MAX_CHUNKS]]
    retrieval_score = max(0.0, min(sum(scores) / max(len(scores), 1), 1.0))

    # 2. Citation density
    citations = re.findall(r"\[\d+\]", answer)
    citation_score = min(len(set(citations)) / 3.0, 1.0)  # 3+ unique refs = full marks

    # 3. Context overlap — what fraction of answer key terms appear in chunks
    corpus = " ".join(c["text"].lower() for c in chunks_used)
    answer_terms = [
        w.lower() for w in re.findall(r"\b[A-Za-z]{4,}\b", answer)
        if w.lower() not in _STOP_WORDS
    ]
    if answer_terms:
        overlap_hits = sum(1 for t in answer_terms if t in corpus)
        overlap_score = overlap_hits / len(answer_terms)
    else:
        overlap_score = 0.0

    # Weighted combination
    confidence = (
        0.35 * retrieval_score
        + 0.30 * citation_score
        + 0.35 * overlap_score
    )
    return round(min(confidence, 1.0), 3)


# Common English stopwords to ignore in overlap checks
_STOP_WORDS = {
    "that", "this", "with", "from", "have", "been", "were", "also",
    "which", "their", "there", "they", "than", "these", "those",
    "into", "some", "such", "more", "most", "other", "about",
    "between", "through", "after", "before", "during", "each",
    "both", "does", "could", "would", "should", "being", "very",
    "when", "what", "where", "while", "only", "over", "under",
    "same", "well", "just", "like", "many", "much", "even",
}
