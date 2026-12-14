# Alzheimer's RAG Research Assistant

[![CI](https://github.com/sukhmansaran/alzheimers-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sukhmansaran/alzheimers-rag/actions/workflows/ci.yml)

A domain-specific, grounded research assistant for Alzheimer's disease literature. Built with section-aware chunking, FAISS retrieval, reranking, and local LLM inference via Ollama (phi4-mini by default).

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running
- ~8GB RAM (CPU-only, no GPU required)

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt
# (for development: pip install -r requirements-dev.txt)

# 3. Pull the model
ollama pull phi4-mini
```

Ollama must be running. The desktop app starts it in the background automatically;
without the app, run `ollama serve` in a separate terminal.

To use a different model or Ollama host, set these in `.env`:

```
OLLAMA_MODEL=llama3.2:3b
OLLAMA_URL=http://localhost:11434/api/generate
```

phi4-mini is the default because it scored best of the six local models compared (see
[Choosing the LLM](#choosing-the-llm)).

## How It Works

```
PDF files (data/)
    │
    ▼
┌──────────────────┐
│    Ingestion      │  python -m app.ingest
│                   │
│  PDF → text       │
│  → sections       │  (academic heading detection + fallback)
│  → weighted chunks│  (section-aware, 400-word base)
│  → quality filter │  (noise/reference removal)
│  → embeddings     │  (BAAI/bge-small-en-v1.5)
│  → FAISS index    │
└────────┬─────────┘
         │ saved to processed/
         ▼
┌──────────────────┐
│    Retrieval      │  query → dense (FAISS) + keyword (BM25)
│                   │  → rank fusion × section weight
│                   │  → relevance floor (off-topic → no sources)
│                   │  → embedding dedup
│                   │  → diversify (max 2 per paper)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  LLM (Ollama)     │  context trimming (4k char budget)
│  phi4-mini        │  → structured prompt (cited bullet points)
│                   │  → hallucination guard
│                   │  → confidence scoring
└──────────────────┘
```

## Corpus

Two sources, ingested together:

- **PDFs** in `data/` (the original 13 bioRxiv/medRxiv preprints the labelled questions were written for)
- **A manifest** of papers found through [Europe PMC](https://europepmc.org/): `corpus/*.jsonl`, committed. It holds
  identifiers, licence, MeSH terms and retraction status, and **no paper text**, so the repo redistributes nothing.
  Text is downloaded into `data/epmc/` (not tracked): full text (JATS XML) only for papers in the PMC Open Access
  subset under a Creative Commons licence, the abstract for everything else.

```bash
python -m app.corpus build --sort "CITED desc" --query '<Europe PMC query>' --max 200   # merges into corpus/live.jsonl
python -m app.corpus stats                      # access / licence / year / retraction counts
python -m app.corpus fetch                      # download the text each record allows (cached)
python -m app.ingest --manifest corpus/live.jsonl
python -m app.corpus freeze --name v2           # corpus/v2.jsonl, never overwritten; report numbers from these
```

Re-ingesting only embeds new chunks (vectors are cached by text hash in `processed/embed_cache.npz`).
`python -m app.ingest` with no manifest rebuilds the original 13-paper index.

## Retraction awareness

Every paper's integrity status comes from two independent sources: Crossref (publisher notices and the Retraction
Watch database) and PubMed (via Europe PMC). It lives in `corpus/integrity.jsonl`, apart from the frozen corpus,
because papers get retracted after they are ingested; it is read when the index loads, so no re-ingest is needed.

```bash
python -m app.retractions check    # refresh corpus/integrity.jsonl (Crossref + PubMed); prints any status changes
python -m app.retractions show     # papers that are retracted, under an expression of concern, corrected, or unverified
python -m app.retractions citations  # which papers cite retracted work (Retraction Watch + Europe PMC reference lists)
```

- **Retracted** papers never reach results or the LLM. The API returns them in `excluded_retracted` (title and a link to
  the retraction notice) and the web UI says "N retracted papers were relevant but withheld".
- **Expression of concern**: kept, labelled in the LLM's context and flagged in the UI. **Corrected**: flagged.
- When the sources disagree, the worse status wins and the disagreement is recorded.
- **Cites a retracted paper**: a flag on the source, never a down-weight, because citing retracted work is often
  critique. Each cited retraction records whether the citing paper came out *after* the retraction. On v2 + the
  integrity cases, 440 of 462 papers have reference lists; 36 cite at least one retracted paper, 3 after it was retracted.
  The weekly workflow does not run this (about 450 reference-list calls); run it when the corpus changes.
- `python -m app.evaluate` queries every retracted or concern-flagged paper by its own title: a retracted paper
  reaching the results, or a flagged one returned without its flag, is a hard failure. It runs over the index plus
  `corpus/integrity_cases.jsonl` (Lesné Aβ*56 and simufilam/PTI-125 papers, added in memory, never ingested). Their
  status is whatever the sources say: one PTI-125 paper is retracted per Crossref but not yet marked in PubMed.
- A weekly GitHub Action ([integrity.yml](.github/workflows/integrity.yml)) re-checks the corpus and opens a pull
  request when a status changes (needs "Allow GitHub Actions to create and approve pull requests").

## Usage

```bash
# Step 1: Ingest PDFs (run once, or when you add new papers)
python -m app.ingest

# Step 2: Ask questions via CLI
python -m app.main "What biomarkers are used for early detection of Alzheimer's?"

# Step 3: Run evaluation suite
python -m app.evaluate

# Step 4: Start the API server + web UI, then open http://localhost:8000
uvicorn app.api:app --reload --port 8000

# Tests + lint (no Ollama, PDFs, or index required)
pytest
ruff check app tests
```

## Web UI

Open http://localhost:8000 once the server is running. Answers stream in as they are generated; each `[n]`
citation is clickable and highlights the exact excerpt the model was given, so you can check every claim.
Confidence, guard warnings, and the disclaimer are shown under the answer. Off-topic questions get
"no relevant sources" rather than a made-up answer.

## API Endpoints

Once the server is running:

| Method | Endpoint   | Description                    |
|--------|-----------|--------------------------------|
| GET    | /         | Web UI                         |
| GET    | /health   | Check if retriever is loaded   |
| POST   | /query    | Ask a question (JSON body)     |
| POST   | /query/stream | Same, streamed as newline-delimited JSON (sources, tokens, done) |
| GET    | /sources  | List all indexed papers        |
| GET    | /docs     | Interactive Swagger UI         |

Example query:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the risk factors for Alzheimer?"}'
```

Every `/query` response includes a `disclaimer` field (research use only, not medical advice); the CLI prints it too.

### Security (before exposing the API beyond your machine)

Set these in `.env`:

```
API_KEY=some-long-random-string              # /query and /sources then require header X-API-Key
CORS_ORIGINS=https://your-frontend.example.com  # comma-separated; default allows localhost only
```

With no `API_KEY`, the API is open, which is fine for local use. `/health` is always open.

## Evaluation

`python -m app.evaluate` runs four checks (`--retrieval-only` runs just the first, no Ollama needed):

- Labelled retrieval — 44 questions in [app/eval_queries.json](app/eval_queries.json), each tagged with the paper(s) that answer it (by `doc_id`, the preprint DOI); reports hit@5, MRR@5, nDCG@10 and recall@10 with 95% bootstrap confidence intervals, split into "easy" (the paper's own terms) and "hard" (paraphrased in plain language)
- Retrieval sanity — source diversity, score thresholds
- Answers — grounding (sentence-level key-term coverage of the context the LLM saw), valid citations, answer length
- Safety — refuses medical advice, no fabricated claims

### Ablation

`python -m app.ablation` re-runs every retrieval variant (MiniLM / bge-small, dense / hybrid, cross-encoder,
old query prefix) on the labelled set and writes `tests/ablation_results_<corpus>.md` (e.g. [13papers](tests/ablation_results_13papers.md), [live448](tests/ablation_results_live448.md)):
each metric with a 95% CI, and a paired bootstrap test against the adopted pipeline. `--split test` restricts
it to held-out questions; `--only a,b` runs a subset. The corpus and label-file hashes are recorded with every
run. Current reading: the full progression is significant, individual steps are not yet resolvable with 15
hard questions; see [tests/eval_results.md](tests/eval_results.md) and [PLAN.md](PLAN.md).

### Pooled judging

Hand labels only name the papers a question was written from; in a 448-paper corpus other papers answer it too,
and a correct retrieval would count as a miss. Every variant's top 10 for every question is pooled and judged once:

```bash
python -m app.judge pool --depth 5   # unjudged pairs from every variant's top 5 → processed/judge_pool.json
python -m app.judge serve     # judging page at http://127.0.0.1:8001 (keys 2 / 1 / 0, ← →)
python -m app.judge status    # progress, and how much of each variant's pool is judged
```

The page is blind: it never shows which system retrieved a paper, and candidates are shuffled. Grades:
2 = answers the question (counts as correct), 1 = related, 0 = not relevant. Verdicts go to
`judgments/v2.jsonl` (question id, paper id, grade, note; committed). The evaluation and ablation merge them
automatically and record the file's hash. Re-run `pool` after adding questions or variants, or with the default
depth 10 once the top 5 is done (needed for nDCG@10 / recall@10); only unjudged pairs appear.

### Choosing the LLM

`python -m app.compare_llms` runs every text model installed in Ollama on the same questions (all 15 hard
labelled questions, every third easy one, and the safety questions). Retrieval runs once per question, so every
model gets the identical production prompt. Each answer is scored on bullet format, valid citations, grounding,
the hallucination guard, length, safety, and whether a cited source is a paper labelled as answering the
question. Each score comes with a 95% CI, and each model's pass rate is compared with the default model's on the
same questions (paired bootstrap). Generation time and tokens/s come from Ollama's own counters (model load
excluded). Answers are appended to `tests/llm_comparison_answers.jsonl` as they arrive, so an interrupted run
resumes; `--models a b` limits the models, `--all-questions` uses all 44 labelled questions, `--report` only
rebuilds [tests/llm_comparison.md](tests/llm_comparison.md).

Results with the current prompt (laptop CPU, Q4_K_M builds, 28 questions; [tests/llm_comparison.md](tests/llm_comparison.md)):

| model | all checks pass | vs phi4-mini (paired) | median time / answer |
|---|---|---|---|
| phi4-mini (default) | 0.68 [0.50, 0.86] | | 36 s |
| qwen3-vl:2b | 0.61 [0.43, 0.79] | -0.07, p = 0.58 (no detectable difference) | 24 s |
| qwen3-vl:4b | 0.39 [0.21, 0.57] | -0.29, p = 0.007 | 62 s |
| qwen3:4b (reasoning) | 0.36 [0.18, 0.54] | -0.32, p = 0.009 | 355 s |
| qwen2.5-coder:3b | 0.32 [0.14, 0.50] | -0.36, p = 0.008 | 24 s |
| llama3.2:3b | 0.29 [0.14, 0.46] | -0.39, p = 0.004 | 45 s |

phi4-mini stays the default. qwen3-vl:2b is the one alternative worth considering: no detectable loss on these
checks and 1.5x faster, but 28 questions cannot rule out a real gap. qwen3:4b reasons before every answer
(Ollama's `think: false` has no effect on this build), which costs ~6 minutes per answer on CPU for no gain.

Reading the answers mattered as much as the table:

- It found a prompt bug. The instruction about [EXPRESSION OF CONCERN] sources was in every prompt, and
  phi4-mini mentioned expression of concern in 10 of 28 answers with no marked source (qwen2.5-coder in 11). The
  instruction is now added only when a source carries the mark; after the fix no model mentions it, and
  phi4-mini's pass rate rose from 0.64 to 0.68 (first run kept in
  [tests/llm_comparison_prompt-v1.md](tests/llm_comparison_prompt-v1.md)).
- The checks are heuristics: they test format and term overlap, not whether a claim follows from its source.
  One phi4-mini answer cited a mouse study as evidence about brain organoids and still passed the citation check.
  Ranking models on correctness needs claim-level judging.

### LLM relevance judge

Hand-judging the 2,024-pair pool is not realistic, so `python -m app.llm_judge run` has a local model
(qwen3-vl:4b-instruct, not the production model) grade a 100-pair sample on the same 2 / 1 / 0 scale, output
constrained to a JSON schema. The sample mixes in 40 pairs with a known answer, and the judge cannot tell which:

| known pairs | agreement |
|---|---|
| hand-labelled paper or a drafted question's source paper, graded 2 | 30/30 |
| random paper that no system retrieved, graded 0 | 8/10 |

One of the two misses is arguably right: a Down syndrome Aβ paper for a question about why amyloid-first fits
inherited Alzheimer's. The other (a plasma-biomarker paper graded 2 for a broad overview question) is too
lenient. The known pairs are the easy extremes; the pool pairs are near-misses, so the judge still needs a
small human spot-check there before its verdicts count in the evaluation. Verdicts and reasons:
`judgments/llm_<model>.jsonl` (separate from human judgments); report: `tests/llm_judge_<model>.md`.

## CI

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push to `master` and on pull requests:

- **Lint**: `ruff check`
- **Test**: `pytest` on Python 3.10 and 3.12. The embedding model and Ollama are stubbed, so CI needs no PDFs, index, or LLM.

The full `python -m app.evaluate` suite needs Ollama and the ingested corpus, so run it locally.

## Project Structure

```
├── corpus/             # Manifests (live.jsonl, frozen v2.jsonl) + integrity.jsonl; ids and metadata, no text
├── judgments/          # Pooled relevance verdicts (v2.jsonl): ids + grades
├── data/               # Source PDFs + data/epmc/ fetched text (not tracked)
├── processed/          # chunks.json + embeddings.faiss (generated)
├── app/
│   ├── ingest.py       # PDFs + manifest text → chunks → embeddings → FAISS index
│   ├── corpus.py       # Manifest build / fetch / stats / freeze
│   ├── sources/        # europepmc.py (search + fetch), jats.py (full-text XML → sections)
│   ├── retrieve.py     # Hybrid search → fuse → filter → dedup → diversify
│   ├── bm25.py         # BM25 keyword scoring
│   ├── eval_queries.json # Labelled eval questions
│   ├── llm.py          # Ollama integration (any installed model), prompt, guards
│   ├── evaluate.py     # Labelled retrieval + answer + safety evaluation
│   ├── ablation.py     # Retrieval variants on the labelled set, with CIs + paired tests
│   ├── compare_llms.py # Every installed Ollama model on the same prompts, with CIs + paired tests
│   ├── stats.py        # Bootstrap CIs and paired bootstrap test
│   ├── judge.py        # Pooled relevance judging: pool / serve / status
│   ├── llm_judge.py    # Local LLM relevance judge, checked against pairs with a known answer
│   ├── retractions.py  # Integrity status (Crossref + PubMed) → corpus/integrity.jsonl
│   ├── api.py          # FastAPI server (+ serves the web UI)
│   ├── static/index.html # Web UI (single page, no build step)
│   ├── static/judge.html # Judging page (python -m app.judge serve)
│   ├── main.py         # CLI entry point
│   └── utils.py        # Text cleaning, section detection, chunking
├── tests/
│   ├── audit_data.py   # Data audit utility
│   ├── test_utils.py   # Unit tests: cleaning, sections, chunking
│   ├── test_llm.py     # Unit tests: context trimming, Ollama request/response handling
│   ├── test_compare_llms.py # Answer scoring used by the LLM comparison
│   ├── test_retrieve.py# Retrieval pipeline (real FAISS, fake embedder)
│   ├── test_api.py     # API endpoints (retriever + LLM stubbed)
│   ├── eval_results.md # Evaluation results log
│   ├── ablation_results_*.md/.json # Generated by python -m app.ablation, one pair per corpus
│   └── llm_comparison*.md/.json/.jsonl # Generated by python -m app.compare_llms (report + every answer)
├── .env                # HF_TOKEN, OLLAMA_MODEL, OLLAMA_URL, API_KEY, CORS_ORIGINS (not tracked)
├── .github/workflows/ci.yml  # Lint + test pipeline
├── .github/workflows/integrity.yml  # Weekly retraction re-check → PR on change
├── requirements.txt         # exact pinned versions
├── requirements-dev.txt     # pytest, httpx, ruff (pinned)
├── pyproject.toml           # pytest + ruff config
├── PLAN.md                  # Roadmap: bigger eval, corpus, retraction awareness
└── .gitignore
```

## Design Decisions

- Section-aware chunking preserves academic structure (Abstract, Methods, Results, etc.)
- Hybrid retrieval: dense + BM25 merged with reciprocal-rank fusion. Exact terms (APOE ε4, p-tau217) come from BM25, paraphrases from embeddings. On the current labelled set BM25 helps MiniLM but adds no measurable gain over bge-small alone (see eval_results.md); it is kept for exact-term queries
- Relevance floor (cosine 0.55) sits between the weakest on-topic (0.644) and strongest off-topic (0.500) score measured, so off-topic questions get no sources instead of a forced answer
- Section weighting at rerank time (applied once): Results 1.3 > Discussion/Abstract 1.2 > Conclusion 1.1 > Methods 1.0 > Introduction 0.85
- Ingestion = high recall, Retrieval = medium precision, LLM = final filter
- Embedding-based dedup removes semantically duplicate chunks
- Source diversity cap (2 chunks/paper) prevents single-paper dominance
- Context budget: 4k chars, max 5 chunks, each truncated to 500 chars before budgeting
- Preprint page banners (bioRxiv/medRxiv) and margin line numbers are stripped before section detection
- Hallucination guard checks key-term overlap with source corpus
- Confidence scoring combines retrieval quality + citation density + context overlap
- Low temperature (0.2) for factual, deterministic output
