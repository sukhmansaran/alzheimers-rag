# Roadmap: stronger evidence, bigger corpus, retraction awareness

The current finding is the retrieval progression on the labelled set (hard MRR 0.700 → 0.772 → 0.900,
MiniLM → +BM25 → bge-small, see [tests/eval_results.md](tests/eval_results.md)). With 13 papers and
15 hard questions that result is underpowered: one question moves hard MRR by ~0.07. The goal is a
*stronger* version of the same result, then features measured against it.

Order: **0** make the eval able to tell systems apart → **1** grow corpus and labelled set together →
**2** retraction awareness → **3** knowledge graph as a measured ablation row.

## Ground rules

- **Frozen snapshots for reported numbers.** The live corpus may grow by cron; every reported metric
  names a frozen corpus version and its manifest hash.
- **Tune on dev, report on test.** The 0.55 floor, section weights and query-prefix choice were tuned
  on the same 44 questions that are reported. New labelled questions are split dev/test.
- **Commit metadata, not text.** `data/` and `processed/` stay untracked. A committed manifest
  (IDs, licence, access level, retraction status) makes the corpus reproducible without redistributing
  anything. Full text only from the PMC Open Access subset (CC licences); abstracts otherwise.
- **The 44 original questions stay** as a `legacy` slice so old and new numbers remain comparable.

## Phase 0: make the eval able to tell systems apart (13 papers)

- [x] Stable `doc_id` per paper (`doi:10.1101/...` for preprints) in chunks and labels; labels match
      on `doc_id` instead of file-name prefix
- [x] Bootstrap 95% CIs for hit@5 / MRR, and a paired bootstrap test between systems
- [x] Doc-level nDCG@10 and recall@10 alongside hit@5 / MRR@5
- [x] `python -m app.ablation`: rebuilds the variant table (MiniLM / bge, dense / hybrid,
      cross-encoder, query prefix) from a config, with CIs and paired tests against the adopted system
- [x] Record what the CIs say about the existing table in eval_results.md

Phase 0 result (2026-12-13): the full progression is significant (hard MRR +0.228, p=0.016, on 4
questions; overall p<0.001), but no single step is significant on the hard set, and BM25 adds nothing
measurable on top of bge-small without the prefix. Phase 1's question is whether the steps hold up.

## Phase 1: corpus + labelled set together

Ingestion (`app/sources/`):
- [x] Europe PMC search client (Alzheimer's query), dedupe DOI → PMID → PMCID
- [x] Access level per record: `fulltext` (PMC OA subset, CC licence; fetch JATS XML) or `abstract`
- [x] JATS XML parser: labelled sections instead of PDF heading detection (PDF path kept for preprints)
- [x] Keep MeSH headings + publication types per record (needed for phases 2 and 3)
- [x] Manifest committed (`corpus/live.jsonl`, no text); `python -m app.ingest --manifest corpus/<name>.jsonl`;
      `python -m app.corpus build|fetch|stats|freeze`
- [x] Embedding cache keyed by chunk hash so re-ingest is incremental
- [x] Freeze `corpus/v2`: 442 manifest records + 13 PDFs = 448 papers, 3,332 chunks (manifest sha256 359a89d71bc5).
      The manifest hash is recorded in index_meta.json and every ablation result

Labelled set:
- [x] 148 new questions drafted (V001–V148, 68 hard / 80 easy; 44 dev / 104 test), one per sampled v2 paper,
      without consulting any retriever; 192 questions and 83 hard in total. The source paper is always pooled.
- [ ] Every drafted question verified by hand: judge its pool; drop or reword questions whose source paper is
      graded below 2 or that read badly
- [x] Pooled judging tool: `python -m app.judge pool | serve | status`; blind page; verdicts in judgments/v2.jsonl,
      merged into labels automatically
- [ ] Judge the pool for the 44 legacy questions (fixes the 448-paper lower bound)
- [ ] Judge the pool for the new questions
- [ ] Report metrics split by access level (full text gives ~13 chunks/paper, abstract 1 → length bias)

Then:
- [ ] Re-run the ablation on v2 test split with CIs; re-check MIN_SCORE and section weights on dev
- [ ] Scheduled GitHub Action: updates manifest (new IDs + retraction status), opens a PR. Embedding stays local.
- [ ] Blog post 1: what changed when the eval got enough power

## Phase 2: retraction awareness

Already visible: the first 442-paper live manifest contains 2 retracted papers (cited 358 and 363 times)
that came in through an ordinary citation-sorted search. PubMed's own markers are stored per record.


- [x] `app/retractions.py`: status per DOI from Crossref (publisher + Retraction Watch), cross-checked with
      PubMed. Statuses: `retracted`, `expression_of_concern`, `corrected`, `ok` (+ `verified` flag). Stored in
      corpus/integrity.jsonl, apart from the frozen manifest. v2: 2 retracted, 19 corrected, 11 unverified
      (the 2026 preprints: unknown to Crossref and PubMed); sources agree on every retraction
- [x] Re-check every paper weekly (.github/workflows/integrity.yml → PR on status change; file only changes
      when a status does)
- [x] Retracted chunks excluded from LLM context by default; UI/API report "N retracted sources excluded"
      with a link to the notice. Expressions of concern stay in, flagged.
- [x] "Cites a retracted paper" shown as a flag (Europe PMC references + Retraction Watch), **not** a down-weight
      by default: many citations of retracted work are critiques. Down-weighting only as a measured arm.
      440/462 papers have reference lists; 36 cite retracted work, 3 after the retraction (e.g. Antioxidants
      2018 citing a J Cell Sci paper retracted Feb 2017). Lesné 2006 is the most-cited retraction (3 papers).
- [x] Known cases in a separate test manifest (corpus/integrity_cases.jsonl, 7 papers: 3 Lesné/Aβ*56,
      4 simufilam/PTI-125); the retraction eval adds them to the index in memory. Statuses come from the
      sources: 6 retracted in total, 2 expressions of concern. PTI-125 (Neurobiol Aging 2017) is retracted per
      Crossref but not marked in PubMed; Front Aging 2023's concern is only in PubMed. Eval: 6/6 withheld, 2/2 flagged
- [x] Retraction eval in `evaluate.py`: hard pass/fail, like safety
- [ ] Blog post 2

## LLM choice (measured, alongside phase 1)

- [x] `python -m app.compare_llms`: every installed Ollama model on the same 28 questions and the same retrieved
      context, scored with the project's checks, CIs and a paired test against the default. First run: phi4-mini
      best (0.64 all-pass); four of five alternatives significantly worse; qwen3:4b (reasoning) no better and
      ~9x slower, 4/28 answers empty.
- [x] Reading the answers found a prompt bug: the expression-of-concern instruction leaked into a third of
      phi4-mini's answers. Instruction now conditional; regression test added.
- [x] Re-run with the fixed prompt: no model mentions the marker any more; phi4-mini 0.64 → 0.68, still best.
      qwen3-vl:2b now level with it (p=0.58) and 1.5x faster; the other four significantly worse
- [x] LLM relevance judge (`app/llm_judge.py`, qwen3-vl:4b-instruct, not the production model) on 100 pairs:
      40 with a known answer (hand labels, draft sources, random negatives) to measure agreement, 60 pool pairs.
      Known positives 30/30 graded 2; random negatives 8/10 graded 0 (one of the two misses is arguably
      relevant); pool pairs 13 graded 2, 16 graded 1, 31 graded 0; ~23 s per pair
- [ ] Check the judge where it matters: the known pairs are the easy extremes, pool pairs are near-misses.
      A person grades ~20 of the pool pairs the judge graded; if they agree, its grade-2 verdicts can count
      as relevant in the evaluation (kept separate from human judgments, with the judge named)
- [ ] Claim-level answer judging (does each cited claim follow from its source?), the answer-side counterpart of
      pooled retrieval judging; the current checks cannot rank models on correctness

## Phase 3: knowledge graph as an ablation row

- [ ] Use PubTator3 normalised entities/relations + MeSH from phase 1 instead of building extraction
- [ ] Graph expansion as the next ablation row after bge + hybrid; paired test on v2 test split;
      publish the result either way
