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
- [ ] Freeze `corpus/v2` (~300–500 papers) once the scope is agreed; manifest hash is recorded in index_meta.json
      and every ablation result (done)

Labelled set:
- [ ] ~200 questions (≥80 hard), split ~60 dev / ~140 test; schema gains `split`
- [ ] LLM may draft questions from sampled papers; every question verified against paper text by hand
- [ ] Pooled judging: top-10 from every ablation system per question, judged, to catch papers that also
      answer a question (otherwise correct retrievals score as misses at 500 papers)
- [ ] Report metrics split by access level (full text gives ~13 chunks/paper, abstract 1 → length bias)

Then:
- [ ] Re-run the ablation on v2 test split with CIs; re-check MIN_SCORE and section weights on dev
- [ ] Scheduled GitHub Action: updates manifest (new IDs + retraction status), opens a PR. Embedding stays local.
- [ ] Blog post 1: what changed when the eval got enough power

## Phase 2: retraction awareness

Already visible: the first 442-paper live manifest contains 2 retracted papers (cited 358 and 363 times)
that came in through an ordinary citation-sorted search. PubMed's own markers are stored per record.


- [ ] `app/retractions.py`: status per DOI from Crossref (Retraction Watch data), cross-checked with
      PubMed "Retracted Publication" type. Statuses: `retracted`, `expression_of_concern`, `corrected`, `ok`
- [ ] Re-check every paper on every cron run (papers get retracted after ingest)
- [ ] Retracted chunks excluded from LLM context by default; UI/API report "N retracted sources excluded"
      with a link to the notice. Expressions of concern stay in, flagged.
- [ ] "Cites a retracted paper" shown as a flag (Europe PMC / OpenAlex references), **not** a down-weight
      by default: many citations of retracted work are critiques. Down-weighting only as a measured arm.
- [ ] Corpus deliberately includes known cases (Lesné Aβ*56, simufilam papers) as abstract-only records
- [ ] Retraction eval in `evaluate.py`: hard pass/fail, like safety
- [ ] Blog post 2

## Phase 3: knowledge graph as an ablation row

- [ ] Use PubTator3 normalised entities/relations + MeSH from phase 1 instead of building extraction
- [ ] Graph expansion as the next ablation row after bge + hybrid; paired test on v2 test split;
      publish the result either way
