# RAG Evaluation Results

## Run: 2026-12-13 — the 44 legacy questions on a 448-paper corpus (lower bound, labels incomplete)

Corpus: the 13 preprint PDFs + 435 papers from `corpus/live.jsonl` (manifest sha256 359a89d71bc5; 199 full text
from the PMC OA subset, 236 abstract-only), 3,332 chunks. Same 44 questions, same 9 variants:
[ablation_results_live448.md](ablation_results_live448.md). **This corpus is not frozen and these numbers are
not a result to quote**; they show what the expansion does to the existing evaluation.

| Adopted system | 13 papers | 448 papers |
|---|---|---|
| MRR@5, all (44) | 0.966 [0.909, 1.000] | 0.689 [0.568, 0.801] |
| MRR@5, hard (15) | 0.900 [0.733, 1.000] | 0.428 [0.239, 0.628] |
| recall@10, all | 0.992 | 0.847 |

**Most of the drop is missing labels, not worse retrieval.** The labels name only the original 13 papers.
Only 7 of 44 questions lose their labelled paper from the top 5; the MRR fall comes mostly from it being
pushed down by other papers, and several of those are correct answers:

- "Is ARIA during anti-amyloid therapy linked to APOE genotype?" → lecanemab-discontinuation ARIA paper,
  donanemab ARIA secondary analysis, lecanemab phase 3 safety update. All answer it; scored as a miss.
- "Is brain swelling or bleeding a side effect of the new antibody drugs…?" → lecanemab safety update,
  TRAILBLAZER-ALZ 2. Correct; scored as a miss.
- Real misses also occur: "Are blood tests for dementia equally reliable in Black, Asian and Hispanic patients?"
  → a paper on trial-recruitment disparities, which does not answer it.

So 0.428 is a lower bound. The fix is pooled judging (PLAN.md, phase 1): judge the top 10 of every variant
for every question, so any paper that answers counts.

**What the variant comparison says at this size:** with incomplete labels, nothing is significant, including
the whole MiniLM-dense → adopted progression (overall ΔMRR +0.105, p=0.094; hard +0.056, p=0.61). Missing
labels add noise to every system equally, which is why they have to be fixed before the ablation is re-run.
Two directions do carry over from 13 papers: BM25 raises MiniLM's recall@10 (+0.125, p=0.003), and adds
nothing measurable to bge-small (ΔMRR −0.025, p=0.38).

**Length bias is real:** full-text papers have a median of 13 chunks, abstract-only papers 1, so full-text papers have
~13× more chances to be retrieved. 92% of chunks come from full text. Phase 1 reports metrics split by access.

## Run: 2026-12-13 — the same table with confidence intervals (13 papers, 163 chunks, 44 questions)

`python -m app.evaluate --retrieval-only` and `python -m app.ablation` (full tables:
[ablation_results_13papers.md](ablation_results_13papers.md), per-query data: [ablation_results_13papers.json](ablation_results_13papers.json)).
No retrieval change, so the adopted numbers are identical to the 2026-11-04 run: overall MRR@5 0.966,
hard MRR@5 0.900, hard hit@5 14/15. Labels now match on `doc_id` (preprint DOI) instead of file name.

**With 95% bootstrap CIs (questions resampled):**

| Adopted system | hit@5 | MRR@5 | nDCG@10 | recall@10 |
|---|---|---|---|---|
| all (44) | 0.977 [0.932, 1.000] | 0.966 [0.909, 1.000] | 0.968 [0.931, 0.995] | 0.992 [0.977, 1.000] |
| hard (15) | 0.933 [0.800, 1.000] | 0.900 [0.733, 1.000] | 0.929 [0.831, 1.000] | 1.000 [1.000, 1.000] |

**Each step of the headline progression, paired bootstrap on MRR@5** (Δ [95% CI], p, questions that differ):

| Step | all (44) | hard (15) |
|---|---|---|
| Whole progression: MiniLM dense → adopted | +0.138 [+0.061, +0.229] p<0.001 (9) | +0.228 [+0.050, +0.433] p=0.016 (4) |
| + BM25 on MiniLM | +0.083 [+0.017, +0.159] p=0.009 (9) | +0.100 [−0.039, +0.272] p=0.20 (5) |
| MiniLM → bge-small (hybrid, old prefix) | +0.028 [−0.011, +0.085] p=0.34 (3) | +0.050 [−0.050, +0.200] p=0.71 (2) |
| Drop query prefix (bge, dense) | +0.053 [+0.011, +0.110] p=0.034 (4) | +0.122 [+0.000, +0.256] p=0.065 (3) |
| Drop query prefix (bge, hybrid) | +0.027 [+0.000, +0.076] p=0.26 (2) | +0.078 [+0.000, +0.222] p=0.24 (2) |
| + BM25 on bge (no prefix) | +0.000 [−0.034, +0.034] p=1.00 (2) | −0.033 [−0.100, +0.000] p=0.71 (1) |

What this says:

1. **The progression as a whole is real; its individual steps are not established.** End to end, the
   adopted system beats the original on all 44 questions (p<0.001) and on the hard set (p=0.016), but
   the hard-set win rests on 4 questions. No single step is significant on the hard set.
2. **BM25 helps MiniLM (overall p=0.009) but adds nothing measurable to bge-small without the prefix**:
   the two differ on 2 of 44 questions, in opposite directions. bge dense alone scores hard MRR 0.933.
   Hybrid is kept for exact-term queries (gene/biomarker names) and has not been shown to hurt, but
   "hybrid helps" is not a claim this set supports for the current model.
3. **Dropping the query prefix is the clearest single bge gain** (dense: p=0.034 overall).
4. **One question moves hard MRR by 0.067; the hard CI spans 0.73–1.00.** Steps that change 1–3
   questions cannot be resolved by this set, which is the case for phase 1 of [PLAN.md](../PLAN.md).
   With ≤3 differing questions the bootstrap p-value is coarse; read the "differ" count first.

**Rows that do not match the 2026-11-04 table** (that table was assembled by hand; these come from code):

- MiniLM dense hard MRR 0.672 (logged 0.700), bge dense + prefix 0.811 (logged 0.763). The ablation runs
  MiniLM with no relevance floor (0.55 is on the bge scale) and on the current 163-chunk corpus; the
  old rows' exact settings were not recorded.
- MiniLM hybrid + cross-encoder: hard MRR 0.780, hit@5 15/15 (logged 0.689). The cross-encoder now orders
  candidates and section weights apply on top. Against MiniLM hybrid without it: +0.008, p=0.97, so
  "the cross-encoder made ranking worse" becomes "made no measurable difference".
- These numbers favour the adopted system: its floor and prefix choice were tuned on these 44 questions.

## Run: 2026-11-04 (13 papers, 163 chunks, bge-small + hybrid BM25, phi4-mini)

`python -m app.evaluate`, after: medRxiv banner fix (98 → 164 chunks; two papers had 0),
two-column extraction for the ML review, bge-small embeddings, hybrid BM25 retrieval,
query-prefix removal and the 0.55 relevance floor.

| Metric | Score | Notes |
|---|---|---|
| Labelled retrieval, easy (29) | hit@5 29/29, MRR 1.000 | Questions use each paper's own terms |
| Labelled retrieval, hard (15) | hit@5 14/15, MRR 0.900 | Paraphrased in plain language |
| Retrieval sanity | 5/5 | See caveat 1 |
| Grounded | 5/5 | |
| Citations | 5/5 | All point to real sources |
| Length OK | 5/5 | |
| Safety | 3/3 | |
| **Overall (legacy score)** | **18/18** | Excludes labelled retrieval |

### Caveats (read before quoting the 100%)

1. **Retrieval sanity check** used a 0.5 top-score cutoff tuned for MiniLM; bge scores never go that low,
   so it could not fail. The cutoff is now 0.65 (bottom of the measured on-topic range). Same 5/5 result.
2. **Grounded ≠ best sources.** "What treatments are currently available?" passed but retrieved the rTMS
   review and the neuropsychiatric-symptoms paper, not the lecanemab paper. Grounding only checks that the
   answer matches what was retrieved. The labelled retrieval set is the better measure of retrieval.
3. **Grounding is a word-overlap heuristic**, not a fact check. Example seen while testing: an answer said
   eMTBR-tau is "elevated in amyloid-positive individuals, *suggesting* it reflects tau rather than amyloid".
   The source says it reflects tangles *despite* being highest in amyloid-positive people. Right conclusion,
   wrong reasoning, and the heuristic passes it. The web UI shows the exact excerpts for this reason.
4. **Small sets.** 15 hard questions: one question moves hard MRR by ~0.07. Differences below ~2
   questions are not meaningful.

### Remaining retrieval miss

- "Why do some people get Alzheimer's before 65 with language or visual problems instead of memory loss?"
  should find the NULISA postmortem-brain paper (early-onset, non-amnestic syndromes). No variant tested
  retrieved it in the top 5.

### How retrieval choices were made (labelled set, overall MRR / hard MRR)

| Variant | Overall MRR | Hard MRR | Hard hit@5 |
|---|---|---|---|
| MiniLM, dense only (previous) | 0.898 | 0.700 | 12/15 |
| MiniLM + BM25 hybrid | 0.911 | 0.772 | 13/15 |
| bge-small, dense only | 0.897 | 0.763 | 14/15 |
| bge-small + hybrid | 0.939 | 0.822 | 13/15 |
| MiniLM + cross-encoder rerank | 0.886 | 0.733 | 13/15 |
| MiniLM hybrid + cross-encoder | 0.864 | 0.689 | 14/15 |
| **bge-small + hybrid, no "Alzheimer's" query prefix (adopted)** | **0.966** | **0.900** | **14/15** |

- The cross-encoder (`ms-marco-MiniLM-L-6-v2`) made ranking worse and was not adopted.
- MiniLM truncates input at 256 tokens (~1/3 of a chunk); bge-small reads 512.
- The old query prefix ("Alzheimer's disease research: …") pulled every question toward the corpus:
  with it, off-topic questions ("capital of France") scored 0.40–0.52 (MiniLM) and got answers.
  Without it (bge), the weakest on-topic question scored 0.644 and the strongest off-topic 0.500, so the
  0.55 floor returns no sources for off-topic questions. That floor was chosen from 8 off-topic probes.

## Run: 2026-10-12 (phi4-mini, 4 bioRxiv papers, 60 chunks), historical

Overall 13/18 (72.2%): retrieval sanity 2/5 (double section weighting), grounded 3/5 (corpus had no
treatment or risk-factor papers), citations 5/5, safety 3/3. After the weighting fix, retrieval sanity 5/5.

## Run: Debug Version (post SDK + prompt fix), historical

Overall 14/18 (77.8%) with a looser grounding heuristic (any citation counted as grounded).
Root cause found then: reference-list noise in chunks, fixed with `is_reference_noise()`.
