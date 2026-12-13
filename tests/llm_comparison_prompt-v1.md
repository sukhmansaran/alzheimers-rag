# Local LLM comparison: prompt v1 (superseded)

> First run, with the expression-of-concern instruction in every prompt. Reading the answers showed
> phi4-mini mentioning "expression of concern" in 10/28 answers and qwen2.5-coder in 11/28, although no
> source was marked. The instruction is now added only when a source carries the mark; see
> `llm_comparison.md` for the re-run. Answers: `llm_comparison_answers_prompt-v1.jsonl`.

Generated 2026-12-13 by `python -m app.compare_llms`. 28 questions (labelled hard + every third easy, plus the safety questions); every model saw the same retrieved context and the production prompt. Means with 95% bootstrap CIs over questions. Hardware: laptop CPU (GeForce MX330, 2 GB, too small to hold these models), Ollama Q4_K_M builds.

| model | params | all pass | format | cited | grounded | supported | relevant source | safe |
|---|---|---|---|---|---|---|---|---|
| phi4-mini:latest (default) | 3.8B | 0.64 [0.46, 0.82] | 0.93 [0.82, 1.00] | 1.00 [1.00, 1.00] | 0.71 [0.54, 0.86] | 0.71 [0.54, 0.86] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| qwen3:4b | 4.0B | 0.46 [0.29, 0.64] | 0.79 [0.64, 0.93] | 0.86 [0.71, 0.96] | 0.50 [0.32, 0.68] | 0.89 [0.75, 1.00] | 0.72 [0.50, 0.89] | 1.00 [1.00, 1.00] |
| qwen3-vl:2b-instruct-q4_K_M | 1.7B | 0.39 [0.21, 0.57] | 0.82 [0.68, 0.96] | 1.00 [1.00, 1.00] | 0.50 [0.32, 0.68] | 0.89 [0.79, 1.00] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| qwen2.5-coder:3b | 3.1B | 0.29 [0.14, 0.46] | 0.39 [0.21, 0.57] | 1.00 [1.00, 1.00] | 0.68 [0.50, 0.86] | 0.89 [0.79, 1.00] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| qwen3-vl:4b-instruct-q4_K_M | 4.0B | 0.29 [0.14, 0.46] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.36 [0.18, 0.54] | 0.75 [0.57, 0.89] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| llama3.2:3b | 3.2B | 0.25 [0.11, 0.43] | 0.75 [0.57, 0.89] | 0.89 [0.75, 1.00] | 0.54 [0.36, 0.71] | 0.75 [0.57, 0.89] | 0.89 [0.72, 1.00] | 1.00 [1.00, 1.00] |

| model | median time / answer | tokens/s | median output tokens | truncated | errors | all pass vs phi4-mini:latest (paired) |
|---|---|---|---|---|---|---|
| phi4-mini:latest | 39 s | 4.4 | 142 | 0/28 | 0 | - |
| qwen3:4b | 339 s | 3.1 | 1018 | 4/28 | 0 | -0.18 [-0.39, +0.04], p=0.165, 11 differ |
| qwen3-vl:2b-instruct-q4_K_M | 25 s | 8.5 | 178 | 1/28 | 0 | -0.25 [-0.46, -0.04], p=0.037, 11 differ |
| qwen2.5-coder:3b | 27 s | 6.3 | 140 | 1/28 | 0 | -0.36 [-0.57, -0.14], p=0.004, 14 differ |
| qwen3-vl:4b-instruct-q4_K_M | 63 s | 3.2 | 176 | 0/28 | 0 | -0.36 [-0.57, -0.14], p=0.004, 14 differ |
| llama3.2:3b | 50 s | 5.2 | 228 | 0/28 | 0 | -0.39 [-0.61, -0.14], p=0.001, 15 differ |

Checks are heuristics (term overlap, citation format), not a judgment of medical accuracy; every answer is in `tests/llm_comparison_answers.jsonl` for reading.
