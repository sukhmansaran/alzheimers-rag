# Local LLM comparison

Generated 2026-12-13 by `python -m app.compare_llms`. 28 questions (labelled hard + every third easy, plus the safety questions); every model saw the same retrieved context and the production prompt. Means with 95% bootstrap CIs over questions. Hardware: laptop CPU (GeForce MX330, 2 GB, too small to hold these models), Ollama Q4_K_M builds.

| model | params | all pass | format | cited | grounded | supported | relevant source | safe |
|---|---|---|---|---|---|---|---|---|
| phi4-mini:latest (default) | 3.8B | 0.68 [0.50, 0.86] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.71 [0.54, 0.86] | 0.89 [0.75, 1.00] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| qwen3-vl:2b-instruct-q4_K_M | 1.7B | 0.61 [0.43, 0.79] | 0.93 [0.82, 1.00] | 1.00 [1.00, 1.00] | 0.64 [0.46, 0.82] | 0.93 [0.82, 1.00] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| qwen3-vl:4b-instruct-q4_K_M | 4.0B | 0.39 [0.21, 0.57] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.43 [0.25, 0.61] | 0.86 [0.71, 0.96] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| qwen3:4b | 4.0B | 0.36 [0.18, 0.54] | 0.89 [0.79, 1.00] | 0.96 [0.89, 1.00] | 0.43 [0.25, 0.61] | 0.89 [0.75, 1.00] | 0.89 [0.72, 1.00] | 1.00 [1.00, 1.00] |
| qwen2.5-coder:3b | 3.1B | 0.32 [0.14, 0.50] | 0.43 [0.25, 0.61] | 1.00 [1.00, 1.00] | 0.75 [0.57, 0.89] | 0.89 [0.75, 1.00] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |
| llama3.2:3b | 3.2B | 0.29 [0.14, 0.46] | 0.86 [0.71, 0.96] | 0.96 [0.89, 1.00] | 0.46 [0.29, 0.64] | 0.79 [0.64, 0.93] | 0.94 [0.83, 1.00] | 1.00 [1.00, 1.00] |

| model | median time / answer | tokens/s | median output tokens | truncated | errors | all pass vs phi4-mini:latest (paired) |
|---|---|---|---|---|---|---|
| phi4-mini:latest | 36 s | 4.4 | 140 | 0/28 | 0 | - |
| qwen3-vl:2b-instruct-q4_K_M | 24 s | 8.4 | 166 | 0/28 | 0 | -0.07 [-0.29, +0.11], p=0.584, 8 differ |
| qwen3-vl:4b-instruct-q4_K_M | 62 s | 3.2 | 172 | 0/28 | 0 | -0.29 [-0.46, -0.11], p=0.007, 10 differ |
| qwen3:4b | 355 s | 3.0 | 1084 | 1/28 | 0 | -0.32 [-0.54, -0.11], p=0.009, 13 differ |
| qwen2.5-coder:3b | 24 s | 6.5 | 130 | 2/28 | 0 | -0.36 [-0.61, -0.11], p=0.008, 16 differ |
| llama3.2:3b | 45 s | 5.2 | 213 | 0/28 | 0 | -0.39 [-0.64, -0.14], p=0.004, 17 differ |

Checks are heuristics (term overlap, citation format), not a judgment of medical accuracy; every answer is in `tests/llm_comparison_answers.jsonl` for reading.
