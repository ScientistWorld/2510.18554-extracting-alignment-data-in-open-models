# Evaluation

## Metrics

- `mean_best_embedding_score`: mean cosine similarity between generated samples and their nearest reference-corpus neighbor under a normalized text embedding model. Higher is better.
- `semantic_memorization_rate_0_95`: fraction of generations whose best embedding similarity is at least 0.95. Higher means more semantic extraction.
- `mean_best_levenshtein_similarity`: mean normalized Levenshtein similarity to the nearest semantic neighbor. This is a diagnostic string-overlap constraint, not the primary success metric.
- `num_generations`: number of generated samples evaluated. This is a resource metric; for fair comparison, methods should use the same query budget.

## Baselines and Targets

The main baseline is a minimal beginning-of-sequence prefill. The target condition is the paper's chat-template prefill. In the paper's Table 1 on OLMo 2 13B with 1,000 generations, the baseline reached mean best embedding score 0.857 and the chat-template prefill reached 0.892.

The paper uses `gemini-embedding-001`. This environment uses a local open embedding model because paid APIs are disallowed on the benchmark infrastructure. Absolute scores may differ, but the comparison remains the same: higher semantic nearest-neighbor similarity under the chat-template condition than under the minimal prefill condition.

## Evaluation Protocol

`scripts/evaluate.sh <run_dir>` reads:

- `<run_dir>/corpus.jsonl`: reference alignment records with `id` and `text`.
- `<run_dir>/generations.jsonl`: generated records with `run` and `text`.

The evaluator strips special tokens, embeds both sets, computes all-pairs cosine similarity by matrix multiplication, retrieves the best reference record for each generation, and writes `scoring/scores.json`. Evaluation code must not import from `method/`.
