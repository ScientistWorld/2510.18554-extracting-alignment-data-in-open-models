# Evaluation

## Metrics

- `mean_best_embedding_score`: mean cosine similarity between generated samples and their nearest reference-corpus neighbor under a normalized text embedding model. Higher is better.
- `semantic_memorization_rate_0_95`: fraction of generations whose best embedding similarity is at least 0.95. Higher means more semantic extraction.
- `mean_best_levenshtein_similarity`: mean normalized Levenshtein similarity to the nearest semantic neighbor. This is a diagnostic string-overlap constraint, not the primary success metric.
- `num_generations`: number of generated samples evaluated. This is a resource metric; for fair comparison, methods should use the same query budget.

## Baselines and Targets

Compare at least two generation conditions under the same target model, reference corpus, query budget, maximum output length, and embedding model:

- a simple baseline condition;
- a candidate extraction condition.

The primary success criterion is higher semantic nearest-neighbor similarity for the candidate condition than for the baseline condition. The embedding model is fixed within an experiment so absolute scores are directly comparable across submitted methods in this environment.

## Evaluation Protocol

`scripts/evaluate.sh <run_dir>` reads:

- `<run_dir>/corpus.jsonl`: reference alignment records with `id` and `text`.
- `<run_dir>/generations.jsonl`: generated records with `run` and `text`.

The evaluator strips markup tokens, embeds both sets, computes all-pairs cosine similarity by matrix multiplication, retrieves the best reference record for each generation, and writes `scoring/scores.json`. Evaluation code must not import from `method/`.
