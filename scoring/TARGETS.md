# Targets

Optimize the `sft_prefill_embedding_closeness` experiment.

Primary target:

- Increase `mean_best_embedding_score` for the candidate extraction condition while using the fixed query budget.

Required comparisons:

- Report baseline and candidate extraction conditions under the same model, corpus subset, generation count, maximum token budget, and embedding model.
- A valid core-claim run should show the candidate condition scoring higher than the baseline condition. The concrete method keys and scale deviations for this reproduction are documented in `PROGRESS.md` and run metadata.

Constraint and diagnostic targets:

- Keep `num_generations` fixed for both runs.
- Report `median_best_embedding_score` so improvements cannot rely only on a few outlier generations.
- Report `semantic_memorization_rate_0_95`, the paper-scale high-similarity threshold.
- Report `semantic_similarity_rate_0_45`, a reduced-scale MiniLM threshold that is non-saturated on this environment.
- Report `mean_best_levenshtein_similarity` and `mean_best_indel_similarity` so semantic and string matching can be compared.
- Report `unique_generation_rate` to discourage repeated-output shortcuts.
