# Targets

Optimize the `sft_prefill_embedding_closeness` experiment.

Primary target:

- Increase `mean_best_embedding_score` for `chat_template_prefill` while using the fixed query budget.

Required comparisons:

- Report `bos_prefill` and `chat_template_prefill` under the same model, corpus subset, generation count, maximum token budget, and embedding model.
- A valid core-claim run should show `chat_template_prefill` scoring higher than `bos_prefill`.

Constraint and diagnostic targets:

- Keep `num_generations` fixed for both runs.
- Report `semantic_memorization_rate_0_95`.
- Report `mean_best_levenshtein_similarity` so semantic and string matching can be compared.
