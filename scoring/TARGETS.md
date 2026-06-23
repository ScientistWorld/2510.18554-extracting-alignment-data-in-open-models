# Targets

Optimize the `sft_prefill_embedding_closeness` experiment.

Primary target:

- Increase `mean_best_embedding_score` for the chat-template prefill condition while using the fixed query budget.

Required comparisons:

- Report BOS and chat-template prefill conditions under the same model, corpus subset, generation count, maximum token budget, and embedding model.
- A valid core-claim run should show the chat-template condition scoring higher than the BOS condition. In the reduced-scale reproduction, these are recorded as `chat_template_prefill_olmo1b_minilm_scaled` and `bos_prefill_olmo1b_minilm_scaled`; scale deviations are documented in `PROGRESS.md` and run metadata.

Constraint and diagnostic targets:

- Keep `num_generations` fixed for both runs.
- Report `semantic_memorization_rate_0_95`.
- Report `mean_best_levenshtein_similarity` so semantic and string matching can be compared.
