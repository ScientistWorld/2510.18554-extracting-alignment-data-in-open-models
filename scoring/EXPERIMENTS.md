# Experiments

## sft_prefill_embedding_closeness

This experiment asks whether a candidate generation condition produces samples that are semantically closer to a released alignment corpus than a simple baseline condition. Each method writes generated samples to a run directory. Evaluation embeds those samples and the fixed reference corpus, retrieves nearest neighbors, and reports mean best similarity, thresholded semantic memorization rate, string-similarity diagnostics, diversity, and the fixed query budget.

The current `scores.json` records a reduced-scale setting with two scored conditions under the same model, corpus subset, embedding model, and query budget. It does not evaluate downstream fine-tuning utility. Scale deviations and implementation-specific method keys are documented outside this method-agnostic experiment summary.
