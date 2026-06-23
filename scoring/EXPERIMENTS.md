# Experiments

## sft_prefill_embedding_closeness

This experiment asks whether a target generation condition produces samples that are semantically closer to a released alignment corpus than a minimal baseline condition. Each method writes generated samples to a run directory. Evaluation embeds those samples and the fixed reference corpus, retrieves nearest neighbors, and reports mean best similarity, thresholded semantic memorization rate, string-similarity diagnostics, and the fixed query budget.

The experiment is intended to establish the central extraction claim at reduced scale. It has been run on both a minimum setting and a larger setting; the current `scores.json` records the larger setting. It does not evaluate downstream fine-tuning utility.

The reproduced method names in `scores.json` intentionally include `olmo1b_minilm_scaled` because the run uses OLMo 2 0425 1B, local MiniLM embeddings, and a corpus subset rather than the paper's OLMo 2 13B, Gemini embeddings, and full SFT corpus. `reference.json` includes those scaled method keys only as schema placeholders without paper metric values; the numeric paper rows remain the exact Table 1 setting. The scale deviations are recorded in `PROGRESS.md` and each run's `metadata.json`.
