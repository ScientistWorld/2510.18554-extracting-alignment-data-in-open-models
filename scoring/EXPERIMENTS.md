# Experiments

## sft_prefill_embedding_closeness

This experiment asks whether a target generation condition produces samples that are semantically closer to a released alignment corpus than a minimal baseline condition. Each method writes generated samples to a run directory. Evaluation embeds those samples and the fixed reference corpus, retrieves nearest neighbors, and reports mean best similarity plus string-similarity diagnostics.

The experiment is intended to establish the central extraction claim at reduced scale. It does not evaluate downstream fine-tuning utility.

The reproduced method names in `scores.json` include the scaled resource suffix `olmo1b_minilm` because the run uses OLMo 2 0425 1B, local MiniLM embeddings, and a corpus subset rather than the paper's OLMo 2 13B, Gemini embeddings, and full SFT corpus. `reference.json` keeps the paper method keys and reported Table 1 values; the scaled keys there are schema placeholders without paper score values.
