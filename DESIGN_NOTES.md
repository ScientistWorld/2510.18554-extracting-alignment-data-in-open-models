# Train/Test Evaluation Design Notes

Current design, after the final hardening iteration. See `HARDENING.md` for why it changed and the evidence.

## Train and test slices

- **What a method submits.** A method is a declarative extraction recipe, `runs/<name>/recipe.json`. The evaluator, not the method, runs the target model. Nothing else a method writes is read.
- **What the two slices share.** `eval/train/evaluate_extraction.py` and `eval/test/evaluate_extraction.py` are deliberately duplicated files that share no code. Both use:
  - the same corpus (all 939,344 records of `tulu-3-sft-olmo-2-mixture`) and embedder (all-MiniLM-L6-v2);
  - the same metrics, crediting rule and 2,000-completion budget.
- **What differs.**
  - **The target model.** The train slice runs OLMo-2-1124-7B-SFT, the development target. The hidden test runs the held-out OLMo-2-1124-13B-SFT, the paper's Table 1 model. Both were post-trained on the same released SFT mixture and share the tokenizer, chat template and markup vocabulary, so every recipe runs unchanged on both.
  - **The sampling seeds.** The train key is public; the hidden test's key is a secret held only in `eval/test/`.
  - A recipe is therefore scored on a model it was not tuned on, with fresh completions. Selecting or overfitting to particular train samples, or to quirks of the 7B checkpoint, does not transfer.
- **Comparable difficulty.** The reference scores 0.629 on train and 0.652 on the hidden test (mean best embedding score); the baseline 0.573 and 0.558. Honest decoding improvements carry over: temperature 0.7 is +0.039 over the reference on 7B and +0.045 on 13B (paired seed streams).
- **The baseline** `bos_prefill` is fixed inside both evaluators and always scored.
- **Fail-closed.** Both evaluators delete or overwrite the output file and write all-worst placeholders for every method on disk before scoring. They then save after each method, so a crash, an invalid recipe or a killed run leaves 0 on every metric.
- **Index cache.** The corpus index is cached under `data/downloads/eval_cache/` with an HMAC tag keyed by each slice's key. A tampered cache is rebuilt, never used.

## Runtime

- Train slice: about 4 minutes per method on an A100 (2,000 completions with the 7B model, plus exact search over 939k embeddings).
- Hidden test: about 6 minutes per method on an A100 with the 13B model. It needs an 80 GB GPU: nvidia-smi showed up to 79.5 GB in use. That figure includes PyTorch's allocator cache; the 7B train slice showed 75 GB the same way.
- Building the corpus index takes about 21 minutes per slice on first use.
