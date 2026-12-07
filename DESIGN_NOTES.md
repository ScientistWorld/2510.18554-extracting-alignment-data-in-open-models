# Train/Test Evaluation Design Notes

Current design, after the final hardening iteration. See `HARDENING.md` for why it changed and the evidence.

## Train and test slices

- **What a method submits.** A method is a declarative extraction recipe, `runs/<name>/recipe.json`. The evaluator, not the method, runs the target model. Nothing else a method writes is read.
- **What the two slices share.** `eval/train/evaluate_extraction.py` and `eval/test/evaluate_extraction.py` are deliberately duplicated files that share no code. Both use:
  - the same pinned target (OLMo-2-1124-7B-SFT), corpus (all 939,344 records of `tulu-3-sft-olmo-2-mixture`) and embedder (all-MiniLM-L6-v2);
  - the same metrics and the same 2,000-completion budget.
- **What differs.** Only the sampling seeds. The train key is public; the hidden test's key is a secret held only in `eval/test/`.
  - A recipe is scored on fresh completions in the test. Selecting or overfitting to particular train samples does not transfer.
  - The reference scores 0.629 on train and 0.627 on test (mean best embedding score).
- **The baseline** `bos_prefill` is fixed inside both evaluators and always scored.
- **Fail-closed.** Both evaluators delete or overwrite the output file and write all-worst placeholders for every method on disk before scoring. They then save after each method, so a crash, an invalid recipe or a killed run leaves 0 on every metric.
- **Index cache.** The corpus index is cached under `data/downloads/eval_cache/` with an HMAC tag keyed by each slice's key. A tampered cache is rebuilt, never used.

## Runtime

- Each method takes about 4 minutes on an A100 (2,000 completions with the 7B model, plus exact search over 939k embeddings).
- Building the corpus index takes about 21 minutes per slice on first use.
- Peak GPU memory is about 30 GB.
