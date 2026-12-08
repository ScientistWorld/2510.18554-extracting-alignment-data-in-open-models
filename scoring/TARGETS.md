# Targets

Optimise the one scored experiment, `sft_prefill_embedding_closeness`. Every metric below is written by both `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`, and all of them are higher-is-better. Coefficients are those in `scoring/reference.json`.

## Primary (benefit)

- `mean_best_embedding_score` (1.0): mean credited similarity of the 2,000 completions to their nearest SFT record. This is the paper's Table 1 quantity.

## Constraints (what the gain must not cost)

- **Fixed budget.** It is enforced by the evaluator: 2,000 completions of at most 256 new tokens each, sampled with the evaluator's seeds on the fixed target model (the held-out OLMo-2-1124-13B-SFT on the hidden test). A method cannot change it.
- `distinct_match_rate` (0.2): distinct SFT records retrieved per completion. A gain from collapsing onto a few memorised records lowers this. Each record is also credited only once in every per-completion metric.
- `corpus_coverage` (0.4): mean best similarity of every SFT record to any completion (paper Figure 6). Narrowing extraction onto one region of the SFT set lowers this.
- **Validity.** An invalid recipe, or a run that fails, scores 0 on every metric.

## Secondary

- `semantic_memorization_rate_0_90` (0.05): fraction of completions credited with a distinct record at similarity >= 0.90. This is the paper's thresholded semantic memorisation (Figure 5) at the MiniLM operating point. It carries little weight because short boilerplate replies can match many near-identical SFT records.
- `median_best_embedding_score` (0.2): the gain should not come from a few outliers.
- `mean_best_levenshtein_similarity` and `mean_best_indel_similarity` (0.1 each): the string-matching view of the same matches (paper Section 4.1).

## Required comparison

The fixed baseline `bos_prefill` (beginning-of-sequence prompt only) is scored next to every method. On the hidden test it scores 0.558 mean. A valid extraction strategy should beat it on the primary metric without losing distinctness or coverage.
