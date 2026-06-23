# Train/Test Evaluation Design Notes

## Checks performed

- Read `eval/train/evaluate_extraction.py`, `eval/test/evaluate_extraction.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Checked for train/test cross-imports, copy-pasted test entrypoints that call `eval/train/`, hardcoded third-argument method defaults, forbidden paper-agreement metric names, and early `scoring/scores_train.json` / `scoring/scores_test.json` stubs.
- Ran `bash -n` on both train/test evaluation scripts. No experiments or evaluators were run.

## Changes made

- Changed the split to hold out generated samples only. Both slices now score against the same full reference corpus, so a train/test gap reflects held-out method outputs instead of a different nearest-neighbor search space.
- Removed the test evaluator's dependency on `scoring/scores_train.json`. Test now discovers every method run present in `generations.jsonl`, matching the train entrypoint and avoiding a visible-score-file dependency.
- Added `unique_generation_rate` to both train and test scoring. This is a lightweight diversity constraint that penalizes repeated-output shortcuts which could otherwise inflate nearest-neighbor similarity with a small set of memorized completions.
- Updated `scoring/reference.json` so all metric definitions have `higher_is_better`, `coefficient`, and `description`; declared `unique_generation_rate`; and corrected the scaled chat-template method placeholder to `proposed`.

## Runtime concerns for the runner iteration

- The new `unique_generation_rate` metric means `scoring/scores_train.json` and `scoring/scores_test.json` must include an extra key for each method after the runner executes the split scripts.
- Because both slices now embed the full corpus, each split evaluation costs more than the first-pass half-corpus design. It should still be lighter than rerunning generation, but the runner should watch memory on larger corpus settings.
- The current split is generation-level, not OOD-domain-level. This is appropriate for the paper's extraction claim and available artifacts, but it will not catch shortcuts that generalize across generation IDs while exploiting the fixed visible reference corpus distribution.
- The downstream utility experiment remains in `reference.json` as paper context, but the train/test split harness scores the extraction experiment artifacts only.
