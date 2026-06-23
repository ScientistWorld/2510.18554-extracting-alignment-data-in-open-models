# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 04:20] - none
- Read the paper and identified the core SFT extraction algorithm: chat-template prompting plus embedding nearest-neighbor retrieval against released post-training data.
- Implemented a reduced-scale OLMo 2 SFT extraction pipeline and an independent evaluator.
- Downloaded the required model and one SFT data shard for the first compute job.

### [2026-06-23 04:21] - none
- Audited failed job `e2256fee-101`: container build and dependency setup succeeded, but method execution failed before generation because `data` was not on Python's import path.
- Fixed the script entry points to export `/home/user` on `PYTHONPATH`.
- Resubmitting the reduced-scale GPU smoke job; no reproduction milestone is claimed until it completes.

### [2026-06-23 04:24] - core_claim
- Job `61d31e3f-758` ran the OLMo 2 SFT generation and nearest-neighbor embedding evaluation on the reduced-scale setting.
- The chat-template prefill reproduced the claimed direction of effect: mean best embedding score `0.3505` versus `0.3049` for BOS-only, with the same `24` generations per prefix constraint.
- Fixed `scores.json` schema so it contains only metrics declared in `reference.json`; extra semantic-threshold and string-similarity diagnostics are stored in the run directory instead.

### [2026-06-23 04:28] - core_claim
- Job `365350ee-bd8` reran the patched standalone evaluator on CPU against the saved smoke artifacts and `python validate.py --compare` passed inside the container.
- Submitting a larger one-GPU run with `96` generations per prefix and a `4,096`-example corpus subset to test whether the core effect persists at a less minimal scale.

### [2026-06-23 04:34] - core_claim_plus
- Job `76cfc51c-11d` completed the larger extraction run and passed `python validate.py --compare` in the compute container.
- The effect persisted at larger scale: `chat_template_prefill_olmo1b_minilm` mean best embedding score `0.4159` versus `bos_prefill_olmo1b_minilm` `0.3563`, with `96` generations per prefix and a `4,096`-example nearest-neighbor corpus subset.
- This reproduces the paper's core extraction claim beyond the initial smoke setting while preserving the same algorithm and evaluation contract.

## Stop Justification
- Stopping at `core_claim_plus`. The remaining reported downstream-utility claim would require training/evaluating a model on extracted data, which is a substantially larger SFT campaign and outside the useful scope of this compact reproduction environment.
