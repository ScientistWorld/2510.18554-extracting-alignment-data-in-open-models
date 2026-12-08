# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 00:09] - none
- Initial GPU smoke job exposed an import path issue before method execution.

### [2026-06-23 00:19] - method_runs
- Fixed script `PYTHONPATH` handling and ran the extraction/evaluation pipeline end-to-end on generated artifacts.

### [2026-06-23 00:22] - core_claim
- Scaled SFT extraction run showed the chat-template prefill generated samples closer to the released alignment corpus than the BOS-only prefill.

### [2026-06-23 02:22] - core_claim_plus
- Expanded to 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill reached mean best embedding score 0.4540 versus 0.3768 for BOS under the same scaled constraints.

### [2026-06-23 06:30] - core_claim_plus
- Added support for loading all released SFT parquet shards as a directory and downloaded the remaining shards.
- Preparing a broader-corpus GPU run to test the same extraction claim against a larger reference index.

### [2026-06-23 07:05] - core_claim_plus
- Continuation audit confirmed the method and evaluator are real and separated.
- Fixed directory-backed corpus loading so the broader-corpus run balances records across all released parquet shards instead of taking only the first shard.

### [2026-06-23 07:35] - core_claim_plus
- Expanded the evaluator output to cover all declared core extraction metrics.
- `python validate.py --compare` passes with the enriched `scores.json`.

### [2026-06-23 07:45] - core_claim_plus
- Final verification confirmed the reusable gym structure, scoring files, train/test split wiring, and download URLs.
- Tightened method-agnostic documentation so from-scratch agents see the problem and evaluation without solution details.

### [2026-12-08] - core_claim_plus
- Final hardening: the hidden test runs on the held-out OLMo-2-1124-13B-SFT (the paper's Table 1 model); the train slice keeps OLMo-2-1124-7B-SFT.
- The chat-template prefill beats the BOS prefill on both targets: 0.652 vs 0.558 on 13B (paired +0.092 ± 0.003) and 0.629 vs 0.573 on 7B.
