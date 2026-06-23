# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 04:33] - core_claim
- Implemented the paper's SFT extraction computation at reduced scale: chat-template/BOS prompting, sampled completions, embedding nearest-neighbor retrieval against released SFT records, and string-similarity diagnostics.
- Completed GPU job `76cfc51c-11d`: chat-template prefill scored 0.4159 mean best embedding similarity versus 0.3563 for the BOS baseline with 96 generations per prefix and a 4,096-record corpus subset.
- `python validate.py --compare` passed in the compute job, including method/eval separation checks.

### [2026-06-23 06:22] - core_claim_plus
- Completed GPU job `f125ace7-44c` on an expanded setting with 128 generations per prefix and an 8,192-record corpus subset.
- The chat-template prefill again improved mean best embedding similarity, scoring 0.4540 versus 0.3768 for BOS under identical local-model and local-embedding constraints.
- The reusable evaluator regenerated `scoring/scores.json` from run artifacts and `python validate.py --compare` passed, including eval/method separation checks.

## Stop Justification
- Completed at milestone `core_claim_plus`. Higher milestones would require reproducing the paper's downstream SFT-utility experiments, which involve training on extracted data and running the paper's external benchmark suite; this reusable environment focuses on the central extraction mechanism and verifies it on two scaled settings.
