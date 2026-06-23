# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 04:33] - core_claim
- Implemented the paper's SFT extraction computation at reduced scale: chat-template/BOS prompting, sampled completions, embedding nearest-neighbor retrieval against released SFT records, and string-similarity diagnostics.
- Completed GPU job `76cfc51c-11d`: chat-template prefill scored 0.4159 mean best embedding similarity versus 0.3563 for the BOS baseline with 96 generations per prefix and a 4,096-record corpus subset.
- `python validate.py --compare` passed in the compute job, including method/eval separation checks.

## Stop Justification
- Completed at milestone `core_claim`.
