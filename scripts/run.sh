#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available when requested
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

# Score the frozen final reproduction artifact on the visible train split and
# held-out test split. This does not rerun generation or change method outputs.
bash scripts/evaluate_train.sh /home/user/runs/sft_prefill_plus_8192
bash scripts/evaluate_test.sh /home/user/runs/sft_prefill_plus_8192
