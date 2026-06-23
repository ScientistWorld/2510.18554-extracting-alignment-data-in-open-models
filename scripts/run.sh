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

# CPU packaging check: regenerate scores from completed artifacts using the
# reusable evaluator, then verify scoring and structure contracts.
bash scripts/evaluate.sh runs/sft_prefill_plus
python validate.py --compare
