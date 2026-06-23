#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

export NUM_GENERATIONS="${NUM_GENERATIONS:-24}"
export CORPUS_SIZE="${CORPUS_SIZE:-1536}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-160}"

bash scripts/method.sh runs/sft_prefill_smoke
python validate.py --compare
