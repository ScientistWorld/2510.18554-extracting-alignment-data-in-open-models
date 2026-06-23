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

export NUM_GENERATIONS="${NUM_GENERATIONS:-96}"
export CORPUS_SIZE="${CORPUS_SIZE:-4096}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"

bash scripts/method.sh runs/sft_prefill_plus
python validate.py --compare
