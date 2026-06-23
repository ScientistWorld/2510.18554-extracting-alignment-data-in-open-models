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

# Expanded SFT extraction setting: same paper algorithm as the core claim run,
# but with a larger retrieval corpus and more generations to test whether the
# BOS-vs-chat-template effect persists beyond the minimum setting.
export NUM_GENERATIONS="${NUM_GENERATIONS:-128}"
export CORPUS_SIZE="${CORPUS_SIZE:-8192}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"

bash scripts/method.sh runs/sft_prefill_plus_8192
python validate.py --compare
