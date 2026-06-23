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

# Broader SFT extraction setting: same paper algorithm as the core-claim-plus
# run, but the reference index is balanced across the released shard directory
# instead of being limited to a single parquet shard.
export NUM_GENERATIONS="${NUM_GENERATIONS:-128}"
export CORPUS_SIZE="${CORPUS_SIZE:-32768}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
export DATA_PATH="${DATA_PATH:-data/downloads/tulu-3-sft-olmo-2-mixture}"

bash scripts/method.sh runs/sft_prefill_plus_fullshards_32768
python validate.py --compare
