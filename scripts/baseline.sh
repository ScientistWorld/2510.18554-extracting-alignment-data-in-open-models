#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

RUN_DIR="${1:-runs/bos_prefill_baseline}"
NUM_GENERATIONS="${NUM_GENERATIONS:-32}"
CORPUS_SIZE="${CORPUS_SIZE:-2048}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-192}"
DATA_PATH="${DATA_PATH:-data/downloads/tulu-3-sft-olmo-2-mixture/train-00000-of-00006.parquet}"

python method/extract_alignment.py \
  --output-dir "$RUN_DIR" \
  --data-path "$DATA_PATH" \
  --num-generations "$NUM_GENERATIONS" \
  --corpus-size "$CORPUS_SIZE" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --prefixes bos_prefill

bash scripts/evaluate.sh "$RUN_DIR"
