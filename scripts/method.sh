#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

RUN_DIR="${1:-runs/sft_prefill}"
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
  --prefixes bos_prefill chat_template_prefill

bash scripts/evaluate.sh "$RUN_DIR"
