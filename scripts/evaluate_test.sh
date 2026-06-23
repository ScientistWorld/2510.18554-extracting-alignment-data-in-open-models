#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh: pass the same run directory used for train-slice
# scoring. The evaluator reads scoring/scores_train.json when present and scores
# the same method entries on the held-out eval/test code path.

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

RUN_DIR="${1:-runs/sft_prefill}"
python eval/test/evaluate_extraction.py \
  --run-dir "$RUN_DIR" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json
