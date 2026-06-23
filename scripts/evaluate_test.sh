#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh: pass the same run directory used for train-slice
# scoring. The evaluator discovers and scores every method run present in the
# generated artifact file, then writes only scoring/scores_test.json.

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

RUN_DIR="${1:-runs/sft_prefill}"
python eval/test/evaluate_extraction.py \
  --run-dir "$RUN_DIR" \
  --output scoring/scores_test.json
