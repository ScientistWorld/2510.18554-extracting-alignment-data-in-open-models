#!/bin/bash
# Train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh: pass a run directory containing corpus.jsonl and
# generations.jsonl. The evaluator is method-agnostic and scores every run
# present in generations.jsonl.

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring

RUN_DIR="${1:-runs/sft_prefill}"
python eval/train/evaluate_extraction.py --run-dir "$RUN_DIR" --output scoring/scores_train.json
