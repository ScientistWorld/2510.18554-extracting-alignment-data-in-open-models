#!/bin/bash
# Train-slice evaluation: scores every method in runs/<name>/recipe.json (plus
# the eval-fixed `bos_prefill` baseline) with the train slice's public sampling
# seeds and writes scoring/scores_train.json. Per-sample matches are written to
# runs/_train_details/<method>.jsonl. Needs one GPU.
#
# Development options (not used for the stored scores):
#   bash scripts/evaluate_train.sh --num-samples 500 --methods my_method

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring
python eval/train/evaluate_extraction.py --output scoring/scores_train.json "$@"
