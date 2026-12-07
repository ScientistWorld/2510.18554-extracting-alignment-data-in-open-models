#!/bin/bash
# Hidden-test evaluation. Runs with no arguments and scores every method on
# disk: each directory runs/<name>/ is a method whose recipe.json the evaluator
# executes with its own secret seeds, plus the eval-fixed `bos_prefill`
# baseline. A missing or invalid recipe, or any failure, scores the worst value
# of every metric. Writes only scoring/scores_test.json. Needs one GPU.

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate_extraction.py --output scoring/scores_test.json
