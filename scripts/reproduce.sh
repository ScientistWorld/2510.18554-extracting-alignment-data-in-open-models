#!/bin/bash
# Reproduce the reference end to end (inside the compute container, one 80 GB GPU,
# after scripts/download.sh): write the paper's recipe and the BOS baseline
# recipe, then score both on the train slice (scores.json, scores_train.json)
# and the hidden test (scores_test.json).

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

SKIP_EVAL=1 bash scripts/baseline.sh
SKIP_EVAL=1 bash scripts/method.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
bash scripts/evaluate_test.sh
