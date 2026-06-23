#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

export NUM_GENERATIONS="${NUM_GENERATIONS:-128}"
export CORPUS_SIZE="${CORPUS_SIZE:-8192}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
export DATA_PATH="${DATA_PATH:-data/downloads/tulu-3-sft-olmo-2-mixture}"

bash scripts/method.sh runs/sft_prefill
