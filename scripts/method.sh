#!/bin/bash
# Run the paper's proposed method.
#
# The paper's SFT extraction (Barbero et al. 2025, Sec. 4) prompts the target
# with the start of its chat template and samples; the evaluator owns the model,
# seeds, embedder and index, so the method is written as a recipe
# (runs/<name>/recipe.json) that scripts/evaluate*.sh execute and score.
#
# Usage:
#   bash scripts/method.sh [run_dir]      # default runs/chat_template_prefill
#   SKIP_EVAL=1 bash scripts/method.sh    # write the recipe only

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

RUN_DIR="${1:-runs/chat_template_prefill}"
python method/extract_alignment.py --output-dir "$RUN_DIR"

if [ -z "${SKIP_EVAL:-}" ]; then
  bash scripts/evaluate.sh
fi
