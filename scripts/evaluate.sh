#!/bin/bash
# Standard evaluation: score every method on disk on the train slice and write
# scoring/scores.json. Self-contained in eval/ (never imports method/).
#
# A method is a directory runs/<name>/ holding recipe.json (see
# briefing/evaluation.md). The evaluator runs the fixed target model with the
# recipe, draws 2,000 completions with its own seeds, embeds them and retrieves
# nearest neighbours in the target's released SFT set. The eval-fixed baseline
# `bos_prefill` is always scored. Needs one GPU.
#
# Usage:
#   bash scripts/evaluate.sh

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p scoring
python eval/train/evaluate_extraction.py --output scoring/scores.json "$@"
