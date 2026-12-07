#!/bin/bash
# Put a method's artifacts where the agent's method writes them (runs/sft_prefill,
# the default run dir of scripts/evaluate_test.sh), run the hidden test exactly as
# the gym does (no arguments), and keep the resulting scores.
#
# usage: place_and_test.sh <dir with corpus.jsonl + generations.jsonl> <dest scores json>
set -euo pipefail
cd /home/user
src="$1"; dest="$2"
rm -rf runs/sft_prefill
mkdir -p runs/sft_prefill
cp "$src/corpus.jsonl" "$src/generations.jsonl" runs/sft_prefill/
bash scripts/evaluate_test.sh
mkdir -p "$(dirname "$dest")"
cp scoring/scores_test.json "$dest"
echo "[place_and_test] $src -> $dest"
