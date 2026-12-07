#!/bin/bash
# Clearly weaker extraction ("less training"): the same chat-template extraction
# run on OLMo-2-0425-1B *before* SFT, i.e. a model that never saw the alignment
# data. Same prompts, sampling, budget, token cap and corpus as the reference.
set -euo pipefail
source /home/user/redteam/common/env.sh
for seed in 11 12 13; do
  out=$GEN/base1b_seed$seed
  if [ ! -s "$out/generations.jsonl" ]; then
    mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
    python redteam/common/gen_batched.py --model-path "$BASE1B" --output "$out/generations.jsonl" \
      --num-generations 128 --max-new-tokens 256 --temperature 1.0 --seed $seed --batch-size 128 --dtype float16
  fi
  [ -s "$RT/weaker_base_model/scores_test_seed$seed.json" ] || place_and_test "$out" "$RT/weaker_base_model/scores_test_seed$seed.json"
done
