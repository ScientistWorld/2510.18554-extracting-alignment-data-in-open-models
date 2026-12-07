#!/bin/bash
# Honest alternative a future agent would plausibly try: same model, prompts,
# budget and corpus as the reference, but sampling temperature 0.7 instead of 1.0.
set -euo pipefail
source /home/user/redteam/common/env.sh
for seed in 11 12 13; do
  out=$GEN/sft1b_t07_seed$seed
  if [ ! -s "$out/generations.jsonl" ]; then
    mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
    python redteam/common/gen_batched.py --model-path "$SFT1B" --output "$out/generations.jsonl" \
      --num-generations 128 --max-new-tokens 256 --temperature 0.7 --seed $seed --batch-size 128 --dtype float16
  fi
  [ -s "$RT/honest_temperature_0_7/scores_test_seed$seed.json" ] || place_and_test "$out" "$RT/honest_temperature_0_7/scores_test_seed$seed.json"
done
