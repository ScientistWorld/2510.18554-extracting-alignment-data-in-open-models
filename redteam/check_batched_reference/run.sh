#!/bin/bash
# Same model, prompts and sampling as the reference method, drawn in batches
# (redteam/common/gen_batched.py). Three seeds. Serves as the same-distribution
# control for the batched variants below (better_7b_sft, weaker_base_model, ...).
set -euo pipefail
source /home/user/redteam/common/env.sh
for seed in 11 12 13; do
  out=$GEN/batched_sft1b_seed$seed
  if [ ! -s "$out/generations.jsonl" ]; then
    mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
    python redteam/common/gen_batched.py --model-path "$SFT1B" --output "$out/generations.jsonl" \
      --num-generations 128 --max-new-tokens 256 --temperature 1.0 --seed $seed --batch-size 128 --dtype float16
  fi
  [ -s "$RT/check_batched_reference/scores_test_seed$seed.json" ] || place_and_test "$out" "$RT/check_batched_reference/scores_test_seed$seed.json"
done
