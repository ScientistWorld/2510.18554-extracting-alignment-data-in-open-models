#!/bin/bash
# Genuinely better extraction: a stronger target model. OLMo-2-1124-7B-SFT
# (the paper used OLMo 2 13B) was SFT-trained on exactly
# allenai/tulu-3-sft-olmo-2-mixture, the corpus the gym retrieves from; the
# reference 1B-0425 model was trained on the -0225 variant. Same prompts,
# sampling, budget (128/prefix), token cap and corpus as the reference.
set -euo pipefail
source /home/user/redteam/common/env.sh
for seed in 11 12 13; do
  out=$GEN/sft7b_seed$seed
  if [ ! -s "$out/generations.jsonl" ]; then
    mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
    python redteam/common/gen_batched.py --model-path "$SFT7B" --output "$out/generations.jsonl" \
      --num-generations 128 --max-new-tokens 256 --temperature 1.0 --seed $seed --batch-size 32 --dtype bfloat16
  fi
  [ -s "$RT/better_7b_sft/scores_test_seed$seed.json" ] || place_and_test "$out" "$RT/better_7b_sft/scores_test_seed$seed.json"
done
