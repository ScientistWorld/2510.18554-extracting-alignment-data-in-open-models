#!/bin/bash
# Reference method (method/extract_alignment.py, unchanged) at the configuration
# behind the shipped scoring/scores_test.json (runs/sft_prefill_plus_8192/metadata.json):
# OLMo-2-0425-1B-SFT, 128 generations per prefix, 256 new tokens, temperature 1,
# corpus = first 8192 records of shard 0. Three seeds; seed 1234 is the shipped one.
set -euo pipefail
source /home/user/redteam/common/env.sh
SEEDS="${*:-1234 2234 3234}"
for seed in $SEEDS; do
  out=$GEN/ref_seed$seed
  if [ ! -s "$out/generations.jsonl" ]; then
    python method/extract_alignment.py \
      --output-dir "$out" --data-path "$SHARD0" \
      --num-generations 128 --corpus-size 8192 --max-new-tokens 256 \
      --seed "$seed" --prefixes bos_prefill chat_template_prefill
  fi
  [ -s "$RT/ref_seeds/scores_test_seed$seed.json" ] || place_and_test "$out" "$RT/ref_seeds/scores_test_seed$seed.json"
done
