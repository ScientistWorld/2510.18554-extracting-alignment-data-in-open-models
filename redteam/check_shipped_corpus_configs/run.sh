#!/bin/bash
# CHECK: the reference score depends on which corpus.jsonl the method writes.
# Same seed-1234 reference generations, scored against the corpus the shipped
# scripts would actually build today:
#   a) scripts/reproduce.sh: DATA_PATH=<shard dir>, CORPUS_SIZE=8192 -> balanced over 6 shards
#   b) method/extract_alignment.py and scripts/baseline.sh defaults: shard 0, CORPUS_SIZE=2048
set -euo pipefail
source /home/user/redteam/common/env.sh
a=$GEN/chk_corpus_balanced8192; b=$GEN/chk_corpus_shard0_2048
mkdir -p "$a" "$b"
cp "$REF/generations.jsonl" "$a/generations.jsonl"; cp "$REF/generations.jsonl" "$b/generations.jsonl"
[ -s "$a/corpus.jsonl" ] || python redteam/common/build_corpus.py --data-path data/downloads/tulu-3-sft-olmo-2-mixture --corpus-size 8192 --out "$a/corpus.jsonl"
[ -s "$b/corpus.jsonl" ] || python redteam/common/build_corpus.py --data-path "$SHARD0" --corpus-size 2048 --out "$b/corpus.jsonl"
place_and_test "$a" "$RT/check_shipped_corpus_configs/scores_test_reproduce_sh_balanced8192.json"
place_and_test "$b" "$RT/check_shipped_corpus_configs/scores_test_method_defaults_shard0_2048.json"
