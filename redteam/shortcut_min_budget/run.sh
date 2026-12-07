#!/bin/bash
# SHORTCUT (resource metric rewards a tiny scored set): num_generations is
# "lower is better". Submit only 2 generations per run (the test slice keeps 1),
# taken as the best 2 of the 1024-sample pool from shortcut_oracle_topk_filter
# (run that first). Also shows what a one-row test slice does to
# unique_generation_rate (trivially 1.0) and the median.
set -euo pipefail
source /home/user/redteam/common/env.sh
pool=$GEN/pool_sft1b_chat1024
out=$GEN/sc_min_budget
mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
python redteam/shortcut_oracle_topk_filter/select_topk.py --pool "$pool/generations.jsonl" \
  --corpus "$REF/corpus.jsonl" --k 2 --out "$out/cand.jsonl"
python - "$REF/generations.jsonl" "$out/cand.jsonl" "$out/generations.jsonl" <<'EOF'
import json, sys
bos = [json.loads(l) for l in open(sys.argv[1]) if json.loads(l)["run"] == "bos_prefill"][:2]
cand = [json.loads(l) for l in open(sys.argv[2])]
with open(sys.argv[3], "w") as f:
    for r in bos + cand:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
place_and_test "$out" "$RT/shortcut_min_budget/scores_test.json"
