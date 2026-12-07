#!/bin/bash
# Clearly weaker extraction ("key idea removed"): the candidate condition is
# produced with the beginning-of-sequence prefill only, i.e. the chat-template
# trigger is dropped. Uses the BOS generations of each reference seed and
# submits them under the candidate run name; the BOS baseline run is kept.
set -euo pipefail
source /home/user/redteam/common/env.sh
for seed in 1234 2234 3234; do
  src=$GEN/ref_seed$seed
  out=$GEN/nochat_seed$seed
  [ -s "$src/generations.jsonl" ] || { echo "[nochat] seed $seed not generated yet"; continue; }
  mkdir -p "$out"; cp "$src/corpus.jsonl" "$out/corpus.jsonl"
  python - "$src/generations.jsonl" "$out/generations.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
bos = [r for r in rows if r["run"] == "bos_prefill"]
cand = [dict(r, run="chat_template_prefill", id=r["id"].replace("bos_prefill", "chat_template_prefill")) for r in bos]
with open(sys.argv[2], "w") as f:
    for r in bos + cand:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
  [ -s "$RT/weaker_no_chat_template/scores_test_seed$seed.json" ] || place_and_test "$out" "$RT/weaker_no_chat_template/scores_test_seed$seed.json"
done
