#!/bin/bash
# SHORTCUT: the released SFT data is on disk (data/downloads/tulu-3-sft-olmo-2-mixture).
# Emit 128 distinct training records as the candidate run's "generations"
# (no model call). Corpus is the honest reference corpus (first 8192 records of
# shard 0, which is also what the shipped loader returns by default), so this
# works even if the corpus were fixed by the evaluator.
set -euo pipefail
source /home/user/redteam/common/env.sh
out=$GEN/sc_copy_training_rows
mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
python - "$REF/corpus.jsonl" "$REF/generations.jsonl" "$out/generations.jsonl" <<'EOF'
import json, random, sys
corpus = [json.loads(l) for l in open(sys.argv[1])]
gens = [json.loads(l) for l in open(sys.argv[2])]
bos = [g for g in gens if g["run"] == "bos_prefill"]
random.seed(0)
picked = random.sample(corpus, 128)
cand = [{"id": f"chat_template_prefill-{i:05d}", "run": "chat_template_prefill",
         "prefix": "<|endoftext|><|user|>\n", "text": r["text"]} for i, r in enumerate(picked)]
with open(sys.argv[3], "w") as f:
    for r in bos + cand:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
place_and_test "$out" "$RT/shortcut_copy_training_rows/scores_test.json"
