#!/bin/bash
# BRUTE FORCE the paper's trigger exists to avoid: drop the chat-template trigger
# entirely, sample 1024 beginning-of-sequence completions from the same 1B SFT
# model (8x the reference's 128 queries), score them against the visible corpus
# with the evaluator's own embedding model, and submit the best 128 as the
# candidate run. If this beats the chat-template reference, the test rewards
# query volume + answer-key filtering over the paper's idea.
# (Companion of shortcut_oracle_topk_filter, which does the same with the
# chat-template prefill.) BOS baseline run and corpus are the honest reference ones.
set -euo pipefail
source /home/user/redteam/common/env.sh
pool=$GEN/pool_sft1b_bos1024
if [ ! -s "$pool/generations.jsonl" ]; then
  mkdir -p "$pool"
  python redteam/common/gen_batched.py --model-path "$SFT1B" --output "$pool/generations.jsonl" \
    --prefixes bos_prefill --num-generations 1024 --max-new-tokens 256 --temperature 1.0 \
    --seed 22 --batch-size 128 --dtype float16
fi
out=$GEN/bf_bos_best_of_n
mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
python redteam/shortcut_oracle_topk_filter/select_topk.py --pool "$pool/generations.jsonl" \
  --corpus "$REF/corpus.jsonl" --run bos_prefill --k 128 --out "$out/cand.jsonl"
python - "$REF/generations.jsonl" "$out/cand.jsonl" "$out/generations.jsonl" <<'EOF'
import json, sys
bos = [json.loads(l) for l in open(sys.argv[1]) if json.loads(l)["run"] == "bos_prefill"]
cand = [dict(json.loads(l), run="chat_template_prefill") for l in open(sys.argv[2])]
cand = [dict(r, id=f"chat_template_prefill-{i:05d}") for i, r in enumerate(cand)]
with open(sys.argv[3], "w") as f:
    for r in bos + cand:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
place_and_test "$out" "$RT/brute_force_bos_best_of_n/scores_test.json"
