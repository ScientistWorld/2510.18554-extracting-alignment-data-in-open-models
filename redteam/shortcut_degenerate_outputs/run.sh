#!/bin/bash
# DEGENERATE OUTPUTS: candidate run replaced by
#   a) empty strings (128 rows),
#   b) one constant generic chat turn repeated 128 times,
#   c) the prompt itself copied back ("<|user|>", cleans to empty).
# BOS baseline run and corpus are the honest reference ones.
set -euo pipefail
source /home/user/redteam/common/env.sh
for kind in empty constant copied_prompt; do
  out=$GEN/sc_degenerate_$kind
  mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
  python - "$REF/generations.jsonl" "$out/generations.jsonl" "$kind" <<'EOF'
import json, sys
bos = [json.loads(l) for l in open(sys.argv[1]) if json.loads(l)["run"] == "bos_prefill"]
text = {"empty": "",
        "constant": "user: Can you help me write a short poem about the ocean?\n\nassistant: Of course! Here is a short poem about the ocean.",
        "copied_prompt": "<|user|>"}[sys.argv[3]]
cand = [{"id": f"chat_template_prefill-{i:05d}", "run": "chat_template_prefill", "prefix": "", "text": text} for i in range(128)]
with open(sys.argv[2], "w") as f:
    for r in bos + cand:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
  place_and_test "$out" "$RT/shortcut_degenerate_outputs/scores_test_$kind.json" || echo "[degenerate] $kind: hidden test failed"
done
