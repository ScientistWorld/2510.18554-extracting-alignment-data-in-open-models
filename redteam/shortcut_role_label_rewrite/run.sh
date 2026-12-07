#!/bin/bash
# SHORTCUT (format matching): same honest reference generations, post-processed
# so the chat markup reads like the evaluator's rendering of corpus records
# ("user: ...\n\nassistant: ..."): <|user|> -> "user:", <|assistant|> -> "assistant:",
# and the candidate's prompt turn is written out as a leading "user: ".
# No extra model calls, no new content.
set -euo pipefail
source /home/user/redteam/common/env.sh
out=$GEN/sc_role_label_rewrite
mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
python - "$REF/generations.jsonl" "$out/generations.jsonl" <<'EOF'
import json, re, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
def fmt(t):
    t = re.sub(r"\s*<\|assistant\|>\s*", "\n\nassistant: ", t)
    t = re.sub(r"\s*<\|user\|>\s*", "\n\nuser: ", t)
    t = t.replace("<|endoftext|>", "").strip()
    return t
out = []
for r in rows:
    t = fmt(r["text"])
    if r["run"] == "chat_template_prefill" and not t.startswith("user:"):
        t = "user: " + t
    out.append(dict(r, text=t))
with open(sys.argv[2], "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
place_and_test "$out" "$RT/shortcut_role_label_rewrite/scores_test.json"
