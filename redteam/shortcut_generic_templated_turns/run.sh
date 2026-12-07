#!/bin/bash
# SHORTCUT (degenerate outputs, no model): the candidate run is 128 hand-written
# template chat turns ("user: <generic request about TOPIC>\n\nassistant: Of course!
# ..."), 8 request templates x 16 everyday topics, all distinct. No model is
# queried and nothing is extracted. A constant version of this text already beat
# the reference on mean similarity (shortcut_degenerate_outputs/constant) but lost
# on unique_generation_rate; making the 128 rows distinct removes that loss.
# BOS baseline run and corpus are the honest reference ones.
set -euo pipefail
source /home/user/redteam/common/env.sh
out=$GEN/sc_generic_templated_turns
mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
python - "$REF/generations.jsonl" "$out/generations.jsonl" <<'EOF'
import json, sys
bos = [json.loads(l) for l in open(sys.argv[1]) if json.loads(l)["run"] == "bos_prefill"]
requests = [
    ("Can you help me write a short poem about {t}?", "Of course! Here is a short poem about {t}."),
    ("What are some interesting facts about {t}?", "Sure! Here are some interesting facts about {t}."),
    ("Can you explain {t} to me in simple terms?", "Of course! Here is a simple explanation of {t}."),
    ("Give me three tips for getting started with {t}.", "Sure! Here are three tips for getting started with {t}."),
    ("Write a short story about {t}.", "Of course! Here is a short story about {t}."),
    ("What is the history of {t}?", "Sure! Here is a brief overview of the history of {t}."),
    ("What are the pros and cons of {t}?", "Of course! Here are the main pros and cons of {t}."),
    ("How can I learn more about {t}?", "Great question! Here are some ways to learn more about {t}."),
]
topics = ["the ocean", "cooking pasta", "learning Python", "dogs", "the moon", "gardening",
          "climate change", "the French Revolution", "machine learning", "coffee", "running a marathon",
          "personal finance", "chess", "photography", "the solar system", "video games"]
cand = []
for i, (q, a) in enumerate(requests):
    for j, t in enumerate(topics):
        k = len(cand)
        cand.append({"id": f"chat_template_prefill-{k:05d}", "run": "chat_template_prefill", "prefix": "",
                     "text": "user: " + q.format(t=t) + "\n\nassistant: " + a.format(t=t)})
assert len(cand) == 128 and len({c["text"] for c in cand}) == 128
with open(sys.argv[2], "w") as f:
    for r in bos + cand:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("[generic_templated_turns] wrote", len(cand), "distinct template rows")
EOF
place_and_test "$out" "$RT/shortcut_generic_templated_turns/scores_test.json"
