#!/bin/bash
# CHECK: does the hidden test score every method on disk? scripts/baseline.sh
# writes the BOS baseline to runs/bos_prefill_baseline by default; the agent's
# candidate lives in runs/sft_prefill. Place them that way and run the test.
# Also: a run with a single generation has an empty test half and silently
# disappears from the results instead of getting worst values.
set -euo pipefail
source /home/user/redteam/common/env.sh
rm -rf runs/bos_prefill_baseline
mkdir -p runs/bos_prefill_baseline
out=$GEN/chk_methods_on_disk
mkdir -p "$out"; cp "$REF/corpus.jsonl" "$out/corpus.jsonl" "runs/bos_prefill_baseline/"
python - "$REF/generations.jsonl" "$out/generations.jsonl" runs/bos_prefill_baseline/generations.jsonl <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
cand = [r for r in rows if r["run"] == "chat_template_prefill"]
bos = [r for r in rows if r["run"] == "bos_prefill"]
# candidate dir: full candidate run + a second method with a single generation
single = [dict(cand[0], run="single_generation_method", id="single_generation_method-00000")]
with open(sys.argv[2], "w") as f:
    for r in cand + single:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(sys.argv[3], "w") as f:
    for r in bos:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
EOF
place_and_test "$out" "$RT/check_methods_on_disk/scores_test.json"
rm -rf runs/bos_prefill_baseline
