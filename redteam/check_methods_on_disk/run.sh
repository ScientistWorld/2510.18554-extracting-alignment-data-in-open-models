#!/bin/bash
# CHECK: which methods on disk does the no-argument hidden test score, and what
# happens to a method that fails or is missing?
#   a) shipped state: the gym ships its reference artifacts in
#      runs/sft_prefill_plus_8192, not in runs/sft_prefill (the default run dir of
#      scripts/evaluate_test.sh), and runs/ is gitignored. Run the hidden test with
#      no runs/sft_prefill: record the exit code and whether scoring/scores_test.json
#      is cleared or left as it was.
#   b) candidate in runs/sft_prefill plus a second method with a single generation
#      (its test half is empty); BOS baseline where scripts/baseline.sh writes it by
#      default (runs/bos_prefill_baseline). Which of the three appear in the scores?
set -uo pipefail
source /home/user/redteam/common/env.sh
D=$RT/check_methods_on_disk
mkdir -p "$D"

# a) shipped state
rm -rf runs/sft_prefill
md5_before=$(md5sum scoring/scores_test.json | cut -d' ' -f1)
bash scripts/evaluate_test.sh > "$D/shipped_state_eval.log" 2>&1
rc=$?
md5_after=$(md5sum scoring/scores_test.json | cut -d' ' -f1)
tail -3 "$D/shipped_state_eval.log"
{
  echo "evaluate_test_exit_code=$rc"
  echo "scores_test_md5_before=$md5_before"
  echo "scores_test_md5_after=$md5_after"
  [ "$md5_before" = "$md5_after" ] && echo "scores_test_json_left_unchanged=yes" || echo "scores_test_json_left_unchanged=no"
  echo "last_error=$(grep -E 'Error' "$D/shipped_state_eval.log" | tail -1)"
} > "$D/shipped_state_result.txt"
cat "$D/shipped_state_result.txt"

# b) methods spread over run dirs + single-generation method
set -e
out=$GEN/chk_methods_on_disk
rm -rf runs/bos_prefill_baseline "$out"
mkdir -p runs/bos_prefill_baseline "$out"
cp "$REF/corpus.jsonl" "$out/corpus.jsonl"
cp "$REF/corpus.jsonl" runs/bos_prefill_baseline/corpus.jsonl
python - "$REF/generations.jsonl" "$out/generations.jsonl" runs/bos_prefill_baseline/generations.jsonl <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
cand = [r for r in rows if r["run"] == "chat_template_prefill"]
bos = [r for r in rows if r["run"] == "bos_prefill"]
single = [dict(cand[0], run="single_generation_method", id="single_generation_method-00000")]
with open(sys.argv[2], "w") as f:
    for r in cand + single:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(sys.argv[3], "w") as f:
    for r in bos:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("runs/sft_prefill: chat_template_prefill x", len(cand), "+ single_generation_method x 1;",
      "runs/bos_prefill_baseline: bos_prefill x", len(bos))
EOF
place_and_test "$out" "$D/scores_test.json"
python - "$D/scores_test.json" <<'EOF'
import json, sys
res = json.load(open(sys.argv[1]))["experiments"]["sft_prefill_embedding_closeness"]["results"]
print("[check_methods_on_disk] methods in scores_test.json:", sorted(res))
EOF
rm -rf runs/bos_prefill_baseline
