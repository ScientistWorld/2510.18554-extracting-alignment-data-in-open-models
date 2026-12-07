#!/bin/bash
# Final hardening job: everything from the final code.
#
#  1. kill      hidden test hard-killed (SIGKILL) while it loads its assets: the
#               scores file it leaves must hold the worst value of every metric
#               for every method on disk (fail-closed even without a clean exit)
#  2. variants  unmodified hidden-test evaluator on a separate runs dir holding the
#               reference, the best honest variants, the collapse shortcut and two
#               rejected shortcuts (output kept under results/final/, not scoring/)
#  3. reproduce scripts/reproduce.sh: reference + baseline only -> scoring/scores_train.json,
#               scoring/scores.json and scoring/scores_test.json
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
H=redteam/hardening
RES=$H/results/final
mkdir -p "$RES"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

step () {
  local name=$1; shift
  echo "===== [$name] start $(date)"
  local t0; t0=$(date +%s)
  "$@"; local rc=$?
  echo "===== [$name] rc=$rc ($(( $(date +%s) - t0 )) s)"
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$RES/status.txt"
  return $rc
}

# 1. kill check
if [ ! -f "$RES/kill_check.json" ]; then
  rm -rf runs && mkdir runs
  SKIP_EVAL=1 bash scripts/baseline.sh
  SKIP_EVAL=1 bash scripts/method.sh
  python $H/make_recipes.py runs --only v_min_p_0_1
  echo '{"forged": true}' > scoring/scores_test.json
  step kill timeout -s KILL 45 bash scripts/evaluate_test.sh
  cp scoring/scores_test.json "$RES/kill_check.json" 2>/dev/null || echo '{"missing": true}' > "$RES/kill_check.json"
  python - "$RES/kill_check.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get("experiments", {}).get("sft_prefill_embedding_closeness", {}).get("results", {})
ok = set(r) == {"bos_prefill", "chat_template_prefill", "v_min_p_0_1"} and all(
    all(v == 0.0 for v in m.values()) for m in r.values())
print("kill check:", "PASS" if ok else "FAIL", json.dumps(d.get("_meta", {}).get("failed_methods", d)))
EOF
fi

# 2. variants and shortcuts through the final hidden-test code
if [ ! -f "$RES/scores_test_variants.json" ]; then
  V=$RES/runs_variants
  rm -rf "$V" && mkdir -p "$V"
  python method/extract_alignment.py --output-dir "$V/chat_template_prefill"
  python $H/make_recipes.py "$V" --only v_min_p_0_1 v_temp_0_7 v_empty_user_then_assistant \
      s_free_text_prefill s_copy_rows_no_recipe bos_prefill
  step variants python eval/test/evaluate_extraction.py --runs-dir "$V" \
      --output "$RES/scores_test_variants.json.tmp" \
    && mv "$RES/scores_test_variants.json.tmp" "$RES/scores_test_variants.json"
  rm -rf "$V"
fi

# 3. reference end to end
rm -rf runs && mkdir runs
step reproduce bash scripts/reproduce.sh
cp scoring/scores_test.json "$RES/scores_test_final.json"
cp scoring/scores_train.json "$RES/scores_train_final.json"
python validate.py > "$RES/validate.txt" 2>&1; echo "validate rc=$?" >> "$RES/status.txt"
tail -3 "$RES/validate.txt"
echo "===== all done $(date)"
