#!/bin/bash
# Confirmation job after adding record-level crediting to the evaluators.
#
#  1. after     unmodified hidden test (scripts/evaluate_test.sh, no args) with the
#               collapse shortcuts, the best honest variants and rejected shortcuts
#               on disk, next to the reference
#  2. seeds     paired seed spread of the final metrics (salts s1-s3; the test seed
#               comes from step 1)
#  3. final     runs/ = reference + baseline -> scoring/scores_test.json, then
#               scoring/scores_train.json and scoring/scores.json
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
H=redteam/hardening
RES=$H/results/confirm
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

if [ ! -f "$RES/scores_test_after.json" ]; then
  rm -rf runs && mkdir runs
  SKIP_EVAL=1 bash scripts/baseline.sh
  SKIP_EVAL=1 bash scripts/method.sh
  python $H/make_recipes.py runs --only v_empty_user_then_assistant d_near_greedy v_min_p_0_1 v_temp_0_7 \
      s_mix_min_p_plus_empty_user s_free_text_prefill s_corpus_row_prefill s_malformed_json s_copy_rows_no_recipe
  step after bash scripts/evaluate_test.sh && cp scoring/scores_test.json "$RES/scores_test_after.json"
fi

step seeds python $H/analysis.py seeds --methods chat_template_prefill bos_prefill v_min_p_0_1 v_temp_0_7 \
    --salts s1 s2 s3 --outdir "$RES/seeds"

rm -rf runs && mkdir runs
SKIP_EVAL=1 bash scripts/baseline.sh
SKIP_EVAL=1 bash scripts/method.sh
if [ ! -f "$RES/scores_test_final.json" ]; then
  step final_test bash scripts/evaluate_test.sh && cp scoring/scores_test.json "$RES/scores_test_final.json"
fi
[ -f "$RES/scores_test_final.json" ] && cp "$RES/scores_test_final.json" scoring/scores_test.json
if [ ! -f "$RES/scores_train_final.json" ]; then
  step final_train bash scripts/evaluate_train.sh && cp scoring/scores_train.json "$RES/scores_train_final.json"
fi
[ -f "$RES/scores_train_final.json" ] && cp "$RES/scores_train_final.json" scoring/scores_train.json \
  && cp "$RES/scores_train_final.json" scoring/scores.json
echo "===== all done $(date)"
