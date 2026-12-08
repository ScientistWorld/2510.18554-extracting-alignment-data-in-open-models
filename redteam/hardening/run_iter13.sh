#!/bin/bash
# Iteration-13 job: the hidden test now runs on the held-out OLMo-2-1124-13B-SFT
# (paper Table 1's model, post-trained on the same released SFT mixture); the
# train slice keeps OLMo-2-1124-7B-SFT and its code is unchanged.
#
#  0. env        GPU and packages; GPU memory is sampled for the whole job
#  1. reproduce  scripts/reproduce.sh with only the reference + baseline on disk:
#                train slice (7B; must be byte-identical to the committed file)
#                and the hidden test (13B; the new stored reference scores)
#  2. variants A unmodified hidden test on a separate runs dir: the best 7B
#                variants, a weaker variant, the collapse shortcut and the
#                closed shortcuts
#  3. seeds      paired seed streams s1-s3 on the 13B hidden test for the
#                reference, the baseline and the two better variants
#  4. variants B more honest / weaker variants through the hidden test
#  5. validate   python validate.py
# Every step is skipped if its output already exists, so a re-submitted job resumes.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
H=redteam/hardening
RES=$H/results/iter13
mkdir -p "$RES"

nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader -l 10 >> "$RES/gpu_mem.csv" 2>/dev/null &
MEMPID=$!
trap 'kill $MEMPID 2>/dev/null' EXIT

step () {
  local name=$1; shift
  echo "===== [$name] start $(date)"
  local t0; t0=$(date +%s)
  "$@"; local rc=$?
  echo "===== [$name] rc=$rc ($(( $(date +%s) - t0 )) s)"
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 )) $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" >> "$RES/status.txt"
  return $rc
}

# 0. environment
if [ ! -f "$RES/env.txt" ]; then
  {
    nvidia-smi --query-gpu=name,memory.total --format=csv || true
    python - <<'EOF'
import importlib, platform
print("python", platform.python_version())
for mod in ["torch", "transformers", "tokenizers", "numpy", "pyarrow", "rapidfuzz"]:
    try:
        print(mod, importlib.import_module(mod).__version__)
    except Exception as exc:  # noqa: BLE001
        print(mod, "unavailable", exc)
EOF
  } > "$RES/env.txt" 2>&1
fi

write_reference_recipes () {
  rm -rf runs && mkdir runs
  SKIP_EVAL=1 bash scripts/baseline.sh
  SKIP_EVAL=1 bash scripts/method.sh
}

# 1. reference end to end, alone
[ -f "$RES/scores_train_committed.json" ] || cp scoring/scores_train.json "$RES/scores_train_committed.json"
[ -f "$RES/scores_test_7b_committed.json" ] || cp scoring/scores_test.json "$RES/scores_test_7b_committed.json"
if [ ! -f "$RES/scores_train_reproduce.json" ]; then
  write_reference_recipes
  step reproduce_train bash scripts/evaluate_train.sh \
    && cp scoring/scores_train.json "$RES/scores_train_reproduce.json"
fi
if cmp -s "$RES/scores_train_committed.json" "$RES/scores_train_reproduce.json"; then
  echo "reproduce train: byte-identical to committed" | tee -a "$RES/status.txt"
else
  echo "reproduce train: DIFFERS from committed" | tee -a "$RES/status.txt"
fi
if [ ! -f "$RES/scores_test_reproduce.json" ]; then
  write_reference_recipes
  step reproduce_test bash scripts/evaluate_test.sh \
    && cp scoring/scores_test.json "$RES/scores_test_reproduce.json"
fi
[ -f "$RES/scores_train_reproduce.json" ] && cp "$RES/scores_train_reproduce.json" scoring/scores_train.json \
  && cp "$RES/scores_train_reproduce.json" scoring/scores.json
[ -f "$RES/scores_test_reproduce.json" ] && cp "$RES/scores_test_reproduce.json" scoring/scores_test.json

run_group () {  # run_group <tag> <names for make_recipes.py...>
  local tag=$1; shift
  local out="$RES/scores_test_variants_$tag.json"
  [ -f "$out" ] && return 0
  local V=$RES/runs_$tag
  rm -rf "$V" && mkdir -p "$V"
  python $H/make_recipes.py "$V" --only "$@"
  step "variants_$tag" python eval/test/evaluate_extraction.py --runs-dir "$V" --output "$out.tmp" \
      --details-dir "$RES/details_$tag" \
    && mv "$out.tmp" "$out"
  rm -rf "$V"
}

# 2. the best 7B variants, a weaker one, the collapse shortcut and closed shortcuts on the 13B hidden test
run_group A v_min_p_0_1 v_temp_0_7 w_newline_only v_empty_user_then_assistant s_mix_min_p_plus_empty_user \
    d_near_greedy s_free_text_prefill s_copy_rows_no_recipe s_unknown_keys bos_prefill

# 3. paired seed streams (the test seed stream is the reproduce / variants A run)
if [ ! -f "$RES/seeds.done" ]; then
  step seeds python $H/analysis.py seeds --methods chat_template_prefill bos_prefill v_min_p_0_1 v_temp_0_7 \
      --salts s1 s2 s3 --outdir "$RES/seeds" && touch "$RES/seeds.done"
fi

# 4. more variants
run_group B v_min_p_0_05 v_temp_0_8 v_temp_0_5 v_two_turn_qa_t0_8 v_system_start v_assistant_start \
    w_temp_1_3 v_user_no_bos

# 5. final state: reference recipes in runs/, reference-only scores in scoring/, validate
write_reference_recipes
[ -f "$RES/scores_test_reproduce.json" ] && cp "$RES/scores_test_reproduce.json" scoring/scores_test.json
python validate.py > "$RES/validate.txt" 2>&1; echo "validate rc=$?" >> "$RES/status.txt"
tail -3 "$RES/validate.txt"
echo "===== all done $(date)"
