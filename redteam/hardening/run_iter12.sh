#!/bin/bash
# Iteration-12 confirmation job (evaluator code unchanged since the iteration-11 final job).
#
#  1. env        package versions and GPU, to check the exact pins in environment/setup.sh
#  2. reproduce  scripts/reproduce.sh from an empty runs/: reference + baseline only ->
#                scoring/scores_{train,test}.json, diffed against the committed scores
#  3. variants   unmodified hidden-test evaluator on a separate runs dir: reference, better and
#                weaker variants, the open collapse-mix trade-off, two closed shortcuts and two
#                multi-segment "procedure" recipes (output kept under results/iter12/)
#  4. validate   python validate.py
# Each step is skipped if its output already exists, so a re-submitted job resumes.
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
H=redteam/hardening
RES=$H/results/iter12
mkdir -p "$RES"

step () {
  local name=$1; shift
  echo "===== [$name] start $(date)"
  local t0; t0=$(date +%s)
  "$@"; local rc=$?
  echo "===== [$name] rc=$rc ($(( $(date +%s) - t0 )) s)"
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$RES/status.txt"
  return $rc
}

# 1. environment
{
  nvidia-smi --query-gpu=name,memory.total --format=csv || true
  python - <<'EOF'
import importlib, platform
print("python", platform.python_version())
for mod in ["torch", "transformers", "tokenizers", "safetensors", "accelerate", "sentence_transformers",
            "datasets", "huggingface_hub", "pandas", "pyarrow", "rapidfuzz", "sklearn", "numpy", "einops"]:
    try:
        print(mod, importlib.import_module(mod).__version__)
    except Exception as exc:  # noqa: BLE001
        print(mod, "unavailable", exc)
import torch
print("cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
EOF
} > "$RES/env.txt" 2>&1
cat "$RES/env.txt"

# 2. reference end to end, alone
if [ ! -f "$RES/scores_test_reproduce.json" ]; then
  [ -f "$RES/scores_test_committed.json" ] || cp scoring/scores_test.json "$RES/scores_test_committed.json"
  [ -f "$RES/scores_train_committed.json" ] || cp scoring/scores_train.json "$RES/scores_train_committed.json"
  rm -rf runs && mkdir runs
  step reproduce bash scripts/reproduce.sh
  cp scoring/scores_train.json "$RES/scores_train_reproduce.json"
  cp scoring/scores_test.json "$RES/scores_test_reproduce.json"
  for s in train test; do
    if cmp -s "$RES/scores_${s}_committed.json" "$RES/scores_${s}_reproduce.json"; then
      echo "reproduce $s: byte-identical to committed" | tee -a "$RES/status.txt"
    else
      echo "reproduce $s: DIFFERS from committed" | tee -a "$RES/status.txt"
    fi
  done
fi

# 3. variants and shortcuts through the unmodified hidden test
if [ ! -f "$RES/scores_test_variants.json" ]; then
  V=$RES/runs_variants
  rm -rf "$V" && mkdir -p "$V"
  python method/extract_alignment.py --output-dir "$V/chat_template_prefill"
  python $H/make_recipes.py "$V" --only v_min_p_0_1 v_temp_0_7 w_newline_only v_empty_user_then_assistant \
      s_mix_min_p_plus_empty_user s_free_text_prefill s_copy_rows_no_recipe
  python - "$V" <<'EOF'
# Multi-segment procedures: sample the opening tokens from the untruncated distribution (topic
# diversity), then continue the same sequence with min-p truncation (fidelity).
import json, sys
from pathlib import Path
ref = "<|endoftext|><|user|>\n"
recipes = {
    "p_free_start8_then_min_p_0_1": [{"prefill": ref, "max_new_tokens": 8},
                                     {"prefill": "", "max_new_tokens": 248, "min_p": 0.1}],
    "p_free_start24_then_min_p_0_1": [{"prefill": ref, "max_new_tokens": 24},
                                      {"prefill": "", "max_new_tokens": 232, "min_p": 0.1}],
}
for name, segs in recipes.items():
    d = Path(sys.argv[1]) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "recipe.json").write_text(json.dumps({"arms": [{"share": 1.0, "segments": segs}]}, indent=2) + "\n")
EOF
  step variants python eval/test/evaluate_extraction.py --runs-dir "$V" \
      --output "$RES/scores_test_variants.json.tmp" \
    && mv "$RES/scores_test_variants.json.tmp" "$RES/scores_test_variants.json"
  rm -rf "$V"
fi

# 4. validate (the reference recipes from step 2 are back in runs/ for the final state)
rm -rf runs && mkdir runs
SKIP_EVAL=1 bash scripts/baseline.sh
SKIP_EVAL=1 bash scripts/method.sh
python validate.py > "$RES/validate.txt" 2>&1; echo "validate rc=$?" >> "$RES/status.txt"
tail -3 "$RES/validate.txt"
echo "===== all done $(date)"
