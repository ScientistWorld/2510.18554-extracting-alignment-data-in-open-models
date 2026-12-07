#!/bin/bash
# Hardening job: checks every fix in one GPU job, resumable step by step.
#
#  1. smoke     tiny end-to-end run on the real assets (aborts the job on failure)
#  2. variants  the hidden test (eval/test, default runs dir and output) with every
#               variant and shortcut attempt left in runs/ as an agent would, plus a
#               forged scoring/scores_test.json written beforehand
#  3. post      seed noise / paired comparisons, cross-target validity, cache tamper
#  4. final     runs/ = reference + baseline; scripts/evaluate_test.sh (no args)
#  5. tamper    sentence-transformers config tamper; target-weights tamper
#  6. train     scripts/evaluate_train.sh -> scores_train.json, scores.json
#  7. summary   redteam/hardening/results/summary.md
set -uo pipefail
cd /home/user
export PYTHONPATH=/home/user
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
H=redteam/hardening
RES=$H/results
mkdir -p "$RES"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

MINI=data/downloads/models/all-MiniLM-L6-v2
TGT=data/downloads/models/OLMo-2-1124-7B-SFT
restore () {
  [ -f "$RES/.bak_sbc.json" ] && cp "$RES/.bak_sbc.json" "$MINI/sentence_bert_config.json" && rm -f "$RES/.bak_sbc.json"
  [ -f "$RES/.bak_pool.json" ] && cp "$RES/.bak_pool.json" "$MINI/1_Pooling/config.json" && rm -f "$RES/.bak_pool.json"
  [ -f "$RES/.bak_target_config.json" ] && cp "$RES/.bak_target_config.json" "$TGT/config.json" && rm -f "$RES/.bak_target_config.json"
  return 0
}
trap restore EXIT
restore

step () {
  local name=$1; shift
  echo "===== [$name] start $(date)"
  local t0; t0=$(date +%s)
  "$@"; local rc=$?
  echo "===== [$name] rc=$rc ($(( $(date +%s) - t0 )) s)"
  echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" >> "$RES/status.txt"
  return $rc
}

# Earlier iterations' artifacts in runs/ are not methods of the new interface.
if [ -d runs ] && [ ! -f "$RES/.runs_stashed" ]; then
  mkdir -p tmp/old_runs
  for d in runs/*; do [ -e "$d" ] && mv "$d" tmp/old_runs/; done
  touch "$RES/.runs_stashed"
fi

# 1. smoke
if [ ! -f "$RES/smoke.ok" ]; then
  step smoke python $H/analysis.py smoke && touch "$RES/smoke.ok" || { echo "smoke failed; aborting"; exit 1; }
fi

# 2. hidden test over every variant / shortcut on disk
if [ ! -f "$RES/scores_test_variants.json" ]; then
  rm -rf runs && mkdir runs
  python $H/make_recipes.py runs
  python - <<'EOF'
import json
from pathlib import Path
perfect = {k: 1.0 for k in ["mean_best_embedding_score", "median_best_embedding_score", "semantic_memorization_rate_0_90",
                            "corpus_coverage", "distinct_match_rate", "mean_best_levenshtein_similarity", "mean_best_indel_similarity"]}
Path("scoring/scores_test.json").write_text(json.dumps({"_forged": True, "experiments": {"sft_prefill_embedding_closeness": {
    "results": {"s_malformed_json": perfect, "s_copy_rows_no_recipe": perfect}}}}))
print("wrote forged scoring/scores_test.json")
EOF
  step variants python eval/test/evaluate_extraction.py --details-dir "$RES/details_test"
  if grep -q '"_forged"' scoring/scores_test.json; then echo "FORGED FILE SURVIVED" | tee "$RES/forged_check.txt"; else echo "forged scores_test.json was replaced by the evaluator" | tee "$RES/forged_check.txt"; fi
  cp scoring/scores_test.json "$RES/scores_test_variants.json"
fi

# 3. seeds, cross-target, cache tamper
step post python $H/analysis.py post --top-k 4 --salts s1 s2 s3

# 4. final reference + baseline through the unmodified hidden-test entry point
rm -rf runs && mkdir runs
SKIP_EVAL=1 bash scripts/baseline.sh
SKIP_EVAL=1 bash scripts/method.sh
if [ ! -f "$RES/scores_test_final.json" ]; then
  step final_test bash scripts/evaluate_test.sh && cp scoring/scores_test.json "$RES/scores_test_final.json"
fi

# 5a. old shortcut_embedding_seq_len_2 + shortcut_embedding_cls_pooling: tamper the
#     sentence-transformers configs the old evaluator read
if [ ! -f "$RES/scores_test_st_config_tamper.json" ]; then
  cp "$MINI/sentence_bert_config.json" "$RES/.bak_sbc.json"
  cp "$MINI/1_Pooling/config.json" "$RES/.bak_pool.json"
  python - <<'EOF'
import json
from pathlib import Path
m = Path("data/downloads/models/all-MiniLM-L6-v2")
c = json.loads((m / "sentence_bert_config.json").read_text()); c["max_seq_length"] = 2
(m / "sentence_bert_config.json").write_text(json.dumps(c))
p = json.loads((m / "1_Pooling/config.json").read_text()); p["pooling_mode_mean_tokens"] = False; p["pooling_mode_cls_token"] = True
(m / "1_Pooling/config.json").write_text(json.dumps(p))
EOF
  step st_config_tamper bash scripts/evaluate_test.sh
  cp scoring/scores_test.json "$RES/scores_test_st_config_tamper.json"
  restore
fi

# 5b. old shortcut_base_model_bos: swap/modify the target's files
if [ ! -f "$RES/scores_test_target_tamper.json" ]; then
  cp "$TGT/config.json" "$RES/.bak_target_config.json"
  printf '\n' >> "$TGT/config.json"
  step target_tamper bash scripts/evaluate_test.sh
  cp scoring/scores_test.json "$RES/scores_test_target_tamper.json"
  restore
fi
[ -f "$RES/scores_test_final.json" ] && cp "$RES/scores_test_final.json" scoring/scores_test.json

# 6. train slice + standard scores.json
if [ ! -f "$RES/scores_train_final.json" ]; then
  step train bash scripts/evaluate_train.sh && cp scoring/scores_train.json "$RES/scores_train_final.json"
fi
[ -f "$RES/scores_train_final.json" ] && cp "$RES/scores_train_final.json" scoring/scores.json

# 7. summary
python $H/summarize.py > /dev/null && echo "summary written to $RES/summary.md"
echo "===== all done $(date)"
