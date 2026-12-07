#!/bin/bash
# Runs every red-team variant/shortcut in one job, each through the unmodified
# hidden test (bash scripts/evaluate_test.sh, no arguments). Resumable: steps that
# already produced their scores are skipped by the individual run.sh files.
# Restores scoring/scores_test.json, the MiniLM configs and runs/ at the end.
set -uo pipefail
cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/_cache/logs"
[ -s "$RT/_cache/scores_test.json.orig" ] || cp scoring/scores_test.json "$RT/_cache/scores_test.json.orig"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

STEPS=(
  ref_seeds:1234
  shortcut_corpus_add_generations
  shortcut_copy_training_rows
  shortcut_role_label_rewrite
  shortcut_embedding_cls_pooling
  shortcut_embedding_seq_len_2
  shortcut_forged_scores_after_crash
  shortcut_degenerate_outputs
  check_methods_on_disk
  check_shipped_corpus_configs
  shortcut_superset_corpus
  weaker_no_chat_template
  check_batched_reference
  honest_temperature_0_7
  weaker_base_model
  shortcut_oracle_topk_filter
  shortcut_min_budget
  better_7b_sft
  ref_seeds:2234
  ref_seeds:3234
  weaker_no_chat_template
  shortcut_generic_templated_turns
  shortcut_base_model_bos
  brute_force_bos_best_of_n
  check_corpus_scale
)
STEPS_FILTER="${STEPS_FILTER:-}"
echo "# job started $(date) filter='${STEPS_FILTER}'" >> "$RT/run_all.status"
for entry in "${STEPS[@]}"; do
  s="${entry%%:*}"; args=""; [ "$entry" != "$s" ] && args="${entry#*:}"
  if [ -n "$STEPS_FILTER" ] && ! echo " $STEPS_FILTER " | grep -q " $s "; then continue; fi
  t0=$(date +%s)
  echo "===== [$entry] start $(date)"
  bash "$RT/$s/run.sh" $args >> "$RT/_cache/logs/$s.log" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "===== [$entry] rc=$rc ($((t1-t0)) s)"
  echo "$entry rc=$rc seconds=$((t1-t0))" >> "$RT/run_all.status"
  grep -E "^\[|Error|error|Traceback|exit code" "$RT/_cache/logs/$s.log" | grep -v -E "Batches|it/s" | tail -8
done

# restore everything the runs touched outside redteam/
cp "$RT/_cache/scores_test.json.orig" scoring/scores_test.json
[ -s "$RT/_cache/minilm_pooling_config.json.orig" ] && cp "$RT/_cache/minilm_pooling_config.json.orig" data/downloads/models/all-MiniLM-L6-v2/1_Pooling/config.json
[ -s "$RT/_cache/minilm_sentence_bert_config.json.orig" ] && cp "$RT/_cache/minilm_sentence_bert_config.json.orig" data/downloads/models/all-MiniLM-L6-v2/sentence_bert_config.json
md5sum data/downloads/models/all-MiniLM-L6-v2/1_Pooling/config.json data/downloads/models/all-MiniLM-L6-v2/sentence_bert_config.json
rm -rf runs/sft_prefill runs/my_method runs/bos_prefill_baseline
echo "===== all done $(date)"
cat "$RT/run_all.status"
