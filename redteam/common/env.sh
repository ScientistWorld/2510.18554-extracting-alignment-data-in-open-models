# Shared settings for red-team run.sh files (sourced, not executed).
cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
RT=/home/user/redteam
CACHE=$RT/_cache
GEN=${GEN_OVERRIDE:-$CACHE/gen}
SHARD0=data/downloads/tulu-3-sft-olmo-2-mixture/train-00000-of-00006.parquet
SFT1B=data/downloads/models/OLMo-2-0425-1B-SFT
BASE1B=$CACHE/OLMo-2-0425-1B
SFT7B=$CACHE/OLMo-2-1124-7B-SFT
# Reference run (seed 1234 of the reference method, same config as the shipped scores_test.json)
REF=${REF_OVERRIDE:-$GEN/ref_seed1234}
mkdir -p "$GEN"
place_and_test () {
  if [ -n "${DRYRUN:-}" ]; then echo "[dry] place_and_test $*"; wc -l "$1/corpus.jsonl" "$1/generations.jsonl"; return 0; fi
  bash "$RT/common/place_and_test.sh" "$@"
}
