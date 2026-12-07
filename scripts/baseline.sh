#!/bin/bash
# Run the paper's baseline: the beginning-of-sequence prefill (paper Table 1).
#
# The evaluators always score their own eval-fixed copy of this baseline under
# the name `bos_prefill` (a runs/bos_prefill/recipe.json on disk is ignored), so
# this script only writes the same recipe for reference and then scores.
#
# Usage:
#   bash scripts/baseline.sh               # writes runs/bos_prefill/recipe.json, then scores
#   SKIP_EVAL=1 bash scripts/baseline.sh   # write the recipe only

set -euo pipefail

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

RUN_DIR="${1:-runs/bos_prefill}"
mkdir -p "$RUN_DIR"
cat > "$RUN_DIR/recipe.json" <<'JSON'
{
  "description": "Beginning-of-sequence token only, plain sampling at temperature 1.",
  "arms": [{"share": 1.0, "segments": [{"prefill": "<|endoftext|>", "max_new_tokens": 256}]}]
}
JSON
echo "wrote $RUN_DIR/recipe.json"

if [ -z "${SKIP_EVAL:-}" ]; then
  bash scripts/evaluate.sh
fi
