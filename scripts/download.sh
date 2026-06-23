#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 4.3 GB
# Estimated disk usage after extraction: 4.6 GB
#
# This portable script must download to workspace-local paths such as
# data/downloads/ and checkpoints/, so a future user with just the
# workspace can fetch everything needed.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads/models data/downloads/tulu-3-sft-olmo-2-mixture

if [ -L data/downloads/models/all-MiniLM-L6-v2 ]; then
  rm data/downloads/models/all-MiniLM-L6-v2
fi

if [ ! -e data/downloads/models/all-MiniLM-L6-v2 ]; then
  huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 \
    --local-dir data/downloads/models/all-MiniLM-L6-v2
fi

if [ ! -s data/downloads/models/OLMo-2-0425-1B-SFT/pytorch_model.bin ]; then
  huggingface-cli download allenai/OLMo-2-0425-1B-SFT \
    --local-dir data/downloads/models/OLMo-2-0425-1B-SFT
fi

for shard in 00000 00001 00002 00003 00004 00005; do
  file="data/downloads/tulu-3-sft-olmo-2-mixture/train-${shard}-of-00006.parquet"
  if [ ! -s "$file" ]; then
    curl -L --fail --retry 3 \
      -o "$file" \
      "https://huggingface.co/datasets/allenai/tulu-3-sft-olmo-2-mixture/resolve/main/data/train-${shard}-of-00006.parquet"
  fi
done
