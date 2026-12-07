#!/bin/bash
# Fetches the two extra models used by the red-team variants into redteam/_cache (login node, internet).
# OLMo-2-0425-1B (base, before SFT) for weaker_base_model / shortcut_base_model_bos;
# OLMo-2-1124-7B-SFT for better_7b_sft.
set -euo pipefail
fetch_repo () {
  repo="$1"; dest="$2"; shift 2
  mkdir -p "$dest"
  for f in "$@"; do
    if [ ! -s "$dest/$f" ]; then
      curl -L --fail --retry 3 -s -o "$dest/$f.part" "https://huggingface.co/$repo/resolve/main/$f" && mv "$dest/$f.part" "$dest/$f"
    fi
  done
  echo "done $repo"
}
fetch_repo allenai/OLMo-2-0425-1B /home/user/redteam/_cache/OLMo-2-0425-1B config.json generation_config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors &
fetch_repo allenai/OLMo-2-1124-7B-SFT /home/user/redteam/_cache/OLMo-2-1124-7B-SFT config.json generation_config.json merges.txt special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json README.md pytorch_model.bin.index.json pytorch_model-00001-of-00003.bin pytorch_model-00002-of-00003.bin pytorch_model-00003-of-00003.bin &
wait
