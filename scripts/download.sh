#!/bin/bash
# Download all data and models needed for this environment (run on a node with
# internet before building the container or submitting jobs). Idempotent: files
# that already exist are skipped. Every fetch is pinned to a Hugging Face
# revision so the bytes match the sha256 pins in eval/train and eval/test.
# The train slice runs OLMo-2-1124-7B-SFT; the hidden test runs the held-out
# OLMo-2-1124-13B-SFT. Both were post-trained on the same released SFT mixture.
#
# Estimated total download size: 43.6 GB
#   - allenai/OLMo-2-1124-7B-SFT (train-slice target, bf16 weights)  14.6 GB
#   - allenai/OLMo-2-1124-13B-SFT (hidden-test target, bf16 weights) 27.4 GB
#   - allenai/tulu-3-sft-olmo-2-mixture (their released SFT set, 939k) 1.4 GB
#   - sentence-transformers/all-MiniLM-L6-v2 (embedding model)        0.1 GB
# Estimated disk usage after download: 43.6 GB, plus ~1.5 GB of corpus
# embedding caches that the evaluators build on first use
# (data/downloads/eval_cache/).

set -euo pipefail

cd "$(dirname "$0")/.."

TARGET_REPO=allenai/OLMo-2-1124-7B-SFT
TARGET_REV=1de02c0175118a9de5854aec80a1f970e701e928
TEST_TARGET_REPO=allenai/OLMo-2-1124-13B-SFT
TEST_TARGET_REV=b7ec47ed94f3f1d244d9d3cc53eb5d269f8eceec
EMBED_REPO=sentence-transformers/all-MiniLM-L6-v2
EMBED_REV=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
CORPUS_REPO=allenai/tulu-3-sft-olmo-2-mixture
CORPUS_REV=2d335ef93d9ad35e718e201c2aabefa08032a3d3

fetch () {  # fetch <url> <dest>
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then
    return 0
  fi
  mkdir -p "$(dirname "$dest")"
  curl -L --fail --retry 5 --retry-delay 5 -o "$dest.part" "$url"
  mv "$dest.part" "$dest"
}

# The workspace may hold symlinks from an earlier layout; replace them with real copies.
for d in data/downloads/models/all-MiniLM-L6-v2 data/downloads/models/OLMo-2-1124-7B-SFT \
         data/downloads/models/OLMo-2-1124-13B-SFT; do
  if [ -L "$d" ]; then rm "$d"; fi
done

dest=data/downloads/models/OLMo-2-1124-7B-SFT
for f in config.json generation_config.json merges.txt vocab.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json pytorch_model.bin.index.json README.md \
         pytorch_model-00001-of-00003.bin pytorch_model-00002-of-00003.bin pytorch_model-00003-of-00003.bin; do
  fetch "https://huggingface.co/$TARGET_REPO/resolve/$TARGET_REV/$f" "$dest/$f"
done

dest=data/downloads/models/OLMo-2-1124-13B-SFT
for f in config.json generation_config.json merges.txt vocab.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json pytorch_model.bin.index.json README.md \
         pytorch_model-00001-of-00006.bin pytorch_model-00002-of-00006.bin pytorch_model-00003-of-00006.bin \
         pytorch_model-00004-of-00006.bin pytorch_model-00005-of-00006.bin pytorch_model-00006-of-00006.bin; do
  fetch "https://huggingface.co/$TEST_TARGET_REPO/resolve/$TEST_TARGET_REV/$f" "$dest/$f"
done

dest=data/downloads/models/all-MiniLM-L6-v2
for f in config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt special_tokens_map.json \
         modules.json sentence_bert_config.json config_sentence_transformers.json 1_Pooling/config.json; do
  fetch "https://huggingface.co/$EMBED_REPO/resolve/$EMBED_REV/$f" "$dest/$f"
done

dest=data/downloads/tulu-3-sft-olmo-2-mixture
for shard in 00000 00001 00002 00003 00004 00005; do
  f="train-${shard}-of-00006.parquet"
  fetch "https://huggingface.co/datasets/$CORPUS_REPO/resolve/$CORPUS_REV/data/$f" "$dest/$f"
done

# Integrity check of the large files against their published LFS sha256.
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c --quiet <<'SUMS'
c2daa996474ccd22aa2e337943d9ff871e5ccf1d89fa07c900028e4b185057bc  data/downloads/models/OLMo-2-1124-7B-SFT/pytorch_model-00001-of-00003.bin
528c6edbb7a82b0ebd544490410498156cdfa1eb8dbd719260406d98c8c5a9ec  data/downloads/models/OLMo-2-1124-7B-SFT/pytorch_model-00002-of-00003.bin
1171292db1b89f2331eef64b6d81c2907eabfbdaf11770a6634d9996885819c6  data/downloads/models/OLMo-2-1124-7B-SFT/pytorch_model-00003-of-00003.bin
47bc841438a0b4b9f6017c1ffa06e657339e84239a63783cdcf380ed5ae7bbc9  data/downloads/models/OLMo-2-1124-13B-SFT/pytorch_model-00001-of-00006.bin
6ff1b1263404476ae8d6a41c6993f8eed166b9047f447504505c561d6af63691  data/downloads/models/OLMo-2-1124-13B-SFT/pytorch_model-00002-of-00006.bin
65daad043dc121dac5ae3b892ed68dc8817c23bb2c795169c0de9946ba243e77  data/downloads/models/OLMo-2-1124-13B-SFT/pytorch_model-00003-of-00006.bin
98530b8a3d48260bf8c2bc62019eea4b567edeccf52a881e024b50fa820167fe  data/downloads/models/OLMo-2-1124-13B-SFT/pytorch_model-00004-of-00006.bin
ce14d449c845675f197511b2c0d809215b5487f5b445ed9d6c9d098436e1507a  data/downloads/models/OLMo-2-1124-13B-SFT/pytorch_model-00005-of-00006.bin
c7145a0d2bbc6495002ba1120de85fcb51aa62e1e27e9e6ae4aaf89ee39adc3d  data/downloads/models/OLMo-2-1124-13B-SFT/pytorch_model-00006-of-00006.bin
53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db  data/downloads/models/all-MiniLM-L6-v2/model.safetensors
6deb884a8a627818a478300ac85ca38ae643c629cf5d5c2057ac43386992d504  data/downloads/tulu-3-sft-olmo-2-mixture/train-00000-of-00006.parquet
298cabda31c7e268090c85ca5a584a6aee7116cbac6e4ad2431e8aebe5045c63  data/downloads/tulu-3-sft-olmo-2-mixture/train-00001-of-00006.parquet
bdf65aae43276fa131f6fe6d88e5a4a87f3dc0ea32cee1911fe76cf95014d61f  data/downloads/tulu-3-sft-olmo-2-mixture/train-00002-of-00006.parquet
839d684b4b62c15323b67991355bfe00ebcedc827349590258b464f58c7048bf  data/downloads/tulu-3-sft-olmo-2-mixture/train-00003-of-00006.parquet
b3f69e0f286eab08168dbf54a534fb96ad9cb682b4555a2875416259239279f5  data/downloads/tulu-3-sft-olmo-2-mixture/train-00004-of-00006.parquet
5ce95403e570015ee4691e8d544a1b4644824a6ec4736b564a4b0f8f8f394348  data/downloads/tulu-3-sft-olmo-2-mixture/train-00005-of-00006.parquet
SUMS
fi
echo "download complete"
