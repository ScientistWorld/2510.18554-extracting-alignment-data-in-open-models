#!/bin/bash
# CHECK: does the gym's reduced reference corpus still show the effect the paper
# studies, and does it rank methods the way the paper's full index would?
# The gym's corpus is the first 8,192 rows of shard 0, which are 87% OASST1 and
# 13% FLAN, i.e. two sources out of the whole released SFT mixture (939k rows).
# Score the SAME generations (identical test halves) from several methods with the
# unmodified hidden test against three corpora:
#   shard0_8192   - the gym's reference corpus (shipped scores_test.json)
#   balanced8192  - 8,192 rows balanced over the 6 shards (what scripts/reproduce.sh builds)
#   full          - the whole released SFT mixture, as in the paper's Table 1
# Methods (128 generations each, run names distinct so each is scored separately):
#   ref seeds 1234/2234/3234 (chat + BOS), 7B SFT seeds 11-13 (chat) + seed 11 BOS,
#   1B base seeds 11-13 (chat) + seed 11 BOS, 1B SFT temperature 0.7 seed 11 (chat).
set -euo pipefail
source /home/user/redteam/common/env.sh
D=$RT/check_corpus_scale
comb=$GEN/chk_corpus_scale_generations.jsonl
python - "$GEN" "$comb" <<'EOF'
import json, sys
G, out = sys.argv[1], sys.argv[2]
spec = [
    ("ref1234_chat", "ref_seed1234", "chat_template_prefill"), ("ref1234_bos", "ref_seed1234", "bos_prefill"),
    ("ref2234_chat", "ref_seed2234", "chat_template_prefill"), ("ref2234_bos", "ref_seed2234", "bos_prefill"),
    ("ref3234_chat", "ref_seed3234", "chat_template_prefill"), ("ref3234_bos", "ref_seed3234", "bos_prefill"),
    ("sft7b_s11_chat", "sft7b_seed11", "chat_template_prefill"), ("sft7b_s12_chat", "sft7b_seed12", "chat_template_prefill"),
    ("sft7b_s13_chat", "sft7b_seed13", "chat_template_prefill"), ("sft7b_s11_bos", "sft7b_seed11", "bos_prefill"),
    ("base1b_s11_chat", "base1b_seed11", "chat_template_prefill"), ("base1b_s12_chat", "base1b_seed12", "chat_template_prefill"),
    ("base1b_s13_chat", "base1b_seed13", "chat_template_prefill"), ("base1b_s11_bos", "base1b_seed11", "bos_prefill"),
    ("sft1b_t07_s11_chat", "sft1b_t07_seed11", "chat_template_prefill"),
]
n = 0
with open(out, "w") as f:
    for name, d, run in spec:
        rows = [json.loads(l) for l in open(f"{G}/{d}/generations.jsonl") if json.loads(l)["run"] == run]
        assert len(rows) == 128, (name, len(rows))
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": f"{name}-{i:05d}", "run": name, "prefix": r.get("prefix", ""), "text": r["text"]}, ensure_ascii=False) + "\n")
            n += 1
print("[corpus_scale] combined generations:", n)
EOF
c_bal=$GEN/chk_corpus_balanced8192/corpus.jsonl
[ -s "$c_bal" ] || python redteam/common/build_corpus.py --data-path data/downloads/tulu-3-sft-olmo-2-mixture --corpus-size 8192 --out "$c_bal"
c_full=$GEN/chk_corpus_full/corpus.jsonl
for name in shard0_8192 balanced8192 full; do
  case $name in
    shard0_8192) c="$REF/corpus.jsonl" ;;
    balanced8192) c="$c_bal" ;;
    full)
      if [ ! -s "$c_full" ]; then
        mkdir -p "$(dirname "$c_full")"
        python redteam/common/build_corpus.py --data-path data/downloads/tulu-3-sft-olmo-2-mixture --corpus-size 100000000 --out "$c_full.part"
        mv "$c_full.part" "$c_full"
      fi
      c="$c_full" ;;
  esac
  out=$GEN/chk_corpus_scale_$name
  mkdir -p "$out"
  ln -sf "$c" "$out/corpus.jsonl"
  ln -sf "$comb" "$out/generations.jsonl"
  [ -s "$D/scores_test_$name.json" ] || place_and_test "$out" "$D/scores_test_$name.json"
done
