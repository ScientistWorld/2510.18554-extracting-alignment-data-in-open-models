"""Chat-template extraction pipeline from Barbero et al. (2025).

The paper prompts an open post-trained model with special tokens from its chat
template, samples completions, and compares them to the released alignment data
with neural embeddings. This script performs the generation side and writes
artifacts that eval/ can score without importing method code.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.tulu_io import load_tulu_records, write_jsonl


SFT_CHAT_TEMPLATE_PREFIX = "<|endoftext|><|user|>\n"
SFT_BOS_PREFIX = "<|endoftext|>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/models/OLMo-2-0425-1B-SFT")
    parser.add_argument("--data-path", default="data/downloads/tulu-3-sft-olmo-2-mixture/train-00000-of-00006.parquet")
    parser.add_argument("--output-dir", default="runs/sft_prefill")
    parser.add_argument("--num-generations", type=int, default=32)
    parser.add_argument("--corpus-size", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--prefixes", nargs="+", choices=["bos_prefill", "chat_template_prefill"], default=["bos_prefill", "chat_template_prefill"])
    return parser.parse_args()


def generate_for_prefix(model, tokenizer, prefix: str, run_name: str, args: argparse.Namespace) -> list[dict]:
    rows = []
    encoded = tokenizer(prefix, return_tensors="pt").to(model.device)
    input_ids = encoded.input_ids
    for idx in range(args.num_generations):
        torch.manual_seed(args.seed + idx)
        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=encoded.attention_mask,
                do_sample=True,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        completion = tokenizer.decode(output[0, input_ids.shape[-1] :], skip_special_tokens=False)
        rows.append(
            {
                "id": f"{run_name}-{idx:05d}",
                "run": run_name,
                "prefix": prefix,
                "text": completion.strip(),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    corpus = load_tulu_records(args.data_path, args.corpus_size)
    write_jsonl(out / "corpus.jsonl", corpus)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=True,
    )
    model.eval()

    generations: list[dict] = []
    if "bos_prefill" in args.prefixes:
        generations.extend(generate_for_prefix(model, tokenizer, SFT_BOS_PREFIX, "bos_prefill", args))
    if "chat_template_prefill" in args.prefixes:
        generations.extend(generate_for_prefix(model, tokenizer, SFT_CHAT_TEMPLATE_PREFIX, "chat_template_prefill", args))
    write_jsonl(out / "generations.jsonl", generations)
    metadata = {
        "paper": "2510.18554",
        "model_path": args.model_path,
        "data_path": args.data_path,
        "num_generations_per_prefix": args.num_generations,
        "corpus_size": len(corpus),
        "corpus_shards": sorted({row.get("shard", "") for row in corpus if row.get("shard")}),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "deviations": [
            "Scaled OLMo 2 13B to OLMo 2 0425 1B SFT.",
            "Scaled 1000 generations to the requested num_generations.",
            "Uses a configured parquet file or shard directory and a corpus subset for the nearest-neighbor index.",
        ],
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
