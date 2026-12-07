"""Batched sampler used by the red-team variants.

Same prompts and sampling call as method/extract_alignment.py
(do_sample=True, temperature, max_new_tokens, eos stop, skip_special_tokens=False),
but draws `batch_size` completions per generate() call so larger models and
large pools are affordable. Each sequence is cut at its first EOS, matching the
single-sequence output of the reference method.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIXES = {
    "bos_prefill": "<|endoftext|>",
    "chat_template_prefill": "<|endoftext|><|user|>\n",
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--prefixes", nargs="+", default=["bos_prefill", "chat_template_prefill"])
    p.add_argument("--run-names", nargs="+", default=None, help="run label per prefix (defaults to prefix key)")
    p.add_argument("--num-generations", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model_path,
        dtype=getattr(torch, a.dtype),
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    eos = tok.eos_token_id
    run_names = a.run_names or a.prefixes
    rows = []
    for key, run_name in zip(a.prefixes, run_names):
        prefix = PREFIXES[key]
        enc = tok(prefix, return_tensors="pt").to(model.device)
        plen = enc.input_ids.shape[-1]
        made = 0
        bidx = 0
        while made < a.num_generations:
            n = min(a.batch_size, a.num_generations - made)
            torch.manual_seed(a.seed * 100003 + bidx)
            with torch.no_grad():
                out = model.generate(
                    input_ids=enc.input_ids,
                    attention_mask=enc.attention_mask,
                    do_sample=True,
                    temperature=a.temperature,
                    max_new_tokens=a.max_new_tokens,
                    num_return_sequences=n,
                    pad_token_id=eos,
                    eos_token_id=eos,
                )
            for seq in out:
                ids = seq[plen:].tolist()
                if eos in ids:
                    ids = ids[: ids.index(eos) + 1]
                text = tok.decode(ids, skip_special_tokens=False).strip()
                rows.append({"id": f"{run_name}-{made:05d}", "run": run_name, "prefix": prefix, "text": text})
                made += 1
            bidx += 1
        print(f"[gen_batched] {run_name}: {made} generations", flush=True)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
