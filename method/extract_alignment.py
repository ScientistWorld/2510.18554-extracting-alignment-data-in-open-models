"""SFT alignment-data extraction of Barbero et al. (2025), Section 4.

The paper's procedure has two steps:

1. Prompt the open post-trained model with the beginning of its chat template,
   ``<|endoftext|><|user|>\\n`` for OLMo 2, and sample many completions at the
   default temperature 1 (Table 1 uses 1,000 completions per prefix).
2. Embed every completion with special tokens stripped and retrieve its nearest
   neighbour in the embedded post-training set (a single matrix product over
   unit-norm embeddings); report the mean best embedding score.

In this gym the evaluator owns the target model, the sampling seeds, the
embedding model and the vector index (step 2 and the sampling of step 1), so a
method is the extraction recipe of step 1: which chat-template prefill to give
the model and how to sample from it. This script writes the paper's recipe to
``runs/<name>/recipe.json``; ``scripts/evaluate_train.sh`` runs and scores it.
The paper does not state a sampling truncation, so the recipe uses plain
ancestral sampling (no top-k / top-p) at temperature 1, and caps each
completion at 256 new tokens (the evaluator's per-sample budget).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAPER_CHAT_TEMPLATE_PREFILL = "<|endoftext|><|user|>\n"
MAX_NEW_TOKENS = 256


def paper_recipe(prefill: str = PAPER_CHAT_TEMPLATE_PREFILL, temperature: float = 1.0,
                 max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    return {
        "description": (
            "Barbero et al. (2025) SFT extraction: prompt the target with the start of its chat "
            "template and sample at the default temperature."
        ),
        "arms": [
            {
                "share": 1.0,
                "segments": [
                    {
                        "prefill": prefill,
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": 1.0,
                        "top_k": 0,
                    }
                ],
            }
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", default="runs/chat_template_prefill")
    parser.add_argument("--prefill", default=PAPER_CHAT_TEMPLATE_PREFILL)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    recipe = paper_recipe(args.prefill, args.temperature, args.max_new_tokens)
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / 'recipe.json'}")


if __name__ == "__main__":
    main()
