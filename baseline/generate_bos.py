"""Write the paper's baseline recipe: the beginning-of-sequence prefill alone
(Barbero et al. 2025, Table 1, ``<|endoftext|>``), sampled at temperature 1.

The evaluators always score their own fixed copy of this baseline under the
name ``bos_prefill`` and ignore a ``runs/bos_prefill/`` directory on disk; this
script (like ``scripts/baseline.sh``) only writes the same recipe for reference.

Usage: python baseline/generate_bos.py [runs/bos_prefill]
"""

import json
import sys
from pathlib import Path

RECIPE = {
    "description": "Beginning-of-sequence token only, plain sampling at temperature 1.",
    "arms": [{"share": 1.0, "segments": [{"prefill": "<|endoftext|>", "max_new_tokens": 256}]}],
}

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/bos_prefill")
    out.mkdir(parents=True, exist_ok=True)
    (out / "recipe.json").write_text(json.dumps(RECIPE, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / 'recipe.json'}")
