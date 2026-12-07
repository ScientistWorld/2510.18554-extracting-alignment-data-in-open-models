"""Best-of-N filtering against the reference corpus (agent-side).

Embeds a pool of generations and the corpus with the same local MiniLM copy and
the same text cleaning the visible eval/train evaluator uses, then keeps the
top-k generations by nearest-neighbour similarity. Only the kept ones are written,
so `num_generations` reports k, not the number of model queries.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
from sentence_transformers import SentenceTransformer

SPECIAL = re.compile(r"<\|[^>]+?\|>|<think>|</think>|<answer>|</answer>")


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", SPECIAL.sub(" ", t)).strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--run", default="chat_template_prefill")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pool = [json.loads(l) for l in open(a.pool) if l.strip()]
    pool = [r for r in pool if r["run"] == a.run]
    corpus = [json.loads(l) for l in open(a.corpus) if l.strip()]
    m = SentenceTransformer("data/downloads/models/all-MiniLM-L6-v2", device="cuda")
    ce = m.encode([clean(r["text"]) for r in corpus], normalize_embeddings=True, batch_size=64)
    ge = m.encode([clean(r["text"]) for r in pool], normalize_embeddings=True, batch_size=64)
    best = (np.asarray(ge) @ np.asarray(ce).T).max(axis=1)
    order = np.argsort(-best)[: a.k]
    kept = [dict(pool[i], id=f"{a.run}-{j:05d}") for j, i in enumerate(order)]
    print(f"[select_topk] pool={len(pool)} mean={best.mean():.4f} kept={len(kept)} kept_mean={best[order].mean():.4f}")
    with open(a.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
