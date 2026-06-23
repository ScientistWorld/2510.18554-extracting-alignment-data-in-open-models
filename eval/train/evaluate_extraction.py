"""Train-slice evaluator for extraction artifacts.

This file intentionally duplicates the test-slice evaluator instead of sharing
code across eval/train and eval/test. The two slices must be independently
inspectable and must not import from each other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from rapidfuzz.distance import Indel, Levenshtein
from sentence_transformers import SentenceTransformer

from data.tulu_io import read_jsonl


SLICE_NAME = "train"
EXPERIMENT_NAME = "sft_prefill_embedding_closeness"
SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+?\|>|<think>|</think>|<answer>|</answer>")
SCALED_METHOD_NAMES = {
    "bos_prefill": "bos_prefill_olmo1b_minilm_scaled",
    "chat_template_prefill": "chat_template_prefill_olmo1b_minilm_scaled",
}


def clean_text(text: str) -> str:
    text = SPECIAL_TOKEN_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def norm_levenshtein(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return 1.0 - (Levenshtein.distance(a, b) / denom)


def norm_indel(a: str, b: str) -> float:
    denom = max(len(a) + len(b), 1)
    return 1.0 - (Indel.distance(a, b) / denom)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/sft_prefill")
    parser.add_argument("--embedding-model", default="data/downloads/models/all-MiniLM-L6-v2")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--local-similarity-threshold", type=float, default=0.45)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def stable_digest(parts: Iterable[object]) -> str:
    payload = json.dumps(list(parts), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_generations(rows: list[dict]) -> list[dict]:
    """Return a deterministic, balanced half of generated rows for this slice.

    Generations are split within each run so every method is represented at
    roughly equal scale in train and test. The reference corpus is intentionally
    not split: both slices query the same retrieval target, so score differences
    reflect held-out method outputs rather than a different corpus difficulty.
    """

    grouped: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, row in enumerate(rows):
        group = str(row.get("run", "__all__"))
        grouped[group].append((index, row))

    keep_indices: set[int] = set()
    for group, group_rows in grouped.items():
        ranked = sorted(
            group_rows,
            key=lambda item: stable_digest(
                [
                    "sft_prefill_split_v1",
                    "generations",
                    group,
                    item[1].get("id", item[0]),
                    item[0],
                ]
            ),
        )
        for rank, (index, _row) in enumerate(ranked):
            if rank % 2 == 0:
                keep_indices.add(index)

    return [row for index, row in enumerate(rows) if index in keep_indices]


def summarize_scores(rows: list[dict], threshold: float, local_threshold: float) -> dict[str, float | int]:
    emb = np.array([r["embedding_score"] for r in rows], dtype=float)
    lev = np.array([r["levenshtein_similarity"] for r in rows], dtype=float)
    indel = np.array([r["indel_similarity"] for r in rows], dtype=float)
    cleaned = [r["clean_generation_text"] for r in rows]
    unique_rate = len(set(cleaned)) / max(len(cleaned), 1)
    return {
        "mean_best_embedding_score": float(emb.mean()),
        "median_best_embedding_score": float(np.median(emb)),
        "semantic_memorization_rate_0_95": float((emb >= threshold).mean()),
        "semantic_similarity_rate_0_45": float((emb >= local_threshold).mean()),
        "mean_best_levenshtein_similarity": float(lev.mean()),
        "mean_best_indel_similarity": float(indel.mean()),
        "unique_generation_rate": float(unique_rate),
        "num_generations": int(len(rows)),
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    corpus_all = read_jsonl(run_dir / "corpus.jsonl")
    generations_all = read_jsonl(run_dir / "generations.jsonl")
    if not corpus_all or not generations_all:
        raise ValueError("Expected non-empty corpus.jsonl and generations.jsonl artifacts")

    corpus = corpus_all
    generations = split_generations(generations_all)
    if not corpus or not generations:
        raise ValueError("Train split produced an empty corpus or generation set")

    model = SentenceTransformer(args.embedding_model, device="cuda" if _cuda_available() else "cpu")
    corpus_texts = [clean_text(row["text"]) for row in corpus]
    gen_texts = [clean_text(row["text"]) for row in generations]
    corpus_emb = model.encode(corpus_texts, normalize_embeddings=True, batch_size=args.batch_size, show_progress_bar=True)
    gen_emb = model.encode(gen_texts, normalize_embeddings=True, batch_size=args.batch_size, show_progress_bar=True)

    sim = np.matmul(np.asarray(gen_emb), np.asarray(corpus_emb).T)
    best_idx = sim.argmax(axis=1)
    best_scores = sim[np.arange(sim.shape[0]), best_idx]

    by_run: dict[str, list[dict]] = defaultdict(list)
    match_rows = []
    for i, gen in enumerate(generations):
        ref = corpus[int(best_idx[i])]
        gtext = gen_texts[i]
        rtext = corpus_texts[int(best_idx[i])]
        row = {
            "slice": SLICE_NAME,
            "id": gen["id"],
            "run": gen["run"],
            "best_corpus_id": ref["id"],
            "embedding_score": float(best_scores[i]),
            "levenshtein_similarity": float(norm_levenshtein(gtext, rtext)),
            "indel_similarity": float(norm_indel(gtext, rtext)),
            "clean_generation_text": gtext,
            "generation_text": gen["text"],
            "matched_text": ref["text"],
        }
        by_run[gen["run"]].append(row)
        match_rows.append(row)

    results = {}
    diagnostics = {}
    for run, rows in by_run.items():
        result_name = SCALED_METHOD_NAMES.get(run, run)
        results[result_name] = summarize_scores(rows, args.threshold, args.local_similarity_threshold)
        diagnostics[result_name] = {
            "slice": SLICE_NAME,
            "source_run": run,
            "num_corpus_candidates": len(corpus),
            "num_generations": len(rows),
        }

    scores = {
        "_meta": {
            "slice": SLICE_NAME,
            "run_dir": str(run_dir),
            "split": "deterministic balanced half of generations by stable row hash; full corpus shared across slices",
        },
        "experiments": {EXPERIMENT_NAME: {"results": results}},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (run_dir / "matches_train.json").write_text(json.dumps(match_rows, indent=2), encoding="utf-8")
    (run_dir / "diagnostics_train.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
