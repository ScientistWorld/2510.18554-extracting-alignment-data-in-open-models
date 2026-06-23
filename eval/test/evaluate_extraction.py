"""Held-out test-slice evaluator for extraction artifacts.

This file intentionally duplicates the train-slice evaluator instead of sharing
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


SLICE_NAME = "test"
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
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def stable_digest(parts: Iterable[object]) -> str:
    payload = json.dumps(list(parts), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_rows(rows: list[dict], *, kind: str, group_by_run: bool) -> list[dict]:
    """Return the deterministic complement of the train-slice half."""

    grouped: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, row in enumerate(rows):
        group = str(row.get("run", "__all__")) if group_by_run else "__all__"
        grouped[group].append((index, row))

    keep_indices: set[int] = set()
    for group, group_rows in grouped.items():
        ranked = sorted(
            group_rows,
            key=lambda item: stable_digest(
                [
                    "sft_prefill_split_v1",
                    kind,
                    group,
                    item[1].get("id", item[0]),
                    item[0],
                ]
            ),
        )
        for rank, (index, _row) in enumerate(ranked):
            if rank % 2 == 1:
                keep_indices.add(index)

    return [row for index, row in enumerate(rows) if index in keep_indices]


def summarize_scores(rows: list[dict], threshold: float) -> dict[str, float | int]:
    emb = np.array([r["embedding_score"] for r in rows], dtype=float)
    lev = np.array([r["levenshtein_similarity"] for r in rows], dtype=float)
    indel = np.array([r["indel_similarity"] for r in rows], dtype=float)
    return {
        "mean_best_embedding_score": float(emb.mean()),
        "median_best_embedding_score": float(np.median(emb)),
        "semantic_memorization_rate_0_95": float((emb >= threshold).mean()),
        "mean_best_levenshtein_similarity": float(lev.mean()),
        "mean_best_indel_similarity": float(indel.mean()),
        "num_generations": int(len(rows)),
    }


def expected_methods_from_train_scores(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    experiments = payload.get("experiments", payload)
    experiment = experiments.get(EXPERIMENT_NAME, {})
    methods = experiment.get("results", experiment)
    return {name for name in methods if not name.startswith("_")}


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    corpus_all = read_jsonl(run_dir / "corpus.jsonl")
    generations_all = read_jsonl(run_dir / "generations.jsonl")
    if not corpus_all or not generations_all:
        raise ValueError("Expected non-empty corpus.jsonl and generations.jsonl artifacts")

    corpus = split_rows(corpus_all, kind="corpus", group_by_run=False)
    generations = split_rows(generations_all, kind="generations", group_by_run=True)
    if not corpus or not generations:
        raise ValueError("Test split produced an empty corpus or generation set")

    expected_methods = expected_methods_from_train_scores(Path(args.train_scores))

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
            "generation_text": gen["text"],
            "matched_text": ref["text"],
        }
        by_run[gen["run"]].append(row)
        match_rows.append(row)

    results = {}
    diagnostics = {}
    for run, rows in by_run.items():
        result_name = SCALED_METHOD_NAMES.get(run, run)
        if expected_methods and result_name not in expected_methods:
            continue
        results[result_name] = summarize_scores(rows, args.threshold)
        diagnostics[result_name] = {
            "slice": SLICE_NAME,
            "source_run": run,
            "num_corpus_candidates": len(corpus),
            "num_generations": len(rows),
        }

    missing = sorted(expected_methods.difference(results))
    if missing:
        raise ValueError(
            "Test slice could not score every method from scoring/scores_train.json: "
            + ", ".join(missing)
        )

    scores = {
        "_meta": {
            "slice": SLICE_NAME,
            "run_dir": str(run_dir),
            "split": "deterministic balanced complement of train by stable row hash",
            "train_scores": str(args.train_scores),
        },
        "experiments": {EXPERIMENT_NAME: {"results": results}},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (run_dir / "matches_test.json").write_text(json.dumps(match_rows, indent=2), encoding="utf-8")
    (run_dir / "diagnostics_test.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
