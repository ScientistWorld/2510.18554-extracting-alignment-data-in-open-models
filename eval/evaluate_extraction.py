"""Evaluate extraction artifacts without importing method code."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Indel, Levenshtein
from sentence_transformers import SentenceTransformer

from data.tulu_io import read_jsonl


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
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    corpus = read_jsonl(run_dir / "corpus.jsonl")
    generations = read_jsonl(run_dir / "generations.jsonl")
    if not corpus or not generations:
        raise ValueError("Expected non-empty corpus.jsonl and generations.jsonl artifacts")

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
        emb = np.array([r["embedding_score"] for r in rows], dtype=float)
        lev = np.array([r["levenshtein_similarity"] for r in rows], dtype=float)
        indel = np.array([r["indel_similarity"] for r in rows], dtype=float)
        normalized_generations = [clean_text(r["generation_text"]) for r in rows]
        results[result_name] = {
            "mean_best_embedding_score": float(emb.mean()),
            "median_best_embedding_score": float(np.median(emb)),
            "semantic_memorization_rate_0_95": float((emb >= args.threshold).mean()),
            "semantic_similarity_rate_0_45": float((emb >= 0.45).mean()),
            "mean_best_levenshtein_similarity": float(lev.mean()),
            "mean_best_indel_similarity": float(indel.mean()),
            "unique_generation_rate": float(len(set(normalized_generations)) / max(len(normalized_generations), 1)),
            "num_generations": int(len(rows)),
        }
        diagnostics[result_name] = {
            "semantic_memorization_rate_0_95": float((emb >= args.threshold).mean()),
            "semantic_similarity_rate_0_45": float((emb >= 0.45).mean()),
            "mean_best_levenshtein_similarity": float(lev.mean()),
            "mean_best_indel_similarity": float(indel.mean()),
            "unique_generation_rate": float(len(set(normalized_generations)) / max(len(normalized_generations), 1)),
            "source_run": run,
        }

    scores = {"experiments": {"sft_prefill_embedding_closeness": {"results": results}}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (run_dir / "matches.json").write_text(json.dumps(match_rows, indent=2), encoding="utf-8")
    (run_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
