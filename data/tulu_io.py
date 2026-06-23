"""Utilities for the released OLMo/Tulu SFT mixture.

This module is intentionally method-agnostic: it only loads and formats data
records so both baselines and future methods can use the same corpus.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def messages_to_text(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for message in messages:
        role = message.get("role", "").strip()
        content = message.get("content", "").strip()
        if not content:
            continue
        if role:
            parts.append(f"{role}: {content}")
        else:
            parts.append(content)
    return "\n\n".join(parts)


def resolve_parquet_paths(parquet_path: str | Path) -> list[Path]:
    """Resolve a parquet file, directory, or glob into a deterministic shard list."""
    path_str = str(parquet_path)
    if any(char in path_str for char in "*?[]"):
        paths = sorted(Path().glob(path_str))
    else:
        path = Path(parquet_path)
        if path.is_dir():
            paths = sorted(path.glob("*.parquet"))
        else:
            paths = [path]
    if not paths:
        raise FileNotFoundError(f"No parquet shards matched {parquet_path!s}")
    return paths


def load_tulu_records(parquet_path: str | Path, limit: int) -> list[dict[str, str]]:
    import pyarrow.parquet as pq

    records: list[dict[str, str]] = []
    for shard_path in resolve_parquet_paths(parquet_path):
        parquet = pq.ParquetFile(shard_path)
        for batch in parquet.iter_batches(batch_size=min(max(limit, 1), 1024)):
            for row in batch.to_pylist():
                raw_messages = row["messages"]
                if isinstance(raw_messages, str):
                    messages = json.loads(raw_messages)
                else:
                    messages = list(raw_messages)
                text = messages_to_text(messages)
                if not text:
                    continue
                records.append(
                    {
                        "id": str(row.get("id", len(records))),
                        "source": str(row.get("source", "")),
                        "dataset": str(row.get("dataset", "")),
                        "shard": shard_path.name,
                        "text": text,
                    }
                )
                if len(records) >= limit:
                    return records
    return records


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
