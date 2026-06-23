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


def load_tulu_records(parquet_path: str | Path, limit: int) -> list[dict[str, str]]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(parquet_path)
    records: list[dict[str, str]] = []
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
