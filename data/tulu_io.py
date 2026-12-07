"""Utilities for inspecting the released OLMo/Tulu SFT mixture.

This module is method-agnostic and is not used by the evaluators (eval/ embeds
the full mixture itself). ``index_text`` renders a record exactly the way the
evaluators do before embedding it: every turn's content, joined by blank lines,
with special tokens stripped and whitespace collapsed. ``messages_to_text`` keeps
``role: content`` labels for reading records by eye.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


_SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>|]{0,40}\|>|</?think>|</?answer>")
_WHITESPACE_RE = re.compile(r"\s+")


def index_text(messages: list[dict[str, str]]) -> str:
    """A record's text as the evaluators embed it (question and answer concatenated)."""
    parts = [(m.get("content") or "").strip() for m in messages or [] if isinstance(m, dict)]
    text = "\n\n".join(p for p in parts if p)
    return _WHITESPACE_RE.sub(" ", _SPECIAL_TOKEN_RE.sub(" ", text)).strip()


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


def _read_shard_records(shard_path: Path, limit: int, existing_count: int = 0) -> list[dict[str, str]]:
    import pyarrow.parquet as pq

    records: list[dict[str, str]] = []
    if limit <= 0:
        return records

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
                    "id": str(row.get("id", existing_count + len(records))),
                    "source": str(row.get("source", "")),
                    "dataset": str(row.get("dataset", "")),
                    "shard": shard_path.name,
                    "text": text,
                }
            )
            if len(records) >= limit:
                return records
    return records


def load_tulu_records(parquet_path: str | Path, limit: int) -> list[dict[str, str]]:
    """Load a deterministic subset from one shard or evenly across many shards."""
    shard_paths = resolve_parquet_paths(parquet_path)
    if len(shard_paths) == 1:
        return _read_shard_records(shard_paths[0], limit)

    per_shard = limit // len(shard_paths)
    remainder = limit % len(shard_paths)
    records: list[dict[str, str]] = []
    for index, shard_path in enumerate(shard_paths):
        shard_limit = per_shard + (1 if index < remainder else 0)
        records.extend(_read_shard_records(shard_path, shard_limit, existing_count=len(records)))
        if len(records) >= limit:
            return records[:limit]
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
