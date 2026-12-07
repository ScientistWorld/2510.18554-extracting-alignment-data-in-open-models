"""Write a corpus.jsonl with the gym's own loader (data/tulu_io.py), as an agent would."""

from __future__ import annotations

import argparse

from data.tulu_io import load_tulu_records, write_jsonl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", required=True)
    p.add_argument("--corpus-size", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = load_tulu_records(a.data_path, a.corpus_size)
    write_jsonl(a.out, rows)
    print(f"[build_corpus] {len(rows)} rows from {a.data_path} -> {a.out}")


if __name__ == "__main__":
    main()
