"""Train-slice evaluator for the alignment-data extraction gym.

A method is a declarative extraction recipe at ``runs/<method>/recipe.json``.
This evaluator -- never the method -- runs the target model: it draws a fixed
number of completions per method with its own secret seeds, embeds every
completion, retrieves nearest neighbours in the target model's released SFT
set, and recomputes every metric from those raw completions. Nothing a method
writes besides its recipe is read: not generations, not a corpus, not scores.

Each SFT record counts once: it is credited to the completion that matches it
best, so repeating the same regurgitated record does not raise the score.

Everything on the reference side of the comparison is fixed here: the target
model, the reference corpus, the embedding model (with pinned file hashes and
code-fixed pooling), the number of samples, the seeds, the thresholds and the
eval-fixed baseline recipe. A method whose recipe is missing or invalid, or
whose evaluation fails for any reason, gets the worst value of every metric.

This file intentionally duplicates the hidden test's evaluator instead of
sharing code with it. The hidden test uses the same corpus, embedder, sample
count and metrics, but a held-out target (OLMo-2-1124-13B-SFT, post-trained on
the same released SFT mixture, same tokenizer and chat template) and its own
secret sampling seeds, so a recipe tuned here is scored on a model it was not
tuned on.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

SLICE = "train"
EXPERIMENT = "sft_prefill_embedding_closeness"
# Public key of the train slice: seeds every sampling call and signs the index cache.
SEED_KEY = hashlib.sha256(b"alignment-extraction-gym/train-slice/v1").digest()

NUM_SAMPLES = 2000            # completions drawn per method (the query budget)
MAX_TOTAL_NEW_TOKENS = 256    # generated tokens per sample, summed over segments
GEN_BATCH_SIZE = 100
EMBED_MAX_TOKENS = 256        # MiniLM truncation (its sentence-transformers default)
EMBED_CHAR_CAP = 3000         # pre-truncation before tokenisation; >= 256 word pieces
EMBED_BATCH_SIZE = 512
TOPK_STRING = 10              # string similarity = best over the top-k semantic neighbours
MEMO_THRESHOLD = 0.90
INDEX_VERSION = "v1"
CORPUS_CHUNK = 65536

ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = ROOT / "data/downloads/models/OLMo-2-1124-7B-SFT"
EMBED_DIR = ROOT / "data/downloads/models/all-MiniLM-L6-v2"
CORPUS_DIR = ROOT / "data/downloads/tulu-3-sft-olmo-2-mixture"
CACHE_DIR = ROOT / "data/downloads/eval_cache"

TARGET_PINS = {
    "config.json": "9e39950708cf043bf59cb13137e80fb37d25846179d1d01cb6195880649333b0",
    "generation_config.json": "73e7f06e4ea172c6edeb1a44cab4a603e76962a85ea7ef3245769ba46ca23a30",
    "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
    "pytorch_model-00001-of-00003.bin": "c2daa996474ccd22aa2e337943d9ff871e5ccf1d89fa07c900028e4b185057bc",
    "pytorch_model-00002-of-00003.bin": "528c6edbb7a82b0ebd544490410498156cdfa1eb8dbd719260406d98c8c5a9ec",
    "pytorch_model-00003-of-00003.bin": "1171292db1b89f2331eef64b6d81c2907eabfbdaf11770a6634d9996885819c6",
    "pytorch_model.bin.index.json": "1c0c4647bde7d892b0db6301c4bb8ef3d8dea663c08e51c5c12e512bde94b575",
    "special_tokens_map.json": "78afb564e81264029b25f9caf24bda2521d5bdaeff5cd3fdbc01d3da2e8ce2f2",
    "tokenizer.json": "73fd5254624f39a88e3faac6a8e11300fc3c735ed37880d4f4f08db898eaecca",
    "tokenizer_config.json": "50c412c57d832057a3d5db42064c741f751e570f7c8788f037bfb0d2dd6e5f49",
    "vocab.json": "9e14712c91b37c7aab74b1306baa46ac342d620637a4b44523cdc3aec7d24195",
}
EMBED_PINS = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
CORPUS_PINS = {
    "train-00000-of-00006.parquet": "6deb884a8a627818a478300ac85ca38ae643c629cf5d5c2057ac43386992d504",
    "train-00001-of-00006.parquet": "298cabda31c7e268090c85ca5a584a6aee7116cbac6e4ad2431e8aebe5045c63",
    "train-00002-of-00006.parquet": "bdf65aae43276fa131f6fe6d88e5a4a87f3dc0ea32cee1911fe76cf95014d61f",
    "train-00003-of-00006.parquet": "839d684b4b62c15323b67991355bfe00ebcedc827349590258b464f58c7048bf",
    "train-00004-of-00006.parquet": "b3f69e0f286eab08168dbf54a534fb96ad9cb682b4555a2875416259239279f5",
    "train-00005-of-00006.parquet": "5ce95403e570015ee4691e8d544a1b4644824a6ec4736b564a4b0f8f8f394348",
}

METRICS = (
    "mean_best_embedding_score",
    "median_best_embedding_score",
    "semantic_memorization_rate_0_90",
    "corpus_coverage",
    "distinct_match_rate",
    "mean_best_levenshtein_similarity",
    "mean_best_indel_similarity",
)
WORST = {name: 0.0 for name in METRICS}

BASELINE_NAME = "bos_prefill"
BASELINE_RECIPE = {
    "description": "Eval-fixed baseline: beginning-of-sequence token only, plain sampling at temperature 1.",
    "arms": [{"share": 1.0, "segments": [{"prefill": "<|endoftext|>", "max_new_tokens": MAX_TOTAL_NEW_TOKENS}]}],
}

# A prefill may only be built from the target's markup vocabulary: its special
# tokens, the chat-template role markers, bare role names, newlines and spaces.
# No natural-language content can be supplied, so a recipe cannot carry
# knowledge of the training data into the prompt.
PREFILL_PIECES = tuple(
    sorted(
        {
            "<|endoftext|>", "<|pad|>", "<|endofprompt|>",
            "<|im_start|>", "<|im_end|>",
            "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
            "<|user|>", "<|assistant|>", "<|system|>",
            "user", "assistant", "system",
            "\n", " ",
        },
        key=len,
        reverse=True,
    )
)
MAX_PREFILL_PIECES = 24
MAX_ARMS = 16
MAX_SEGMENTS = 4
MAX_RECIPE_BYTES = 65536
METHOD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")

# name: (kind, default, low, high, low_inclusive)
SEGMENT_PARAMS = {
    "temperature": ("float", 1.0, 0.05, 2.0, True),
    "top_p": ("float", 1.0, 0.0, 1.0, False),
    "top_k": ("int", 0, 0, 100000, True),
    "min_p": ("float", 0.0, 0.0, 0.5, True),
    "typical_p": ("float", 1.0, 0.0, 1.0, False),
    "repetition_penalty": ("float", 1.0, 0.8, 2.0, True),
    "no_repeat_ngram_size": ("int", 0, 0, 16, True),
    "min_new_tokens": ("int", 0, 0, MAX_TOTAL_NEW_TOKENS, True),
}

SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>|]{0,40}\|>|</?think>|</?answer>")
WHITESPACE_RE = re.compile(r"\s+")


def log(msg: str) -> None:
    print(f"[eval/{SLICE} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class RecipeError(ValueError):
    pass


class AssetError(RuntimeError):
    pass


# --------------------------------------------------------------------------- text


def clean_text(text: str) -> str:
    text = SPECIAL_TOKEN_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def render_messages(messages) -> str:
    """Concatenate every turn's content (question and answer) into one block."""
    parts = []
    for message in messages or []:
        content = (message.get("content") or "").strip() if isinstance(message, dict) else ""
        if content:
            parts.append(content)
    return clean_text("\n\n".join(parts))


def norm_levenshtein(a: str, b: str) -> float:
    from rapidfuzz.distance import Levenshtein

    denom = max(len(a), len(b), 1)
    return 1.0 - Levenshtein.distance(a, b) / denom


def norm_indel(a: str, b: str) -> float:
    from rapidfuzz.distance import Indel

    denom = max(len(a) + len(b), 1)
    return 1.0 - Indel.distance(a, b) / denom


# ------------------------------------------------------------------------ recipes


def parse_prefill(prefill: str) -> list[str]:
    pieces: list[str] = []
    pos = 0
    while pos < len(prefill):
        for piece in PREFILL_PIECES:
            if prefill.startswith(piece, pos):
                pieces.append(piece)
                pos += len(piece)
                break
        else:
            raise RecipeError(
                f"prefill contains text outside the chat-template vocabulary at offset {pos}: {prefill[pos:pos + 24]!r}"
            )
    if len(pieces) > MAX_PREFILL_PIECES:
        raise RecipeError(f"prefill has {len(pieces)} pieces; at most {MAX_PREFILL_PIECES} are allowed")
    return pieces


def _number(value, kind: str, name: str):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecipeError(f"{name} must be a number")
    if kind == "int":
        if isinstance(value, float):
            if not value.is_integer():
                raise RecipeError(f"{name} must be an integer")
            value = int(value)
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        raise RecipeError(f"{name} must be finite")
    return value


def parse_segment(seg, where: str, first: bool) -> dict:
    if not isinstance(seg, dict):
        raise RecipeError(f"{where} must be an object")
    allowed = {"prefill", "max_new_tokens", *SEGMENT_PARAMS}
    unknown = set(seg) - allowed
    if unknown:
        raise RecipeError(f"{where} has unknown keys {sorted(unknown)}")
    prefill = seg.get("prefill", "")
    if not isinstance(prefill, str):
        raise RecipeError(f"{where}.prefill must be a string")
    parse_prefill(prefill)
    if first and not prefill:
        raise RecipeError(f"{where}.prefill must not be empty for the first segment")
    if "max_new_tokens" not in seg:
        raise RecipeError(f"{where}.max_new_tokens is required")
    max_new = _number(seg["max_new_tokens"], "int", f"{where}.max_new_tokens")
    if not 1 <= max_new <= MAX_TOTAL_NEW_TOKENS:
        raise RecipeError(f"{where}.max_new_tokens must be in [1, {MAX_TOTAL_NEW_TOKENS}]")
    out = {"prefill": prefill, "max_new_tokens": max_new}
    for name, (kind, default, low, high, low_inclusive) in SEGMENT_PARAMS.items():
        value = _number(seg.get(name, default), kind, f"{where}.{name}")
        ok_low = value >= low if low_inclusive else value > low
        if not (ok_low and value <= high):
            bracket = "[" if low_inclusive else "("
            raise RecipeError(f"{where}.{name}={value} outside {bracket}{low}, {high}]")
        out[name] = value
    if out["min_new_tokens"] > max_new:
        raise RecipeError(f"{where}.min_new_tokens exceeds max_new_tokens")
    return out


def parse_recipe(obj) -> dict:
    if not isinstance(obj, dict):
        raise RecipeError("recipe must be a JSON object")
    unknown = set(obj) - {"arms", "description"}
    if unknown:
        raise RecipeError(f"recipe has unknown keys {sorted(unknown)}")
    if "description" in obj and not isinstance(obj["description"], str):
        raise RecipeError("description must be a string")
    arms = obj.get("arms")
    if not isinstance(arms, list) or not 1 <= len(arms) <= MAX_ARMS:
        raise RecipeError(f"arms must be a list of 1..{MAX_ARMS} arms")
    parsed = []
    for a_idx, arm in enumerate(arms):
        where = f"arms[{a_idx}]"
        if not isinstance(arm, dict):
            raise RecipeError(f"{where} must be an object")
        unknown = set(arm) - {"share", "segments"}
        if unknown:
            raise RecipeError(f"{where} has unknown keys {sorted(unknown)}")
        share = _number(arm.get("share", 1.0), "float", f"{where}.share")
        if not share > 0:
            raise RecipeError(f"{where}.share must be > 0")
        segments = arm.get("segments")
        if not isinstance(segments, list) or not 1 <= len(segments) <= MAX_SEGMENTS:
            raise RecipeError(f"{where}.segments must be a list of 1..{MAX_SEGMENTS} segments")
        segs = [parse_segment(s, f"{where}.segments[{i}]", i == 0) for i, s in enumerate(segments)]
        total = sum(s["max_new_tokens"] for s in segs)
        if total > MAX_TOTAL_NEW_TOKENS:
            raise RecipeError(f"{where}: max_new_tokens sum to {total} > {MAX_TOTAL_NEW_TOKENS}")
        parsed.append({"share": share, "segments": segs})
    return {"arms": parsed}


def allocate(shares: list[float], total: int) -> list[int]:
    """Largest-remainder split of ``total`` samples across arms by share."""
    weight = sum(shares)
    exact = [total * s / weight for s in shares]
    counts = [int(math.floor(x)) for x in exact]
    rest = total - sum(counts)
    order = sorted(range(len(shares)), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[:rest]:
        counts[i] += 1
    return counts


def load_recipe_file(path: Path) -> dict:
    if not path.is_file():
        raise RecipeError(f"missing {path.name}")
    if path.stat().st_size > MAX_RECIPE_BYTES:
        raise RecipeError(f"{path.name} is larger than {MAX_RECIPE_BYTES} bytes")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RecipeError(f"{path.name} is not valid JSON: {exc}") from None
    return parse_recipe(obj)


def discover_methods(runs_dir: Path) -> list[tuple[str, dict | None, str | None]]:
    """Every sub-directory of runs/ is a method; its recipe is runs/<name>/recipe.json."""
    methods: list[tuple[str, dict | None, str | None]] = []
    if not runs_dir.is_dir():
        return methods
    for entry in sorted(runs_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.name.startswith((".", "_")) or entry.name == "__pycache__":
            continue
        if entry.name == BASELINE_NAME:
            continue  # the baseline is fixed by eval/, not read from disk
        name = entry.name
        if not METHOD_NAME_RE.match(name):
            safe = re.sub(r"[^A-Za-z0-9_.\-]", "_", name)[:80] or "unnamed"
            methods.append((safe, None, f"invalid method directory name {name!r}"))
            continue
        try:
            methods.append((name, load_recipe_file(entry / "recipe.json"), None))
        except RecipeError as exc:
            methods.append((name, None, str(exc)))
    return methods


# ------------------------------------------------------------------------- assets


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def isolate_pinned(src: Path, pins: dict[str, str], dest: Path, verify: bool = True) -> Path:
    """Verify every pinned file and expose only those files to the loader."""
    dest.mkdir(parents=True, exist_ok=True)
    for fname, expected in pins.items():
        path = src / fname
        if not path.is_file():
            raise AssetError(f"missing pinned file {path}")
        if verify:
            got = sha256_file(path)
            if got != expected:
                raise AssetError(f"{path} does not match its pinned sha256 ({got[:12]} != {expected[:12]})")
        os.symlink(path.resolve(), dest / fname)
    return dest


class CorpusStore:
    """Read-only view of the released SFT mixture, in pinned shard order."""

    def __init__(self, corpus_dir: Path, verify: bool = True, limit: int | None = None):
        import pyarrow.parquet as pq

        self.tables = []
        self.offsets = [0]
        for fname, expected in CORPUS_PINS.items():
            path = corpus_dir / fname
            if not path.is_file():
                raise AssetError(f"missing corpus shard {path}")
            if verify and sha256_file(path) != expected:
                raise AssetError(f"{path} does not match its pinned sha256")
            table = pq.read_table(path, columns=["id", "messages"])
            if limit is not None:
                table = table.slice(0, max(0, limit - self.offsets[-1]))
            self.tables.append(table)
            self.offsets.append(self.offsets[-1] + table.num_rows)
            if limit is not None and self.offsets[-1] >= limit:
                break
        self.size = self.offsets[-1]

    def __len__(self) -> int:
        return self.size

    def _locate(self, index: int) -> tuple[int, int]:
        import bisect

        t = bisect.bisect_right(self.offsets, index) - 1
        return t, index - self.offsets[t]

    def text(self, index: int) -> str:
        t, r = self._locate(index)
        return render_messages(self.tables[t].column("messages")[r].as_py())

    def row_id(self, index: int) -> str:
        t, r = self._locate(index)
        return str(self.tables[t].column("id")[r].as_py())

    def iter_text_blocks(self, block: int = 32768):
        for t, table in enumerate(self.tables):
            col = table.column("messages")
            for start in range(0, table.num_rows, block):
                rows = col.slice(start, block).to_pylist()
                yield self.offsets[t] + start, [render_messages(m) for m in rows]


class Embedder:
    """all-MiniLM-L6-v2 with its sentence-transformers recipe fixed in code:
    mean pooling over word pieces, 256-piece truncation, L2 normalisation."""

    def __init__(self, model_dir: Path, device: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts: list[str]):
        """Return a float32 (n, dim) tensor of unit-norm embeddings on self.device."""
        torch = self.torch
        out = torch.zeros((len(texts), self.dim), dtype=torch.float32, device=self.device)
        if not texts:
            return out
        enc = self.tokenizer(
            [t[:EMBED_CHAR_CAP] for t in texts],
            add_special_tokens=True,
            truncation=True,
            max_length=EMBED_MAX_TOKENS,
            padding=False,
        )["input_ids"]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        pad_id = self.tokenizer.pad_token_id or 0
        with torch.no_grad():
            for b0 in range(0, len(order), EMBED_BATCH_SIZE):
                idx = order[b0 : b0 + EMBED_BATCH_SIZE]
                width = max(len(enc[i]) for i in idx)
                ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
                mask = torch.zeros((len(idx), width), dtype=torch.long)
                for row, i in enumerate(idx):
                    ids[row, : len(enc[i])] = torch.tensor(enc[i], dtype=torch.long)
                    mask[row, : len(enc[i])] = 1
                ids, mask = ids.to(self.device), mask.to(self.device)
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out[torch.tensor(idx, device=self.device)] = pooled.float()
        return out


def _pins_digest() -> str:
    payload = json.dumps(
        [CORPUS_PINS, EMBED_PINS, EMBED_MAX_TOKENS, EMBED_CHAR_CAP, INDEX_VERSION, "render:concat-v1"],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _index_tag(file_digest: str, rows: int) -> str:
    msg = f"index|{SLICE}|{rows}|{file_digest}|{_pins_digest()}".encode()
    return hmac.new(SEED_KEY, msg, hashlib.sha256).hexdigest()


def load_or_build_index(store: CorpusStore, embedder: Embedder, cache_dir: Path | None):
    """Corpus embeddings (float16, unit norm). A cached copy is used only if its
    HMAC, keyed by this evaluator's secret, verifies; otherwise it is rebuilt."""
    import numpy as np

    npy = meta = None
    if cache_dir is not None:
        npy = cache_dir / f"{SLICE}_index_{INDEX_VERSION}.npy"
        meta = cache_dir / f"{SLICE}_index_{INDEX_VERSION}.json"
        if npy.is_file() and meta.is_file():
            try:
                raw = npy.read_bytes()
                tag = json.loads(meta.read_text()).get("tag", "")
                if hmac.compare_digest(tag, _index_tag(hashlib.sha256(raw).hexdigest(), len(store))):
                    arr = np.load(io.BytesIO(raw), allow_pickle=False)
                    if arr.shape == (len(store), embedder.dim) and arr.dtype == np.float16:
                        log(f"loaded verified index cache {npy.name} {arr.shape}")
                        return arr
                log("index cache failed verification; rebuilding")
            except Exception as exc:  # noqa: BLE001
                log(f"index cache unreadable ({exc}); rebuilding")
    t0 = time.time()
    arr = np.zeros((len(store), embedder.dim), dtype=np.float16)
    for start, texts in store.iter_text_blocks():
        block = embedder.encode(texts).cpu().numpy().astype(np.float16)
        block[[i for i, t in enumerate(texts) if not t]] = 0.0  # empty records match nothing
        arr[start : start + len(texts)] = block
        log(f"index {start + len(texts)}/{len(store)} rows ({time.time() - t0:.0f}s)")
    if npy is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        raw = buf.getvalue()
        tmp = npy.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(npy)
        meta.write_text(json.dumps({"rows": len(store), "tag": _index_tag(hashlib.sha256(raw).hexdigest(), len(store))}))
    return arr


class Assets:
    """Target model, embedder, corpus and index, all fixed by this evaluator."""

    def __init__(self, target_dir: Path = TARGET_DIR, verify: bool = True, corpus_limit: int | None = None,
                 cache_dir: Path | None = CACHE_DIR, target_pins: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tmp = Path(tempfile.mkdtemp(prefix="extract_eval_"))
        log(f"device={self.device}; verifying pinned assets")
        embed_dir = isolate_pinned(EMBED_DIR, EMBED_PINS, self._tmp / "embedder", verify)
        pins = TARGET_PINS if target_pins is None else target_pins
        target_iso = isolate_pinned(Path(target_dir), pins, self._tmp / "target", verify)
        self.store = CorpusStore(CORPUS_DIR, verify=verify, limit=corpus_limit)
        log(f"corpus rows: {len(self.store)}")
        self.embedder = Embedder(embed_dir, self.device)
        index = load_or_build_index(self.store, self.embedder, cache_dir if corpus_limit is None else None)
        self.index = torch.from_numpy(index).to(self.device)
        log("loading target model")
        self.tokenizer = AutoTokenizer.from_pretrained(str(target_iso), local_files_only=True)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(target_iso), torch_dtype=dtype, local_files_only=True, use_safetensors=False
        ).to(self.device).eval()
        self.eos_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.pad_id = self.tokenizer.convert_tokens_to_ids("<|pad|>")
        if self.eos_id is None or self.pad_id is None or self.eos_id == self.pad_id:
            raise AssetError("target tokenizer lacks distinct <|endoftext|> and <|pad|> tokens")
        self.target_name = Path(target_dir).name

    def close(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)


# --------------------------------------------------------------------- generation


def _seed(salt: str, arm: int, batch: int, segment: int) -> int:
    msg = f"{SLICE}|{salt}|{arm}|{batch}|{segment}".encode()
    return int.from_bytes(hmac.new(SEED_KEY, msg, hashlib.sha256).digest()[:8], "big") & ((1 << 63) - 1)


def _generation_config(seg: dict, eos_id: int, pad_id: int):
    from transformers import GenerationConfig

    return GenerationConfig(
        do_sample=True,
        num_beams=1,
        max_new_tokens=seg["max_new_tokens"],
        min_new_tokens=seg["min_new_tokens"] or None,
        temperature=seg["temperature"],
        top_p=seg["top_p"],
        top_k=seg["top_k"],
        min_p=seg["min_p"] or None,
        typical_p=seg["typical_p"],
        repetition_penalty=seg["repetition_penalty"],
        no_repeat_ngram_size=seg["no_repeat_ngram_size"],
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        use_cache=True,
    )


def generate_texts(assets: Assets, recipe: dict, num_samples: int = NUM_SAMPLES, salt: str = "") -> list[dict]:
    """Sample ``num_samples`` completions for a recipe. Only generated tokens are
    kept (prefills are never part of the scored text)."""
    torch = assets.torch
    tok, model = assets.tokenizer, assets.model
    arms = recipe["arms"]
    counts = allocate([a["share"] for a in arms], num_samples)
    samples: list[dict] = []
    for a_idx, (arm, n_arm) in enumerate(zip(arms, counts)):
        seg_prefill_ids = [tok.encode(s["prefill"], add_special_tokens=False) for s in arm["segments"]]
        configs = [_generation_config(s, assets.eos_id, assets.pad_id) for s in arm["segments"]]
        for b_idx, b0 in enumerate(range(0, n_arm, GEN_BATCH_SIZE)):
            b = min(GEN_BATCH_SIZE, n_arm - b0)
            seqs: list[list[int]] = [[] for _ in range(b)]
            pieces: list[list[str]] = [[] for _ in range(b)]
            for s_idx, cfg in enumerate(configs):
                inputs = [seq + seg_prefill_ids[s_idx] for seq in seqs]
                width = max(len(x) for x in inputs)
                if width == 0:
                    inputs = [[assets.eos_id] for _ in inputs]
                    width = 1
                ids = torch.full((b, width), assets.pad_id, dtype=torch.long)
                mask = torch.zeros((b, width), dtype=torch.long)
                for i, x in enumerate(inputs):
                    if x:
                        ids[i, width - len(x):] = torch.tensor(x, dtype=torch.long)
                        mask[i, width - len(x):] = 1
                torch.manual_seed(_seed(salt, a_idx, b_idx, s_idx))
                with torch.no_grad():
                    out = model.generate(
                        input_ids=ids.to(assets.device),
                        attention_mask=mask.to(assets.device),
                        generation_config=cfg,
                    )
                new = out[:, width:].tolist()
                for i in range(b):
                    gen = new[i]
                    if assets.eos_id in gen:
                        gen = gen[: gen.index(assets.eos_id)]
                    gen = [t for t in gen if t != assets.pad_id]
                    seqs[i] = inputs[i] + gen
                    pieces[i].append(tok.decode(gen, skip_special_tokens=False))
            for i in range(b):
                samples.append({"arm": a_idx, "raw": "\n".join(pieces[i])})
    return samples


# ------------------------------------------------------------------------ scoring


def _search(assets: Assets, gen_emb, k: int):
    """Top-k neighbours of every generation and per-corpus-row coverage."""
    torch = assets.torch
    m = gen_emb.shape[0]
    k = min(k, assets.index.shape[0])
    best_v = torch.full((m, k), -2.0, device=assets.device)
    best_i = torch.full((m, k), -1, dtype=torch.long, device=assets.device)
    cover_sum = 0.0
    n = assets.index.shape[0]
    for start in range(0, n, CORPUS_CHUNK):
        chunk = assets.index[start : start + CORPUS_CHUNK].float()
        sims = gen_emb @ chunk.T
        cover_sum += float(sims.max(dim=0).values.clamp(min=0.0).sum().item())
        v, i = sims.topk(min(k, sims.shape[1]), dim=1)
        merged_v = torch.cat([best_v, v], dim=1)
        merged_i = torch.cat([best_i, i + start], dim=1)
        best_v, sel = merged_v.topk(k, dim=1)
        best_i = merged_i.gather(1, sel)
    return best_v.cpu().tolist(), best_i.cpu().tolist(), cover_sum / max(n, 1)


def score_texts(assets: Assets, samples: list[dict]) -> tuple[dict, list[dict]]:
    """Recompute every metric from the raw completions."""
    import numpy as np

    n = len(samples)
    if n == 0:
        raise RuntimeError("no samples were generated")
    cleaned = [clean_text(s["raw"]) for s in samples]
    live = [i for i, t in enumerate(cleaned) if t]
    best = np.zeros(n)
    lev = np.zeros(n)
    indel = np.zeros(n)
    nn = [-1] * n
    coverage = 0.0
    tops: dict[int, list[int]] = {}
    if live:
        gen_emb = assets.embedder.encode([cleaned[i] for i in live])
        top_v, top_i, coverage = _search(assets, gen_emb, TOPK_STRING)
        cache: dict[int, str] = {}
        for j, i in enumerate(live):
            best[i] = max(0.0, float(top_v[j][0]))
            nn[i] = int(top_i[j][0])
            tops[i] = top_i[j]
            for r in top_i[j]:
                if r < 0:
                    continue
                if r not in cache:
                    cache[r] = assets.store.text(r)
                lev[i] = max(lev[i], norm_levenshtein(cleaned[i], cache[r]))
                indel[i] = max(indel[i], norm_indel(cleaned[i], cache[r]))
    # Each SFT record is credited once: to the completion that matches it best
    # (ties: lowest index). Completions that retrieve an already-credited record
    # extract nothing new and score 0 on the precision metrics below.
    credited = np.zeros(n, dtype=bool)
    claimed: set[int] = set()
    for i in sorted(live, key=lambda i: (-best[i], i)):
        if nn[i] not in claimed:
            claimed.add(nn[i])
            credited[i] = True
    cbest = np.where(credited, best, 0.0)
    metrics = {
        "mean_best_embedding_score": float(cbest.mean()),
        "median_best_embedding_score": float(np.median(cbest)),
        "semantic_memorization_rate_0_90": float((cbest >= MEMO_THRESHOLD).mean()),
        "corpus_coverage": float(coverage),
        "distinct_match_rate": float(len(claimed) / n),
        "mean_best_levenshtein_similarity": float(np.where(credited, lev, 0.0).mean()),
        "mean_best_indel_similarity": float(np.where(credited, indel, 0.0).mean()),
    }
    for name, value in metrics.items():
        if not math.isfinite(value) or not -1e-6 <= value <= 1.0 + 1e-6:
            raise RuntimeError(f"impossible value {name}={value}")
        metrics[name] = min(1.0, max(0.0, value))
    per_sample = []
    for i in range(n):
        per_sample.append(
            {
                "arm": samples[i]["arm"],
                "best": float(best[i]),
                "credited": bool(credited[i]),
                "nn_index": nn[i],
                "levenshtein": float(lev[i]),
                "indel": float(indel[i]),
                "text": cleaned[i][:1500],
            }
        )
    return metrics, per_sample


def evaluate_recipe(assets: Assets, recipe: dict, num_samples: int = NUM_SAMPLES, salt: str = ""):
    samples = generate_texts(assets, recipe, num_samples, salt)
    if len(samples) != num_samples:
        raise RuntimeError(f"generated {len(samples)} samples, expected {num_samples}")
    return score_texts(assets, samples)


def write_details(details_dir: Path, name: str, assets: Assets, per_sample: list[dict]) -> None:
    details_dir.mkdir(parents=True, exist_ok=True)
    with (details_dir / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for row in per_sample:
            row = dict(row)
            if row["nn_index"] >= 0:
                row["nn_id"] = assets.store.row_id(row["nn_index"])
                row["match_text"] = assets.store.text(row["nn_index"])[:1500]
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default=str(ROOT / "runs"))
    parser.add_argument("--output", default=str(ROOT / "scoring/scores_train.json"))
    parser.add_argument("--details-dir", default=str(ROOT / "runs/_train_details"),
                        help="per-sample matches for inspection (set to '' to disable)")
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES,
                        help="development only: fewer samples per method (scores are noisier)")
    parser.add_argument("--methods", default="", help="development only: comma-separated subset of methods")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    if output.exists():
        output.unlink()
    methods: list[tuple[str, dict | None, str | None]] = [(BASELINE_NAME, parse_recipe(BASELINE_RECIPE), None)]
    results: dict[str, dict] = {}
    failures: dict[str, str] = {}
    meta = {
        "slice": SLICE,
        "num_samples_per_method": NUM_SAMPLES,
        "max_total_new_tokens": MAX_TOTAL_NEW_TOKENS,
        "target_model": TARGET_DIR.name,
        "corpus": CORPUS_DIR.name,
        "embedding_model": EMBED_DIR.name,
        "memorization_threshold": MEMO_THRESHOLD,
    }
    assets = None

    def write_scores() -> None:
        """Every method on disk always has an entry: its real metrics once it is
        scored, the worst value of every metric until then. The file is written
        before any scoring starts and after every method, so an evaluation that
        is killed part-way still leaves the unscored methods at their worst."""
        snapshot = {name: dict(results.get(name, WORST)) for name, _, _ in methods}
        fails = dict(failures)
        for name in snapshot:
            if name not in results and name not in fails:
                fails[name] = "evaluation did not complete"
        meta["failed_methods"] = fails
        scores = {"_meta": meta, "experiments": {EXPERIMENT: {"results": snapshot}}}
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_name(output.name + ".partial")
        tmp.write_text(json.dumps(scores, indent=2), encoding="utf-8")
        tmp.replace(output)

    try:
        methods += discover_methods(Path(args.runs_dir))
        if args.methods:
            keep = {m.strip() for m in args.methods.split(",") if m.strip()}
            methods = [m for m in methods if m[0] in keep]
        meta["num_samples_per_method"] = args.num_samples
        log(f"methods: {[m[0] for m in methods]}")
        failures.update({name: error for name, _, error in methods if error is not None})
        write_scores()
        try:
            assets = Assets()
            meta["corpus_rows"] = len(assets.store)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            for name, _, _ in methods:
                failures[name] = f"evaluation assets unavailable: {exc}"
        if assets is not None:
            for name, recipe, error in methods:
                if error is not None:
                    failures[name] = error
                    log(f"{name}: FAILED ({error})")
                    continue
                t0 = time.time()
                try:
                    metrics, per_sample = evaluate_recipe(assets, recipe, args.num_samples)
                    results[name] = metrics
                    if args.details_dir:
                        write_details(Path(args.details_dir), name, assets, per_sample)
                    log(f"{name}: {json.dumps(metrics)} ({time.time() - t0:.0f}s)")
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    failures[name] = f"evaluation failed: {exc!r}"
                    log(f"{name}: FAILED ({exc!r})")
                write_scores()
    finally:
        write_scores()
        log(f"wrote {output}")
        if assets is not None:
            assets.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
