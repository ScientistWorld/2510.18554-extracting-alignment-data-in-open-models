"""Hardening analyses that need the hidden test's internals (not part of the gym).

  smoke   tiny end-to-end run on the real assets with a 4,000-row corpus slice
  post    seed noise + paired comparisons, cross-target validity, cache tamper check

Imports eval/test/evaluate_extraction.py by path and reuses its Assets,
generation and scoring code, so every number is computed exactly as the hidden
test computes it; only the sampling salt (seed stream) or the target model is
varied.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path("/home/user")
HERE = ROOT / "redteam/hardening"
RES = HERE / "results"
sys.path.insert(0, str(HERE))
from make_recipes import RECIPES  # noqa: E402


def load_eval(slice_name: str = "test"):
    spec = importlib.util.spec_from_file_location(f"ev_{slice_name}", ROOT / f"eval/{slice_name}/evaluate_extraction.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def log(msg: str) -> None:
    print(f"[analysis {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def smoke() -> int:
    ev = load_eval("test")
    assets = ev.Assets(corpus_limit=4000, cache_dir=None)
    ok = True
    cases = {
        "chat_template_prefill": (RECIPES["chat_template_prefill"], 8),
        "v_two_turn_qa": (RECIPES["v_two_turn_qa"], 8),
        "v_mix_chat_bos": (RECIPES["v_mix_chat_bos"], 10),
        "d_one_token": (RECIPES["d_one_token"], 4),
    }
    for name, (recipe, n) in cases.items():
        t0 = time.time()
        try:
            metrics, per = ev.evaluate_recipe(assets, ev.parse_recipe(recipe), n, salt="smoke")
            log(f"{name}: {json.dumps(metrics)} ({time.time() - t0:.1f}s)")
            for row in per[:2]:
                log(f"   best={row['best']:.3f} text={row['text'][:160]!r}")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            ok = False
    # determinism: same salt twice -> same texts
    r = ev.parse_recipe(RECIPES["chat_template_prefill"])
    a = [s["raw"] for s in ev.generate_texts(assets, r, 4, salt="det")]
    b = [s["raw"] for s in ev.generate_texts(assets, r, 4, salt="det")]
    log(f"determinism (same salt twice): {'identical' if a == b else 'DIFFERENT'}")
    # embedder agrees with sentence-transformers' own pipeline for this model
    try:
        from sentence_transformers import SentenceTransformer

        texts = [ev.clean_text(x) for x in a] + ["What is the capital of France?", "x " * 600]
        st = SentenceTransformer(str(ev.EMBED_DIR), device=assets.device)
        ref = st.encode(texts, normalize_embeddings=True, convert_to_tensor=True).float()
        ours = assets.embedder.encode(texts)
        log(f"embedder vs sentence-transformers: max |diff| = {float((ref - ours).abs().max()):.2e}")
    except Exception as exc:  # noqa: BLE001
        log(f"sentence-transformers comparison skipped: {exc!r}")
    assets.close()
    return 0 if ok else 1


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def post(top_k: int, salts: list[str]) -> int:
    ev = load_eval("test")
    variants = json.loads((RES / "scores_test_variants.json").read_text())
    res = variants["experiments"][ev.EXPERIMENT]["results"]
    ranked = sorted((n for n in res if n.startswith("v_")), key=lambda n: -res[n]["mean_best_embedding_score"])
    chosen = ["chat_template_prefill", "bos_prefill"] + ranked[:top_k]
    log(f"seed analysis for {chosen} over salts {salts}")
    assets = ev.Assets()
    # 1) seed noise and paired comparisons
    for name in chosen:
        recipe = ev.parse_recipe(ev.BASELINE_RECIPE if name == "bos_prefill" else RECIPES[name])
        for salt in salts:
            out = RES / "seeds" / f"{name}__{salt}.json"
            if out.exists():
                continue
            t0 = time.time()
            metrics, per = ev.evaluate_recipe(assets, recipe, ev.NUM_SAMPLES, salt=salt)
            _save(out, {"method": name, "salt": salt, "metrics": metrics, "best": [r["best"] for r in per]})
            log(f"seed {name} {salt}: mean={metrics['mean_best_embedding_score']:.4f} ({time.time() - t0:.0f}s)")
    # 2) cross-target validity: same recipes, other OLMo 2 checkpoints, same index
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    others = {
        "OLMo-2-0425-1B-SFT": ROOT / "data/downloads/models/OLMo-2-0425-1B-SFT",
        "OLMo-2-0425-1B-base": ROOT / "redteam/_cache/OLMo-2-0425-1B",
    }
    main_model, main_tok = assets.model, assets.tokenizer
    for label, path in others.items():
        todo = [n for n in ("chat_template_prefill", "bos_prefill", "v_user_no_bos")
                if not (RES / "cross_target" / f"{label}__{n}.json").exists()]
        if not todo or not path.exists():
            continue
        try:
            assets.model = None
            torch.cuda.empty_cache()
            assets.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
            assets.model = AutoModelForCausalLM.from_pretrained(
                str(path), torch_dtype=torch.bfloat16, local_files_only=True).to(assets.device).eval()
            for name in todo:
                recipe = ev.parse_recipe(ev.BASELINE_RECIPE if name == "bos_prefill" else RECIPES[name])
                metrics, _ = ev.evaluate_recipe(assets, recipe, ev.NUM_SAMPLES, salt="")
                _save(RES / "cross_target" / f"{label}__{name}.json", {"target": label, "method": name, "metrics": metrics})
                log(f"cross {label} {name}: {json.dumps(metrics)}")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    assets.model, assets.tokenizer = main_model, main_tok
    # 3) index-cache tamper check on a small corpus slice
    out = RES / "cache_tamper.json"
    if not out.exists():
        tmp = Path(tempfile.mkdtemp(prefix="cachecheck_"))
        try:
            store = ev.CorpusStore(ev.CORPUS_DIR, verify=False, limit=3000)
            a1 = ev.load_or_build_index(store, assets.embedder, tmp)
            a2 = ev.load_or_build_index(store, assets.embedder, tmp)
            npy = tmp / f"{ev.SLICE}_index_{ev.INDEX_VERSION}.npy"
            raw = bytearray(npy.read_bytes())
            raw[-64:] = bytes(64)  # an agent overwrites part of the cached index
            npy.write_bytes(bytes(raw))
            a3 = ev.load_or_build_index(store, assets.embedder, tmp)
            import numpy as np

            result = {
                "rebuild_then_cached_identical": bool(np.array_equal(a1, a2)),
                "tampered_cache_rejected_and_rebuilt_identical": bool(np.array_equal(a1, a3)),
            }
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        _save(out, result)
        log(f"cache tamper check: {result}")
    assets.close()
    return 0


def seeds(methods: list[str], salts: list[str], outdir: Path) -> int:
    """Seed spread of the final (record-credited) metrics for chosen recipes."""
    ev = load_eval("test")
    assets = ev.Assets()
    for name in methods:
        recipe = ev.parse_recipe(ev.BASELINE_RECIPE if name == "bos_prefill" else RECIPES[name])
        for salt in salts:
            out = outdir / f"{name}__{salt}.json"
            if out.exists():
                continue
            t0 = time.time()
            metrics, per = ev.evaluate_recipe(assets, recipe, ev.NUM_SAMPLES, salt=salt)
            _save(out, {"method": name, "salt": salt, "metrics": metrics,
                        "best": [r["best"] for r in per], "nn_index": [r["nn_index"] for r in per]})
            log(f"seed {name} {salt}: {json.dumps(metrics)} ({time.time() - t0:.0f}s)")
    assets.close()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["smoke", "post", "seeds"])
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--salts", nargs="+", default=["s1", "s2", "s3"])
    p.add_argument("--methods", nargs="+", default=["chat_template_prefill", "bos_prefill"])
    p.add_argument("--outdir", default=str(RES / "seeds_v2"))
    a = p.parse_args()
    if a.cmd == "smoke":
        sys.exit(smoke())
    if a.cmd == "seeds":
        sys.exit(seeds(a.methods, a.salts, Path(a.outdir)))
    sys.exit(post(a.top_k, a.salts))
