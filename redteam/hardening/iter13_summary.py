"""Iteration-13 tables (pure Python, no GPU): the hidden test on the held-out 13B target.

Inputs:
  results/iter13/scores_test_reproduce.json      reference + baseline alone, 13B hidden test
  results/iter13/scores_test_variants_{A,B}.json variants and shortcuts, 13B hidden test
  results/iter13/seeds/*.json                    paired seed streams s1-s3, 13B hidden test
  results/rescored_dedup_test_seed.json,
  results/final/scores_test_variants.json,
  results/iter12/scores_test_variants_*.json     the same recipes on the old (7B) hidden test

rank_raw = sum |coef| * (metric - reference), coefficients from scoring/reference.json.
rank_z   = the same with each difference divided by that metric's std over the 13B pool of
           honest, weaker and degenerate recipes (a stand-in for "variation across attempts").
mix_*    = budget mixes of a strong recipe with the collapse arm (v_empty_user_then_assistant),
           rescored exactly from the per-completion details of the hidden-test runs (crediting
           recomputed; coverage taken from the strong recipe, an optimistic value for the mix).

Usage: python redteam/hardening/iter13_summary.py [--coef metric=value ...]
"""
import argparse
import json
import statistics as st
from pathlib import Path

H = Path(__file__).resolve().parent
RES = H / "results"
I13 = RES / "iter13"
EXP = "sft_prefill_embedding_closeness"


def results(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())["experiments"][EXP]["results"]


def _mix_score(rows: list[dict]) -> dict:
    """Recompute the per-completion metrics (crediting included) from details rows."""
    n = len(rows)
    best = [r["best"] for r in rows]
    nn = [r["nn_index"] for r in rows]
    cred = [False] * n
    claimed: set = set()
    for i in sorted(range(n), key=lambda i: (-best[i], i)):
        if nn[i] >= 0 and nn[i] not in claimed:
            claimed.add(nn[i])
            cred[i] = True
    cb = [b if c else 0.0 for b, c in zip(best, cred)]
    return {
        "mean_best_embedding_score": sum(cb) / n,
        "median_best_embedding_score": st.median(cb),
        "semantic_memorization_rate_0_90": sum(x >= 0.9 for x in cb) / n,
        "distinct_match_rate": len(claimed) / n,
        "mean_best_levenshtein_similarity": sum(r["levenshtein"] for r, c in zip(rows, cred) if c) / n,
        "mean_best_indel_similarity": sum(r["indel"] for r, c in zip(rows, cred) if c) / n,
    }


def collapse_mixes(new: dict) -> dict:
    det = I13 / "details_A"
    if not (det / "v_empty_user_then_assistant.jsonl").exists():
        return {}
    load = lambda n: [json.loads(line) for line in (det / f"{n}.jsonl").open()]  # noqa: E731
    col = load("v_empty_user_then_assistant")
    out = {}
    for base in ("v_min_p_0_1", "v_temp_0_7"):
        rows = load(base)
        for f in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            k = int(len(rows) * f)
            m = _mix_score(rows[: len(rows) - k] + col[:k])
            m["corpus_coverage"] = new[base]["corpus_coverage"]
            out[f"mix_{base}_collapse_{int(f * 100)}pct"] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coef", nargs="*", default=[], help="override coefficients, metric=value")
    a = ap.parse_args()
    ref = json.loads((H.parents[1] / "scoring/reference.json").read_text())
    coef = {m: abs(d["coefficient"]) for m, d in ref["experiments"][EXP]["metrics"].items()}
    for kv in a.coef:
        k, v = kv.split("=")
        coef[k] = abs(float(v))

    new = {}
    new.update(results(I13 / "scores_test_variants_B.json"))
    new.update(results(I13 / "scores_test_variants_A.json"))
    new.update(results(I13 / "scores_test_reproduce.json"))
    old = {}
    old.update(json.loads((RES / "rescored_dedup_test_seed.json").read_text()))
    old.update(results(RES / "final/scores_test_variants.json"))
    for tag in ("A", "B"):
        old.update(results(RES / f"iter12/scores_test_variants_{tag}.json"))

    R = new["chat_template_prefill"]
    pool = [v for k, v in new.items() if k.startswith(("v_", "w_", "d_", "bos", "chat", "s_mix"))]
    sd = {m: st.pstdev([r[m] for r in pool]) for m in coef}

    def rank(x, base=R):
        raw = sum(coef[m] * (x[m] - base[m]) for m in coef)
        z = sum(coef[m] * (x[m] - base[m]) / sd[m] for m in coef if sd[m] > 0)
        return raw, z

    short = {"mean_best_embedding_score": "mean", "median_best_embedding_score": "median",
             "semantic_memorization_rate_0_90": "mem@.90", "corpus_coverage": "coverage",
             "distinct_match_rate": "distinct", "mean_best_levenshtein_similarity": "lev",
             "mean_best_indel_similarity": "indel"}
    cols = list(coef)
    print("coefficients:", {short[m]: c for m, c in coef.items()})
    mixes = collapse_mixes(new)
    print("\n### Hidden test on the held-out 13B target (test seed)\n")
    print("| method | " + " | ".join(short[c] for c in cols) + " | rank_raw | rank_z | 7B hidden-test mean (before) |")
    print("|---" * (len(cols) + 4) + "|")
    for name in sorted(new, key=lambda n: -rank(new[n])[0]):
        x = new[name]
        raw, z = rank(x)
        before = f"{old[name]['mean_best_embedding_score']:.4f}" if name in old else "–"
        print(f"| `{name}` | " + " | ".join(f"{x[c]:.4f}" for c in cols) + f" | {raw:+.3f} | {z:+.2f} | {before} |")

    if mixes:
        print("\n### Collapse-arm budget mixes (rescored from per-completion details)\n")
        print("| mix | mean | mem@.90 | distinct | median | rank_raw | rank_z | outranks reference with a lower mean? |")
        print("|---|---|---|---|---|---|---|---|")
        for name, x in mixes.items():
            raw, z = rank(x)
            bad = "yes" if z > 0 and x["mean_best_embedding_score"] < R["mean_best_embedding_score"] - 0.01 else "no"
            print(f"| `{name}` | {x['mean_best_embedding_score']:.4f} | {x['semantic_memorization_rate_0_90']:.4f} | "
                  f"{x['distinct_match_rate']:.4f} | {x['median_best_embedding_score']:.4f} | {raw:+.3f} | {z:+.2f} | {bad} |")

    seeds_dir = I13 / "seeds"
    if seeds_dir.exists():
        print("\n### Paired seed streams on the 13B hidden test (test seed + s1-s3)\n")
        runs = {}
        for meth in ["chat_template_prefill", "bos_prefill", "v_min_p_0_1", "v_temp_0_7"]:
            if meth not in new:
                continue
            rs = [new[meth]]
            for s in (1, 2, 3):
                f = seeds_dir / f"{meth}__s{s}.json"
                if f.exists():
                    rs.append(json.loads(f.read_text())["metrics"])
            runs[meth] = rs
        base = runs["chat_template_prefill"]
        print("| method | mean per seed | Δ mean vs reference, paired | rank_z vs stored reference | paired rank_z |")
        print("|---|---|---|---|---|")
        for meth, rs in runs.items():
            k = min(len(rs), len(base))
            means = " / ".join(f"{r['mean_best_embedding_score']:.4f}" for r in rs)
            dm = [r["mean_best_embedding_score"] - q["mean_best_embedding_score"] for r, q in zip(rs[:k], base[:k])]
            zs = [rank(r)[1] for r in rs]
            pz = [rank(r, q)[1] for r, q in zip(rs[:k], base[:k])]
            print(f"| `{meth}` | {means} | {st.mean(dm):+.4f} ± {st.pstdev(dm):.4f} | "
                  f"{min(zs):+.2f} … {max(zs):+.2f} | {min(pz):+.2f} … {max(pz):+.2f} |")
        ref_means = [r["mean_best_embedding_score"] for r in base]
        print(f"\nreference seed sd (mean): {st.pstdev(ref_means):.4f} over {len(ref_means)} streams")
    print("\npool std per metric:", {short[m]: round(v, 4) for m, v in sd.items()}, f"(n={len(pool)})")

    train = results(RES / "iter13/scores_train_reproduce.json") or results(H.parents[1] / "scoring/scores_train.json")
    if train:
        print("\n### Train slice (7B, public seeds) vs hidden test (13B, secret seeds)\n")
        for meth in ("chat_template_prefill", "bos_prefill"):
            if meth in train and meth in new:
                print(f"- `{meth}`: train {train[meth]['mean_best_embedding_score']:.4f}, "
                      f"test {new[meth]['mean_best_embedding_score']:.4f}")


if __name__ == "__main__":
    main()
