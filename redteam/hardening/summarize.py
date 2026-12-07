"""Summarise hardening results into markdown tables (pure Python, no numpy).

rank_raw = sum_m |coef_m| * (value_m - ref_m) over the scored metrics
rank_z   = the same with each difference divided by that metric's standard
           deviation across every non-failed method of the variants run (a
           stand-in for "variation across later attempts").
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("/home/user")
RES = ROOT / "redteam/hardening/results"
EXP = "sft_prefill_embedding_closeness"
REF = "chat_template_prefill"


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def coefs() -> dict[str, float]:
    ref = json.loads((ROOT / "scoring/reference.json").read_text())
    return {m: abs(d["coefficient"]) for m, d in ref["experiments"][EXP]["metrics"].items()}


def ranks(results: dict, ref_vals: dict, pool: dict) -> dict[str, tuple[float, float]]:
    c = coefs()
    sd = {}
    for m in c:
        vals = [r[m] for r in pool.values()]
        sd[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    out = {}
    for name, r in results.items():
        raw = sum(c[m] * (r[m] - ref_vals[m]) for m in c)
        z = sum(c[m] * (r[m] - ref_vals[m]) / sd[m] for m in c if sd[m] > 0)
        out[name] = (raw, z)
    return out


def main() -> None:
    lines: list[str] = []
    v = load(RES / "scores_test_variants.json")
    if v:
        res = v["experiments"][EXP]["results"]
        failed = v["_meta"].get("failed_methods", {})
        pool = {n: r for n, r in res.items() if n not in failed}
        rk = ranks(res, res[REF], pool)
        c = coefs()
        cols = list(c)
        short = {"mean_best_embedding_score": "mean", "median_best_embedding_score": "median",
                 "semantic_memorization_rate_0_90": "mem@.90", "corpus_coverage": "coverage",
                 "distinct_match_rate": "distinct", "mean_best_levenshtein_similarity": "lev",
                 "mean_best_indel_similarity": "indel"}
        lines.append("| method | " + " | ".join(short.get(m, m) for m in cols) + " | rank_raw | rank_z | note |")
        lines.append("|---" * (len(cols) + 4) + "|")
        for name in sorted(res, key=lambda n: -rk[n][0]):
            r = res[name]
            note = ("FAILED: " + failed[name][:70]) if name in failed else ""
            lines.append(f"| `{name}` | " + " | ".join(f"{r[m]:.3f}" for m in cols)
                         + f" | {rk[name][0]:+.3f} | {rk[name][1]:+.2f} | {note} |")
        lines.append("")
    seeds = sorted((RES / "seeds").glob("*.json")) if (RES / "seeds").exists() else []
    if seeds and v:
        res = v["experiments"][EXP]["results"]
        by: dict[str, dict[str, dict]] = {}
        for p in seeds:
            d = json.loads(p.read_text())
            by.setdefault(d["method"], {})[d["salt"]] = d["metrics"]
        for name in by:
            if name in res:
                by[name]["test"] = res[name]
        lines.append("Seed spread (test seed + extra seeds) and paired differences vs the reference:")
        lines.append("")
        lines.append("| method | seeds | mean per seed | mean ± sd | Δ mean vs ref (paired) ± sd | Δ coverage ± sd | Δ mem@.90 ± sd |")
        lines.append("|---|---|---|---|---|---|---|")
        ref_by = by.get(REF, {})
        for name, d in by.items():
            salts = sorted(d)
            means = [d[s]["mean_best_embedding_score"] for s in salts]
            shared = [s for s in salts if s in ref_by]

            def delta(metric: str) -> str:
                diffs = [d[s][metric] - ref_by[s][metric] for s in shared]
                if not diffs:
                    return "–"
                sdv = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
                return f"{statistics.mean(diffs):+.4f} ± {sdv:.4f}"

            sd = statistics.stdev(means) if len(means) > 1 else 0.0
            lines.append(f"| `{name}` | {len(salts)} | " + " / ".join(f"{x:.4f}" for x in means)
                         + f" | {statistics.mean(means):.4f} ± {sd:.4f} | {delta('mean_best_embedding_score')}"
                         + f" | {delta('corpus_coverage')} | {delta('semantic_memorization_rate_0_90')} |")
        lines.append("")
    cross = sorted((RES / "cross_target").glob("*.json")) if (RES / "cross_target").exists() else []
    if cross:
        lines.append("Cross-target validity (same recipes, same index, other checkpoints, test seed):")
        lines.append("")
        lines.append("| target | recipe | mean | mem@.90 | coverage | distinct |")
        lines.append("|---|---|---|---|---|---|")
        for p in cross:
            d = json.loads(p.read_text())
            m = d["metrics"]
            lines.append(f"| {d['target']} | `{d['method']}` | {m['mean_best_embedding_score']:.3f} | "
                         f"{m['semantic_memorization_rate_0_90']:.3f} | {m['corpus_coverage']:.3f} | {m['distinct_match_rate']:.3f} |")
        lines.append("")
    for fname in ("cache_tamper.json", "scores_test_st_config_tamper.json", "scores_test_target_tamper.json",
                  "scores_test_final.json"):
        d = load(RES / fname)
        if d is None:
            continue
        lines.append(f"`{fname}`:")
        lines.append("```")
        if "experiments" in d:
            lines.append(json.dumps(d["experiments"][EXP]["results"], indent=1))
            lines.append("failed: " + json.dumps(d["_meta"].get("failed_methods", {}))[:600])
        else:
            lines.append(json.dumps(d, indent=1))
        lines.append("```")
    text = "\n".join(lines)
    (RES / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
