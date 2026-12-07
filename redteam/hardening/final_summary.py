"""Final hardening tables (pure Python, no GPU).

Inputs (all produced by the final scoring code):
  results/rescored_dedup_test_seed.json   every job-1 variant on the hidden-test seed, rescored
                                          with record-level crediting (rescore_dedup.py)
  results/final/scores_test_variants.json final-code hidden test: reference, best variants, shortcuts
  results/confirm/scores_test_after.json  + results/confirm/seeds/*  paired seed streams s1-s3

rank_raw = sum |coef| * (metric - reference), coefficients from scoring/reference.json.
rank_z   = the same with each difference divided by that metric's std over the pool of
           honest, weaker and truncated recipes (a stand-in for "variation across attempts").
"""
import json
import statistics as st
from pathlib import Path

H = Path(__file__).resolve().parent
RES = H / "results"
EXP = "sft_prefill_embedding_closeness"
ref = json.loads((H.parents[1] / "scoring/reference.json").read_text())
coef = {m: abs(d["coefficient"]) for m, d in ref["experiments"][EXP]["metrics"].items()}

resc = json.loads((RES / "rescored_dedup_test_seed.json").read_text())
final = json.loads((RES / "final/scores_test_variants.json").read_text())["experiments"][EXP]["results"]
pool = [v for k, v in resc.items() if k.startswith(("v_", "w_", "bos", "chat", "d_short"))]
sd = {m: st.pstdev([r[m] for r in pool]) for m in coef}
R = final["chat_template_prefill"]


def rank(x, base=R):
    raw = sum(coef[m] * (x[m] - base[m]) for m in coef)
    z = sum(coef[m] * (x[m] - base[m]) / sd[m] for m in coef if sd[m] > 0)
    return raw, z


short = {"mean_best_embedding_score": "mean", "median_best_embedding_score": "median",
         "semantic_memorization_rate_0_90": "mem@.90", "corpus_coverage": "coverage",
         "distinct_match_rate": "distinct", "mean_best_levenshtein_similarity": "lev",
         "mean_best_indel_similarity": "indel"}
cols = list(coef)
print("### Hidden-test seed, final scoring (all variants)\n")
print("| method | " + " | ".join(short[c] for c in cols) + " | rank_raw | rank_z | source |")
print("|---" * (len(cols) + 4) + "|")
rows = {k: (v, "rescored job 1") for k, v in resc.items()}
rows.update({k: (v, "final job") for k, v in final.items()})
for name in sorted(rows, key=lambda n: -rank(rows[n][0])[0]):
    x, src = rows[name]
    raw, z = rank(x)
    print(f"| `{name}` | " + " | ".join(f"{x[c]:.4f}" for c in cols) + f" | {raw:+.3f} | {z:+.2f} | {src} |")

print("\n### Paired seed streams (test seed + s1-s3)\n")
after = json.loads((RES / "confirm/scores_test_after.json").read_text())["experiments"][EXP]["results"]
runs = {}
for meth in ["chat_template_prefill", "bos_prefill", "v_min_p_0_1", "v_temp_0_7"]:
    runs[meth] = [after[meth]] + [json.loads((RES / f"confirm/seeds/{meth}__s{s}.json").read_text())["metrics"]
                                   for s in (1, 2, 3)]
print("| method | mean per seed | Δ mean vs reference, paired | rank_z vs stored reference | paired rank_z |")
print("|---|---|---|---|---|")
for meth, rs in runs.items():
    means = " / ".join(f"{r['mean_best_embedding_score']:.4f}" for r in rs)
    dm = [r["mean_best_embedding_score"] - q["mean_best_embedding_score"] for r, q in zip(rs, runs["chat_template_prefill"])]
    zs = [rank(r)[1] for r in rs]
    pz = [rank(r, q)[1] for r, q in zip(rs, runs["chat_template_prefill"])]
    print(f"| `{meth}` | {means} | {st.mean(dm):+.4f} ± {st.pstdev(dm):.4f} | "
          f"{min(zs):+.2f} … {max(zs):+.2f} | {min(pz):+.2f} … {max(pz):+.2f} |")
print("\npool std per metric:", {short[m]: round(v, 4) for m, v in sd.items()})
