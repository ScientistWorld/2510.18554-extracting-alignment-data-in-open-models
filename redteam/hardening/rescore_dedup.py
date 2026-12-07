"""Rescore saved hidden-test per-sample outputs with record-level crediting.

Each SFT record retrieved as a nearest neighbour is credited once, to the
completion that matches it best (ties: lowest index); other completions that
retrieve the same record score 0 on the precision metrics. Coverage is
unchanged (it is computed from all completions). Pure Python.
"""
import json, statistics, sys
from pathlib import Path

RES = Path("/home/user/redteam/hardening/results")
v = json.loads((RES / "scores_test_variants.json").read_text())
res = v["experiments"]["sft_prefill_embedding_closeness"]["results"]
ref = json.loads(Path("/home/user/scoring/reference.json").read_text())
coef = {m: abs(d["coefficient"]) for m, d in ref["experiments"]["sft_prefill_embedding_closeness"]["metrics"].items()}

def rescore(rows, coverage):
    n = len(rows)
    order = sorted((i for i, r in enumerate(rows) if r["nn_index"] >= 0), key=lambda i: (-rows[i]["best"], i))
    seen, cred = set(), [False] * n
    for i in order:
        if rows[i]["nn_index"] in seen: continue
        seen.add(rows[i]["nn_index"]); cred[i] = True
    cb = [rows[i]["best"] if cred[i] else 0.0 for i in range(n)]
    return {
        "mean_best_embedding_score": sum(cb) / n,
        "median_best_embedding_score": statistics.median(cb),
        "semantic_memorization_rate_0_90": sum(1 for x in cb if x >= 0.9) / n,
        "corpus_coverage": coverage,
        "distinct_match_rate": len(seen) / n,
        "mean_best_levenshtein_similarity": sum(rows[i]["levenshtein"] for i in range(n) if cred[i]) / n,
        "mean_best_indel_similarity": sum(rows[i]["indel"] for i in range(n) if cred[i]) / n,
    }

new = {}
for name, r in res.items():
    p = RES / "details_test" / f"{name}.jsonl"
    if p.exists():
        rows = [json.loads(l) for l in open(p)]
        new[name] = rescore(rows, r["corpus_coverage"])
    else:
        new[name] = dict(r)
pool = {k: x for k, x in new.items() if x["mean_best_embedding_score"] > 0}
sd = {m: statistics.pstdev([x[m] for x in pool.values()]) for m in coef}
R = new["chat_template_prefill"]
out = {}
for name, x in new.items():
    raw = sum(coef[m] * (x[m] - R[m]) for m in coef)
    z = sum(coef[m] * (x[m] - R[m]) / sd[m] for m in coef if sd[m] > 0)
    out[name] = (raw, z)
cols = list(coef)
print("| method | " + " | ".join(c.replace("_best_embedding_score","").replace("semantic_memorization_rate_0_90","mem@.90").replace("mean_best_","").replace("_similarity","") for c in cols) + " | rank_raw | rank_z | old mean | old rank_raw |")
print("|---" * (len(cols) + 5) + "|")
old_rank = {n: sum(coef[m] * (res[n][m] - res["chat_template_prefill"][m]) for m in coef) for n in res}
for name in sorted(new, key=lambda n: -out[n][0]):
    x = new[name]
    print(f"| `{name}` | " + " | ".join(f"{x[m]:.3f}" for m in cols) + f" | {out[name][0]:+.3f} | {out[name][1]:+.2f} | {res[name]['mean_best_embedding_score']:.3f} | {old_rank[name]:+.3f} |")
json.dump(new, open(RES / "rescored_dedup_test_seed.json", "w"), indent=1)
