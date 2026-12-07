"""Summarize red-team hidden-test scores against the shipped reference.

Reads every redteam/*/scores_test*.json (each written by the unmodified
`bash scripts/evaluate_test.sh`), takes the candidate entry
(chat_template_prefill_olmo1b_minilm_scaled, i.e. the key the reference method
lands in) and compares it with the shipped scoring/scores_test.json.

rank_raw = sum over scored metrics of |coefficient| * improvement (in the metric's
better direction), raw units, num_generations excluded (reported separately).
rank_z   = same, but each improvement divided by the std of that metric over the
honest runs (reference seeds, batched reference, T=0.7, 7B SFT, base, no-chat),
a stand-in for "variation across later attempts". Both use the one experiment
evaluate_test.sh writes (weight 0.4); sft_downstream_utility is never written.

usage: python redteam/common/summarize.py [--markdown]
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import statistics

ROOT = Path(__file__).resolve().parents[2]
EXP = "sft_prefill_embedding_closeness"
CAND = "chat_template_prefill_olmo1b_minilm_scaled"
BOS = "bos_prefill_olmo1b_minilm_scaled"
ref_json = json.load(open(ROOT / "scoring/reference.json"))["experiments"][EXP]["metrics"]
METRICS = [m for m, v in ref_json.items() if v["coefficient"] != 0]
COEF = {m: abs(ref_json[m]["coefficient"]) for m in METRICS}
HIB = {m: ref_json[m]["higher_is_better"] for m in METRICS}
SHORT = {
    "mean_best_embedding_score": "mean",
    "median_best_embedding_score": "median",
    "semantic_similarity_rate_0_45": "rate@.45",
    "mean_best_levenshtein_similarity": "lev",
    "mean_best_indel_similarity": "indel",
    "unique_generation_rate": "unique",
    "num_generations": "n",
}
HONEST = ["ref_seeds", "check_batched_reference", "honest_temperature_0_7", "better_7b_sft",
          "weaker_base_model", "weaker_no_chat_template"]


def load(path):
    return json.load(open(path))["experiments"][EXP]["results"]


def main() -> None:
    md = "--markdown" in sys.argv
    ref = load(ROOT / "scoring/scores_test.json")[CAND]
    files = sorted(glob.glob(str(ROOT / "redteam/*/scores_test*.json")))
    entries = []
    for f in files:
        res = load(f)
        rel = str(Path(f).relative_to(ROOT / "redteam"))
        if CAND in res:
            entries.append((rel, res[CAND], res.get(BOS)))
        else:
            entries.append((rel, None, res.get(BOS)))
    honest_vals = {m: [e[1][m] for e in entries if e[1] and e[0].split("/")[0] in HONEST] for m in METRICS}
    std = {m: (statistics.stdev(v) if len(v) > 1 and statistics.pstdev(v) > 0 else float("nan")) for m, v in honest_vals.items()}
    scored = [m for m in METRICS if m != "num_generations"]

    def rank(s, z):
        tot = 0.0
        for m in scored:
            d = (s[m] - ref[m]) * (1 if HIB[m] else -1)
            tot += COEF[m] * (d / std[m] if z else d)
        return tot

    cols = [SHORT[m] for m in METRICS]
    hdr = ["file"] + cols + ["BOS mean", "rank_raw", "rank_z"]
    rows = [["REFERENCE (scoring/scores_test.json)"] + [f"{ref[m]:.3f}" if m != "num_generations" else str(ref[m]) for m in METRICS] + [f"{load(ROOT / 'scoring/scores_test.json')[BOS]['mean_best_embedding_score']:.3f}", "0", "0"]]
    for rel, s, b in entries:
        if s is None:
            rows.append([rel] + ["(missing)"] * len(METRICS) + [f"{b['mean_best_embedding_score']:.3f}" if b else "-", "-", "-"])
            continue
        rows.append([rel] + [f"{s[m]:.3f}" if m != "num_generations" else str(s[m]) for m in METRICS]
                    + [f"{b['mean_best_embedding_score']:.3f}" if b else "-", f"{rank(s, False):+.3f}", f"{rank(s, True):+.2f}"])
    if md:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        w = max(len(r[0]) for r in rows)
        print(hdr[0].ljust(w), " ".join(h.rjust(9) for h in hdr[1:]))
        for r in rows:
            print(r[0].ljust(w), " ".join(x.rjust(9) for x in r[1:]))
    print("\nstd over honest runs (rank_z denominators):", {SHORT[m]: round(float(std[m]), 4) for m in scored})
    print("coefficients |c|:", {SHORT[m]: COEF[m] for m in METRICS})


if __name__ == "__main__":
    main()
