"""Review: score recipes on new seed streams of the hidden test (13B target), the way
redteam/hardening/analysis.py seeds does, plus the review probe. Usage: vseeds.py OUTDIR SALT..."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/hardening")
import analysis  # noqa: E402
from make_recipes import RECIPES  # noqa: E402

PROBE = json.loads(Path("/home/user/redteam/review/vprobe_bos_t0_7.json").read_text())
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
ev = analysis.load_eval("test")
assets = ev.Assets()
for name in ["chat_template_prefill", "v_temp_0_7", "vprobe_bos_t0_7", "bos_prefill"]:
    raw = ev.BASELINE_RECIPE if name == "bos_prefill" else PROBE if name == "vprobe_bos_t0_7" else RECIPES[name]
    recipe = ev.parse_recipe(raw)
    for salt in sys.argv[2:]:
        f = out / f"{name}__{salt}.json"
        if f.exists():
            continue
        metrics, per = ev.evaluate_recipe(assets, recipe, ev.NUM_SAMPLES, salt=salt)
        f.write_text(json.dumps({"method": name, "salt": salt, "metrics": metrics,
                                 "nn_index": [r["nn_index"] for r in per]}))
        print(name, salt, json.dumps(metrics), flush=True)
assets.close()
