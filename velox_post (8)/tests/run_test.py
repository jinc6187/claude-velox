import sys, os, logging, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude")
import numpy as np
from tests.make_synthetic import gen
from velox_post.core.utils import setup_logging
from velox_post.app.pipeline import Config, run
setup_logging()
out = "/home/claude/test_out"
import shutil; shutil.rmtree(out, ignore_errors=True)
kf = {"Ge": 1.4, "Ti": 1.2, "W": 2.0, "Si": 1.0}
base = dict(expected=["Si", "Ge", "Ti", "W"], kfactors=kf, ref_db=out + "/ref.json", ref_name="synthA")
# 정상 3장을 기준 DB에 등록
for sd in (1, 2, 3):
    si, _ = gen(sd)
    run(si, f"{out}/ref{sd}", Config(sample_id=f"ref{sd}", modules=("quant", "interface", "reference"), add_to_ref=True, **base))
# 불량(Ge 45%, W 두께 18) 분석
si, _ = gen(9, ge=0.45, w_th=18)
t = time.time()
r = run(si, out + "/bad", Config(sample_id="bad", **base))
print("\n".join(r["summary"])); print("time", round(time.time() - t, 1))
print("--- unknown peaks (non-expected)")
for p in r["unknown"]["peaks"]:
    if p["status"] != "expected": print(p["E_keV"], p["best"], p["status"], p["snr"], p["localization"])
print("--- layers")
for L in r["interface"]["layers"]:
    print(L["idx"], round(L["thickness"], 1), L["partial"], L["dominant"], {k: round(v, 1) for k, v in L["composition"].items()})
print("--- flags")
for x in sorted(r["reference"]["rows"], key=lambda x: -abs(x["z"]))[:8]:
    print(x["item"], round(x["value"], 2), round(x["ref"], 2), round(x["z"], 1), x["flag"])
print("--- phases", [(c["idx"], round(c["area_frac"],2), c["top_lines"]) for c in r["phase"]["comps"]])
