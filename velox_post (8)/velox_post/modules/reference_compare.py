"""[3] 정상(reference) 대비 편차: 층 두께/조성/계면폭 z-score 플래그."""
from __future__ import annotations
import json, os
import numpy as np
from scipy.optimize import linear_sum_assignment


def _table(res):
    """analyze_profiles 결과 -> 비교용 간단 표."""
    rows = []
    for L in res["layers"]:
        rows.append(dict(thickness=L["thickness"], partial=L["partial"], comp=L["composition"]))
    return dict(layers=rows, widths=[i["width"] for i in res["interfaces"]], unit=res["unit"])


class ReferenceDB:
    def __init__(self, path):
        self.path = path
        self.d = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}

    def add(self, name, res):
        t = _table(res)
        e = self.d.setdefault(name, dict(samples=[]))
        e["samples"].append(t)
        self.save()
        return len(e["samples"])

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        json.dump(self.d, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def _stats(self, name):
        S = self.d[name]["samples"]
        nl = int(np.median([len(s["layers"]) for s in S]))
        S = [s for s in S if len(s["layers"]) == nl]
        els = sorted({e for s in S for L in s["layers"] for e in L["comp"]})
        layers = []
        for i in range(nl):
            th = np.array([s["layers"][i]["thickness"] for s in S])
            comp = {e: np.array([s["layers"][i]["comp"].get(e, 0.0) for s in S]) for e in els}
            layers.append(dict(th_m=th.mean(), th_s=th.std(ddof=1) if len(th) > 1 else 0.0,
                               partial=S[0]["layers"][i]["partial"],
                               comp_m={e: v.mean() for e, v in comp.items()},
                               comp_s={e: (v.std(ddof=1) if len(v) > 1 else 0.0) for e, v in comp.items()}))
        wn = np.array([s["widths"] for s in S], float)
        return dict(layers=layers, n=len(S), els=els,
                    w_m=np.nanmean(wn, 0), w_s=np.nanstd(wn, 0, ddof=1) if len(S) > 1 else np.zeros(wn.shape[1]))


def compare(db: ReferenceDB, name, res, z_thr=3.0, th_rel_floor=0.05, th_abs_floor=1.0, comp_abs_floor=3.0, w_rel_floor=0.25):
    if name not in db.d:
        raise KeyError(f"reference '{name}' 없음 (보유: {list(db.d)})")
    ref = db._stats(name)
    cur = _table(res)
    cl, rl = cur["layers"], ref["layers"]
    # 층 매칭: 조성 벡터 + 두께로 헝가리안 (층 수가 달라도 대응)
    els = ref["els"]
    cost = np.zeros((len(cl), len(rl)))
    for i, c in enumerate(cl):
        for j, r in enumerate(rl):
            dc = np.sqrt(sum((c["comp"].get(e, 0) - r["comp_m"][e]) ** 2 for e in els))
            cost[i, j] = dc + 50 * abs(c["thickness"] - r["th_m"]) / (r["th_m"] + 1e-9) * 0.2
    ri, ci = linear_sum_assignment(cost)
    flags, rows = [], []
    matched_cur = set()
    for i, j in zip(ri, ci):
        matched_cur.add(i)
        c, r = cl[i], rl[j]
        if not (c["partial"] or r["partial"]):
            sd = max(r["th_s"], th_rel_floor * r["th_m"], th_abs_floor)
            z = (c["thickness"] - r["th_m"]) / sd
            rows.append(dict(item=f"L{i} thickness", value=c["thickness"], ref=r["th_m"], z=z))
        for e in els:
            sd = max(r["comp_s"][e], comp_abs_floor)
            z = (c["comp"].get(e, 0) - r["comp_m"][e]) / sd
            rows.append(dict(item=f"L{i} {e} (at.%)", value=c["comp"].get(e, 0), ref=r["comp_m"][e], z=z))
    for k, (w, wm, ws) in enumerate(zip(cur["widths"], ref["w_m"][:len(cur["widths"])], ref["w_s"])):
        if np.isfinite(w) and np.isfinite(wm):
            sd = max(ws, w_rel_floor * wm)
            rows.append(dict(item=f"IF{k} width", value=w, ref=wm, z=(w - wm) / sd))
    for r_ in rows:
        r_["flag"] = "FLAG" if abs(r_["z"]) > z_thr else ""
    extra = sorted(set(range(len(cl))) - matched_cur)
    missing = sorted(set(range(len(rl))) - set(cj for _, cj in zip(ri, ci)))
    return dict(rows=rows, n_ref=ref["n"], extra_layers=extra, missing_layers=missing,
                layer_count=(len(cl), len(rl)))
