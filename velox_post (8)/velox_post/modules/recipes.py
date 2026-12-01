"""모듈 레시피: '코어 + 둘러싼 층' 구조(NS 게이트, 컨택/비아, BEOL 배선 등)를 자동 분석.
자동 분할 -> 코어 영역 선택 -> 코어별 CD(치수) + 둘레 shell 두께(표면 거리 기준) -> 코어끼리 비교해 이상 표시."""
from __future__ import annotations
import numpy as np
from . import segment as sg, shell_profile as sp
from .quant import fit_cube


def _robust_flags(vals: dict, floor_rel, z_thr):
    """vals: {core_id: value}. 3개 이상일 때 robust z(MAD) 이상치. 반환 {core_id: z}"""
    ids = [k for k, v in vals.items() if np.isfinite(v)]
    if len(ids) < 3:
        return {}
    v = np.array([vals[k] for k in ids], float)
    med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med))
    sd = max(mad, floor_rel * abs(med), 1e-9)
    return {k: float((vals[k] - med) / sd) for k in ids if abs((vals[k] - med) / sd) > z_thr}


def run_recipe(si, recipe: dict, nuisance=("Cu",), kf=None, si_fit=None, min_px=30, area_ratio=(0.25, 4.0), z_thr=3.5):
    elements = list(recipe["elements"])
    core_el = recipe["core_element"].capitalize()
    shells = [e.capitalize() for e in recipe.get("shell_elements", [])]
    seg = sg.segment(si, elements, nuisance, kf, method="elements", min_px=min_px, si_fit=si_fit)
    seg["out"] = sg.region_outliers(seg["regions"])
    cands = [r for r in seg["regions"] if r["dominant"] == core_el and not r["border"]]
    if len(cands) >= 2:
        med = np.median([r["area_px"] for r in cands])
        cands = [r for r in cands if area_ratio[0] <= r["area_px"] / med <= area_ratio[1]]
    maps = fit_cube(si_fit if si_fit is not None else si, elements, nuisance)["maps"]
    cores = []
    for r in cands:
        others = np.zeros_like(r["mask"])
        for q in cands:
            if q["id"] != r["id"]:
                others |= q["mask"]
        res = sp.shell_profile(r["mask"], maps, si.pixel_size, si.pixel_unit, kf, others)
        rows = {row["element"]: row for row in res["rows"] if row["element"] in shells}
        cores.append(dict(id=r["id"], cd=r["minor"], length=r["major"], area=r["area_nm2"], shell=rows, res=res, region=r))
    flags = {c["id"]: [] for c in cores}
    feats = {"CD(짧은 변)": ({c["id"]: c["cd"] for c in cores}, 0.05), "길이(긴 변)": ({c["id"]: c["length"] for c in cores}, 0.05)}
    for e in shells:
        feats[f"{e} 두께"] = ({c["id"]: (c["shell"][e]["thickness"] if e in c["shell"] else np.nan) for c in cores}, 0.10)
    for name, (vals, fl) in feats.items():
        for cid, z in _robust_flags(vals, fl, z_thr).items():
            flags[cid].append((name, z))
    return dict(seg=seg, cores=cores, flags=flags, recipe=recipe, shells=shells, unit=si.pixel_unit, n_cores=len(cores))


def recipe_table(rr):
    u = rr["unit"]
    head = ["Core", f"CD({u})", f"길이({u})"] + [f"{e} 두께({u})" for e in rr["shells"]] + ["shell 균일도 CV%", "이상"]
    rows = [head]
    for c in rr["cores"]:
        cv = [c["shell"][e]["sector_cv"] for e in rr["shells"] if e in c["shell"] and np.isfinite(c["shell"][e]["sector_cv"])]
        rows.append([f"R{c['id']}", f"{c['cd']:.1f}", f"{c['length']:.1f}"] +
                    [(f"{c['shell'][e]['thickness']:.2f}" if e in c["shell"] and np.isfinite(c["shell"][e]["thickness"]) else "n/a") for e in rr["shells"]] +
                    [f"{np.mean(cv):.0f}" if cv else "n/a", "; ".join(f"{n} {z:+.1f}σ" for n, z in rr["flags"][c["id"]]) or "-"])
    return rows
