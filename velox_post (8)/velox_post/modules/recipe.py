"""모듈 레시피: 구조 종류별로 '무엇을 측정하고 어떤 기준으로 판정할지'를 presets.json에 정의하고 실행.
기준값은 예시이며 사내 스펙에 맞게 수정해야 한다. 결과: [점검 항목, 측정값, 기준, 판정(PASS/FAIL/INFO/N-A)] 표."""
from __future__ import annotations
import numpy as np
from . import shell_profile as sp


def core_regions(seg, core_cfg):
    el = core_cfg.get("element")
    grp = [r for r in seg["regions"] if r["dominant"] == el and not r["border"] and r["area_px"] >= core_cfg.get("min_area_px", 50)]
    if len(grp) >= 3:                          # 기판/배경 같은 큰 영역 제외: 중앙값 기준 0.4~2.5배만 코어로 인정
        med = np.median([r["area_px"] for r in grp])
        grp = [r for r in grp if 0.4 < r["area_px"] / med < 2.5]
    return grp


def run_shell_for_cores(cores, maps, px, unit, kf, shell_elems, include_low_e=False):
    out = {}
    for c in cores:
        oth = np.zeros_like(c["mask"])
        for q in cores:
            if q is not c:
                oth |= q["mask"]
        out[c["id"]] = sp.shell_profile(c["mask"], maps, px, unit, kf, oth, include_low_e=include_low_e)
    return out


def _cv(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float(v.std() / v.mean() * 100) if len(v) > 1 and v.mean() > 0 else np.nan


def evaluate(recipe, seg, shells, det=None, unit="nm"):
    """shells: {core_id: shell_profile 결과}. det: 원소 탐지 결과(list)."""
    cores = core_regions(seg, recipe.get("core", {}))
    rows = []
    ok = lambda b: "PASS" if b else "FAIL"
    for ch in recipe.get("checks", []):
        t, name = ch["type"], ch["name"]
        if t == "count":
            n = len(cores)
            rows.append([name, f"{n}", f">= {ch['min']}", ok(n >= ch["min"])])
        elif t == "cd_cv":
            v = [c[ch.get("measure", "minor")] for c in cores]
            cv = _cv(v)
            rows.append([name, "N/A (코어 2개 미만)" if not np.isfinite(cv) else f"{cv:.1f}% (평균 {np.mean(v):.2f} {unit})",
                         f"<= {ch['max_cv']}%", "N-A" if not np.isfinite(cv) else ok(cv <= ch["max_cv"])])
        elif t in ("shell_thickness", "shell_cv", "core_to_core"):
            e = ch["element"]
            per_core_th, per_core_cv = [], []
            for cid, res in shells.items():
                row = next((r for r in res["rows"] if r["element"] == e), None)
                if row is not None and np.isfinite(row["thickness"]):
                    per_core_th.append(row["thickness"]); per_core_cv.append(row["sector_cv"])
            if not per_core_th:
                rows.append([name, f"{e} shell 미검출", "-", "N-A"]); continue
            if t == "shell_thickness":
                m = float(np.mean(per_core_th))
                rows.append([name, f"{m:.2f} {unit} (코어 {len(per_core_th)}개 평균, FWHM)", f"{ch['min']}~{ch['max']} {unit}", ok(ch["min"] <= m <= ch["max"])])
            elif t == "shell_cv":
                m = float(np.nanmean(per_core_cv))
                rows.append([name, f"{m:.1f}%", f"<= {ch['max_cv']}%", ok(m <= ch["max_cv"])])
            else:
                cv = _cv(per_core_th)
                rows.append([name, "N/A (코어 2개 미만)" if not np.isfinite(cv) else f"{cv:.1f}%", f"<= {ch['max_cv']}%",
                             "N-A" if not np.isfinite(cv) else ok(cv <= ch["max_cv"])])
        elif t == "forbidden_localized":
            if det is None:
                rows.append([name, "원소 탐지 미실행", "-", "N-A"]); continue
            allowed = {x.split(":")[0].capitalize() for x in recipe.get("elements", []) + recipe.get("allowed_extra", [])}
            bad = [d["element"] for d in det if d["element"] not in allowed and (d["localization"].startswith("localized") or "국소" in d["flag"])]
            rows.append([name, ", ".join(bad) if bad else "없음", "허용 목록 밖 국소 원소 없음", ok(not bad)])
        elif t == "outliers":
            ids = [r["id"] for r in seg["regions"] if seg["out"].get(r["id"])]
            rows.append([name, f"{len(ids)}개" + (f" (R{', R'.join(map(str, ids))})" if ids else ""), f"<= {ch.get('max', 0)}개", ok(len(ids) <= ch.get("max", 0))])
    return rows
