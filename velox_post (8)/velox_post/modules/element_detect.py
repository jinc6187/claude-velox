"""원소 자동 탐지(추천): 피크 탐색 결과를 원소 단위로 모아 신뢰도/중첩/국소성과 함께 제시. 확정은 사람이 한다."""
from __future__ import annotations
import numpy as np
from ..core.xray_db import LINES, DEFAULT_ARTIFACTS
from . import unknown_peak as up


def _fam_of(label):            # 'W_La' -> ('W','L')
    el, f = label.split("_")
    return el, f[0]


def detect_elements(si, mask=None, min_snr=5.0, artifacts=DEFAULT_ARTIFACTS, local_scan=True, max_fit=14):
    """반환: list[dict(element, family, confidence, snr, lines, notes, flag, localization)] (신뢰도/SNR 순)."""
    res = up.screen(si, [], artifacts=artifacts, min_snr=min_snr, make_maps=False, local_scan=local_scan, mask=mask)
    cand = {}
    for p in res["peaks"]:
        if not p["best"]:
            continue
        el, fam = _fam_of(p["best"])                      # 피크의 '소유자'는 가장 가까운 후보 1개. 나머지는 겹침 메모
        c = cand.setdefault(el, dict(element=el, fams={}, lines=[], notes=[], tile=False, partial=True))
        f = c["fams"].setdefault(fam, dict(snr=0.0, primary=False, unamb=False))
        f["snr"] = max(f["snr"], p["snr"])
        if p["best"].endswith("a"):
            f["primary"] = True
        # 모호하지 않음: 대안이 없거나, 대안보다 에너지 일치가 3배 이상 좋음
        if not p["alternatives"] or min(p["alt_dE"]) >= max(0.02, 3 * p["dE"]):
            f["unamb"] = True
        c["lines"].append(f"{p['best']}({p['E_keV']:.2f})")
        if p.get("support") == "full":
            c["partial"] = False
        if p["alternatives"]:
            c["notes"].append(f"{p['best']} 피크는 {', '.join(p['alternatives'])} 와 겹칠 수 있음")
        c["notes"] += [n for n in p["notes"] if "합피크" in n or "탈출" in n]
        if str(p.get("source", "")).startswith("tile"):
            c["tile"] = True
    out = []
    for el, c in cand.items():
        # 패밀리 선택: 중첩 없는 패밀리 우선, 그다음 SNR
        fam = max(c["fams"], key=lambda f: (c["fams"][f]["unamb"], c["fams"][f]["primary"], c["fams"][f]["snr"]))
        f = c["fams"][fam]
        snr = f["snr"]
        low_e = LINES[el][fam][0][0] < 0.7
        conf = "high" if (snr >= 15 and f["unamb"] and not c["partial"]) else \
               "medium" if snr >= 8 and (f["unamb"] or not c["partial"]) else "low"
        if low_e and conf == "high":
            conf = "medium"
        flag = ""
        notes = sorted(set(c["notes"]))
        if low_e:
            notes.append("0.7 keV 미만 선: 정성만 가능")
        if c["partial"]:
            notes.append("보조선(Kβ/Lβ 등) 미검출 또는 불일치: 단독 근거로 확정하지 말 것")
        out.append(dict(element=el, family=fam, confidence=conf, snr=round(snr, 1), lines=sorted(set(c["lines"])),
                        notes=notes, flag=flag, tile=c["tile"], localization=""))
    mx = max([d["snr"] for d in out] + [1.0])
    for d in out:      # 아티팩트 의심: 아티팩트에 흔한 원소이면서 시료 주요 신호 대비 약할 때만
        if d["element"] in artifacts and d["snr"] < 0.25 * mx:
            d["flag"] = "artifact-suspect"
    out.sort(key=lambda d: ({"high": 0, "medium": 1, "low": 2}[d["confidence"]], -d["snr"]))
    # 분포 판정: 후보 전체를 한 번에 피팅(중첩 분리)한 맵으로
    if len(out) > 0:
        from .quant import fit_cube
        top = [d for d in out if d["confidence"] != "low" or d["tile"]][:max_fit]
        try:
            fc = fit_cube(si, [f"{d['element']}:{d['family']}" for d in top], nuisance=())
            for d in top:
                m = fc["maps"][f"{d['element']}_{d['family']}"]
                d["localization"] = up.classify_localization(m)[0]
                d["map"] = m
        except Exception:
            pass
        for d in out:
            if d["flag"] == "artifact-suspect" and d["localization"].startswith("localized"):
                d["flag"] = "국소 분포(아티팩트 원소지만 시료 내 존재 가능)"
    return out
