"""파운드리 시료에서 흔한 피크 중첩을 라인 DB로부터 자동 점검 + 모듈별 프리셋."""
from __future__ import annotations
import json, os
from ..core.xray_db import LINES, parse_elements


def line_overlaps(si, comps, factor=1.2, min_w=0.1):
    """comps: [(el,fam)]. 라인 쌍 간격이 factor*FWHM 미만이면 경고. 심각도: <0.6 FWHM = high."""
    out = []
    items = [(el, fam, e, w) for el, fam in comps for (e, w) in LINES[el][fam] if w >= min_w]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            if a[0] == b[0]:
                continue
            de = abs(a[2] - b[2])
            fw = float(si.fwhm((a[2] + b[2]) / 2))
            if de < factor * fw:
                out.append(dict(a=f"{a[0]}_{a[1]}({a[2]:.3f})", b=f"{b[0]}_{b[1]}({b[2]:.3f})",
                                dE_eV=round(de * 1000), severity="high" if de < 0.6 * fw else "medium",
                                pair=(a[0], a[1], b[0], b[1])))
    seen, uniq = set(), []
    for o in sorted(out, key=lambda o: o["dE_eV"]):
        k = o["pair"]
        if k in seen:
            continue
        seen.add(k); uniq.append(o)
    return uniq


def advice(si, comps, ov):
    """겹치는 쌍마다, 다른 패밀리로 바꾸면 해소되는지 제안."""
    msgs = []
    cur = {c for c in comps}
    for o in ov:
        el_a, fam_a, el_b, fam_b = o["pair"]
        tip = ""
        for el, fam in ((el_a, fam_a), (el_b, fam_b)):
            for alt in LINES[el]:
                if alt == fam:
                    continue
                trial = [c for c in cur if c[0] != el] + [(el, alt)]
                if not any({(x["pair"][0], x["pair"][1]), (x["pair"][2], x["pair"][3])} & {(el, alt)}
                           for x in line_overlaps(si, trial)):
                    tip = f"{el}:{alt} 로 바꾸면 이 중첩은 해소됨"
                    break
            if tip:
                break
        msgs.append(f"[{o['severity']}] {o['a']} ↔ {o['b']} (간격 {o['dE_eV']} eV)" + (f" - {tip}" if tip else
                    " - 대체 패밀리 없음: 피팅 결과를 정성으로만 해석"))
    return msgs


LOW_E_NOTE = "C, N, O, B 등 0.7 keV 미만 선은 흡수/배경/중첩 때문에 정량 불가, 정성(존재 여부) 위주로만 해석할 것"


def load_presets(path: str | None = None):
    path = path or os.path.join(os.path.dirname(__file__), "..", "presets.json")
    if os.path.isfile(path):
        return json.load(open(path, encoding="utf-8"))
    return {}
