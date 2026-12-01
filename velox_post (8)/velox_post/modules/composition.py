"""at% / wt% 계산과 Ref-Fail 비교표 (Monte Carlo 불확도). k-factor 규약: C_i ∝ k_i * I_i (원자분율 기준, 기준원소=1)."""
from __future__ import annotations
import numpy as np
from .quant import fit_spectrum_err

ATOMIC_WEIGHT = {
    "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "K": 39.098, "Ca": 40.078, "Sc": 44.956, "Ti": 47.867,
    "V": 50.942, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Sr": 87.62, "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95,
    "Ru": 101.07, "Rh": 102.906, "Pd": 106.42, "Ag": 107.868, "In": 114.818, "Sn": 118.710, "Sb": 121.760,
    "Te": 127.60, "I": 126.904, "Ba": 137.327, "La": 138.905, "Ce": 140.116, "Hf": 178.49, "Ta": 180.948,
    "W": 183.84, "Re": 186.207, "Pt": 195.084, "Au": 196.967, "Pb": 207.2, "Bi": 208.980,
}
LOW_E = {"B", "C", "N", "O", "F"}      # 정량 신뢰 낮음(0.7 keV 미만 선)


def _at_wt(counts: dict, kf: dict):
    els = list(counts)
    at = np.array([max(counts[e], 0.0) * kf.get(e, 1.0) for e in els])
    tot = at.sum()
    at = 100 * at / tot if tot > 0 else at
    w = at * np.array([ATOMIC_WEIGHT.get(e, 1.0) for e in els])
    wt = 100 * w / w.sum() if w.sum() > 0 else w
    return dict(zip(els, at)), dict(zip(els, wt))


def fit_region(si, mask, elements, nuisance=("Cu",)):
    """영역 스펙트럼 피팅 -> {원소: (net, sigma)} (원소 심볼 키)."""
    f = fit_spectrum_err(si, si.sum_spectrum(mask), elements, nuisance)
    return {k.split("_")[0]: v for k, v in f.items()}


def composition(fit: dict, kf: dict | None = None, include_low_e=False, n_mc=600, seed=0):
    """fit: {el:(net,sigma)} -> {el: dict(at, at_sd, wt, wt_sd, net, net_sd)}"""
    kf = kf or {}
    els = [e for e in fit if include_low_e or e not in LOW_E]
    rng = np.random.default_rng(seed)
    base_at, base_wt = _at_wt({e: fit[e][0] for e in els}, kf)
    samples_at, samples_wt = [], []
    for _ in range(n_mc):
        a, w = _at_wt({e: rng.normal(fit[e][0], fit[e][1]) for e in els}, kf)
        samples_at.append([a[e] for e in els]); samples_wt.append([w[e] for e in els])
    sa, sw = np.array(samples_at), np.array(samples_wt)
    return {e: dict(at=base_at[e], at_sd=float(sa[:, i].std()), wt=base_wt[e], wt_sd=float(sw[:, i].std()),
                    net=fit[e][0], net_sd=fit[e][1], _sa=sa[:, i], _sw=sw[:, i]) for i, e in enumerate(els)}


def compare(ref_fit, fail_fit, kf=None, include_low_e=False, z_thr=3.0):
    """Ref/Fail at%·wt% 비교표. 행: dict(element, ref_at, fail_at, d_at, d_at_sd, z_at, ref_wt, fail_wt, d_wt, flag...)"""
    A = composition(ref_fit, kf, include_low_e, seed=1)
    B = composition(fail_fit, kf, include_low_e, seed=2)
    rows = []
    for e in A:
        if e not in B:
            continue
        d_at, d_wt = B[e]["at"] - A[e]["at"], B[e]["wt"] - A[e]["wt"]
        sd_at = float(np.sqrt(A[e]["at_sd"] ** 2 + B[e]["at_sd"] ** 2))
        sd_wt = float(np.sqrt(A[e]["wt_sd"] ** 2 + B[e]["wt_sd"] ** 2))
        z = d_at / (sd_at + 1e-9)
        rows.append(dict(element=e, ref_at=A[e]["at"], ref_at_sd=A[e]["at_sd"], fail_at=B[e]["at"], fail_at_sd=B[e]["at_sd"],
                         d_at=d_at, d_at_sd=sd_at, z_at=z, ref_wt=A[e]["wt"], fail_wt=B[e]["wt"], d_wt=d_wt, d_wt_sd=sd_wt,
                         flag=abs(z) > z_thr and abs(d_at) > 0.5))
    rows.sort(key=lambda r: -abs(r["d_at"]))
    return rows


def kfactors_from_known(fit: dict, known_at: dict, ref_element: str):
    """알려진 조성(at%)의 영역으로 k 추정: k_i = (C_i/I_i)/(C_ref/I_ref)."""
    if ref_element not in fit or ref_element not in known_at:
        raise ValueError("기준 원소가 피팅/알려진 조성에 없습니다")
    base = known_at[ref_element] / max(fit[ref_element][0], 1e-9)
    return {e: (known_at[e] / max(fit[e][0], 1e-9)) / base for e in known_at if e in fit and fit[e][0] > 0}


def compare_table(rows_by_fail: dict, kind="at"):
    """Fail 여러 개의 비교표(화면/리포트 공용). rows_by_fail={'Fail1': compare() 결과,...}. 반환 [헤더, 행...]"""
    fails = list(rows_by_fail)
    by = {f: {r["element"]: r for r in rows_by_fail[f]} for f in fails}
    mx = {}
    for f in fails:
        for e, r in by[f].items():
            mx[e] = max(mx.get(e, 0), abs(r["d_at"]))
    els = sorted(mx, key=lambda e: -mx[e])
    u = "at%" if kind == "at" else "wt%"
    head = ["Element", f"Ref {u}"]
    for f in fails:
        head += [f"{f} {u}", f"{f} Δ{u}"] + ([f"{f} z"] if kind == "at" else [])
    rows = [head]
    for e in els:
        r0 = by[fails[0]][e]
        row = [e, (f"{r0['ref_at']:.1f} ± {r0['ref_at_sd']:.1f}" if kind == "at" else f"{r0['ref_wt']:.1f}")]
        for f in fails:
            r = by[f][e]
            star = " *" if r["flag"] else ""
            row += ([f"{r['fail_at']:.1f} ± {r['fail_at_sd']:.1f}", f"{r['d_at']:+.1f}{star}", f"{r['z_at']:+.0f}"] if kind == "at"
                    else [f"{r['fail_wt']:.1f}", f"{r['d_wt']:+.1f}{star}"])
        rows.append(row)
    return rows
