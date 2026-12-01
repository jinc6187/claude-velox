"""ROI 비교: 같은 박편 안의 불량 영역(A)과 정상 이웃(B)을 사람이 지정해 비교.
위치/크기/두께 차이에 덜 민감하도록 픽셀당 카운트와 원소 비(기준원소 대비)를 함께 본다.
스펙트럼 피팅으로 피크 중첩을 분리한 net counts와 포아송 불확도를 사용."""
from __future__ import annotations
import numpy as np
from matplotlib.path import Path
from .quant import fit_spectrum_err


def mask_rect(shape, x0, y0, x1, y1):
    m = np.zeros(shape[:2], bool)
    xa, xb = sorted((int(round(x0)), int(round(x1))))
    ya, yb = sorted((int(round(y0)), int(round(y1))))
    m[max(0, ya):yb + 1, max(0, xa):xb + 1] = True
    return m


def mask_polygon(shape, pts):
    ny, nx = shape[:2]
    yy, xx = np.mgrid[0:ny, 0:nx]
    return Path(pts).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(ny, nx)


def compare_regions(si, mask_a, mask_b, elements, nuisance=("Cu",), ref_element=None, z_thr=3.0):
    na, nb = int(mask_a.sum()), int(mask_b.sum())
    if min(na, nb) < 4:
        raise ValueError("ROI가 너무 작습니다 (4 픽셀 미만)")
    fa = fit_spectrum_err(si, si.sum_spectrum(mask_a), elements, nuisance)
    fb = fit_spectrum_err(si, si.sum_spectrum(mask_b), elements, nuisance)
    ref = None
    if ref_element:
        ref = next((k for k in fa if k.split("_")[0] == ref_element.capitalize()), None)
    rows = []
    for k in fa:
        ca, sa = fa[k]; cb, sb = fb[k]
        ra, rb = ca / na, cb / nb
        ea, eb = sa / na, sb / nb
        z = (ra - rb) / np.sqrt(ea ** 2 + eb ** 2 + 1e-12)
        row = dict(line=k, rate_A=ra, rate_B=rb, err_A=ea, err_B=eb, z=float(z), flag=abs(z) > z_thr)
        if ref and k != ref:
            (rA, sRA), (rB, sRB) = fa[ref], fb[ref]
            if rA > 3 * sRA and rB > 3 * sRB and ca > 3 * sa and cb > 3 * sb:   # 둘 다 유의할 때만 비율 계산
                qa, qb = ca / rA, cb / rB
                eqa = qa * np.hypot(sa / ca, sRA / rA)
                eqb = qb * np.hypot(sb / cb, sRB / rB)
                row.update(ratio_A=qa, ratio_B=qb, ratio_z=float((qa - qb) / np.hypot(eqa, eqb)))
        rows.append(row)
    return dict(rows=rows, n_A=na, n_B=nb, ref=ref)


def format_rows(res):
    out = []
    for r in res["rows"]:
        s = f"{r['line']:8s} A={r['rate_A']:.3f}±{r['err_A']:.3f}  B={r['rate_B']:.3f}±{r['err_B']:.3f}  z={r['z']:+.1f}"
        if "ratio_z" in r:
            s += f"  | /{res['ref']}: A={r['ratio_A']:.2f} B={r['ratio_B']:.2f} z={r['ratio_z']:+.1f}"
        out.append(s + ("  <== FLAG" if r["flag"] else ""))
    return out


def plot_spectra_compare(si, mask_a, mask_b, path, e_max=12.0):
    """A/B 스펙트럼을 픽셀당 카운트로 겹쳐 그림 + 차이."""
    import matplotlib.pyplot as plt
    from ..core.utils import save_fig
    E = si.energy
    sel = (E >= 0.3) & (E <= e_max)
    a = si.sum_spectrum(mask_a) / mask_a.sum()
    b = si.sum_spectrum(mask_b) / mask_b.sum()
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    ax.semilogy(E[sel], np.clip(a[sel], 1e-3, None), lw=0.8, label="A (대상)", color="tab:red")
    ax.semilogy(E[sel], np.clip(b[sel], 1e-3, None), lw=0.8, label="B (기준)", color="tab:blue")
    ax.set_ylabel("counts / pixel"); ax.legend(fontsize=8)
    ax2.plot(E[sel], (a - b)[sel], lw=0.7, color="k"); ax2.axhline(0, color="gray", lw=0.5)
    ax2.set_ylabel("A - B"); ax2.set_xlabel("Energy (keV)")
    return save_fig(fig, path)
