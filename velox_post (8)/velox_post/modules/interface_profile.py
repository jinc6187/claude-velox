"""[2] 계면 자동 검출 + 정량 프로파일 (평면 적층 영역 또는 ROI 선 기준)."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.signal import find_peaks
from ..core.utils import save_fig
from .quant import cliff_lorimer


def estimate_normal_angle(img, sigma=2.0):
    """그래디언트 지배 방향(도, x축 기준)과 coherence(0~1)."""
    a = ndimage.gaussian_filter(np.nan_to_num(img.astype(float)), sigma)
    gx, gy = ndimage.sobel(a, axis=1), ndimage.sobel(a, axis=0)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    theta = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))
    coh = np.hypot(jxx - jyy, 2 * jxy) / (jxx + jyy + 1e-12)
    return float(theta), float(coh)


def _rot(a, ang):
    return ndimage.rotate(a.astype(float), ang, reshape=True, order=1, mode="constant", cval=np.nan)


def auto_profiles(channels: dict, ref="HAADF", sigma=2.0):
    """계면이 수평이 되도록 회전한 뒤 행 방향 평균 프로파일 추출."""
    base = channels[ref] if ref in channels else next(iter(channels.values()))
    theta, coh = estimate_normal_angle(base, sigma)
    a = (90 - theta + 90) % 180 - 90
    best = None
    for ang in (a, -a):
        t2, _ = estimate_normal_angle(np.nan_to_num(_rot(base, ang)), sigma)
        err = abs(((t2 - 90) + 90) % 180 - 90)
        if best is None or err < best[1]:
            best = (ang, err)
    ang = best[0]
    rot = {k: _rot(v, ang) for k, v in channels.items()}
    cnt = np.sum(~np.isnan(rot[next(iter(rot))]), axis=1)
    ok = cnt >= 0.6 * cnt.max()
    prof = {k: np.array([np.nanmean(v[i]) if ok[i] else np.nan for i in range(v.shape[0])])
            for k, v in rot.items()}
    rows = np.where(ok)[0]
    sl = slice(rows[0], rows[-1] + 1)
    prof = {k: v[sl] for k, v in prof.items()}
    return dict(profiles=prof, angle=float(ang), coherence=coh, rotated={k: v[sl] for k, v in rot.items()},
                z0_px=int(rows[0]))


def line_profiles(channels: dict, p0, p1, width=10):
    """ROI 선(p0=(x0,y0)→p1) 방향 프로파일, 선폭 방향 평균."""
    (x0, y0), (x1, y1) = p0, p1
    L = int(np.hypot(x1 - x0, y1 - y0))
    t = np.linspace(0, 1, L)
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    nx_, ny_ = -(y1 - y0) / max(L, 1), (x1 - x0) / max(L, 1)
    offs = np.linspace(-width / 2, width / 2, max(2, int(width)))
    prof = {}
    for k, a in channels.items():
        acc = []
        for o in offs:
            acc.append(ndimage.map_coordinates(a.astype(float), [ys + o * ny_, xs + o * nx_], order=1, mode="nearest"))
        prof[k] = np.mean(acc, 0)
    return dict(profiles=prof, angle=float(np.degrees(np.arctan2(y1 - y0, x1 - x0))), coherence=1.0,
                rotated=None, z0_px=0)


def _norm(p):
    lo, hi = np.nanpercentile(p, [5, 95])
    return (p - lo) / (hi - lo + 1e-12)


def analyze_profiles(prof: dict, pixel_size: float, unit="nm", ref="HAADF", smooth_px=1.0,
                     min_rel_prom=0.25, min_layer_px=3, kfactors=None):
    names = list(prof)
    n = len(prof[names[0]])
    z = np.arange(n)
    sm = {k: ndimage.gaussian_filter1d(np.nan_to_num(v, nan=np.nanmean(v)), smooth_px) for k, v in prof.items()}
    g = sum(np.abs(np.gradient(_norm(v))) for v in sm.values())
    g = ndimage.gaussian_filter1d(g, 1.0)
    pk, _ = find_peaks(g, prominence=min_rel_prom * g.max(), distance=min_layer_px)
    bounds = [0] + [int(p) for p in pk] + [n]
    layers = []
    elem_ch = [k for k in names if k != ref]
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        if b - a < 2:
            continue
        m0, m1 = a + int(0.2 * (b - a)), max(a + int(0.2 * (b - a)) + 1, b - int(0.2 * (b - a)))
        vals = {k: float(np.nanmean(prof[k][m0:m1])) for k in names}
        comp = cliff_lorimer({k: max(vals[k], 0) for k in elem_ch}, kfactors) if elem_ch else {}
        dom = max(comp, key=comp.get) if comp else ""
        layers.append(dict(idx=len(layers), z0=a, z1=b, thickness=(b - a) * pixel_size,
                           partial=(i == 0 or i == len(bounds) - 2), values=vals, composition=comp,
                           dominant=dom))
    ifaces = []
    for i in range(len(layers) - 1):
        L, R = layers[i], layers[i + 1]
        zb = L["z1"]
        best_k, best_d = None, 0
        for k in names:
            d = abs(R["values"][k] - L["values"][k]) / (np.nanstd(prof[k]) + 1e-12)
            if d > best_d:
                best_k, best_d = k, d
        width = float("nan")
        if best_k is not None and best_d > 0.3:
            p = ndimage.gaussian_filter1d(np.nan_to_num(prof[best_k], nan=np.nanmean(prof[best_k])), 0.7)
            l1, l2 = L["values"][best_k], R["values"][best_k]
            lo_i, hi_i = (L["z0"] + L["z1"]) // 2, (R["z0"] + R["z1"]) // 2
            seg = p[lo_i:hi_i + 1]
            def cross(level):
                s = np.sign(seg - level)
                idx = np.where(s[:-1] * s[1:] < 0)[0]
                if not len(idx):
                    return None
                xs = [lo_i + j + (level - seg[j]) / (seg[j + 1] - seg[j]) for j in idx]
                return min(xs, key=lambda x: abs(x - zb))
            z10, z90 = cross(l1 + 0.1 * (l2 - l1)), cross(l1 + 0.9 * (l2 - l1))
            if z10 is not None and z90 is not None:
                width = abs(z90 - z10) * pixel_size
        ifaces.append(dict(idx=i, z=zb, width=width, channel=best_k))
    return dict(layers=layers, interfaces=ifaces, pixel_size=pixel_size, unit=unit, ref=ref,
                z=z, profiles=prof)


def plot_profiles(res, rot_img, path, angle=0.0):
    prof, ps, u = res["profiles"], res["pixel_size"], res["unit"]
    z = res["z"] * ps
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(9, 5), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.4]))
    if rot_img is not None:
        a0.imshow(rot_img, cmap="gray", extent=[0, rot_img.shape[1] * ps, z[-1] + ps, 0])
        a0.set_title(f"rotated HAADF ({angle:.1f} deg)", fontsize=9)
    for k, v in prof.items():
        a1.plot(_norm(v), z, label=k, lw=1.2)
    for it in res["interfaces"]:
        for a in (a0, a1):
            a.axhline(it["z"] * ps, color="r", lw=0.6, ls="--")
    for L in res["layers"]:
        a1.text(1.02, (L["z0"] + L["z1"]) / 2 * ps, f"L{L['idx']}:{L['dominant']}", fontsize=7, va="center",
                transform=a1.get_yaxis_transform())
    if rot_img is None:
        a1.invert_yaxis()                       # 이미지가 있으면 sharey로 이미 위가 0
    a1.legend(fontsize=7); a1.set_xlabel("normalized intensity")
    a0.set_ylabel(f"z ({u})")
    return save_fig(fig, path)
