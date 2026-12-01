"""라인스캔: 지정한 직선(폭 평균)을 따라 원소별 net counts / at% 프로파일."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from .composition import _at_wt, LOW_E


def snap_point(p0, p1, step_deg=45.0):
    """Ctrl 직선 모드: p0에서 p1 방향을 step_deg 배수 각도로 맞춤(길이 유지)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = float(np.hypot(dx, dy))
    if L == 0:
        return tuple(p1)
    ang = np.degrees(np.arctan2(dy, dx))
    a = np.radians(round(ang / step_deg) * step_deg)
    return (p0[0] + L * np.cos(a), p0[1] + L * np.sin(a))


def sample_line(arr, p0, p1, width=5):
    (x0, y0), (x1, y1) = p0, p1
    L = max(2, int(np.hypot(x1 - x0, y1 - y0)))
    t = np.linspace(0, 1, L)
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    nx_, ny_ = -(y1 - y0) / L, (x1 - x0) / L
    offs = np.linspace(-width / 2, width / 2, max(1, int(width)))
    acc = [ndimage.map_coordinates(np.asarray(arr, float), [ys + o * ny_, xs + o * nx_], order=1, mode="nearest") for o in offs]
    return np.mean(acc, 0)


def run_linescan(maps: dict, haadf, p0, p1, width=5, pixel_size=1.0, unit="px", kf=None, smooth=1.0,
                 include_low_e=False):
    """maps: {'W_L': 2D net counts, ...}. 반환 dict(dist, counts{el}, at{el}, haadf, unit)"""
    kf = kf or {}
    n = None
    counts = {}
    for k, m in maps.items():
        el = k.split("_")[0]
        if not include_low_e and el in LOW_E:
            continue
        prof = sample_line(m, p0, p1, width)
        counts[el] = ndimage.gaussian_filter1d(prof, smooth) if smooth > 0 else prof
        n = len(prof)
    L = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    dist = np.linspace(0, L * pixel_size, n)
    at = {e: np.zeros(n) for e in counts}
    for i in range(n):
        a, _ = _at_wt({e: counts[e][i] for e in counts}, kf)
        for e in counts:
            at[e][i] = a[e]
    h = sample_line(haadf, p0, p1, width) if haadf is not None else None
    return dict(dist=dist, counts=counts, at=at, haadf=h, unit=unit, length=L * pixel_size, width=width)


def table_rows(res, step=None, use="at"):
    """표 행(리스트): [거리, 원소들...]. step 간격으로 솎아냄."""
    els = list(res["counts"])
    n = len(res["dist"])
    idx = np.arange(0, n, step or max(1, n // 25))
    head = [f"dist({res['unit']})"] + [f"{e} {'at%' if use == 'at' else 'cnt'}" for e in els]
    src = res["at"] if use == "at" else res["counts"]
    return [head] + [[f"{res['dist'][i]:.2f}"] + [f"{src[e][i]:.1f}" for e in els] for i in idx]
