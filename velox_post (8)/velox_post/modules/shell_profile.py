"""NS 등 코어를 감싼 shell(HK/WFM 등)의 표면 법선 방향 프로파일과 섹터별 두께.
직선이 아니라 코어 경계로부터의 거리(signed distance)를 기준으로 평균하므로 곡면/둘러싸는 구조에 적용 가능.
주의: EDS 공간분해능/박편 두께 때문에 수 nm 이하 두께는 '상대 비교'로만 해석할 것."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from .composition import _at_wt, LOW_E

SECTORS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]


def _width_at_half(d, y):
    """프로파일 y(d)의 최대값 기준 반치폭(FWHM, 선형 보간). 양쪽이 반치 아래로 내려가지 않으면 NaN."""
    if len(y) < 3 or not np.isfinite(y).all():
        return np.nan, np.nan, np.nan
    j = int(np.argmax(y)); pk = y[j]
    if pk < 15.0:
        return np.nan, np.nan, pk
    h = pk / 2
    if np.mean(y[-2:]) > h:                       # 바깥쪽 끝까지 반치 아래로 내려오지 않음 = shell이 아니라 충진/배경
        return np.nan, float(d[j]), pk
    left = np.nan; right = np.nan
    for i in range(j, 0, -1):
        if y[i - 1] < h <= y[i]:
            left = d[i - 1] + (h - y[i - 1]) / (y[i] - y[i - 1]) * (d[i] - d[i - 1]); break
    for i in range(j, len(y) - 1):
        if y[i + 1] < h <= y[i]:
            right = d[i] + (y[i] - h) / (y[i] - y[i + 1]) * (d[i + 1] - d[i]); break
    return (right - left if np.isfinite(left) and np.isfinite(right) else np.nan), float(d[j]), pk


def shell_profile(core, maps: dict, pixel_size=1.0, unit="px", kf=None, others=None, dmin=-3, dmax=14, n_sectors=8,
                  include_low_e=False):
    """core: bool 마스크, maps: {'Hf_L': 2D net counts}, others: 같은 종류의 다른 코어 합집합(영역 혼입 방지)"""
    kf = kf or {}
    out_d = ndimage.distance_transform_edt(~core) - 0.5
    in_d = -(ndimage.distance_transform_edt(core) - 0.5)
    d = np.where(core, in_d, out_d)
    valid = np.ones(core.shape, bool)
    if others is not None and others.any():
        valid = ndimage.distance_transform_edt(~core) <= ndimage.distance_transform_edt(~others)
    ys, xs = np.mgrid[:core.shape[0], :core.shape[1]]
    cy, cx = ndimage.center_of_mass(core)
    ang = (np.degrees(np.arctan2(-(ys - cy), xs - cx)) + 360 + 180 / n_sectors) % 360
    sec = (ang // (360 / n_sectors)).astype(int)
    els = {k.split("_")[0]: m for k, m in maps.items() if include_low_e or k.split("_")[0] not in LOW_E}
    edges = np.arange(dmin, dmax + 1e-9, 1.0)
    centers = (edges[:-1] + edges[1:]) / 2

    def profile(selmask):
        counts = {e: np.full(len(centers), np.nan) for e in els}
        for i in range(len(centers)):
            m = selmask & valid & (d >= edges[i]) & (d < edges[i + 1])
            if m.sum() >= 3:
                for e, arr in els.items():
                    counts[e][i] = arr[m].mean()
        at = {e: np.full(len(centers), np.nan) for e in els}
        for i in range(len(centers)):
            if all(np.isfinite(counts[e][i]) for e in els):
                a, _ = _at_wt({e: counts[e][i] for e in els}, kf)
                for e in els:
                    at[e][i] = a[e]
        return counts, at

    counts, at = profile(np.ones(core.shape, bool))
    rows, thick = [], {}
    for s in range(n_sectors):
        _, ats = profile(sec == s)
        for e in els:
            w, pos, pk = _width_at_half(centers, np.nan_to_num(ats[e], nan=0.0))
            thick[(s, e)] = (w * pixel_size if np.isfinite(w) else np.nan, pos * pixel_size if np.isfinite(pos) else np.nan, pk)
    for e in els:
        vals = np.array([thick[(s, e)][0] for s in range(n_sectors)])
        tot_w, tot_pos, tot_pk = _width_at_half(centers, np.nan_to_num(at[e], nan=0.0))
        ok = vals[np.isfinite(vals)] if np.isfinite(_width_at_half(centers, np.nan_to_num(at[e], nan=0.0))[0]) else np.array([])
        rows.append(dict(element=e, peak_at=float(tot_pk), pos=float(tot_pos * pixel_size) if np.isfinite(tot_pos) else np.nan,
                         thickness=float(tot_w * pixel_size) if np.isfinite(tot_w) else np.nan,
                         sector_mean=float(ok.mean()) if len(ok) else np.nan,
                         sector_cv=float(ok.std() / ok.mean() * 100) if len(ok) > 1 and ok.mean() > 0 else np.nan,
                         n_sector=int(len(ok))))
    return dict(dist=centers * pixel_size, at=at, counts=counts, rows=rows, sector_thickness=thick, unit=unit,
                sectors=SECTORS[:n_sectors] if n_sectors == 8 else [str(i) for i in range(n_sectors)], px=pixel_size)
