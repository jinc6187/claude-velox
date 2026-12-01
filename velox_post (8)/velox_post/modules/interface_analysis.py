"""계면 프로파일: 선을 따라 '구간별 스펙트럼을 합산 → 포아송 가중 피팅'으로 조성(at%)과 오차를 얻고,
사람이 지정(또는 자동 검출)한 계면을 0으로 정렬해 전이 폭(10-90%), 계면 양쪽 수준, 구배, 비대칭, 혼합(excess),
평행 측정 균일도를 계산하고 Ref/Fail을 비교한다.
주의: 10-90% 폭은 EDS 분해능/박편 두께로 부풀어 보이므로 같은 조건의 Ref/Fail 상대 비교에만 의미가 있다."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from ..core.xray_db import LINES, parse_elements
from . import quant, composition as cp


def _geom(si, p0, p1):
    (x0, y0), (x1, y1) = p0, p1
    L = float(np.hypot(x1 - x0, y1 - y0))
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    ys, xs = np.mgrid[:si.shape[0], :si.shape[1]]
    t = (xs - x0) * ux + (ys - y0) * uy
    u = -(xs - x0) * uy + (ys - y0) * ux
    return L, t, u


def extract_profile(si, p0, p1, width, elements, nuisance=("Cu",), kf=None, step_px=2.0, e_min=0.4,
                    include_low_e=False, n_mc=150):
    """반환 dict(dist[nm], at{el}, at_sd{el}, haadf, n_pix, ...). at%는 k-factor(kf)로 환산(미지정=1)."""
    kf = kf or {}
    L, t, u = _geom(si, p0, p1)
    inside = np.abs(u) <= width / 2
    edges = np.arange(0.0, L + 1e-9, step_px)
    if len(edges) < 3:
        raise ValueError("선이 너무 짧습니다")
    comps = parse_elements(list(elements))
    nuis = [c for c in parse_elements(list(nuisance)) if c[0] not in {e for e, _ in comps}]
    allc = comps + nuis
    e_hi = min(si.energy[-1], max(max(e for e, _ in LINES[el][fam]) for el, fam in allc) + 0.8)
    line_mask = inside & (t >= 0) & (t <= L)
    bg_spec = si.sum_spectrum(line_mask)
    A, names, nl, sel = quant.build_design(si, allc, e_min, e_hi, sum_spec=bg_spec)
    nq = len(comps)
    dist, at, at_sd, hd, npix = [], {}, {}, [], []
    for i in range(len(edges) - 1):
        m = inside & (t >= edges[i]) & (t < edges[i + 1])
        c = 0.5 * (edges[i] + edges[i + 1]) * si.pixel_size
        if m.sum() < 3:
            continue
        y = si.sum_spectrum(m)[sel]
        w = 1.0 / np.clip(y, 1, None)
        coef = np.zeros(A.shape[1])
        for _ in range(5):
            coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
            w = 1.0 / np.clip(A @ coef, 1, None)
        cov = np.linalg.pinv((A * w[:, None]).T @ A)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
        fit = {names[j].split("_")[0]: (float(coef[j]), float(sd[j])) for j in range(nq)}
        comp = cp.composition(fit, kf, include_low_e, n_mc=n_mc, seed=i)
        for e, v in comp.items():
            at.setdefault(e, []).append(v["at"]); at_sd.setdefault(e, []).append(v["at_sd"])
        dist.append(c); npix.append(int(m.sum()))
        hd.append(float(si.haadf[m].mean()) if si.haadf is not None else np.nan)
    return dict(dist=np.array(dist), at={e: np.array(v) for e, v in at.items()}, at_sd={e: np.array(v) for e, v in at_sd.items()},
                haadf=np.array(hd), n_pix=np.array(npix), px=si.pixel_size, unit=si.pixel_unit, step_nm=step_px * si.pixel_size,
                length=L * si.pixel_size, p0=tuple(p0), p1=tuple(p1), width=width)


def detect_interfaces(prof, rel=0.3, min_sep_steps=3):
    """원소 프로파일 기울기(+HAADF)로 계면 후보 위치(nm) 자동 검출"""
    g = 0
    for e, a in prof["at"].items():
        s = ndimage.gaussian_filter1d(a, 0.8)
        rng = np.ptp(s)
        if rng > 5:
            g = g + np.abs(np.gradient(s)) / rng
    if np.ndim(g) == 0:
        return []
    pk, _ = find_peaks(ndimage.gaussian_filter1d(g, 0.7), prominence=rel * g.max(), distance=min_sep_steps)
    return [float(prof["dist"][i]) for i in pk]


def _levels(d, y, x0, lo, hi, frac=(0.1, 0.5, 0.9)):
    """x0 주변 [lo,hi] 구간에서 L→R 전이의 frac 수준 위치(nm). 못 찾으면 NaN"""
    m = (d >= lo) & (d <= hi)
    if m.sum() < 3:
        return [np.nan] * len(frac)
    dd, yy = d[m], y[m]
    L, R = yy[: max(1, len(yy) // 5)].mean(), yy[-max(1, len(yy) // 5):].mean()
    if abs(R - L) < 1e-6:
        return [np.nan] * len(frac)
    out = []
    for f in frac:
        lev = L + f * (R - L)
        s = np.sign(yy - lev)
        idx = np.where(s[:-1] * s[1:] < 0)[0]
        if not len(idx):
            out.append(np.nan); continue
        xs = [dd[j] + (lev - yy[j]) / (yy[j + 1] - yy[j]) * (dd[j + 1] - dd[j]) for j in idx]
        out.append(min(xs, key=lambda x: abs(x - x0)))
    return out


def interface_metrics(prof, positions, n_mc=200, min_step=10.0, seed=0, smooth=0.7):
    """계면별/원소별 지표. positions: nm 리스트(정렬됨). 반환 list[dict]"""
    rng = np.random.default_rng(seed)
    d = prof["dist"]
    # 구간 평균(box)과 평활이 폭을 부풀리는 몫을 제곱합으로 보정 (EDS 빔 퍼짐/박편 두께 효과는 보정하지 못함)
    w_inst = 2.563 * np.sqrt((prof["step_nm"] / np.sqrt(12)) ** 2 + (smooth * prof["step_nm"]) ** 2)
    corr = lambda w: float(np.sqrt(max(w * w - w_inst * w_inst, 0.0)))
    pos = sorted(positions)
    bounds = [d[0]] + pos + [d[-1]]
    rows = []
    for k, x0 in enumerate(pos):
        lo_b, hi_b = (bounds[k] + x0) / 2, (x0 + bounds[k + 2]) / 2          # 이웃 계면까지의 중간
        for e, a in prof["at"].items():
            sd = prof["at_sd"][e]
            s = ndimage.gaussian_filter1d(a, smooth)
            lm = (d >= bounds[k] + 0.2 * (x0 - bounds[k])) & (d <= x0 - 0.3 * (x0 - bounds[k]))
            rm = (d >= x0 + 0.3 * (bounds[k + 2] - x0)) & (d <= bounds[k + 2] - 0.2 * (bounds[k + 2] - x0))
            if lm.sum() < 1 or rm.sum() < 1:
                continue
            Lv, Rv = float(a[lm].mean()), float(a[rm].mean())
            row = dict(interface=k + 1, x0=x0, element=e, L=Lv, R=Rv, delta=Rv - Lv)
            zone = (d >= x0 - 3 * prof["step_nm"]) & (d <= x0 + 3 * prof["step_nm"])
            if zone.sum() >= 2:
                row["excess"] = float(a[zone].max() - max(Lv, Rv))
            if abs(Rv - Lv) >= min_step:
                x10, x50, x90 = _levels(d, s, x0, lo_b, hi_b)
                ws = []
                for _ in range(n_mc):
                    sm = ndimage.gaussian_filter1d(np.clip(rng.normal(a, np.maximum(sd, 1e-6)), 0, 100), smooth)
                    q = _levels(d, sm, x0, lo_b, hi_b, (0.1, 0.9))
                    if np.isfinite(q).all():
                        ws.append(corr(abs(q[1] - q[0])))
                row.update(width_raw=abs(x90 - x10) if np.isfinite([x10, x90]).all() else np.nan,
                           width=corr(abs(x90 - x10)) if np.isfinite([x10, x90]).all() else np.nan,
                           width_sd=float(np.std(ws)) if len(ws) > 5 else np.nan, x10=x10, x50=x50, x90=x90)
                row["resolved"] = bool(np.isfinite(row["width"]) and row["width"] >= 2 * prof["step_nm"])   # 구간 폭의 2배 미만이면 분해능 이하
                gz = np.abs(np.gradient(s, d))[zone] if zone.sum() >= 2 else np.array([np.nan])
                row["grad"] = float(np.nanmax(gz))
                if np.isfinite([x10, x50, x90]).all():
                    a_, b_ = abs(x50 - x10), abs(x90 - x50)
                    row["asym"] = float((a_ - b_) / (a_ + b_ + 1e-12))
            rows.append(row)
    return rows


def refine_position(prof, expected, radius_nm):
    """기대 위치 ±radius 안에서 기울기가 최대인 위치로 보정(평행 측정에서 계면 어긋남 보정)"""
    g = 0
    for e, a in prof["at"].items():
        s = ndimage.gaussian_filter1d(a, 0.8)
        if np.ptp(s) > 5:
            g = g + np.abs(np.gradient(s)) / np.ptp(s)
    if np.ndim(g) == 0:
        return expected
    m = np.abs(prof["dist"] - expected) <= radius_nm
    return float(prof["dist"][m][np.argmax(g[m])]) if m.any() else expected


def uniformity(si, p0, p1, width, elements, nuisance, kf, x0_nm, interface_index=1, n_par=3, step_px=2.0, spacing=None, **kw):
    """같은 선을 계면 방향으로 평행 이동한 n_par개 측정으로 전이 폭의 산포(CV) 계산. 반환 dict(widths{el:[...]}, mean, sd, cv)"""
    (x0, y0), (x1, y1) = p0, p1
    L = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx_, ny_ = -uy, ux
    sp = spacing or width
    widths = {}
    for k in range(n_par):
        off = (k - (n_par - 1) / 2) * sp
        q0, q1 = (x0 + nx_ * off, y0 + ny_ * off), (x1 + nx_ * off, y1 + ny_ * off)
        pr = extract_profile(si, q0, q1, width, elements, nuisance, kf, step_px, **kw)
        xr = refine_position(pr, x0_nm, 3 * pr["step_nm"])
        for r in interface_metrics(pr, [xr], n_mc=60, seed=k):
            if np.isfinite(r.get("width", np.nan)):
                widths.setdefault(r["element"], []).append(r["width"])
    out = {e: dict(widths=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                   cv=float(np.std(v, ddof=1) / np.mean(v) * 100) if len(v) > 1 and np.mean(v) > 0 else np.nan, n=len(v))
           for e, v in widths.items()}
    return out


def compare_interfaces(m_ref, m_fail, z_thr=3.0):
    """같은 번호 계면의 원소별 Ref/Fail 비교. m_*: interface_metrics 행 중 한 계면(interface 필드 동일)의 리스트."""
    by_f = {r["element"]: r for r in m_fail}
    rows = []
    for r in m_ref:
        f = by_f.get(r["element"])
        if f is None:
            continue
        row = dict(element=r["element"], ref_L=r["L"], ref_R=r["R"], fail_L=f["L"], fail_R=f["R"],
                   dL=f["L"] - r["L"], dR=f["R"] - r["R"], ref_excess=r.get("excess", np.nan), fail_excess=f.get("excess", np.nan))
        if "width" in r and "width" in f and np.isfinite([r["width"], f["width"]]).all():
            sd = np.hypot(r.get("width_sd", np.nan) if np.isfinite(r.get("width_sd", np.nan)) else 0,
                          f.get("width_sd", np.nan) if np.isfinite(f.get("width_sd", np.nan)) else 0)
            row.update(ref_w=r["width"], fail_w=f["width"], dw=f["width"] - r["width"], w_sd=float(sd),
                       z_w=(f["width"] - r["width"]) / (sd + 1e-6), ref_grad=r.get("grad", np.nan), fail_grad=f.get("grad", np.nan),
                       ref_asym=r.get("asym", np.nan), fail_asym=f.get("asym", np.nan))
            row["flag"] = abs(row["z_w"]) > z_thr and abs(row["dw"]) > 0.3 * min(r["width"], f["width"])
        else:
            row["flag"] = (abs(row["dL"]) > 10 or abs(row["dR"]) > 10)
        rows.append(row)
    return rows
