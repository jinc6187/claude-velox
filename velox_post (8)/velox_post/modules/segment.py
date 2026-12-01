"""구조 자동 분할: 조성(NMF) 또는 HAADF 강도로 영역을 나누고 영역별 치수/조성을 계산.
반복 구조끼리 비교해 이상 후보를 제안한다. (좌표/ROI 시작 위치에 무관: 객체 단위)"""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
from . import phase_separation as ps
from . import composition as cp
from .quant import fit_cube


def _merge_similar(frac, spectra, thr=0.95):
    """스펙트럼이 거의 같은 성분(코사인 유사도>thr)은 하나로 합침(같은 상의 두께차 과분할 방지)."""
    k = frac.shape[-1]
    H = spectra / (np.linalg.norm(spectra, axis=1, keepdims=True) + 1e-12)
    S = H @ H.T
    parent = list(range(k))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(k):
        for j in range(i + 1, k):
            if S[i, j] > thr:
                parent[find(j)] = find(i)
    roots = sorted({find(i) for i in range(k)})
    out = np.stack([sum(frac[..., i] for i in range(k) if find(i) == r) for r in roots], -1)
    return out


def _haadf_split(lab, haadf, sigma=1.0, min_frac=0.05, sep=4.0):
    """같은 원소로 분류된 영역 안에서 HAADF 밝기가 뚜렷하게 둘로 갈리면(예: NS Si vs ILD) 라벨을 분리."""
    if haadf is None:
        return lab
    h = ndimage.gaussian_filter(haadf.astype(float), sigma)
    nxt = int(lab.max()) + 1
    out = lab.copy()
    for l in np.unique(lab):
        m = lab == l
        if m.sum() < 60:
            continue
        v = h[m].reshape(-1, 1)
        km = KMeans(n_clusters=2, n_init=3, random_state=0).fit(v)
        c = km.cluster_centers_.ravel(); k = km.labels_
        lo, hi = (0, 1) if c[0] < c[1] else (1, 0)
        n_hi, n_lo = (k == hi).sum(), (k == lo).sum()
        pooled = np.sqrt((v[k == hi].var() * n_hi + v[k == lo].var() * n_lo) / len(v)) + 1e-9
        if min(n_hi, n_lo) >= min_frac * len(v) and (c[hi] - c[lo]) > sep * pooled:
            idx = np.flatnonzero(m.ravel())
            out.ravel()[idx[k == hi]] = nxt; nxt += 1
    return out


def element_label_map(si, elements, nuisance, kf, sigma=1.0):
    """원소(k 보정 강도) 최대값으로 라벨 -> 풀해상도에서 얇은 층도 분리. 반환 (라벨맵, 원소명 리스트, 원소 맵)"""
    fc = fit_cube(si, list(elements), nuisance)
    names = [k.split("_")[0] for k in fc["maps"]]
    F = np.stack([ndimage.gaussian_filter(np.clip(m, 0, None) * (kf or {}).get(n, 1.0), sigma)
                  for n, m in zip(names, fc["maps"].values())], -1)
    lab = F.argmax(-1)
    return _haadf_split(lab, si.haadf, sigma), names, fc["maps"]


def phase_label_map(si, method="nmf", n_phase=None, sigma=1.0, merge_thr=0.95):
    """반환: (ny,nx) int 라벨 맵"""
    ny, nx = si.data.shape[:2]
    if method == "haadf" and si.haadf is not None:
        h = ndimage.gaussian_filter(si.haadf.astype(float), sigma).reshape(-1, 1)
        k = int(n_phase or 4)
        lab = KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(h).reshape(ny, nx)
        order = np.argsort([h[lab.ravel() == i].mean() for i in range(k)])
        remap = np.zeros(k, int); remap[order] = np.arange(k)
        return remap[lab]
    b = 2
    res = ps.separate(si, n_phase, spatial_bin=b)
    frac = _merge_similar(res["maps"] / (res["maps"].sum(-1, keepdims=True) + 1e-12), res["spectra"], merge_thr)
    frac = np.stack([ndimage.gaussian_filter(frac[..., i], sigma) for i in range(frac.shape[-1])], -1)
    lab = frac.argmax(-1)
    lab = np.repeat(np.repeat(lab, b, 0), b, 1)
    pad_y, pad_x = ny - lab.shape[0], nx - lab.shape[1]
    if pad_y > 0 or pad_x > 0:
        lab = np.pad(lab, ((0, max(pad_y, 0)), (0, max(pad_x, 0))), mode="edge")
    return lab[:ny, :nx]


def _props(mask, px):
    ys, xs = np.nonzero(mask)
    pts = np.c_[xs, ys].astype(float)
    c = pts.mean(0)
    if len(pts) > 2:
        w, v = np.linalg.eigh(np.cov((pts - c).T))
        proj = (pts - c) @ v
        ext = proj.max(0) - proj.min(0) + 1
    else:
        ext = np.array([1.0, 1.0])
    # 라벨 표시 위치: 영역 안쪽에서 가장 깊은 점(링 모양 영역에서도 영역 위에 표시됨)
    dist = ndimage.distance_transform_edt(mask)
    ay, ax = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return dict(anchor=(float(ax), float(ay)), area_px=int(mask.sum()), area_nm2=float(mask.sum() * px * px), centroid=(float(c[0]), float(c[1])),
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                minor=float(ext.min() * px), major=float(ext.max() * px))


def segment(si, elements=(), nuisance=("Cu",), kf=None, method="elements", n_phase=None, min_px=30, sigma=1.0, si_fit=None):
    """method: 'elements'(권장, 원소 목록 필요) | 'nmf'(비지도 조성) | 'haadf'(강도)"""
    if method == "elements" and elements:
        lab, _, _ = element_label_map(si_fit if si_fit is not None else si, elements, nuisance, kf, sigma)
    else:
        lab = phase_label_map(si, "nmf" if method == "elements" else method, n_phase, sigma)
    # 작은 조각은 가장 가까운 큰 영역으로 흡수(구멍 방지)
    keep = np.zeros(lab.shape, bool)
    regions_raw = []
    for l in np.unique(lab):
        cc, n = ndimage.label(lab == l)
        for i in range(1, n + 1):
            m = cc == i
            if m.sum() >= min_px:
                keep |= m
                regions_raw.append((int(l), m))
    if not keep.all() and keep.any():
        idx = ndimage.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        lab = lab[idx[0], idx[1]]
        regions_raw = []
        for l in np.unique(lab):
            cc, n = ndimage.label(lab == l)
            for i in range(1, n + 1):
                m = cc == i
                if m.sum() >= min_px:
                    regions_raw.append((int(l), m))
    regions, rmap = [], -np.ones(lab.shape, int)
    for i, (l, m) in enumerate(sorted(regions_raw, key=lambda t: np.nonzero(t[1])[0].mean())):
        r = dict(id=i + 1, label=l, mask=m, **_props(m, si.pixel_size))
        x0, y0, x1, y1 = r["bbox"]
        r["border"] = bool(x0 <= 0 or y0 <= 0 or x1 >= m.shape[1] - 1 or y1 >= m.shape[0] - 1)   # 시야 가장자리에 걸린 영역
        rmap[m] = i
        r["comp"], r["dominant"] = {}, f"L{l}"
        if elements:
            try:
                fit = cp.fit_region(si, m, list(elements), nuisance)
                c = cp.composition(fit, kf or {}, False, n_mc=50)
                r["comp"] = {e: v["at"] for e, v in c.items()}
                if r["comp"]:
                    top = max(r["comp"], key=r["comp"].get)
                    r["dominant"] = top if r["comp"][top] > 0 else f"L{l}"
            except Exception:
                pass
        regions.append(r)
    return dict(regions=regions, region_map=rmap, label_map=lab, px=si.pixel_size, unit=si.pixel_unit)


def region_outliers(regions, z_thr=3.5):
    """같은 종류(dominant)의 반복 영역(3개 이상)끼리 robust z로 이상 후보 표시. 반환: {id: [(feature, z), ...]}"""
    out = {r["id"]: [] for r in regions}
    groups = {}
    for r in regions:
        if not r.get("border"):                      # 시야에 잘린 영역은 반복 구조 비교에서 제외
            groups.setdefault(r["dominant"], []).append(r)
    for key, g in groups.items():
        if len(g) < 3:
            continue
        feats = {"면적": [r["area_px"] for r in g], "긴 변": [r["major"] for r in g], "짧은 변": [r["minor"] for r in g]}
        for e in {e for r in g for e in r["comp"]}:
            feats[f"{e} at%"] = [r["comp"].get(e, 0.0) for r in g]
        for name, vals in feats.items():
            v = np.array(vals, float)
            med = np.median(v)
            mad = 1.4826 * np.median(np.abs(v - med))
            floor = 1.0 if name.endswith("at%") else 0.05 * abs(med)
            sd = max(mad, floor, 1e-9)
            for r, x in zip(g, v):
                z = (x - med) / sd
                if abs(z) > z_thr:
                    out[r["id"]].append((name, float(z)))
    return out
