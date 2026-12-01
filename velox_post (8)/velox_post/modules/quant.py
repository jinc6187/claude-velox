"""[6] 정량 품질 개선: Poisson-PCA 노이즈 제거, 피크 중첩 분리 피팅, Cliff-Lorimer 정량."""
from __future__ import annotations
import numpy as np
from ..core.datamodel import SpectrumImage
from ..core.xray_db import LINES, parse_elements
from ..core.stats import poisson_scale, parallel_analysis
from ..core.utils import log
from ..core.spectral import snip_background
from ..core.stats import randomized_svd


def denoise_pca(si: SpectrumImage, n_components: int | None = None, e_min=0.25, e_max=12.0,
                rebin=1, k_max=30, seed=0):
    """Poisson 정규화 PCA 저랭크 재구성. 에너지 범위를 자르므로 반환 SI의 에너지 축이 바뀜."""
    c = si.crop_energy(e_min, e_max, rebin)
    ny, nx, ne = c.data.shape
    D = c.data.reshape(-1, ne).astype(np.float32)
    if n_components is None:
        n_components, _, _ = parallel_analysis(D, k_max=k_max, seed=seed)
    k = int(n_components)
    Dt, a, b = poisson_scale(D)
    U, S, Vt = randomized_svd(Dt, k, random_state=seed)
    R = (U * S) @ Vt
    R = R * np.sqrt(a)[:, None] * np.sqrt(b)[None, :]
    R = np.clip(R, 0, None).reshape(ny, nx, ne).astype(np.float32)
    out = SpectrumImage(R, c.e_offset, c.e_scale, c.pixel_size, c.pixel_unit, c.haadf, c.beam_kv,
                        c.fwhm_mn_ev, c.title + " [PCA]", dict(c.meta))
    log.info("PCA 노이즈 제거: %d 성분 사용", k)
    return out, dict(n_components=k)


def _gauss_family(E, de, si, lines):
    w = np.array([l[1] for l in lines], float)
    w = w / w.sum()
    g = np.zeros_like(E)
    for (e0, _), wi in zip(lines, w):
        s = float(si.sigma(e0))
        g += wi * de * np.exp(-0.5 * ((E - e0) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return g


def build_design(si: SpectrumImage, comps, e_lo, e_hi, bg_shape=True, sum_spec=None):
    """comps: [(el,fam)]. 열 = 각 패밀리(순계수=net counts) + 배경(SNIP 모양, 상수, 1차항)."""
    E = si.energy
    sel = (E >= e_lo) & (E <= e_hi)
    Ew = E[sel]
    cols, names = [], []
    for el, fam in comps:
        cols.append(_gauss_family(Ew, si.e_scale, si, LINES[el][fam]))
        names.append(f"{el}_{fam}")
    nl = len(cols)
    if bg_shape and sum_spec is not None:
        bg = snip_background(sum_spec[sel], iterations=40)
        cols.append(np.clip(bg, 0, None) / max(bg.max(), 1e-9))
    cols.append(np.ones_like(Ew) / len(Ew) * 10)
    cols.append((Ew - Ew.mean()) / (np.ptp(Ew) + 1e-9))
    A = np.stack(cols, 1)
    return A, names, nl, sel


def fit_cube(si: SpectrumImage, elements, nuisance=("Cu",), e_min=0.4, chunk=20000):
    """픽셀별 선형 피팅(피크 중첩 분리). 반환 maps(원소->(ny,nx) net counts, 클리핑 안 함)."""
    comps = parse_elements(list(elements))
    nuis = [c for c in parse_elements(list(nuisance)) if c[0] not in {e for e, _ in comps}]
    allc = comps + nuis
    e_hi = min(si.energy[-1], max(max(e for e, _ in LINES[el][fam]) for el, fam in allc) + 0.8)
    A, names, nl, sel = build_design(si, allc, e_min, e_hi, sum_spec=si.sum_spectrum())
    P = np.linalg.pinv(A)                              # (m, nch)
    ny, nx, _ = si.data.shape
    flat = si.data.reshape(-1, si.data.shape[-1])[:, sel].astype(np.float32)
    coef = np.empty((flat.shape[0], A.shape[1]), np.float32)
    for i in range(0, flat.shape[0], chunk):
        coef[i:i + chunk] = flat[i:i + chunk] @ P.T.astype(np.float32)
    nq = len(comps)
    maps = {n: coef[:, j].reshape(ny, nx) for j, n in enumerate(names[:nq])}
    nuis_maps = {n: coef[:, nq + j].reshape(ny, nx) for j, n in enumerate(names[nq:nl])}
    resid = flat - coef @ A.T.astype(np.float32)
    return dict(maps=maps, nuisance_maps=nuis_maps, quant_names=[f"{e}_{f}" for e, f in comps], nuisance=[f"{e}_{f}" for e, f in nuis],
                design=A, window=(e_min, float(e_hi)), residual_rms=float(np.sqrt((resid ** 2).mean())))


def fit_spectrum(si: SpectrumImage, spec: np.ndarray, elements, nuisance=("Cu",), e_min=0.4, iters=5):
    """합산/ROI 스펙트럼 가중(Poisson) 피팅. 층별 정량 등 정밀 수치용."""
    comps = parse_elements(list(elements))
    nuis = [c for c in parse_elements(list(nuisance)) if c[0] not in {e for e, _ in comps}]
    allc = comps + nuis
    e_hi = min(si.energy[-1], max(max(e for e, _ in LINES[el][fam]) for el, fam in allc) + 0.8)
    A, names, nl, sel = build_design(si, allc, e_min, e_hi, sum_spec=spec)
    y = spec[sel]
    w = 1.0 / np.clip(y, 1, None)
    for _ in range(iters):
        c = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        w = 1.0 / np.clip(A @ c, 1, None)
    return {n: float(c[j]) for j, n in enumerate(names[:nl])}


def fit_spectrum_err(si: SpectrumImage, spec: np.ndarray, elements, nuisance=("Cu",), e_min=0.4, iters=5):
    """가중 피팅 + 계수 불확도(포아송 공분산). 반환 {이름: (net_counts, sigma)}"""
    comps = parse_elements(list(elements))
    nuis = [c for c in parse_elements(list(nuisance)) if c[0] not in {e for e, _ in comps}]
    allc = comps + nuis
    e_hi = min(si.energy[-1], max(max(e for e, _ in LINES[el][fam]) for el, fam in allc) + 0.8)
    A, names, nl, sel = build_design(si, allc, e_min, e_hi, sum_spec=spec)
    y = spec[sel]
    w = 1.0 / np.clip(y, 1, None)
    c = np.zeros(A.shape[1])
    for _ in range(iters):
        c = np.linalg.lstsq(A * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
        w = 1.0 / np.clip(A @ c, 1, None)
    cov = np.linalg.pinv((A * w[:, None]).T @ A)
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    nq = len(comps)
    return {n: (float(c[j]), float(sd[j])) for j, n in enumerate(names[:nq])}


def cliff_lorimer(intensities: dict, kfactors: dict | None = None):
    """C_i ∝ k_i * I_i (원자분율 기준 k, 기준원소 대비). k 미지정=1(강도 비율일 뿐 정량 아님)."""
    kf = kfactors or {}
    v = {el: max(float(I), 0.0) * float(kf.get(el.split("_")[0], 1.0)) for el, I in intensities.items()}
    s = sum(v.values()) or 1.0
    return {el: 100.0 * x / s for el, x in v.items()}
