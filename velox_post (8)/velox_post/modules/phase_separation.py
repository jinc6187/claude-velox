"""[5] 비지도 상(phase) 분리: Poisson 정규화 + NMF. 원소를 고르지 않아도 조성이 다른 영역을 구분."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
try:
    from sklearn.decomposition import NMF
except ImportError:                      # scikit-learn 없는 환경용 대체 구현 (Lee-Seung 곱셈갱신)
    class NMF:
        def __init__(self, n_components, init=None, max_iter=500, random_state=0):
            self.k, self.it, self.seed = n_components, min(max_iter, 600), random_state

        def fit_transform(self, X):
            rng = np.random.default_rng(self.seed)
            X = np.asarray(X, dtype=np.float64)
            W = rng.random((X.shape[0], self.k)) + 0.1
            H = rng.random((self.k, X.shape[1])) + 0.1
            eps = 1e-12
            for _ in range(self.it):
                H *= (W.T @ X) / (W.T @ W @ H + eps)
                W *= (X @ H.T) / (W @ H @ H.T + eps)
            self.components_ = H
            return W
from scipy.signal import find_peaks
from scipy import ndimage
from ..core.datamodel import SpectrumImage
from ..core.stats import parallel_analysis
from ..core.xray_db import all_lines
from ..core.utils import save_fig, log


def separate(si: SpectrumImage, n_components: int | None = None, e_min=0.3, e_max=11.0,
             spatial_bin=2, energy_rebin=2, k_max=15, seed=0, prefer=()):
    c = si.crop_energy(e_min, e_max, energy_rebin).bin_spatial(spatial_bin)
    ny, nx, ne = c.data.shape
    D = c.data.reshape(-1, ne).astype(np.float32)
    if n_components is None:
        n_components, _, _ = parallel_analysis(D, k_max=k_max, seed=seed)
    k = int(n_components)
    # NMF는 원자료(비음수)에 적용, 픽셀 총계수로 정규화해 두께/선량 변동 영향 완화
    tot = D.sum(1, keepdims=True) + 1e-6
    X = D / tot
    model = NMF(n_components=k, init="nndsvda", max_iter=1500, random_state=seed)
    W = model.fit_transform(X)
    H = model.components_
    scale = H.sum(1)
    H = H / scale[:, None]
    W = W * scale[None, :]
    maps = W.reshape(ny, nx, k)
    frac = maps / (maps.sum(-1, keepdims=True) + 1e-12)
    label = frac.argmax(-1)
    comps = []
    lines = [l for l in all_lines() if l[4] >= 0.5]
    prefer = {p_.split(":")[0].capitalize() for p_ in prefer}
    for j in range(k):
        h = ndimage.gaussian_filter1d(H[j], 1.0)
        pk, _ = find_peaks(h, prominence=0.15 * h.max())
        top = sorted(pk, key=lambda i: -h[i])[:6]
        tags = []
        for i in top:
            e = c.energy[i]
            tol_ = max(0.05, 0.4 * float(c.fwhm(e)))
            near = sorted((l for l in lines if abs(l[3] - e) < tol_),
                          key=lambda l: (l[1] not in prefer, abs(l[3] - e)))
            if near and near[0][0] not in tags:
                tags.append(near[0][0])
        comps.append(dict(idx=j, area_frac=float((label == j).mean()), top_lines=tags))
    log.info("상 분리: %d 성분 %s", k, [c_["top_lines"][:2] for c_ in comps])
    return dict(n=k, maps=maps, frac=frac, label=label, spectra=H, energy=c.energy, comps=comps,
                pixel_size=c.pixel_size)


def plot_phases(res, haadf, path):
    k = res["n"]
    fig, axs = plt.subplots(2, k + 1, figsize=(2.6 * (k + 1), 5.4), squeeze=False)
    axs[0, 0].imshow(res["label"], cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    axs[0, 0].set_title("phase label", fontsize=9)
    if haadf is not None:
        axs[1, 0].imshow(haadf, cmap="gray"); axs[1, 0].set_title("HAADF", fontsize=9)
    for j in range(k):
        axs[0, j + 1].imshow(res["frac"][..., j], cmap="viridis", vmin=0, vmax=1)
        tl = ",".join(res["comps"][j]["top_lines"][:3])
        axs[0, j + 1].set_title(f"C{j}: {tl}", fontsize=8)
        axs[1, j + 1].plot(res["energy"], res["spectra"][j], lw=0.8)
        axs[1, j + 1].set_xlabel("keV", fontsize=8); axs[1, j + 1].tick_params(labelsize=7)
    for a in axs[0]:
        a.axis("off")
    axs[1, 0].axis("off") if haadf is None else axs[1, 0].axis("off")
    return save_fig(fig, path)
