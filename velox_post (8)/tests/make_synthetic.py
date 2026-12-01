import numpy as np
from scipy import ndimage
from velox_post.core.xray_db import LINES
from velox_post.core.datamodel import SpectrumImage

KTRUE = {"Si": 1.0, "Ge": 1.4, "Ti": 1.2, "W": 2.0}


def gen(seed=0, ge=0.30, w_th=24, fe=True, ny=96, nx=96, angle=6.0, scale=40.0):
    rng = np.random.default_rng(seed)
    N = 160
    # (두께px, 조성at분율, HAADF값)
    stack = [(34, {"Si": 1.0}, 0.25), (14, {"Si": 1 - ge, "Ge": ge}, 0.40), (8, {"Ti": 1.0}, 0.55),
             (w_th, {"W": 1.0}, 1.0), (40, {"Si": 1.0}, 0.25)]
    lab = np.zeros((N, N), int); z = 0; bounds = []
    for i, (t, c, h) in enumerate(stack):
        lab[z:z + t] = i; z += t
    lab[z:] = len(stack) - 1
    lab = np.roll(lab, 0, 0)
    lab = ndimage.rotate(lab, angle, reshape=False, order=0, mode="nearest")
    c0 = (N - ny) // 2
    lab = lab[c0:c0 + ny, c0:c0 + nx]
    E = 0.01 * np.arange(2048)
    de = 0.01
    fw = 0.135 / 2.3548
    def sig(e): return np.sqrt(fw ** 2 + 0.12 * 0.00385 * (e - 5.898))
    def fam(el, f="K"):
        ls = LINES[el][f]; w = np.array([x[1] for x in ls]); w = w / w.sum(); g = 0
        for (e0, _), wi in zip(ls, w):
            s = sig(e0); g = g + wi * de * np.exp(-0.5 * ((E - e0) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        return g
    shapes = {"Si": fam("Si"), "Ge": fam("Ge"), "Ti": fam("Ti"), "W": fam("W", "L")}
    cu, ga = fam("Cu"), fam("Ga", "K")
    feS = fam("Fe")
    bg = np.where(E > 0.3, (20.0 - E).clip(0) / np.maximum(E, 0.3) * np.exp(-(0.5 / np.maximum(E, 0.2)) ** 2), 0)
    bg = bg / bg.sum() * 60.0
    mean = np.zeros((ny, nx, E.size), np.float32)
    haadf = np.zeros((ny, nx))
    for i, (t, c, h) in enumerate(stack):
        m = lab == i
        s = bg.copy()
        for el, fr in c.items():
            s = s + scale * fr / KTRUE[el] * shapes[el]
        s = s + 1.5 * cu + 0.8 * ga
        mean[m] = s
        haadf[m] = h
    if fe:
        mean[20:24, 60:64] += (40.0 * feS).astype(np.float32)
    data = rng.poisson(mean).astype(np.float32)
    haadf = ndimage.gaussian_filter(haadf, 0.7) + rng.normal(0, 0.03, haadf.shape)
    return SpectrumImage(data, 0.0, 0.01, 1.0, "nm", haadf.astype(np.float32), 200.0, 135.0, f"synth{seed}"), lab
