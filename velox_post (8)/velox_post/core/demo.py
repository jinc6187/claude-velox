"""데모 데이터(EMD 없이 동작): 2D 나노시트(NS) 게이트 유사 구조. 실제 측정이 아닌 합성 데이터.
구성: Si NS 3장(폭 제각각) + Hf/Ti 컨포멀 shell + W 충진 + ILD + (옵션) Ti 잔류 결함 + 작은 Fe 입자."""
import numpy as np
from scipy import ndimage
from .xray_db import LINES
from .datamodel import SpectrumImage

DEMO_K = {"Si": 1.0, "Hf": 1.8, "Ti": 1.2, "W": 2.0}      # 합성 시 사용한 k-factor(데모 정량이 맞게 나오도록)
IDX = {"ILD": 0, "Si": 1, "Hf": 2, "Ti": 3, "W": 4, "defect": 5}


def make_demo(seed=0, defect=True, fe_particle=True, scale=35.0, n=128):
    rng = np.random.default_rng(seed)
    lab = np.zeros((n, n), int)
    lab[120:] = IDX["Si"]
    gate = np.zeros((n, n), bool); gate[22:118, 10:118] = True
    sheets = [(36, 44, 20, 100), (66, 74, 24, 96), (96, 104, 22, 104)]
    core = np.zeros((n, n), bool)
    for (y0, y1, x0, x1) in sheets:
        core[y0:y1, x0:x1] = True
    d1 = ndimage.binary_dilation(core, iterations=3)
    d2 = ndimage.binary_dilation(core, iterations=6)
    lab[gate] = IDX["W"]; lab[d2 & gate] = IDX["Ti"]; lab[d1 & gate] = IDX["Hf"]; lab[core] = IDX["Si"]
    if defect:
        sub = lab[52:59, 50:70]; sub[sub == IDX["W"]] = IDX["defect"]
    E = 0.01 * np.arange(2048); de = 0.01; fw = 0.135 / 2.3548
    sig = lambda e: np.sqrt(fw ** 2 + 0.12 * 0.00385 * (e - 5.898))

    def fam(el, f="K"):
        ls = LINES[el][f]; w = np.array([x[1] for x in ls]); w = w / w.sum(); g = 0
        for (e0, _), wi in zip(ls, w):
            s = sig(e0); g = g + wi * de * np.exp(-0.5 * ((E - e0) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        return g
    sh = {"Si": fam("Si"), "Hf": fam("Hf", "L"), "Ti": fam("Ti"), "W": fam("W", "L")}
    bg = np.where(E > 0.3, (20.0 - E).clip(0) / np.maximum(E, 0.3), 0); bg = bg / bg.sum() * 60.0
    comp = {0: {"Si": 0.35}, 1: {"Si": 1.0}, 2: {"Hf": 1.0}, 3: {"Ti": 1.0}, 4: {"W": 1.0}, 5: {"Ti": 1.0}}
    haadf_v = {0: .15, 1: .25, 2: .9, 3: .5, 4: 1.0, 5: .5}
    mean = np.zeros((n, n, E.size), np.float32); haadf = np.zeros((n, n))
    for k, c in comp.items():
        m = lab == k
        s = bg.copy()
        for el, fr in c.items():
            s = s + scale * fr / DEMO_K[el] * sh[el]
        s = s + 1.2 * fam("Cu") + 0.6 * fam("Ga")
        mean[m] = s; haadf[m] = haadf_v[k]
    if fe_particle:
        mean[104:108, 12:16] += (40.0 * fam("Fe")).astype(np.float32)
    data = rng.poisson(mean).astype(np.float32)
    haadf = ndimage.gaussian_filter(haadf, 0.6) + rng.normal(0, 0.03, haadf.shape)
    si = SpectrumImage(data, 0.0, 0.01, 0.4, "nm", haadf.astype(np.float32), 200.0, 135.0, "DEMO (합성 데이터)")
    si.meta["demo"] = True
    return si, lab
