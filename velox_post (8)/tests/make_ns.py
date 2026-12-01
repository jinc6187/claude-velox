"""2D 나노시트(NS) 게이트 유사 합성 구조: Si NS 3장(폭 제각각) + Hf/Ti 컨포멀 shell + W 충진 + ILD + 결함(Ti 잔류)."""
import numpy as np
from scipy import ndimage
from velox_post.core.xray_db import LINES
from velox_post.core.datamodel import SpectrumImage

KT = {"Si": 1.0, "Hf": 1.8, "Ti": 1.2, "W": 2.0}
IDX = {"ILD": 0, "Si": 1, "Hf": 2, "Ti": 3, "W": 4, "defect": 5}


def gen_ns(seed=0, defect=True, ox=0, oy=0, scale=35.0, n=128):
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
    lab[gate] = IDX["W"]
    lab[d2 & gate] = IDX["Ti"]
    lab[d1 & gate] = IDX["Hf"]
    lab[core] = IDX["Si"]
    if defect:
        sub = lab[52:59, 50:70]; sub[sub == IDX["W"]] = IDX["defect"]
    # 전체 구조를 (ox,oy)만큼 이동 (ROI 시작 위치 불변성 테스트용)
    lab = np.roll(np.roll(lab, oy, 0), ox, 1)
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
            s = s + scale * fr / KT[el] * sh[el]
        s = s + 1.2 * fam("Cu") + 0.6 * fam("Ga")
        mean[m] = s; haadf[m] = haadf_v[k]
    data = rng.poisson(mean).astype(np.float32)
    haadf = ndimage.gaussian_filter(haadf, 0.6) + rng.normal(0, 0.03, haadf.shape)
    return SpectrumImage(data, 0.0, 0.01, 0.4, "nm", haadf.astype(np.float32), 200.0, 135.0, "ns"), lab
