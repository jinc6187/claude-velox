"""공용 스펙트럼 유틸."""
from __future__ import annotations
import numpy as np


def snip_background(y, iterations=24):
    y = np.clip(np.asarray(y, dtype=float), 0, None)
    v = np.log(np.log(np.sqrt(y + 1) + 1) + 1)
    for p in range(iterations, 0, -1):
        if 2 * p >= len(v):
            continue
        w = v.copy()
        w[p:-p] = np.minimum(v[p:-p], (v[:-2 * p] + v[2 * p:]) / 2)
        v = w
    return (np.exp(np.exp(v) - 1) - 1) ** 2 - 1
