"""측정 이력 DB: 같은 제품/모듈 태그의 과거 측정 분포 대비 현재 영역이 벗어났는지 robust z로 비교.
외부 기준 시료 없이, 객체 단위 특징(면적/치수/조성)을 위치와 무관하게 비교한다. 최소 5건 이상 쌓여야 의미가 있다."""
from __future__ import annotations
import json, os
import numpy as np


class MeasureDB:
    def __init__(self, path):
        self.path = path
        self.rows = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else []

    def add(self, sample, tag, regions):
        n = 0
        for r in regions:
            if r.get("border"):
                continue
            self.rows.append(dict(sample=sample, tag=tag, dominant=r["dominant"], area_nm2=r["area_nm2"],
                                  major=r["major"], minor=r["minor"], comp={k: float(v) for k, v in r["comp"].items()}))
            n += 1
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        json.dump(self.rows, open(self.path, "w", encoding="utf-8"), ensure_ascii=False)
        return n

    def compare(self, regions, tag, exclude_sample=None, min_n=5, z_thr=3.0):
        out = []
        pool = [r for r in self.rows if r["tag"] == tag and r["sample"] != exclude_sample]
        for g in regions:
            if g.get("border"):
                continue
            ref = [r for r in pool if r["dominant"] == g["dominant"]]
            if len(ref) < min_n:
                out.append(dict(id=g["id"], cls=g["dominant"], feature="(비교 불가)", value=np.nan, med=np.nan, z=np.nan, n=len(ref)))
                continue
            feats = {"면적(nm²)": ("area_nm2", g["area_nm2"]), "긴 변(nm)": ("major", g["major"]), "짧은 변(nm)": ("minor", g["minor"])}
            for e, v in g["comp"].items():
                feats[f"{e} at%"] = (("comp", e), v)
            for name, (key, val) in feats.items():
                arr = np.array([(r[key] if isinstance(key, str) else r["comp"].get(key[1], 0.0)) for r in ref], float)
                med = float(np.median(arr)); mad = 1.4826 * np.median(np.abs(arr - med))
                sd = max(mad, 1.0 if "at%" in name else 0.05 * abs(med), 1e-9)
                z = (val - med) / sd
                out.append(dict(id=g["id"], cls=g["dominant"], feature=name, value=float(val), med=med, z=float(z), n=len(ref),
                                flag=abs(z) > z_thr))
        return out
