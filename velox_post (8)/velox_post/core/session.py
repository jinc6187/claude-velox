"""작업 세션: 파일 1회 로드, 무거운 계산 캐시, ROI/사람 판정/리포트 항목 보관 + 저장/복원."""
from __future__ import annotations
import json, os
from dataclasses import dataclass, field
import numpy as np
from .datamodel import SpectrumImage
from ..modules import roi_compare as rc
from ..modules import quant, overlap


@dataclass
class Session:
    si: SpectrumImage | None = None
    sample_id: str = "sample"
    elements: list = field(default_factory=list)
    nuisance: list = field(default_factory=lambda: ["Cu"])
    kfactors: dict = field(default_factory=dict)
    rois: dict = field(default_factory=dict)          # 이름 -> {'type':'rect'|'poly','pts':[...]}
    decisions: dict = field(default_factory=dict)     # 미지 피크 판정
    items: list = field(default_factory=list)         # 리포트 항목
    mask_store: dict = field(default_factory=dict)    # 이름 -> bool 마스크 (구조 분할에서 지정한 ROI)
    _cache: dict = field(default_factory=dict)

    # --- 데이터 ---
    def set_si(self, si):
        self.si = si
        self._cache.clear()

    def add_mask(self, name, arr):
        self.mask_store[name] = np.asarray(arr, bool)
        self.rois.pop(name, None)

    def remove_roi(self, name):
        self.rois.pop(name, None); self.mask_store.pop(name, None)

    def roi_names(self):
        return list(dict.fromkeys(list(self.rois) + list(self.mask_store)))

    def mask(self, name):
        if not name or name == "(전체)":
            return None
        if name in self.mask_store:
            return self.mask_store[name]
        r = self.rois[name]
        if r["type"] == "rect":
            return rc.mask_rect(self.si.shape, *r["pts"])
        return rc.mask_polygon(self.si.shape, r["pts"])

    def add_roi(self, name, kind, pts):
        """kind='rect': pts=(x0,y0,x1,y1) / kind='poly': pts=[(x,y),...] (픽셀 좌표)"""
        if kind == "rect":
            self.rois[name] = dict(type="rect", pts=[float(v) for v in pts])
        else:
            self.rois[name] = dict(type="poly", pts=[[float(a), float(b)] for a, b in pts])

    def denoised(self, pca=True):
        if not pca:
            return self.si
        if "pca" not in self._cache:
            self._cache["pca"] = quant.denoise_pca(self.si)
        return self._cache["pca"][0]

    def fit(self, pca=True):
        key = ("fit", pca, tuple(self.elements), tuple(self.nuisance))
        if key not in self._cache:
            self._cache[key] = quant.fit_cube(self.denoised(pca), self.elements, self.nuisance)
        return self._cache[key]

    def overlap_report(self):
        comps = quant.parse_elements(self.elements + [n for n in self.nuisance if n.split(":")[0] not in
                                                      [e.split(":")[0] for e in self.elements]])
        ov = overlap.line_overlaps(self.si, comps)
        return overlap.advice(self.si, comps, ov), overlap.LOW_E_NOTE

    # --- 리포트 항목 ---
    def add_item(self, title, png=None, notes=None, table=None):
        self.items.append(dict(title=title, png=png, notes=notes or [], table=table))

    def upsert_item(self, title, png=None, notes=None, table=None):
        """같은 제목이 있으면 갱신(중복 방지), 없으면 추가."""
        it = dict(title=title, png=png, notes=notes or [], table=table)
        for i, old in enumerate(self.items):
            if old["title"] == title:
                self.items[i] = it
                return
        self.items.append(it)

    # --- 저장/복원 (판정, ROI, 설정) ---
    def save_state(self, path):
        import base64
        masks = {k: dict(shape=list(v.shape), bits=base64.b64encode(np.packbits(v.ravel()).tobytes()).decode())
                 for k, v in self.mask_store.items()}
        json.dump(dict(sample_id=self.sample_id, elements=self.elements, nuisance=self.nuisance,
                       kfactors=self.kfactors, rois=self.rois, decisions=self.decisions, masks=masks),
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def load_state(self, path):
        d = json.load(open(path, encoding="utf-8"))
        import base64
        for k in ("sample_id", "elements", "nuisance", "kfactors", "rois", "decisions"):
            if k in d:
                setattr(self, k, d[k])
        self.mask_store = {}
        for k, v in d.get("masks", {}).items():
            n = int(np.prod(v["shape"]))
            bits = np.unpackbits(np.frombuffer(base64.b64decode(v["bits"]), np.uint8))[:n]
            self.mask_store[k] = bits.reshape(v["shape"]).astype(bool)
