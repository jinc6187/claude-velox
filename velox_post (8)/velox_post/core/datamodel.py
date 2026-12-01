from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class SpectrumImage:
    """EDS 스펙트럼 이미지 (ny, nx, nE). hyperspy 없이도 모듈이 돌도록 만든 최소 컨테이너."""
    data: np.ndarray
    e_offset: float = 0.0            # keV, 0번 채널 중심 에너지
    e_scale: float = 0.01            # keV/channel
    pixel_size: float = 1.0
    pixel_unit: str = "px"
    haadf: np.ndarray | None = None  # (ny, nx), SI와 같은 격자로 맞춰 둠
    beam_kv: float = 200.0
    fwhm_mn_ev: float = 135.0        # Mn Ka 분해능 (Spectra 200 Super-X 대략 130~140 eV)
    title: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def energy(self) -> np.ndarray:
        return self.e_offset + self.e_scale * np.arange(self.data.shape[-1])

    @property
    def shape(self):
        return self.data.shape

    def sum_spectrum(self, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            return self.data.reshape(-1, self.data.shape[-1]).sum(0).astype(np.float64)
        return self.data[mask].sum(0).astype(np.float64)

    def channel(self, e_kev: float) -> int:
        return int(round((e_kev - self.e_offset) / self.e_scale))

    def sigma(self, e_kev):
        """가우시안 sigma(keV). sigma^2 = sigma_Mn^2 + F*eps*(E-E_Mn)."""
        s_mn = self.fwhm_mn_ev / 1000.0 / 2.3548
        var = s_mn ** 2 + 0.12 * 0.00385 * (np.asarray(e_kev, dtype=float) - 5.898)
        return np.sqrt(np.clip(var, 0.015 ** 2, None))

    def fwhm(self, e_kev):
        return 2.3548 * self.sigma(e_kev)

    def crop_energy(self, e_min: float, e_max: float, rebin: int = 1) -> "SpectrumImage":
        i0 = max(0, self.channel(e_min))
        i1 = min(self.data.shape[-1], self.channel(e_max) + 1)
        d = self.data[..., i0:i1]
        off = self.e_offset + self.e_scale * i0
        sc = self.e_scale
        if rebin > 1:
            k = d.shape[-1] // rebin
            d = d[..., : k * rebin].reshape(*d.shape[:-1], k, rebin).sum(-1)
            off += sc * (rebin - 1) / 2.0
            sc *= rebin
        return SpectrumImage(d, off, sc, self.pixel_size, self.pixel_unit, self.haadf,
                             self.beam_kv, self.fwhm_mn_ev, self.title, dict(self.meta))

    def bin_spatial(self, b: int) -> "SpectrumImage":
        if b <= 1:
            return self
        ny, nx, ne = self.data.shape
        ny2, nx2 = ny // b, nx // b
        d = self.data[: ny2 * b, : nx2 * b].reshape(ny2, b, nx2, b, ne).sum((1, 3))
        h = None
        if self.haadf is not None:
            h = self.haadf[: ny2 * b, : nx2 * b].reshape(ny2, b, nx2, b).mean((1, 3))
        return SpectrumImage(d, self.e_offset, self.e_scale, self.pixel_size * b, self.pixel_unit,
                             h, self.beam_kv, self.fwhm_mn_ev, self.title, dict(self.meta))
