"""Velox EMD 로더 (hyperspy 사용). 실제 EMD로는 아직 검증 전이므로 첫 실행 시 로그를 확인할 것."""
from __future__ import annotations
import os
import numpy as np
from scipy import ndimage
from .datamodel import SpectrumImage
from .utils import log


def load_emd(path: str, fwhm_mn_ev: float | None = None) -> SpectrumImage:
    try:
        import hyperspy.api as hs
    except ImportError as e:
        raise ImportError("hyperspy(+exspy)가 필요합니다: pip install hyperspy exspy") from e

    # Velox EDS 스트림은 로드 시 정수형 dtype으로 누적된다. 작은 dtype이면 복셀당 카운트가 포화/오버플로될 수 있어
    # uint16으로 명시하고(필요 시 rebin_energy 옵션으로 메모리 절감), 읽은 뒤 포화 여부를 검사한다.
    try:
        sigs = hs.load(path, sum_EDS_detectors=True, sum_frames=True, SI_dtype=np.uint16)
    except TypeError:
        log.warning("hyperspy가 SI_dtype 옵션을 받지 않음: 기본 로드 사용 (카운트 포화 여부를 직접 확인할 것)")
        sigs = hs.load(path)
    sigs = sigs if isinstance(sigs, list) else [sigs]
    eds, imgs = None, []
    for s in sigs:
        am = s.axes_manager
        if am.signal_dimension == 1 and am.navigation_dimension == 2:
            if eds is None or s.data.size > eds.data.size:
                eds = s
        elif am.signal_dimension == 2 and am.navigation_dimension == 0:
            imgs.append(s)
    if eds is None:
        raise ValueError("EDS 스펙트럼 이미지를 찾지 못했습니다 (EMD 내 신호 목록: "
                         + ", ".join(str(s.metadata.General.title) for s in sigs) + ")")
    if getattr(eds, "_lazy", False):
        eds.compute()

    ax_e = eds.axes_manager.signal_axes[0]
    ax_x = eds.axes_manager.navigation_axes[0]
    raw = np.asarray(eds.data)
    if np.issubdtype(raw.dtype, np.integer) and raw.max() >= np.iinfo(raw.dtype).max:
        log.warning("EDS 데이터가 dtype(%s) 최댓값에 도달: 카운트 포화/오버플로 가능. 결과를 신뢰하지 말 것", raw.dtype)
    data = raw.astype(np.float32)                           # (ny, nx, nE)
    unit = str(ax_e.units).lower()
    scale, offset = float(ax_e.scale), float(ax_e.offset)
    if unit in ("ev",):
        scale, offset = scale / 1000.0, offset / 1000.0

    haadf = None
    if imgs:
        pick = next((i for i in imgs if "haadf" in str(i.metadata.General.title).lower()), imgs[0])
        h = np.asarray(pick.data, dtype=np.float32)
        if h.shape != data.shape[:2]:
            log.info("HAADF %s -> SI 격자 %s 로 리샘플", h.shape, data.shape[:2])
            h = ndimage.zoom(h, (data.shape[0] / h.shape[0], data.shape[1] / h.shape[1]), order=1)
        haadf = h

    md = eds.metadata.as_dictionary()
    fw = fwhm_mn_ev
    beam = 200.0
    try:
        fw = fw or float(md["Acquisition_instrument"]["TEM"]["Detector"]["EDS"]["energy_resolution_MnKa"])
        beam = float(md["Acquisition_instrument"]["TEM"]["beam_energy"])
    except Exception:
        pass
    px_nm, px_unit = _to_nm(float(ax_x.scale), ax_x.units)
    si = SpectrumImage(data, offset, scale, px_nm, px_unit, haadf, beam,
                       fw or 135.0, str(md.get("General", {}).get("title", path)), {"path": path})
    log.info("로드: SI %s, %.1f eV/ch, 픽셀 %.3f %s", data.shape, scale * 1000, si.pixel_size, si.pixel_unit)
    return si


def _to_nm(size, unit):
    u = str(unit).lower().replace("µ", "u").strip()
    f = {"m": 1e9, "um": 1e3, "nm": 1.0, "a": 0.1, "å": 0.1, "angstrom": 0.1, "px": None, "pixel": None}.get(u)
    return (size * f, "nm") if f else (size, "px")


def load_npz(path: str) -> SpectrumImage:
    """NPZ: data(ny,nx,nE) + energy(keV 배열) [+ image(HAADF)] [+ nm_per_pixel]. GPT 데모 NPZ와 호환."""
    z = np.load(path, allow_pickle=False)
    keys = list(z.keys())
    dk = next((k for k in ("data", "spectrum_image", "cube", "counts") if k in keys and z[k].ndim == 3), None)
    if dk is None:
        raise ValueError(f"NPZ에서 3D 스펙트럼 이미지를 찾지 못했습니다. 키: {keys}")
    a = np.asarray(z[dk])
    energy = next((np.asarray(z[k], float) for k in ("energy", "energy_keV", "energy_axis") if k in keys), None)
    ei = [i for i, n in enumerate(a.shape) if energy is not None and n == len(energy)]
    ei = ei[-1] if ei else int(np.argmax(a.shape))
    data = np.moveaxis(a, ei, -1).astype(np.float32)
    if energy is None:
        offset, scale = 0.0, 0.01
    else:
        scale = float(np.mean(np.diff(energy))); offset = float(energy[0])
        if np.max(np.abs(np.diff(energy) - scale)) > 0.05 * abs(scale):
            log.warning("에너지 축이 선형이 아닙니다: 평균 간격으로 근사")
    img = np.asarray(z["image"], float) if "image" in keys and z["image"].shape == data.shape[:2] else data.sum(-1)
    px, unit = 1.0, "px"
    for k in ("nm_per_pixel", "pixel_size_nm", "spatial_calibration_nm_per_pixel"):
        if k in keys:
            px, unit = float(np.asarray(z[k]).reshape(-1)[0]), "nm"
            break
    return SpectrumImage(data, offset, scale, px, unit, img.astype(np.float32), 200.0, 135.0,
                         os.path.basename(path), {"path": path})


def load_any(path: str, **kw) -> SpectrumImage:
    p = path.lower()
    if p.endswith(".npz"):
        return load_npz(path)
    return load_emd(path, **kw)
