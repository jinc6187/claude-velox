"""EMD 진단 스크립트: 측정값은 출력하지 않고 구조/자료형/축 보정/동작 여부만 확인한다.
사용: python -m velox_post.diagnose 파일.emd    (결과는 화면과 emd_diagnosis.txt 에 저장. 공유 전에 내용을 검토할 것)"""
from __future__ import annotations
import importlib, os, platform, sys, time, traceback


def _ver(m):
    try:
        mod = importlib.import_module(m)
        return getattr(mod, "__version__", "설치됨")
    except Exception as e:
        return f"없음 ({type(e).__name__})"


def main(argv=None):
    argv = argv or sys.argv[1:]
    if not argv:
        print("사용법: python -m velox_post.diagnose 파일.emd")
        return 1
    path = argv[0]
    out = []

    def P(s=""):
        print(s); out.append(s)

    P(f"python {platform.python_version()} / {platform.system()} {platform.release()}")
    for m in ("numpy", "scipy", "sklearn", "matplotlib", "pptx", "openpyxl", "h5py", "hyperspy", "exspy", "rsciio"):
        P(f"  {m}: {_ver(m)}")
    P(f"파일 크기: {os.path.getsize(path) / 1e6:.1f} MB, 확장자: {os.path.splitext(path)[1]}")

    P("\n[1] HDF5 구조 (이름/크기/자료형만, 값은 출력 안 함)")
    if path.lower().endswith(".npz"):
        P("  npz 파일: 건너뜀")
    else:
        try:
            import h5py
            with h5py.File(path, "r") as f:
                def v(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        P(f"  [D] {name}  shape={obj.shape} dtype={obj.dtype} attr_keys={list(obj.attrs.keys())[:6]}")
                    else:
                        P(f"  [G] {name}")
                f.visititems(v)
        except ImportError:
            P("  h5py 없음: pip install h5py")
        except Exception as e:
            P(f"  실패: {type(e).__name__}: {e}")

    P("\n[2] hyperspy 로드 결과")
    try:
        import numpy as np
        import hyperspy.api as hs
        try:
            sigs = hs.load(path, sum_EDS_detectors=True, sum_frames=True, SI_dtype=np.uint16)
            P("  (SI_dtype=uint16 옵션으로 로드)")
        except TypeError:
            sigs = hs.load(path)
            P("  (옵션 없이 로드: SI_dtype 미지원 버전)")
        sigs = sigs if isinstance(sigs, list) else [sigs]
        for i, s in enumerate(sigs):
            am = s.axes_manager
            P(f"  #{i} title={s.metadata.General.title!r} nav_dim={am.navigation_dimension} sig_dim={am.signal_dimension} "
              f"shape={s.data.shape} dtype={s.data.dtype}")
            for ax in list(am.navigation_axes) + list(am.signal_axes):
                P(f"      axis {ax.name!r}: size={ax.size} scale={ax.scale:g} offset={ax.offset:g} units={ax.units!r}")
            if am.signal_dimension == 1 and am.navigation_dimension == 2:
                d = np.asarray(s.data)
                P(f"      최댓값={d.max()}  (dtype 최대={np.iinfo(d.dtype).max if np.issubdtype(d.dtype, np.integer) else 'float'})")
                if np.issubdtype(d.dtype, np.integer) and d.max() >= np.iinfo(d.dtype).max:
                    P("      !!! 포화 의심: 카운트가 dtype 최댓값에 도달")
    except ImportError as e:
        P(f"  hyperspy 없음: {e}")
    except Exception:
        P("  로드 실패:\n" + "".join("    " + l for l in traceback.format_exc().splitlines(True)))

    P("\n[3] 파이프라인 드라이런 (로드 -> 원소 탐지)")
    try:
        from .core.loader import load_any
        from .modules import element_detect as ed
        t = time.time()
        si = load_any(path)
        P(f"  로드 OK: SI {si.shape}, {si.e_scale * 1000:.2f} eV/ch, 에너지 {si.energy[0]:.2f}~{si.energy[-1]:.1f} keV, "
          f"픽셀 {si.pixel_size:.4g} {si.pixel_unit}, HAADF={'있음' if si.haadf is not None else '없음'} ({time.time() - t:.1f}s)")
        t = time.time()
        det = ed.detect_elements(si.bin_spatial(2) if min(si.shape[:2]) >= 64 else si)
        P(f"  원소 탐지 OK ({time.time() - t:.1f}s): " + ", ".join(f"{d['element']}({d['confidence']})" for d in det))
    except Exception:
        P("  실패:\n" + "".join("    " + l for l in traceback.format_exc().splitlines(True)))

    with open("emd_diagnosis.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    P("\n저장: emd_diagnosis.txt  (경로/파일명이 포함됐을 수 있으니 공유 전에 검토하세요)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
