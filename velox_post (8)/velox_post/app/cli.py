from __future__ import annotations
import argparse, json, os
from ..core.utils import setup_logging
from ..core.loader import load_any
from .pipeline import Config, run, ALL_MODULES


def main(argv=None):
    ap = argparse.ArgumentParser(prog="velox_post", description="Velox EMD EDS 후처리")
    ap.add_argument("emd")
    ap.add_argument("-e", "--elements", nargs="+", required=True, help="예상 원소 (예: Si Ge Ti W 또는 W:M)")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--modules", nargs="+", default=list(ALL_MODULES), choices=ALL_MODULES)
    ap.add_argument("--nuisance", nargs="*", default=["Cu"])
    ap.add_argument("--kfactors", default=None, help='JSON 파일 또는 문자열 {"Ge":1.4}')
    ap.add_argument("--no-pca", action="store_true")
    ap.add_argument("--n-phase", type=int, default=None)
    ap.add_argument("--ref-db", default="")
    ap.add_argument("--ref-name", default="")
    ap.add_argument("--add-to-ref", action="store_true", help="이 샘플을 정상 기준으로 DB에 추가")
    ap.add_argument("--roi", nargs=5, type=float, metavar=("X0", "Y0", "X1", "Y1", "WIDTH"),
                    help="계면 프로파일 ROI 선(픽셀좌표). 생략 시 자동 회전")
    a = ap.parse_args(argv)
    setup_logging()
    kf = {}
    if a.kfactors:
        kf = json.load(open(a.kfactors)) if os.path.isfile(a.kfactors) else json.loads(a.kfactors)
    sid = a.sample or os.path.splitext(os.path.basename(a.emd))[0]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.emd)), f"result_{sid}")
    roi = ((a.roi[0], a.roi[1]), (a.roi[2], a.roi[3]), a.roi[4]) if a.roi else None
    cfg = Config(expected=a.elements, nuisance=a.nuisance, kfactors=kf, sample_id=sid, modules=tuple(a.modules),
                 pca=not a.no_pca, n_phase=a.n_phase, ref_db=a.ref_db, ref_name=a.ref_name,
                 add_to_ref=a.add_to_ref, roi_line=roi)
    res = run(load_any(a.emd), out, cfg)
    print("\n".join(res["summary"]))


if __name__ == "__main__":
    main()
