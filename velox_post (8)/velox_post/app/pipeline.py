"""전체 파이프라인: 로드 -> (1)미지피크 -> (6)PCA+피팅 맵 -> (2)계면 -> (3)기준비교 -> (5)상분리 -> (4)리포트."""
from __future__ import annotations
import csv, json, os
from dataclasses import dataclass, field
import numpy as np
from ..core.datamodel import SpectrumImage
from ..core.xray_db import DEFAULT_ARTIFACTS
from ..core.utils import ensure_dir, save_fig, log
from ..core import viz
from ..modules import unknown_peak, quant, interface_profile as ip, reference_compare as rc, phase_separation as ps

ALL_MODULES = ("unknown", "quant", "interface", "reference", "phase", "report")


@dataclass
class Config:
    expected: list = field(default_factory=list)            # ['Si','Ge','Ti','W']  (패밀리 지정: 'W:M')
    nuisance: list = field(default_factory=lambda: ["Cu"])  # 피팅에는 넣되 정량에서 제외
    artifacts: tuple = DEFAULT_ARTIFACTS
    kfactors: dict = field(default_factory=dict)            # {'Ge':1.4,...} 기준원소 대비 (미지정=1)
    sample_id: str = "sample"
    modules: tuple = ALL_MODULES
    pca: bool = True
    n_phase: int | None = None
    ref_db: str = ""
    ref_name: str = ""
    add_to_ref: bool = False
    roi_line: tuple | None = None                           # ((x0,y0),(x1,y1),width_px)
    min_snr: float = 5.0


def run(si: SpectrumImage, outdir: str, cfg: Config) -> dict:
    ensure_dir(outdir)
    mods = set(cfg.modules)
    out, info, summary = {}, {}, [f"Sample: {cfg.sample_id}", f"SI {si.shape}, {si.e_scale * 1000:.1f} eV/ch, "
                                 f"pixel {si.pixel_size:.3g} {si.pixel_unit}"]

    if "unknown" in mods:
        log.info("[1] 미지 신호 스크리닝")
        res = unknown_peak.screen(si, cfg.expected, cfg.artifacts, min_snr=cfg.min_snr)
        sp = unknown_peak.plot_spectrum(res, os.path.join(outdir, "unknown_spectrum.png"))
        mp = unknown_peak.plot_unknown_maps(res, si.haadf, os.path.join(outdir, "unknown_maps.png"))
        with open(os.path.join(outdir, "unknown_peaks.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["E_keV", "net_counts", "snr", "best", "alternatives", "status", "localization", "notes"])
            for p in res["peaks"]:
                w.writerow([p["E_keV"], p["net_counts"], p["snr"], p["best"], ";".join(p["alternatives"]),
                            p["status"], p["localization"], " / ".join(p["notes"])])
        unx = [p for p in res["peaks"] if p["status"] in ("UNEXPECTED", "unassigned")]
        chk = [p for p in res["peaks"] if p["status"] == "check(low-E)"]
        art = [p for p in res["peaks"] if p["status"] == "artifact-suspect"]
        summary.append(f"[미지 신호] UNEXPECTED/unassigned {len(unx)}건: " +
                       (", ".join(f"{p['best'] or '?'}({p['E_keV']:.2f}keV, {p['localization'].split(' ')[0]})" for p in unx) or "없음"))
        if chk:
            summary.append("[저에너지 확인] " + ", ".join(f"{p['best'] or '?'}({p['E_keV']:.2f}keV)" for p in chk))
        if art:
            summary.append("[아티팩트 의심] " + ", ".join(p["best"] for p in art))
        info["unknown"] = dict(peaks=res["peaks"], spectrum_png=sp, maps_png=mp)
        out["unknown"] = res

    maps = None
    if "quant" in mods or {"interface", "reference"} & mods:
        log.info("[6] PCA 노이즈 제거 + 피크 중첩 분리 피팅")
        work = si
        if cfg.pca:
            work, pinfo = quant.denoise_pca(si)
            summary.append(f"[정량] PCA 성분 {pinfo['n_components']}개로 노이즈 제거")
        fit = quant.fit_cube(work, cfg.expected, cfg.nuisance)
        maps = fit["maps"]
        disp = {k: v for k, v in maps.items()}
        fg = viz.maps_grid(disp, si.haadf, title="net counts (overlap-resolved fit)")
        gp = save_fig(fg, os.path.join(outdir, "element_maps.png"))
        names = list(maps)[:3]
        rp = save_fig(viz.rgb_composite(maps, names), os.path.join(outdir, "rgb_composite.png"))
        tot = {k: float(v.sum()) for k, v in maps.items()}
        comp = quant.cliff_lorimer(tot, cfg.kfactors)
        kf_note = "k-factor 미지정: 강도 비율(정량 아님)" if not cfg.kfactors else "Cliff-Lorimer(k 지정), 흡수보정 없음"
        summary.append("[전체 조성] " + ", ".join(f"{k.split('_')[0]} {v:.1f}" for k, v in comp.items()) + f" at.% ({kf_note})")
        info["maps"] = dict(grid_png=gp, rgb_png=rp, notes=[kf_note, f"fit residual rms {fit['residual_rms']:.2f}"])
        out["quant"] = fit

    if "interface" in mods or "reference" in mods:
        log.info("[2] 계면 검출/프로파일")
        ch = {"HAADF": si.haadf} if si.haadf is not None else {}
        ch.update(maps)
        prof_src = (ip.line_profiles(ch, cfg.roi_line[0], cfg.roi_line[1], cfg.roi_line[2])
                    if cfg.roi_line else ip.auto_profiles(ch))
        res = ip.analyze_profiles(prof_src["profiles"], si.pixel_size, si.pixel_unit,
                                  ref="HAADF" if "HAADF" in ch else list(ch)[0], kfactors=cfg.kfactors)
        rot = prof_src["rotated"]["HAADF"] if prof_src["rotated"] and "HAADF" in prof_src["rotated"] else None
        pp = ip.plot_profiles(res, rot, os.path.join(outdir, "interface_profile.png"), prof_src["angle"])
        with open(os.path.join(outdir, "layers.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["layer", "z0", "z1", "thickness", "partial", "dominant", "composition"])
            for L in res["layers"]:
                w.writerow([L["idx"], L["z0"], L["z1"], round(L["thickness"], 2), L["partial"], L["dominant"],
                            json.dumps({k: round(v, 1) for k, v in L["composition"].items()})])
        summary.append(f"[계면] 층 {len(res['layers'])}개, 계면 {len(res['interfaces'])}개 "
                       f"(회전 {prof_src['angle']:.1f}°, 방향 coherence {prof_src['coherence']:.2f})")
        info["interface"] = dict(png=pp, res=res)
        out["interface"] = res

        if "reference" in mods and cfg.ref_db and cfg.ref_name:
            log.info("[3] 기준 대비")
            db = rc.ReferenceDB(cfg.ref_db)
            if cfg.add_to_ref:
                n = db.add(cfg.ref_name, res)
                summary.append(f"[기준 DB] '{cfg.ref_name}'에 샘플 추가 (n={n})")
            else:
                cmp_ = rc.compare(db, cfg.ref_name, res)
                fl = [r for r in cmp_["rows"] if r["flag"]]
                with open(os.path.join(outdir, "reference_compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f); w.writerow(["item", "value", "ref", "z", "flag"])
                    for r in cmp_["rows"]:
                        w.writerow([r["item"], round(r["value"], 3), round(r["ref"], 3), round(r["z"], 2), r["flag"]])
                summary.append(f"[기준 대비] 플래그 {len(fl)}건: " + ", ".join(
                    f"{r['item']}({r['z']:+.1f}σ)" for r in sorted(fl, key=lambda r: -abs(r['z']))[:5]))
                info["reference"] = cmp_
                out["reference"] = cmp_

    if "phase" in mods:
        log.info("[5] 비지도 상 분리")
        res = ps.separate(si, cfg.n_phase, prefer=cfg.expected)
        pp = ps.plot_phases(res, si.haadf, os.path.join(outdir, "phase_separation.png"))
        summary.append(f"[상 분리] {res['n']}개 성분: " + " | ".join(
            f"C{c['idx']}:{','.join(c['top_lines'][:2])}" for c in res["comps"]))
        info["phase"] = dict(png=pp)
        out["phase"] = res

    info["summary"] = summary
    if "report" in mods:
        try:
            from ..report import pptx_report
        except ImportError:
            log.info("python-pptx 미설치 -> PPT 리포트 생략 (pip install python-pptx)")
            pptx_report = None
        if pptx_report:
            out["report"] = pptx_report.build(os.path.join(outdir, f"report_{cfg.sample_id}.pptx"), cfg.sample_id, info)
    with open(os.path.join(outdir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary))
    log.info("완료: %s", outdir)
    out["summary"] = summary
    return out
