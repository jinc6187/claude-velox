"""[1] 미지 신호 스크리닝: 합산 스펙트럼 피크 자동 탐색 -> 예상 원소 목록과 대조 -> 공간 분포 확인."""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d, gaussian_filter
from scipy.signal import find_peaks
from ..core.datamodel import SpectrumImage
from ..core.xray_db import all_lines, LINES, DEFAULT_ARTIFACTS, SI_ESCAPE_KEV
from ..core.utils import save_fig
from ..core.spectral import snip_background


def matched_filter(spec, sig_ch):
    """제로합 Mexican-hat 정합필터(에너지별 폭). 매끈한 배경(상수/선형)에 둔감.
    반환: (면적 추정[counts], 면적 잡음, 유효여부 마스크). sig_ch: 채널별 sigma(채널 단위) 배열."""
    n = len(spec)
    var_y = np.clip(gaussian_filter1d(spec, 3.0), 1.0, None)
    area = np.zeros(n); noise = np.ones(n) * np.inf; valid = np.zeros(n, bool)
    sig_bin = np.round(sig_ch * 4) / 4
    for sb in np.unique(sig_bin):
        sb = max(float(sb), 0.75)
        h = int(np.ceil(4 * sb))
        x = np.arange(-h, h + 1)
        g = np.exp(-0.5 * (x / sb) ** 2)
        k = (1 - (x / sb) ** 2) * g
        k = k - k.mean()
        kg = float((k * g).sum())
        r = np.correlate(spec, k, mode="same")
        nv = np.sqrt(np.correlate(var_y, k * k, mode="same"))
        sel = sig_bin == (np.round(sb * 4) / 4) if sb >= 0.75 else sig_bin <= 0.75
        a2 = sb * np.sqrt(2 * np.pi) / kg                 # 진폭->면적 환산 포함
        area[sel] = (r * a2)[sel]
        noise[sel] = (nv * a2)[sel]
        valid[sel] = True
    valid[:int(4 * sig_ch[0]) + 1] = False          # 가장자리는 양끝 sigma 기준으로만 제외
    valid[-(int(4 * sig_ch[-1]) + 1):] = False
    return area, noise, valid


def _detect(si, spec, expected, artifacts, min_snr, min_counts, e_min, e_max):
    """스펙트럼 1개에서 피크 탐색 + 라인 대조. 반환 (peaks, Ew, sm, bg, net, noise)."""
    E, de = si.energy, si.e_scale
    sl = slice(max(0, si.channel(e_min)), si.channel(e_max) + 1)
    Ew, spec = E[sl], spec[sl]
    fw_ch = lambda e: float(si.fwhm(e)) / de
    sig_s = max(0.5, 0.5 * fw_ch(3.0) / 2.3548)
    sm = gaussian_filter1d(spec, sig_s)
    bg = snip_background(sm, iterations=max(12, int(4 * fw_ch(3.0))))      # 표시용 배경
    sig_ch = np.array([float(si.sigma(e)) / de for e in Ew])
    net, noise, valid = matched_filter(spec, sig_ch)                      # 면적(counts) 및 잡음
    snr = np.where(valid, net / noise, 0.0)
    idx, _ = find_peaks(snr, height=min_snr, prominence=0.6 * min_snr,
                        distance=max(2, int(0.5 * fw_ch(1.5))))
    lines = [l for l in all_lines() if l[4] >= 0.1]

    def tol(e):
        return max(0.035, 0.35 * float(si.fwhm(e)))

    def net_at(e):
        w = max(1, int(round(tol(e) / de)))
        j = int(round((e - Ew[0]) / de))
        if j < 0 or j >= len(net):
            return 0.0, 1.0
        a, b = max(0, j - w), min(len(net), j + w + 1)
        k = a + int(np.argmax(net[a:b]))
        return float(net[k]), float(noise[k])

    peaks = []
    for i in idx:
        if 0 < i < len(sm) - 1:                       # 포물선 보간
            y0, y1, y2 = sm[i - 1], sm[i], sm[i + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
            e_pk = float(Ew[i] + np.clip(d, -1, 1) * de)
        else:
            e_pk = float(Ew[i])
        area = float(net[i])
        if area < min_counts:                          # 저계수 영역의 통계 요동 제외
            continue
        cands = []
        for (lab, el, fam, e, wt) in lines:
            if abs(e - e_pk) > tol(e_pk):
                continue
            n0, z0 = net_at(e_pk)
            amp = max(0.0, n0 - 1.5 * z0) / wt        # 하한 추정(잡음에 의한 과대예측 방지)
            ok = True
            for (e2, w2) in LINES[el][fam]:
                if e2 < e_min or e2 > e_max or abs(e2 - e) < 3.0 * float(si.sigma(e)):
                    continue                    # 너무 가까운 쌍은 정합필터 부엽 때문에 검증 제외
                pred = amp * w2
                n2, nz2 = net_at(e2)
                if pred / nz2 >= 3.0 and n2 < 0.15 * pred:   # 밀집 구간 정합필터 왜곡을 고려해 느슨하게
                    ok = False
            cands.append(dict(label=lab, element=el, dE=round(e - e_pk, 4), consistent=ok))
        cands.sort(key=lambda c: (not c["consistent"], abs(c["dE"])))
        good = [c for c in cands if c["consistent"]]
        support = "full"
        if not good and cands:                      # 보조선(Kb 등)이 안 보이는 경우: 후보는 유지하되 신뢰도 낮춤
            good, support = cands[:1], "partial"
        best = good[0] if good else None
        notes = []
        if support == "partial":
            notes.append(f"{best['label']}: 보조선(Kβ 등) 미검출/불일치 - 신뢰도 낮음")
        if len({c["element"] for c in good}) > 1:
            notes.append("피크 중첩 가능: " + ", ".join(c["label"] for c in good))
        status = "unassigned"
        if best:
            el = best["element"]
            status = ("expected" if el in expected else
                      "artifact-suspect" if el in artifacts else "UNEXPECTED")
            if status == "UNEXPECTED" and any(c["element"] in expected for c in good):
                status = "expected"           # 중첩 후보 중 예상 원소가 있으면 예상으로 분류하되 노트에 남김
        peaks.append(dict(E_keV=round(e_pk, 4), net_counts=round(area, 1), snr=round(float(snr[i]), 1),
                          best=best["label"] if best else "", alternatives=[c["label"] for c in good[1:]],
                          status=status, notes=notes, localization="", map=None, source="global", support=support,
                          dE=abs(best["dE"]) if best else 0.0,
                          alt_dE=[abs(c["dE"]) for c in good[1:]]))
    return peaks, Ew, sm, bg


def screen(si: SpectrumImage, expected, artifacts=DEFAULT_ARTIFACTS, min_snr=5.0,
           e_min=0.25, e_max=None, make_maps=True, min_counts=25.0, local_scan=True, tile=None, mask=None):
    """expected: 원소 기호 리스트. local_scan: 타일별 재탐색으로 합산 스펙트럼에 묻히는 작은 국소 신호 포착."""
    expected = {e.split(":")[0].capitalize() for e in expected}
    artifacts = {a.capitalize() for a in artifacts}
    e_max = min(si.energy[-1], e_max or 20.0)
    spec_all = si.sum_spectrum(mask)                      # mask(ROI)가 있으면 그 영역 스펙트럼만 사용
    peaks, Ew, sm, bg = _detect(si, spec_all, expected, artifacts, min_snr, min_counts, e_min, e_max)
    spec = spec_all[max(0, si.channel(e_min)): si.channel(e_max) + 1]

    def tol(e):
        return max(0.035, 0.35 * float(si.fwhm(e)))

    # 합피크/탈출피크 표시
    strong = sorted((p for p in peaks if p["status"] == "expected"), key=lambda p: -p["net_counts"])[:6]
    for p in peaks:
        for s_ in strong:
            if abs(p["E_keV"] - 2 * s_["E_keV"]) < tol(p["E_keV"]) and p is not s_:
                p["notes"].append(f"{s_['best']} 합피크(sum peak) 가능")
            if abs(p["E_keV"] - (s_["E_keV"] - SI_ESCAPE_KEV)) < 0.03 and p is not s_:
                p["notes"].append(f"{s_['best']} Si 탈출피크 가능")

    # 타일 스캔: 전역에서 안 보인 비예상 피크만 추가
    if local_scan and mask is None:
        ny, nx, _ = si.data.shape
        T = tile or max(8, min(ny, nx) // 8)
        found = {}
        for y0 in range(0, max(1, ny - T + 1), max(1, T // 2)):
            for x0 in range(0, max(1, nx - T + 1), max(1, T // 2)):
                sp = si.data[y0:y0 + T, x0:x0 + T].reshape(-1, si.data.shape[-1]).sum(0).astype(float)
                tp, *_ = _detect(si, sp, expected, artifacts, 6.0, 15.0, e_min, e_max)
                for q in tp:
                    if q["status"] == "expected":
                        continue
                    if any(abs(q["E_keV"] - g["E_keV"]) < tol(g["E_keV"]) for g in peaks):
                        continue
                    if q["best"] and any(g["best"] == q["best"] for g in peaks):
                        continue                      # 같은 라인이 이미 전역에서 보고됨
                    k = q["best"] or round(q["E_keV"] / 0.05)
                    if k not in found or q["snr"] > found[k]["snr"]:
                        q["source"] = f"tile({y0},{x0},{T}px)"
                        found[k] = q
        peaks.extend(found.values())
        peaks.sort(key=lambda p: p["E_keV"])

    # 공간 분포
    if make_maps:
        cube = si.data
        fit_cache = {}
        for p in peaks:
            if p["status"] in ("expected",):
                continue
            m = None
            if p["best"]:                               # 피크 중첩에 강한 피팅 기반 맵
                el, fam = p["best"].split("_")[0], p["best"].split("_")[1][0]
                key = (el, fam)
                if key not in fit_cache:
                    try:
                        from .quant import fit_cube
                        fc = fit_cube(si, sorted(expected) + ([f"{el}:{fam}"] if el not in expected else []), nuisance=())
                        fit_cache[key] = fc["maps"][f"{el}_{fam}"]
                    except Exception:
                        fit_cache[key] = None
                m = fit_cache[key]
            if m is None:                               # 라벨이 없으면 윈도우 적분 맵
                e0, fw = p["E_keV"], float(si.fwhm(p["E_keV"]))
                ch = lambda a, b: slice(max(0, si.channel(a)), max(1, si.channel(b) + 1))
                win = ch(e0 - 0.6 * fw, e0 + 0.6 * fw)
                lo, hi = ch(e0 - 2.0 * fw, e0 - 1.2 * fw), ch(e0 + 1.2 * fw, e0 + 2.0 * fw)
                nw = win.stop - win.start
                m_win = cube[..., win].sum(-1).astype(float)
                sides = [cube[..., s_].mean(-1).astype(float) for s_ in (lo, hi) if s_.stop > s_.start]
                m = m_win - (np.mean(sides, 0) * nw if sides else 0)
            p["localization"] = classify_localization(m)[0]
            p["map"] = m
            if (p["status"] == "artifact-suspect" and p["localization"].startswith("localized")
                    and p["best"].endswith("a")):                          # 주선 기준(약한 Kb는 제외)
                p["status"] = "UNEXPECTED"
                p["notes"].append("아티팩트로 흔한 원소지만 국소 분포 -> 시료 내 존재 가능, 확인 필요")
            if p["status"] in ("UNEXPECTED", "unassigned") and p["E_keV"] < 0.8 and p["localization"].startswith("diffuse"):
                p["status"] = "check(low-E)"
                p["notes"].append("0.8 keV 미만 확산 신호: 배경/저에너지 계통 신호일 수 있음")
    return dict(peaks=peaks, E=Ew, spec=spec, bg=bg + 0 * spec, smooth=sm)


def plot_spectrum(res, path):
    E, spec, bg = res["E"], res["spec"], res["bg"]
    col = {"expected": "tab:green", "artifact-suspect": "tab:orange", "UNEXPECTED": "tab:red",
           "unassigned": "tab:purple", "check(low-E)": "tab:gray"}
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.semilogy(E, np.clip(spec, 0.5, None), lw=0.7, color="k")
    ax.semilogy(E, np.clip(bg, 0.5, None), lw=0.8, color="tab:blue", alpha=0.7)
    for p in res["peaks"]:
        j = int(np.argmin(np.abs(E - p["E_keV"])))
        ax.annotate(p["best"] or f"{p['E_keV']:.2f}", (p["E_keV"], max(spec[j], 1)), xytext=(0, 8),
                    textcoords="offset points", rotation=90, fontsize=7, ha="center", color=col[p["status"]])
    ax.set_xlabel("Energy (keV)"); ax.set_ylabel("Counts (sum)")
    ax.set_title("Sum spectrum  (green=expected, orange=artifact-suspect, red=UNEXPECTED)", fontsize=9)
    return save_fig(fig, path)


def plot_unknown_maps(res, haadf, path):
    sel = [p for p in res["peaks"] if p["map"] is not None]
    if not sel:
        return None
    n = len(sel) + (1 if haadf is not None else 0)
    fig, axs = plt.subplots(1, n, figsize=(3.0 * n, 3.2), squeeze=False)
    k = 0
    if haadf is not None:
        axs[0, 0].imshow(haadf, cmap="gray"); axs[0, 0].set_title("HAADF", fontsize=9); k = 1
    for a, p in zip(axs[0, k:], sel):
        a.imshow(np.clip(p["map"], 0, None), cmap="inferno")
        a.set_title(f"{p['best'] or '?'} {p['E_keV']:.2f} keV\n{p['status']}", fontsize=8)
    for a in axs.ravel():
        a.axis("off")
    return save_fig(fig, path)


def classify_localization(m):
    """맵 m의 분포를 분류: (설명문자열, 종류['localized'|'extended'|'diffuse'])."""
    sm_m = gaussian_filter(m, 1.0)
    mad = np.median(np.abs(sm_m - np.median(sm_m))) * 1.4826 + 1e-9
    z = (sm_m - np.median(sm_m)) / mad
    hot = z > 8
    lab_, nlab = ndimage.label(hot)
    sizes = ndimage.sum(hot, lab_, range(1, nlab + 1)) if nlab else np.array([0])
    frac = hot.mean()
    top = np.sort(np.clip(m, 0, None).ravel())[::-1]
    share = top[: max(1, int(0.05 * top.size))].sum() / (top.sum() + 1e-9)
    if frac >= 0.05:
        return f"extended (area {frac * 100:.0f}%)", "extended"
    if sizes.max() >= 4:                       # 연결된 4픽셀 이상 클러스터만 '국소'
        return f"localized (hot area {frac * 100:.1f}%, max z {z.max():.0f}, top5% share {share:.0%})", "localized"
    return "diffuse/noise-like", "diffuse"


def peak_key(p) -> str:
    return f"{p['E_keV']:.2f}"


def apply_decisions(peaks, decisions: dict):
    """사람 판정 반영. decisions[key] = {'action': 'accept'|'reject'|'relabel', 'label': str, 'note': str}"""
    out = []
    for p in peaks:
        d = decisions.get(peak_key(p))
        q = dict(p)
        if d is None:
            q["final"] = "pending" if p["status"] != "expected" else "auto-expected"
        elif d["action"] == "reject":
            q["final"] = "rejected (오검출/무시)"
        elif d["action"] == "accept":
            q["final"] = f"confirmed: {p['best'] or '?'}"
        else:
            q["final"] = f"relabeled: {d.get('label','?')}"
        q["decision_note"] = (d or {}).get("note", "")
        out.append(q)
    return out
