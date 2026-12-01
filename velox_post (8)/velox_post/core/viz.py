from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


def _norm(a, lo=1, hi=99.5):
    a = np.nan_to_num(np.asarray(a, dtype=float))
    l, h = np.percentile(a, [lo, hi])
    return np.clip((a - l) / (h - l + 1e-12), 0, 1)


def maps_grid(maps: dict, haadf=None, ncols=4, title=""):
    items = ([("HAADF", haadf)] if haadf is not None else []) + list(maps.items())
    n = len(items)
    nr = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nr, min(ncols, n), figsize=(3.0 * min(ncols, n), 3.0 * nr), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (name, m) in zip(axs.ravel(), items):
        ax.imshow(np.clip(m, 0, None) if name != "HAADF" else m, cmap="gray" if name == "HAADF" else "inferno")
        ax.set_title(name, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def rgb_composite(maps: dict, names: list[str], haadf=None):
    chans = [_norm(maps[n]) if n in maps else np.zeros_like(next(iter(maps.values()))) for n in names[:3]]
    while len(chans) < 3:
        chans.append(np.zeros_like(chans[0]))
    img = np.stack(chans, -1)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(" / ".join(f"{c}={n}" for c, n in zip("RGB", names[:3])), fontsize=9)
    return fig


# ------------------------------------------------------------------ v2 추가: 라벨 정리 스펙트럼, Δ 막대, 라인스캔
_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def color_of(el, order):
    return _COLORS[order.index(el) % len(_COLORS)] if el in order else "#555555"


def place_labels(xs, texts, xmin, xmax, char_w=0.0125, n_levels=6):
    """라벨이 겹치지 않도록 x 위치는 유지하고 높이(레벨)만 엇갈리게 배치. 반환: 각 라벨의 레벨."""
    span = xmax - xmin
    order = np.argsort(xs)
    ends = [-1e9] * n_levels
    lv = [0] * len(xs)
    for i in order:
        w = char_w * span * (len(texts[i]) + 1)
        x0 = xs[i] - w / 2
        for L in range(n_levels):
            if x0 > ends[L]:
                lv[i] = L; ends[L] = xs[i] + w / 2
                break
        else:
            lv[i] = int(np.argmin(ends)); ends[lv[i]] = xs[i] + w / 2
    return lv


def _line_labels(families, e_lo, e_hi):
    """[(label, energy, element)] : 선택한 (원소,패밀리)의 실제 선 위치. 라벨과 위치는 같은 소스에서 생성되어 어긋나지 않음."""
    from .xray_db import LINES
    out = []
    greek = {"a": "α", "b": "β", "1": "γ"}
    for el, fam in families:
        for i, (e, w) in enumerate(LINES[el][fam]):
            if w >= 0.1 and e_lo <= e <= e_hi:
                out.append((f"{el} {fam}{greek.get(['a', 'b', '1'][min(i, 2)], '')}", e, el))
    return out


def plot_spectra_labeled(si, mask_a, mask_b, families, path, names=("Ref", "Fail"), e_max=None):
    """참고용 스펙트럼 비교. 라벨은 선택 원소의 선 에너지에 맞춰 눈금+지시선으로 표시, 겹치면 높이를 엇갈리게 배치."""
    E = si.energy
    hi = max([x[1] for x in _line_labels(families, 0, 30)] or [10.0])
    e_max = e_max or min(E[-1], hi + 1.5)
    sel = (E >= 0.3) & (E <= e_max)
    a = si.sum_spectrum(mask_a) / mask_a.sum()
    b = si.sum_spectrum(mask_b) / mask_b.sum()
    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_axes([0.07, 0.30, 0.90, 0.50]); ax2 = fig.add_axes([0.07, 0.08, 0.90, 0.17], sharex=ax)
    ax.plot(E[sel], a[sel], lw=0.9, color="#1f77b4", label=f"{names[0]} (counts/pixel)")
    ax.plot(E[sel], b[sel], lw=0.9, color="#d62728", label=f"{names[1]} (counts/pixel)")
    ax.set_ylabel("counts / pixel"); ax.legend(fontsize=8, loc="upper right")
    ax2.plot(E[sel], (b - a)[sel], lw=0.7, color="k"); ax2.axhline(0, color="gray", lw=0.5)
    ax2.set_ylabel(f"{names[1]} - {names[0]}", fontsize=8); ax2.set_xlabel("Energy (keV)")
    labs = _line_labels(families, E[sel][0], e_max)
    if labs:
        xs = [x[1] for x in labs]; txt = [x[0] for x in labs]
        lv = place_labels(xs, txt, E[sel][0], e_max)
        order = sorted({x[2] for x in labs})
        tr = ax.get_xaxis_transform()
        for (t, x, el), L in zip(labs, lv):
            ax.axvline(x, color=color_of(el, order), lw=0.6, ls=":", alpha=0.8)
            ax.annotate(t, xy=(x, 1.0), xycoords=tr, xytext=(x, 1.04 + 0.075 * L), textcoords=tr, ha="center", va="bottom",
                        fontsize=8, color=color_of(el, order),
                        arrowprops=dict(arrowstyle="-", color=color_of(el, order), lw=0.6, shrinkA=0, shrinkB=0))
    return fig, path


def plot_delta_bars(rows, path, names=("Ref", "Fail")):
    """Ref/Fail at% 막대 + Δat%(오차막대, 유의 항목 강조). 라벨 겹침 없는 보고용 그래프."""
    els = [r["element"] for r in rows]
    y = np.arange(len(els))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, max(2.8, 0.55 * len(els) + 1.2)), sharey=True)
    h = 0.38
    a1.barh(y - h / 2, [r["ref_at"] for r in rows], h, xerr=[r["ref_at_sd"] for r in rows], color="#1f77b4", label=names[0], capsize=2)
    a1.barh(y + h / 2, [r["fail_at"] for r in rows], h, xerr=[r["fail_at_sd"] for r in rows], color="#d62728", label=names[1], capsize=2)
    a1.set_yticks(y); a1.set_yticklabels(els); a1.invert_yaxis(); a1.set_xlabel("at.%"); a1.legend(fontsize=8)
    cols = ["#d62728" if r["flag"] else "#999999" for r in rows]
    a2.barh(y, [r["d_at"] for r in rows], 0.6, xerr=[r["d_at_sd"] for r in rows], color=cols, capsize=2)
    a2.axvline(0, color="k", lw=0.6); a2.set_xlabel(f"Δ at.% ({names[1]} - {names[0]})")
    m = max([abs(r["d_at"]) + r["d_at_sd"] for r in rows] + [1.0]) * 1.3
    a2.set_xlim(-m, m)
    for yi, r in zip(y, rows):
        a2.text(r["d_at"], yi, f" {r['d_at']:+.1f}", va="center", ha="left" if r["d_at"] >= 0 else "right", fontsize=8)
    fig.tight_layout()
    return fig, path


def plot_linescan(res, path, use="at", image=None, p0=None, p1=None, title=""):
    els = list(res["counts"])
    src = res["at"] if use == "at" else res["counts"]
    fig = plt.figure(figsize=(9.5, 6.2 if image is not None else 4.2))
    if image is not None:
        ai = fig.add_axes([0.07, 0.56, 0.40, 0.40]); ai.imshow(image, cmap="gray"); ai.axis("off")
        ai.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", color="yellow", lw=1.5))
        ai.text(p0[0], p0[1], " 0", color="yellow", fontsize=8)
        ap = fig.add_axes([0.07, 0.09, 0.90, 0.40])
    else:
        ap = fig.add_axes([0.08, 0.14, 0.88, 0.76])
    d = res["dist"]
    for e in els:
        ap.plot(d, src[e], lw=1.4, color=color_of(e, els), label=e)
    ap.set_xlabel(f"Distance ({res['unit']})"); ap.set_ylabel("at.%" if use == "at" else "net counts")
    if res["haadf"] is not None:
        ax2 = ap.twinx(); ax2.fill_between(d, res["haadf"], color="gray", alpha=0.15, step="mid"); ax2.set_yticks([])
    ap.legend(fontsize=8, ncol=len(els), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    if title:
        fig.suptitle(title, fontsize=9)
    return fig, path


def plot_compare_multi(rows_by_fail: dict, path, ref_name="Ref"):
    """Ref와 여러 Fail의 at% (그룹 막대) + Fail별 Δat%(오차막대, 유의 항목 진하게)."""
    fails = list(rows_by_fail)
    first = rows_by_fail[fails[0]]
    mx = {}
    for f in fails:
        for r in rows_by_fail[f]:
            mx[r["element"]] = max(mx.get(r["element"], 0), abs(r["d_at"]))
    els = sorted(mx, key=lambda e: -mx[e])
    get = {f: {r["element"]: r for r in rows_by_fail[f]} for f in fails}
    ref = {r["element"]: r for r in first}
    y = np.arange(len(els)); n = len(fails) + 1; h = 0.8 / n
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, max(3.0, 0.65 * len(els) * (1 + 0.25 * len(fails)) + 1.2)), sharey=True)
    pal = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    a1.barh(y - 0.4 + h / 2, [ref[e]["ref_at"] for e in els], h, xerr=[ref[e]["ref_at_sd"] for e in els], color="#1f77b4", label=ref_name, capsize=2)
    for i, f in enumerate(fails):
        a1.barh(y - 0.4 + h * (i + 1.5), [get[f][e]["fail_at"] for e in els], h, xerr=[get[f][e]["fail_at_sd"] for e in els],
                color=pal[i % len(pal)], label=f, capsize=2)
        a2.barh(y - 0.4 + h * (i + 1.5), [get[f][e]["d_at"] for e in els], h, xerr=[get[f][e]["d_at_sd"] for e in els], capsize=2,
                color=[pal[i % len(pal)] if get[f][e]["flag"] else "#cccccc" for e in els], label=f)
    a1.set_yticks(y); a1.set_yticklabels(els); a1.invert_yaxis(); a1.set_xlabel("at.%"); a1.legend(fontsize=8)
    a2.axvline(0, color="k", lw=0.6); a2.set_xlabel(f"Δ at.% (Fail - {ref_name}), 진한 색 = 유의(|z|>3)")
    m = max([abs(get[f][e]["d_at"]) + get[f][e]["d_at_sd"] for f in fails for e in els] + [1.0]) * 1.2
    a2.set_xlim(-m, m)
    fig.tight_layout()
    return fig, path


def plot_segmentation(img, seg, path, selected=None):
    """분할 결과: 영역 번호 오버레이. seg: segment() 결과"""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.8))
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("HAADF", fontsize=9); ax[0].axis("off")
    ax[1].imshow(img, cmap="gray")
    lab = np.ma.masked_where(seg["region_map"] < 0, seg["region_map"] % 20)
    ax[1].imshow(lab, cmap="tab20", alpha=0.45, interpolation="nearest")
    for r in seg["regions"]:
        ax[1].text(r["anchor"][0], r["anchor"][1], str(r["id"]), color="white", fontsize=7, ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.5, lw=0))
    ax[1].set_title("자동 분할 (번호=영역 ID)", fontsize=9); ax[1].axis("off")
    fig.tight_layout()
    return fig, path


def plot_shell(res, path, title=""):
    """shell 프로파일: 표면(0)으로부터의 거리별 at% + 섹터별 두께"""
    els = list(res["at"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    d = res["dist"]
    for e in els:
        a1.plot(d, res["at"][e], lw=1.6, color=color_of(e, els), label=e)
    a1.axvline(0, color="k", lw=0.8, ls="--"); a1.axvspan(d.min(), 0, color="gray", alpha=0.15)
    a1.set_xlabel(f"코어 표면으로부터 거리 ({res['unit']})  (음수=코어 내부)"); a1.set_ylabel("at.%"); a1.legend(fontsize=8, ncol=len(els))
    shell_els = [r["element"] for r in res["rows"] if np.isfinite(r["thickness"])]
    secs = res["sectors"]
    if shell_els:
        w = 0.8 / len(shell_els); x = np.arange(len(secs))
        for i, e in enumerate(shell_els):
            vals = [res["sector_thickness"].get((s, e), (np.nan,))[0] for s in range(len(secs))]
            a2.bar(x + i * w - 0.4 + w / 2, vals, w, color=color_of(e, els), label=e)
        a2.set_xticks(x); a2.set_xticklabels(secs); a2.set_ylabel(f"두께 FWHM ({res['unit']})"); a2.legend(fontsize=8)
        a2.set_title("섹터별 두께 (균일도)", fontsize=9)
    else:
        a2.text(0.5, 0.5, "shell로 정의되는 원소 없음", ha="center", va="center"); a2.axis("off")
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig, path


def plot_recipe(rr, path):
    """코어별 CD와 shell 두께(막대), 이상 코어는 붉게."""
    cores, shells, u = rr["cores"], rr["shells"], rr["unit"]
    n = len(cores)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(n)
    flagged = [bool(rr["flags"][c["id"]]) for c in cores]
    a1.bar(x, [c["cd"] for c in cores], color=["#d62728" if f else "#1f77b4" for f in flagged])
    a1.set_xticks(x); a1.set_xticklabels([f"R{c['id']}" for c in cores]); a1.set_ylabel(f"CD 짧은 변 ({u})"); a1.set_title("코어 CD (붉은색=이상 후보)", fontsize=9)
    if shells:
        w = 0.8 / len(shells)
        for i, e in enumerate(shells):
            vals = [c["shell"][e]["thickness"] if e in c["shell"] else np.nan for c in cores]
            errs = [c["shell"][e]["sector_cv"] / 100 * c["shell"][e]["thickness"] if e in c["shell"] and np.isfinite(c["shell"][e]["thickness"])
                    and np.isfinite(c["shell"][e]["sector_cv"]) else 0 for c in cores]
            a2.bar(x + i * w - 0.4 + w / 2, vals, w, yerr=errs, capsize=2, label=e, color=color_of(e, shells))
        a2.set_xticks(x); a2.set_xticklabels([f"R{c['id']}" for c in cores]); a2.set_ylabel(f"shell 두께 FWHM ({u})")
        a2.legend(fontsize=8); a2.set_title("코어 둘레 shell 두께 (오차막대=섹터 산포)", fontsize=9)
    fig.tight_layout()
    return fig, path


def plot_interface_compare(profs: dict, path, max_el=4, title=""):
    """계면 기준 정렬 후 겹쳐 그림. profs = {'Ref': (prof, x0_nm), 'Fail1': (prof, x0_nm)}; 원소별 at%(오차 띠)."""
    names = list(profs)
    els = []
    for n in names:
        for e in profs[n][0]["at"]:
            if e not in els:
                els.append(e)
    rng = {e: max(np.ptp(profs[n][0]["at"][e]) for n in names if e in profs[n][0]["at"]) for e in els}
    els = sorted(els, key=lambda e: -rng[e])[:max_el]
    n = len(els)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.8), squeeze=False, sharex=True)
    pal = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2"]
    unit = profs[names[0]][0]["unit"]
    for ax, e in zip(axs[0], els):
        for i, nm in enumerate(names):
            pr, x0 = profs[nm]
            if e not in pr["at"]:
                continue
            x = pr["dist"] - x0
            ax.plot(x, pr["at"][e], color=pal[i % len(pal)], lw=1.6, label=nm)
            ax.fill_between(x, pr["at"][e] - pr["at_sd"][e], pr["at"][e] + pr["at_sd"][e], color=pal[i % len(pal)], alpha=0.2)
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.set_title(e, fontsize=10); ax.set_xlabel(f"계면 기준 거리 ({unit})"); ax.set_ylabel("at.%")
    axs[0][0].legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig, path
