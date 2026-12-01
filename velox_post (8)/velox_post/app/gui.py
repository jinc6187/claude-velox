"""Velox EDS 후처리 v2 (반자동): 데이터 / 원소(자동 탐지 + 전체선택 맵) / Ref-Fail 조성 비교(at%, wt% 표) /
라인스캔(Ctrl+드래그 직선) / 리포트.  실행: python -m velox_post.app.gui  (EMD 없이 [데모 열기]로 바로 테스트 가능)"""
from __future__ import annotations
import json, math, os, queue, tempfile, threading, traceback
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from ..core.session import Session
from ..core.loader import load_any
from ..core.demo import make_demo, DEMO_K
from ..core.utils import ensure_dir, save_fig, setup_logging
from ..core import viz
from ..core.xray_db import LINES, parse_elements
from ..modules import overlap, quant, roi_compare as rc, composition as cp, element_detect as ed, linescan as ls
from ..modules import segment as sg, shell_profile as sp, recipes as rcp, phase_separation as ps
from ..modules import interface_profile as ip, reference_compare as refc, interface_analysis as ia
from ..modules.measure_db import MeasureDB
from ..report import pptx_report, export
from .imgcanvas import ImageCanvas

ALL = "(전체)"


def parse_k(text: str) -> dict:
    out = {}
    for tok in text.replace(",", " ").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip().capitalize()] = float(v)
    return out


def fmt_k(d: dict) -> str:
    return " ".join(f"{k}={v:.3g}" for k, v in d.items())


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Velox EDS 후처리 v2 (반자동)")
        self.geometry("1280x860")
        self.S = Session()
        self.q = queue.Queue()
        self.out = ensure_dir(os.path.join(tempfile.gettempdir(), "velox_post_out"))
        self.status = tk.StringVar(value="[데모 열기]로 바로 테스트하거나 파일을 여세요")
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x")
        self.det = []; self.cmp = None; self.line_res = None; self.line_pts = None; self.seg = None; self.shell = None; self.recipe = None; self.nmf_png = None; self.iface = None; self.ref_cmp = None; self.line_maps = None; self.ifp = {}; self.ifp_res = None
        self.presets = overlap.load_presets()
        self._tab_data(); self._tab_elements(); self._tab_struct(); self._tab_compare(); self._tab_line(); self._tab_interface(); self._tab_report()
        self.after(150, self.poll)

    # ------------------------------------------------------------ 공통
    def bg(self, fn, done, msg="처리 중..."):
        self.status.set(msg)

        def work():
            try:
                self.q.put((done, fn(), None))
            except Exception:
                self.q.put((done, None, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        while not self.q.empty():
            done, res, err = self.q.get()
            if err:
                self.status.set("오류 발생")
                messagebox.showerror("오류", err[-1800:])
            else:
                self.status.set("완료")
                done(res)
        self.after(150, self.poll)

    def need_data(self):
        if self.S.si is None:
            messagebox.showwarning("데이터 없음", "[데이터] 탭에서 [데모 열기] 또는 파일을 여세요")
            return False
        return True

    def need_elements(self):
        if not self.S.elements:
            messagebox.showwarning("원소 없음", "[원소] 탭에서 자동 탐지 후 원소 목록에 추가하거나 직접 입력하세요")
            return False
        return True

    def show_png(self, label, path, max_w=900):
        img = tk.PhotoImage(file=path)
        k = max(1, math.ceil(img.width() / max_w))
        if k > 1:
            img = img.subsample(k, k)
        label.configure(image=img)
        label.image = img

    def fig_png(self, fig_path, name):
        fig, p = fig_path
        return save_fig(fig, os.path.join(self.out, name))

    def kf(self):
        return parse_k(self.k_var.get()) if hasattr(self, "k_var") else {}

    def unit_label(self):
        return self.S.si.pixel_unit if self.S.si is not None else "px"

    # ------------------------------------------------------------ 탭1 데이터
    def _tab_data(self):
        f = ttk.Frame(self.nb, padding=8); self.nb.add(f, text="1 데이터")
        bar = ttk.Frame(f); bar.pack(fill="x")
        ttk.Button(bar, text="데모 열기 (EMD 불필요)", command=self.open_demo).pack(side="left", padx=3)
        ttk.Button(bar, text="파일 열기 (EMD / NPZ)", command=self.open_file).pack(side="left", padx=3)
        ttk.Button(bar, text="상태 저장", command=self.save_state).pack(side="left", padx=(20, 3))
        ttk.Button(bar, text="상태 불러오기", command=self.load_state).pack(side="left", padx=3)
        self.sample = tk.StringVar(value="sample"); ttk.Label(bar, text="샘플 ID").pack(side="left", padx=(20, 3))
        ttk.Entry(bar, textvariable=self.sample, width=18).pack(side="left")
        body = ttk.Frame(f); body.pack(fill="both", expand=True, pady=6)
        left = ttk.Frame(body); left.pack(side="left", fill="y", padx=(0, 10))
        self.info = tk.Text(left, width=46, height=12); self.info.pack()
        ttk.Label(left, text="공간 보정 (nm/pixel)").pack(anchor="w", pady=(10, 0))
        self.nm_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.nm_var, width=12).pack(anchor="w")
        ttk.Button(left, text="직접 입력 적용", command=self.apply_nm).pack(anchor="w", pady=2)
        ttk.Button(left, text="길이 보정: 이미지에서 드래그 (Ctrl=직선)", command=self.start_calib).pack(anchor="w", pady=2)
        ttk.Label(left, text="※ 스케일바나 알려진 치수 위를 드래그 후 실제 길이(nm) 입력.\n   Scale bar가 없는 이미지에 임의 길이를 넣지 마세요.",
                  foreground="#555").pack(anchor="w")
        self.ic_data = ImageCanvas(body)
        self.ic_data.widget.pack(side="left")

    def set_data(self, si, name):
        self.S.set_si(si)
        self.sample.set(name)
        self.out = ensure_dir(os.path.join(tempfile.gettempdir(), f"velox_post_{name}"))
        img = si.haadf if si.haadf is not None else si.data.sum(-1)
        self.ifp = {}; self.ifp_res = None
        for ic in (self.ic_data, self.ic_cmp, self.ic_line, self.ic_seg, self.ic_if):
            ic.rects.clear(); ic.lines.clear(); ic.masks.clear(); ic.points.clear(); ic.show(img, "HAADF" if si.haadf is not None else "합산 이미지")
        self.S.rois.clear(); self.S.mask_store.clear(); self.refresh_roi_list()
        self.seg = None; self.shell = None; self.seg_tree.delete(*self.seg_tree.get_children())
        self.ic_seg.overlay = None; self.ic_seg.texts = []
        self.ic_cmp.set_mode("edit"); self.ic_cmp.sel = None
        self.line_res = None; self.cmp = None
        self.nm_var.set(f"{si.pixel_size:.4g}" if si.pixel_unit == "nm" else "")
        self.info.delete("1.0", "end")
        self.info.insert("end", f"{si.title}\nSI: {si.shape[1]}x{si.shape[0]} px, {si.shape[2]} ch\n에너지: {si.e_scale * 1000:.1f} eV/ch, "
                                f"{si.energy[0]:.2f}~{si.energy[-1]:.1f} keV\n픽셀: {si.pixel_size:.4g} {si.pixel_unit}\n"
                                f"HAADF: {'있음' if si.haadf is not None else '없음(합산 이미지 사용)'}\n"
                                + ("\n[데모] 합성 데이터입니다. 구성: Si NS 3장 + HfO2/TiN shell + W 충진 + Ti 잔류 결함 + Cu/Ga(아티팩트) + 작은 Fe 입자\n" if si.meta.get("demo") else ""))
        if si.meta.get("demo"):
            self.k_var.set(fmt_k(DEMO_K))

    def open_demo(self):
        si, _ = make_demo()
        self.set_data(si, "demo")

    def open_file(self):
        p = filedialog.askopenfilename(filetypes=[("EDS 데이터", "*.emd *.npz"), ("all", "*.*")])
        if not p:
            return
        name = os.path.splitext(os.path.basename(p))[0]
        self.bg(lambda: load_any(p), lambda si: self.set_data(si, name), "읽는 중...")

    def apply_nm(self):
        if not self.need_data():
            return
        try:
            v = float(self.nm_var.get())
        except ValueError:
            return messagebox.showerror("입력 오류", "숫자를 입력하세요")
        self.S.si.pixel_size, self.S.si.pixel_unit = v, "nm"
        self.status.set(f"공간 보정 적용: {v:.4g} nm/pixel")

    def start_calib(self):
        if not self.need_data():
            return
        self.status.set("이미지에서 알려진 길이 위를 드래그하세요 (Ctrl 누르면 직선)")

        def on_line(p0, p1):
            L = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            nm = simpledialog.askfloat("길이 보정", f"선택한 선: {L:.1f} px\n실제 길이(nm):", parent=self)
            if nm and nm > 0:
                self.nm_var.set(f"{nm / L:.4g}"); self.apply_nm()
            self.ic_data.set_mode(None, None); self.ic_data.lines.clear(); self.ic_data.redraw()
        self.ic_data.set_mode("line", on_line)

    def save_state(self):
        self.sync()
        p = filedialog.asksaveasfilename(defaultextension=".json")
        if p:
            self.S.save_state(p)

    def load_state(self):
        p = filedialog.askopenfilename()
        if p:
            self.S.load_state(p)
            self.sample.set(self.S.sample_id); self.refresh_elements()

    def sync(self):
        self.S.sample_id = self.sample.get().strip() or "sample"
        self.S.kfactors = self.kf()

    # ------------------------------------------------------------ 탭2 원소
    def _tab_elements(self):
        f = ttk.Frame(self.nb, padding=8); self.nb.add(f, text="2 원소")
        top = ttk.Frame(f); top.pack(fill="x")
        ttk.Label(top, text="영역").pack(side="left")
        self.e_roi_var = tk.StringVar(value=ALL)
        self.e_roi = ttk.Combobox(top, textvariable=self.e_roi_var, values=[ALL], width=12); self.e_roi.pack(side="left", padx=4)
        ttk.Label(top, text="최소 SNR").pack(side="left")
        self.e_snr = tk.StringVar(value="5"); ttk.Entry(top, textvariable=self.e_snr, width=4).pack(side="left", padx=4)
        ttk.Button(top, text="원소 자동 탐지 (추천)", command=self.run_detect).pack(side="left", padx=8)
        ttk.Label(top, text="모듈 프리셋").pack(side="left", padx=(16, 3))
        self.preset = tk.StringVar()
        pc = ttk.Combobox(top, textvariable=self.preset, values=[k for k in self.presets if not k.startswith("_")], width=20)
        pc.pack(side="left"); pc.bind("<<ComboboxSelected>>", self.apply_preset)
        mid = ttk.Frame(f); mid.pack(fill="both", expand=True, pady=6)
        # 후보표
        lf = ttk.LabelFrame(mid, text="탐지 후보 (확정은 사람이 판단: 선택 후 추가)"); lf.pack(side="left", fill="both", expand=True)
        cols = ("el", "fam", "conf", "snr", "flag", "dec", "loc", "note")
        self.d_tree = ttk.Treeview(lf, columns=cols, show="headings", height=12, selectmode="extended")
        for c, w, t in zip(cols, (50, 40, 60, 60, 150, 60, 140, 300), ("원소", "선", "신뢰도", "SNR", "플래그", "판정", "분포", "메모")):
            self.d_tree.heading(c, text=t); self.d_tree.column(c, width=w)
        self.d_tree.pack(fill="both", expand=True)
        self.d_tree.bind("<Control-a>", lambda e: (self.d_tree.selection_set(self.d_tree.get_children()), "break")[1])
        self.d_tree.bind("<<TreeviewSelect>>", lambda e: self.show_evidence())
        bb = ttk.Frame(lf); bb.pack(pady=4)
        ttk.Button(bb, text="승인 → 원소 목록에 추가 (Ctrl+A: 전체 선택)", command=self.adopt).pack(side="left", padx=2)
        ttk.Button(bb, text="거절 (없음/오검출)", command=self.reject).pack(side="left", padx=2)
        ttk.Button(bb, text="선 이름 변경 (예: W:M)", command=self.relabel).pack(side="left", padx=2)
        # 원소 목록
        rf = ttk.LabelFrame(mid, text="분석 원소 목록 (Ctrl+A 전체 선택, Delete 삭제)"); rf.pack(side="left", fill="y", padx=8)
        self.el_list = tk.Listbox(rf, selectmode="extended", height=12, width=16, exportselection=False)
        self.el_list.pack(padx=4, pady=4)
        self.el_list.bind("<Control-a>", lambda e: (self.el_list.select_set(0, "end"), "break")[1])
        self.el_list.bind("<Delete>", lambda e: self.del_elements())
        self.add_var = tk.StringVar()
        ttk.Entry(rf, textvariable=self.add_var, width=10).pack()
        ttk.Button(rf, text="직접 추가 (예: W:L)", command=self.add_manual).pack(pady=2)
        ttk.Button(rf, text="선택 삭제", command=self.del_elements).pack(pady=2)
        ttk.Button(rf, text="전체 선택", command=lambda: self.el_list.select_set(0, "end")).pack(pady=2)
        self.pca = tk.BooleanVar(value=False)
        ttk.Checkbutton(rf, text="PCA 노이즈 제거", variable=self.pca).pack(pady=2)
        ttk.Button(rf, text="선택 원소 맵 보기", command=self.show_maps).pack(pady=2)
        ttk.Button(rf, text="중첩 점검", command=self.check_overlap).pack(pady=2)
        ttk.Button(rf, text="탐지 결과 리포트에 추가", command=self.add_detect_item).pack(pady=2)
        self.e_text = tk.Text(f, height=5); self.e_text.pack(fill="x")
        self.m_img = ttk.Label(f); self.m_img.pack()

    def apply_preset(self, _=None):
        p = self.presets.get(self.preset.get())
        if not p:
            return
        self.S.elements = list(p["elements"]); self.S.nuisance = list(p.get("nuisance", []))
        self.refresh_elements()
        self.e_text.delete("1.0", "end")
        self.e_text.insert("end", f"프리셋 '{self.preset.get()}' 적용 (예시 값이므로 실제 스택에 맞게 수정하세요)\n메모: {p.get('note', '')}\n")

    def refresh_elements(self):
        self.el_list.delete(0, "end")
        for e in self.S.elements:
            self.el_list.insert("end", e)

    def run_detect(self):
        if not self.need_data():
            return
        mask = self.S.mask(self.e_roi_var.get())
        snr = float(self.e_snr.get() or 5)
        self.bg(lambda: ed.detect_elements(self.S.si, mask=mask, min_snr=snr), self.after_detect, "원소 자동 탐지 중...")

    def dec_label(self, el):
        d = self.S.decisions.get(el)
        return {"accept": "확정", "reject": "거절"}.get(d["action"], "-") if isinstance(d, dict) and "action" in d else "-"

    def fill_det(self):
        self.d_tree.delete(*self.d_tree.get_children())
        for i, d in enumerate(self.det):
            dec = self.S.decisions.get(d["element"], {})
            fam = dec.get("family", d["family"]) if isinstance(dec, dict) else d["family"]
            self.d_tree.insert("", "end", iid=str(i), values=(d["element"], fam, d["confidence"], d["snr"], d["flag"] or "-",
                                                              self.dec_label(d["element"]), d["localization"][:22] or "-",
                                                              "; ".join(d["notes"])[:120]))

    def after_detect(self, det):
        self.det = det
        self.fill_det()
        auto = [i for i, d in enumerate(det) if d["confidence"] in ("high", "medium") and not d["flag"]
                and self.dec_label(d["element"]) != "거절"]
        self.d_tree.selection_set([str(i) for i in auto])           # 추천: 신뢰도 높고 플래그 없고 거절 안 한 후보를 미리 선택
        self.e_text.delete("1.0", "end")
        self.e_text.insert("end", "신뢰도 high/medium 이면서 플래그 없는 후보를 미리 선택해 두었습니다. 후보를 클릭하면 근거(검출된 선)가 표시됩니다.\n"
                                  "승인/거절/선 이름 변경은 사람이 판정하며, 판정은 [상태 저장]에 포함됩니다.\n"
                                  "artifact-suspect = Cu/Ga/Fe 등 FIB·홀더에서 흔한 원소가 시료 주신호 대비 약하게 보임. "
                                  "'국소 분포' = 작은 영역에만 존재(시료 내 이물/결함 가능).\n")

    def show_evidence(self):
        sel = self.d_tree.selection()
        if not sel or not self.det:
            return
        d = self.det[int(sel[-1])]
        self.e_text.delete("1.0", "end")
        self.e_text.insert("end", f"[{d['element']}] 근거 피크: {', '.join(d['lines'])}\n신뢰도 {d['confidence']}, SNR {d['snr']}, 분포: {d['localization'] or '-'}\n"
                                  + ("메모: " + "; ".join(d["notes"]) if d["notes"] else "메모 없음") + "\n")

    def add_detect_item(self):
        if not self.det:
            return messagebox.showinfo("탐지", "먼저 원소 자동 탐지를 실행하세요")
        rows = [["Element", "Line", "Confidence", "SNR", "Flag", "Distribution", "Notes"]] + [
            [d["element"], d["family"], d["confidence"], d["snr"], d["flag"] or "-", d["localization"][:30] or "-", "; ".join(d["notes"])[:90]]
            for d in self.det]
        self.S.upsert_item("원소 자동 탐지 (추천)", getattr(self, "maps_png", None),
                           ["피크 탐색(정합필터) + 라인 대조 결과이며 확정은 사람이 판단", "artifact-suspect = FIB/홀더에서 흔한 원소가 주신호 대비 약함"], rows)
        self.refresh_report()

    def adopt(self):
        for iid in self.d_tree.selection():
            d = self.det[int(iid)]
            fam = (self.S.decisions.get(d["element"]) or {}).get("family", d["family"])
            tag = f"{d['element']}:{fam}"
            self.S.elements = [e for e in self.S.elements if e.split(":")[0].capitalize() != d["element"]] + [tag]
            self.S.decisions[d["element"]] = {"action": "accept", "family": fam}
        self.refresh_elements(); self.fill_det()

    def reject(self):
        for iid in self.d_tree.selection():
            el = self.det[int(iid)]["element"]
            self.S.decisions[el] = {"action": "reject"}
            self.S.elements = [e for e in self.S.elements if e.split(":")[0].capitalize() != el]
        self.refresh_elements(); self.fill_det()

    def relabel(self):
        sel = self.d_tree.selection()
        if not sel:
            return messagebox.showinfo("선택", "후보를 선택하세요")
        d = self.det[int(sel[0])]
        t = simpledialog.askstring("선 이름 변경", f"{d['element']} 의 분석 선(예: {d['element']}:L, {d['element']}:M):", parent=self)
        if not t:
            return
        try:
            el, fam = parse_elements([t])[0]
        except ValueError as e:
            return messagebox.showerror("원소 오류", str(e))
        if el != d["element"]:
            return messagebox.showerror("원소 불일치", "원소 기호는 바꿀 수 없습니다. 다른 원소로 보려면 [직접 추가]를 사용하세요")
        self.S.decisions[el] = {"action": "accept", "family": fam}
        self.S.elements = [e for e in self.S.elements if e.split(":")[0].capitalize() != el] + [f"{el}:{fam}"]
        self.refresh_elements(); self.fill_det()

    def add_manual(self):
        t = self.add_var.get().strip()
        if not t:
            return
        try:
            parse_elements([t])
        except ValueError as e:
            return messagebox.showerror("원소 오류", str(e))
        if t not in self.S.elements:
            self.S.elements.append(t)
        self.add_var.set(""); self.refresh_elements()

    def del_elements(self):
        for i in reversed(self.el_list.curselection()):
            self.S.elements.pop(i)
        self.refresh_elements()

    def check_overlap(self):
        if not self.need_data() or not self.need_elements():
            return
        adv, low = self.S.overlap_report()
        self.e_text.delete("1.0", "end")
        self.e_text.insert("end", "[피크 중첩 점검]\n" + ("\n".join(adv) if adv else "가까운 라인 쌍 없음") + "\n" + low + "\n")

    def selected_elements(self):
        sel = [self.S.elements[i] for i in self.el_list.curselection()]
        return sel or list(self.S.elements)          # 선택이 없으면 전체

    def show_maps(self):
        if not self.need_data() or not self.need_elements():
            return
        els = self.selected_elements()
        saved = self.S.elements
        self.S.elements = list(saved)

        def work():
            fit = quant.fit_cube(self.S.denoised(self.pca.get()), saved, self.S.nuisance)
            return {k: v for k, v in fit["maps"].items() if k.split("_")[0] in {e.split(":")[0].capitalize() for e in els}}

        def done(maps):
            fig = viz.maps_grid(maps, self.S.si.haadf, title="net counts (중첩 분리 피팅)")
            self.maps_png = save_fig(fig, os.path.join(self.out, "element_maps.png"))
            self.show_png(self.m_img, self.maps_png, 1100)
        self.bg(work, done, "맵 계산 중...")

    # ------------------------------------------------------------ 탭3 구조 분할 / CD / shell
    def _tab_struct(self):
        f = ttk.Frame(self.nb, padding=8); self.nb.add(f, text="3 구조 분할")
        top = ttk.Frame(f); top.pack(fill="x")
        self.sg_method = tk.StringVar(value="elements"); self.sg_min = tk.StringVar(value="30")
        ttk.Label(top, text="분할 기준").pack(side="left")
        for t, v in (("원소(권장)", "elements"), ("비지도 조성(NMF)", "nmf"), ("HAADF 강도", "haadf")):
            ttk.Radiobutton(top, text=t, variable=self.sg_method, value=v).pack(side="left", padx=3)
        ttk.Label(top, text="최소 면적(px)").pack(side="left", padx=(12, 2)); ttk.Entry(top, textvariable=self.sg_min, width=5).pack(side="left")
        ttk.Button(top, text="자동 분할 실행", command=self.run_segment).pack(side="left", padx=10)
        self.sg_pca = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="PCA 노이즈 제거 사용", variable=self.sg_pca).pack(side="left", padx=6)
        rec = ttk.Frame(f); rec.pack(fill="x", pady=2)
        ttk.Label(rec, text="모듈 레시피").pack(side="left")
        self.recipe_var = tk.StringVar()
        names = [k for k, v in self.presets.items() if isinstance(v, dict) and "core_element" in v]
        ttk.Combobox(rec, textvariable=self.recipe_var, values=names, width=22).pack(side="left", padx=4)
        ttk.Button(rec, text="레시피 실행 (분할 + 코어별 CD/shell 두께 + 이상)", command=self.run_recipe).pack(side="left", padx=4)
        ttk.Button(rec, text="비지도 조성 분리(NMF) 보기", command=self.run_nmf).pack(side="left", padx=4)
        mid = ttk.Frame(f); mid.pack(fill="both", expand=True, pady=4)
        self.ic_seg = ImageCanvas(mid, size=(4.8, 4.4)); self.ic_seg.widget.pack(side="left")
        self.ic_seg.set_mode("click", self.seg_click)
        right = ttk.Frame(mid); right.pack(side="left", fill="both", expand=True, padx=6)
        cols = ("id", "cls", "area", "size", "comp", "flag")
        self.seg_tree = ttk.Treeview(right, columns=cols, show="headings", height=12, selectmode="browse")
        for c, w, t in zip(cols, (36, 50, 90, 110, 200, 220), ("ID", "종류", "면적(nm²)", "긴×짧은(nm)", "조성 at%(상위)", "반복 구조 대비 이상")):
            self.seg_tree.heading(c, text=t); self.seg_tree.column(c, width=w)
        self.seg_tree.pack(fill="both", expand=True)
        self.seg_tree.bind("<<TreeviewSelect>>", lambda e: self.seg_highlight())
        row = ttk.Frame(f); row.pack(fill="x")
        for t, cmd in (("선택 → Ref", lambda: self.seg_assign("Ref")), ("선택 → Fail 추가", lambda: self.seg_assign("Fail")),
                       ("이상 후보 자동 지정 (Fail들 + 대표 Ref)", self.seg_auto), ("선택 영역 shell 프로파일", self.run_shell)):
            ttk.Button(row, text=t, command=cmd).pack(side="left", padx=3, pady=2)
        row2 = ttk.Frame(f); row2.pack(fill="x")
        self.tag_var = tk.StringVar(value="NS_gate"); self.db_path = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "velox_post_db.json"))
        ttk.Label(row2, text="제품/모듈 태그").pack(side="left"); ttk.Entry(row2, textvariable=self.tag_var, width=14).pack(side="left", padx=3)
        ttk.Label(row2, text="이력 DB").pack(side="left", padx=(8, 2)); ttk.Entry(row2, textvariable=self.db_path, width=36).pack(side="left")
        ttk.Button(row2, text="현재 영역을 DB에 기록", command=self.db_add).pack(side="left", padx=4)
        ttk.Button(row2, text="DB 이력과 비교", command=self.db_compare).pack(side="left", padx=4)
        ttk.Button(row2, text="리포트에 추가", command=self.add_struct_items).pack(side="left", padx=4)
        self.sg_text = tk.Text(f, height=7); self.sg_text.pack(fill="x", pady=3)
        self.sh_img = ttk.Label(f); self.sh_img.pack()

    def run_segment(self):
        if not self.need_data():
            return
        self.sync()
        method = self.sg_method.get()
        if method == "elements" and not self.S.elements:
            return messagebox.showinfo("원소 필요", "[원소] 탭에서 원소를 추가하거나 '비지도 조성' / 'HAADF' 방식을 선택하세요")
        kf = self.kf(); mp = int(self.sg_min.get() or 30); pca = self.sg_pca.get()
        self.bg(lambda: sg.segment(self.S.si, self.S.elements, self.S.nuisance, kf, method=method, min_px=mp,
                                   si_fit=self.S.denoised(True) if pca else None), self.after_segment, "구조 분할 중...")

    def after_segment(self, seg):
        self.seg = seg
        self.seg["out"] = sg.region_outliers(seg["regions"])
        img = self.S.si.haadf if self.S.si.haadf is not None else self.S.si.data.sum(-1)
        fig, _ = viz.plot_segmentation(img, seg, "")
        self.seg_png = save_fig(fig, os.path.join(self.out, "segmentation.png"))
        self.seg_tree.delete(*self.seg_tree.get_children())
        for r in seg["regions"]:
            top = sorted(r["comp"].items(), key=lambda kv: -kv[1])[:3]
            fl = "; ".join(f"{n} {z:+.1f}σ" for n, z in seg["out"][r["id"]][:3])
            self.seg_tree.insert("", "end", iid=str(r["id"]), values=(r["id"], r["dominant"] + ("*" if r["border"] else ""),
                                 f"{r['area_nm2']:.0f}", f"{r['major']:.1f} × {r['minor']:.1f}",
                                 " ".join(f"{e} {v:.0f}" for e, v in top), fl or "-"))
        self.ic_seg.masks.clear(); self.ic_seg.sel = None
        self.ic_seg.overlay = np.ma.masked_where(seg["region_map"] < 0, seg["region_map"] % 20)
        self.ic_seg.texts = [(r["anchor"][0], r["anchor"][1], str(r["id"])) for r in seg["regions"]]
        self.ic_seg.show(img, "영역을 클릭하거나 표에서 선택")
        self.sg_text.delete("1.0", "end")
        nflag = sum(1 for v in seg["out"].values() if v)
        self.sg_text.insert("end", f"영역 {len(seg['regions'])}개 (종류 옆 * = 시야 가장자리에 걸려 반복 구조 비교에서 제외). 이상 후보 {nflag}개.\n"
                                   "이상 후보 = 같은 종류의 반복 구조 3개 이상끼리 robust z(MAD) 비교에서 3.5σ를 넘은 영역. "
                                   "얇은 shell은 1~3 px이면 조각나므로, shell은 코어 영역 선택 후 'shell 프로파일'로 측정하세요.\n")

    def seg_click(self, x, y):
        if not self.seg:
            return
        yi, xi = int(round(y)), int(round(x))
        rm = self.seg["region_map"]
        if 0 <= yi < rm.shape[0] and 0 <= xi < rm.shape[1] and rm[yi, xi] >= 0:
            rid = self.seg["regions"][rm[yi, xi]]["id"]
            self.seg_tree.selection_set(str(rid))
            self.seg_highlight(rid)

    def selected_region(self, rid=None):
        if not self.seg:
            return None
        if rid is None:
            s_ = self.seg_tree.selection()
            if not s_:
                return None
            rid = int(s_[0])
        return next((r for r in self.seg["regions"] if r["id"] == rid), None)

    def seg_highlight(self, rid=None):
        r = self.selected_region(rid)
        if r is None:
            return
        self.ic_seg.masks.clear(); self.ic_seg.masks[f"R{r['id']}"] = (r["mask"], "yellow"); self.ic_seg.sel = f"R{r['id']}"
        self.ic_seg.redraw()

    def assign_mask(self, name, mask):
        self.S.rois.pop(name, None); self.ic_cmp.rects.pop(name, None)
        self.S.add_mask(name, mask); self.ic_cmp.masks[name] = (mask, self.color_of_roi(name)); self.ic_cmp.redraw()
        self.refresh_roi_list(name)

    def seg_assign(self, kind):
        r = self.selected_region()
        if r is None:
            return messagebox.showinfo("영역 선택", "표에서 영역을 선택하세요")
        name = "Ref" if kind == "Ref" else self.next_fail()
        self.assign_mask(name, r["mask"])
        self.status.set(f"R{r['id']} → {name} 지정 ([Ref / Fail 조성] 탭에서 비교)")

    def seg_auto(self):
        if not self.seg:
            return messagebox.showinfo("분할", "먼저 자동 분할을 실행하세요")
        flagged = [r for r in self.seg["regions"] if self.seg["out"][r["id"]]]
        if not flagged:
            return messagebox.showinfo("이상 후보 없음", "같은 종류 반복 구조(3개 이상) 대비 이상 후보가 없습니다")
        flagged.sort(key=lambda r: -max(abs(z) for _, z in self.seg["out"][r["id"]]))
        grp = flagged[0]["dominant"]
        peers = [r for r in self.seg["regions"] if r["dominant"] == grp and not r["border"] and not self.seg["out"][r["id"]]]
        for k in [n for n in self.S.roi_names() if n.startswith("Fail")] + ["Ref"]:
            self.delete_roi(k)
        msg = []
        if peers:
            med = np.median([r["area_px"] for r in peers])
            ref = min(peers, key=lambda r: abs(r["area_px"] - med))
            self.assign_mask("Ref", ref["mask"]); msg.append(f"Ref = R{ref['id']} ({grp}, 같은 종류 중앙값에 가장 가까운 정상 영역)")
        for r in flagged[:5]:
            n = self.next_fail(); self.assign_mask(n, r["mask"]); msg.append(f"{n} = R{r['id']} ({r['dominant']}, " +
                                                                           ", ".join(f"{a} {z:+.1f}σ" for a, z in self.seg['out'][r['id']][:2]) + ")")
        messagebox.showinfo("자동 지정", "\n".join(msg) + "\n\n[Ref / Fail 조성] 탭에서 비교를 실행하세요.")

    def run_shell(self):
        r = self.selected_region()
        if r is None or not (self.need_data() and self.need_elements()):
            return messagebox.showinfo("코어 선택", "코어(예: Si NS) 영역을 표에서 선택하세요")
        others = np.zeros_like(r["mask"])
        for q in self.seg["regions"]:
            if q["id"] != r["id"] and q["dominant"] == r["dominant"] and not q["border"] and 0.5 < q["area_px"] / r["area_px"] < 2.0:
                others |= q["mask"]
        kf = self.kf(); low = self.low_e.get(); pca = self.sg_pca.get()

        def work():
            fit = self.S.fit(pca)
            res = sp.shell_profile(r["mask"], fit["maps"], self.S.si.pixel_size, self.unit_label(), kf, others, include_low_e=low)
            fig, _ = viz.plot_shell(res, "", f"R{r['id']} ({r['dominant']}) 코어 둘레 shell")
            return res, save_fig(fig, os.path.join(self.out, f"shell_R{r['id']}.png"))

        def done(x):
            res, png = x
            self.shell = dict(res=res, png=png, rid=r["id"])
            self.show_png(self.sh_img, png, 900)
            u = res["unit"]
            lines = [f"R{r['id']} ({r['dominant']}) 코어 둘레 (표면 거리 기준, 8섹터)"]
            for row in res["rows"]:
                if np.isfinite(row["thickness"]):
                    lines.append(f"  {row['element']}: 두께(FWHM) {row['thickness']:.2f} {u}, 중심 {row['pos']:.2f} {u}, 최대 {row['peak_at']:.0f} at%, "
                                 f"섹터 평균 {row['sector_mean']:.2f} {u}, 균일도 CV {row['sector_cv']:.0f}%")
            lines.append("※ EDS 공간분해능/박편 두께 때문에 수 nm 이하 두께는 절대값이 아닌 상대 비교로만 해석. 두께 정의: 반치폭(FWHM).")
            self.sg_text.delete("1.0", "end"); self.sg_text.insert("end", "\n".join(lines))
        self.bg(work, done, "shell 프로파일 계산 중...")

    def run_recipe(self):
        if not self.need_data():
            return
        rec = self.presets.get(self.recipe_var.get())
        if not rec or "core_element" not in rec:
            return messagebox.showinfo("레시피", "레시피를 선택하세요 (presets.json 에서 core_element 가 있는 항목)")
        self.sync()
        rec = dict(rec); rec["elements"] = list(self.S.elements or rec["elements"])
        have = {e.split(":")[0].capitalize() for e in rec["elements"]}
        need = [rec["core_element"].capitalize()] + [e.capitalize() for e in rec.get("shell_elements", [])]
        miss = [e for e in need if e not in have]
        if miss:
            return messagebox.showinfo("원소 부족", f"레시피에 필요한 원소가 원소 목록에 없습니다: {', '.join(miss)}\n[원소] 탭에서 추가하거나 프리셋을 적용하세요")
        self.tag_var.set(rec.get("tag", self.tag_var.get()))
        kf = self.kf(); mp = int(self.sg_min.get() or 30); pca = self.sg_pca.get()

        def work():
            rr = rcp.run_recipe(self.S.si, rec, self.S.nuisance, kf, si_fit=self.S.denoised(True) if pca else None, min_px=mp)
            fig, _ = viz.plot_recipe(rr, "") if rr["cores"] else (None, None)
            return rr, (save_fig(fig, os.path.join(self.out, "recipe.png")) if fig is not None else None)

        def done(x):
            rr, png = x
            self.recipe = dict(rr=rr, png=png, name=self.recipe_var.get())
            self.after_segment(rr["seg"])
            tab = rcp.recipe_table(rr)
            lines = [f"레시피 '{self.recipe_var.get()}': 코어({rec['core_element']}) {rr['n_cores']}개, shell 원소 {', '.join(rr['shells'])}"]
            lines += ["  " + " | ".join(str(c) for c in row) for row in tab]
            lines.append("이상 = 코어끼리 robust z(MAD)>3.5 (코어 3개 미만이면 비교 불가). shell 두께는 표면 거리 기준 FWHM이며 수 nm 이하는 상대 비교로만 해석.")
            self.sg_text.delete("1.0", "end"); self.sg_text.insert("end", "\n".join(lines))
            if png:
                self.show_png(self.sh_img, png, 900)
        self.bg(work, done, "레시피 실행 중 (분할 + 코어별 분석)...")

    def run_nmf(self):
        if not self.need_data():
            return
        self.sync()
        els = list(self.S.elements)

        def work():
            res = ps.separate(self.S.si, None, prefer=els)
            return res, ps.plot_phases(res, self.S.si.haadf, os.path.join(self.out, "nmf_phases.png"))

        def done(x):
            res, png = x
            self.nmf_png = png
            w = tk.Toplevel(self); w.title("비지도 조성 분리 (NMF)")
            lab = ttk.Label(w); lab.pack(); self.show_png(lab, png, 1200)
            self.sg_text.delete("1.0", "end")
            self.sg_text.insert("end", f"NMF 성분 {res['n']}개: " + " | ".join(f"C{c['idx']}: {','.join(c['top_lines'][:3])} ({c['area_frac'] * 100:.0f}%)" for c in res["comps"])
                                + "\n※ 성분은 순수 상이 아닐 수 있고 같은 상이 두께 차로 나뉘기도 합니다. 성분 수 자동 추정(parallel analysis).")
        self.bg(work, done, "NMF 조성 분리 중...")

    def db_add(self):
        if not self.seg:
            return messagebox.showinfo("분할", "먼저 자동 분할을 실행하세요")
        n = MeasureDB(self.db_path.get()).add(self.sample.get(), self.tag_var.get(), self.seg["regions"])
        self.status.set(f"DB에 {n}개 영역 기록")

    def db_compare(self):
        if not self.seg:
            return messagebox.showinfo("분할", "먼저 자동 분할을 실행하세요")
        db = MeasureDB(self.db_path.get())
        res = db.compare(self.seg["regions"], self.tag_var.get(), exclude_sample=self.sample.get())
        fl = sorted([x for x in res if x.get("flag")], key=lambda x: -abs(x["z"]))
        na = sorted({x["cls"] for x in res if x["feature"] == "(비교 불가)"})
        self.sg_text.delete("1.0", "end")
        self.sg_text.insert("end", f"DB 이력(태그 '{self.tag_var.get()}') 대비 |z|>3 항목 {len(fl)}개\n")
        for x in fl[:12]:
            self.sg_text.insert("end", f"  R{x['id']} ({x['cls']}) {x['feature']}: {x['value']:.1f} (이력 중앙값 {x['med']:.1f}, z={x['z']:+.1f}, n={x['n']})\n")
        if na:
            self.sg_text.insert("end", f"비교 불가(같은 종류 이력 5건 미만): {', '.join(na)}\n")
        self.db_res = fl

    def add_struct_items(self):
        if self.seg:
            rows = [["ID", "종류", "면적(nm²)", "긴(nm)", "짧은(nm)", "조성 at%", "이상"]] + [
                [r["id"], r["dominant"], f"{r['area_nm2']:.0f}", f"{r['major']:.1f}", f"{r['minor']:.1f}",
                 " ".join(f"{e} {v:.0f}" for e, v in sorted(r["comp"].items(), key=lambda kv: -kv[1])[:3]),
                 "; ".join(f"{n} {z:+.1f}σ" for n, z in self.seg["out"][r["id"]][:2]) or "-"] for r in self.seg["regions"]]
            self.S.upsert_item("구조 자동 분할 / 치수 / 조성", self.seg_png,
                            ["영역별 치수·조성. 이상 후보 = 같은 종류 반복 구조 대비 robust z>3.5"], rows)
        if self.shell:
            u = self.shell["res"]["unit"]
            rows = [["Element", f"두께 FWHM({u})", f"중심({u})", "최대 at%", f"섹터 평균({u})", "CV%"]] + [
                [r["element"], f"{r['thickness']:.2f}", f"{r['pos']:.2f}", f"{r['peak_at']:.0f}", f"{r['sector_mean']:.2f}", f"{r['sector_cv']:.0f}"]
                for r in self.shell["res"]["rows"] if np.isfinite(r["thickness"])]
            self.S.upsert_item(f"코어 둘레 shell 프로파일 (R{self.shell['rid']})", self.shell["png"],
                            ["표면 거리 기준 프로파일, 두께=FWHM. 수 nm 이하는 상대 비교로만 해석"], rows)
        if self.recipe and self.recipe.get("png"):
            rr = self.recipe["rr"]
            self.S.upsert_item(f"모듈 레시피: {self.recipe['name']} (코어별 CD / shell 두께)", self.recipe["png"],
                               ["코어끼리 robust z(MAD)>3.5 이상 표시. shell 두께=표면 거리 기준 FWHM(상대 비교용)"], rcp.recipe_table(rr))
        if self.nmf_png:
            self.S.upsert_item("비지도 조성 분리 (NMF)", self.nmf_png, ["성분 수 자동 추정. 성분은 순수 상이 아닐 수 있음"], None)
        self.refresh_report()

    # ------------------------------------------------------------ 탭3 Ref/Fail
    FAIL_COLORS = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf"]

    def _tab_compare(self):
        f = ttk.Frame(self.nb, padding=8); self.nb.add(f, text="4 Ref / Fail 조성")
        left = ttk.Frame(f); left.pack(side="left", fill="y", padx=(0, 8))
        ttk.Button(left, text="Ref ROI 그리기 (드래그, Ctrl=정사각형)", command=self.draw_ref).pack(fill="x", pady=1)
        ttk.Button(left, text="Fail 추가 (드래그) → Fail1, Fail2 ...", command=self.draw_fail).pack(fill="x", pady=1)
        ttk.Button(left, text="Ref와 같은 크기로 Fail 추가 (클릭)", command=self.place_fail).pack(fill="x", pady=1)
        self.ic_cmp = ImageCanvas(left, size=(4.6, 4.2)); self.ic_cmp.widget.pack()
        self.ic_cmp.on_edit = self.roi_edited; self.ic_cmp.on_select = self.roi_selected; self.ic_cmp.on_delete = self.delete_roi
        ttk.Label(left, text="ROI 목록 (선택 → 이동/모서리 드래그로 크기 조절, Delete 삭제)").pack(anchor="w")
        self.roi_list = tk.Listbox(left, height=5, exportselection=False); self.roi_list.pack(fill="x")
        self.roi_list.bind("<<ListboxSelect>>", lambda e: self.ic_cmp.select(self.list_sel()))
        self.roi_list.bind("<Delete>", lambda e: self.delete_roi(self.list_sel()))
        ttk.Button(left, text="선택 ROI 삭제", command=lambda: self.delete_roi(self.list_sel())).pack(fill="x", pady=1)
        ttk.Label(left, text="k-factor (C ∝ k·I, 원자 기준, 예: Si=1 W=2)").pack(anchor="w", pady=(6, 0))
        self.k_var = tk.StringVar()
        ttk.Entry(left, textvariable=self.k_var, width=44).pack(anchor="w")
        kb = ttk.Frame(left); kb.pack(anchor="w", pady=2)
        ttk.Button(kb, text="k 파일 불러오기", command=self.load_k).pack(side="left", padx=2)
        ttk.Button(kb, text="Ref 조성으로 k 추정", command=self.estimate_k).pack(side="left", padx=2)
        self.low_e = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="저에너지 원소(C,N,O,B,F)도 조성에 포함", variable=self.low_e).pack(anchor="w")
        ttk.Button(left, text="비교 실행 (Ref vs 모든 Fail)", command=self.run_compare).pack(fill="x", pady=3)
        ttk.Button(left, text="스펙트럼 보기 (선택 Fail, 참고용)", command=self.show_spectra).pack(fill="x")
        ttk.Button(left, text="리포트에 추가", command=self.add_compare_item).pack(fill="x", pady=2)
        right = ttk.Frame(f); right.pack(side="left", fill="both", expand=True)
        kr = ttk.Frame(right); kr.pack(anchor="w")
        self.c_kind = tk.StringVar(value="at")
        ttk.Label(kr, text="표시:").pack(side="left")
        ttk.Radiobutton(kr, text="at%", variable=self.c_kind, value="at", command=self.render_cmp).pack(side="left")
        ttk.Radiobutton(kr, text="wt%", variable=self.c_kind, value="wt", command=self.render_cmp).pack(side="left")
        self.c_tree = ttk.Treeview(right, columns=("a",), show="headings", height=9); self.c_tree.pack(fill="x")
        self.c_note = tk.Text(right, height=6); self.c_note.pack(fill="x", pady=4)
        self.c_img = ttk.Label(right); self.c_img.pack()

    # --- ROI 관리 ---
    def list_sel(self):
        s = self.roi_list.curselection()
        return self.roi_list.get(s[0]) if s else None

    def fail_names(self):
        def num(n):
            return int(n[4:]) if n[4:].isdigit() else 0
        return sorted([n for n in self.S.roi_names() if n.startswith("Fail")], key=num)

    def next_fail(self):
        i = 1
        while f"Fail{i}" in self.S.roi_names():
            i += 1
        return f"Fail{i}"

    def color_of_roi(self, name):
        if name == "Ref":
            return "#1f77b4"
        n = int(name[4:]) if name[4:].isdigit() else 1
        return self.FAIL_COLORS[(n - 1) % len(self.FAIL_COLORS)]

    def refresh_roi_list(self, select=None):
        self.e_roi.configure(values=[ALL] + self.S.roi_names())      # 원소 탐지의 '영역' 선택지도 함께 갱신
        self.roi_list.delete(0, "end")
        for n in (["Ref"] if "Ref" in self.S.roi_names() else []) + self.fail_names():
            self.roi_list.insert("end", n)
        if select:
            names = list(self.roi_list.get(0, "end"))
            if select in names:
                self.roi_list.selection_set(names.index(select))

    def add_roi_rect(self, name, x0, y0, x1, y1):
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        self.S.mask_store.pop(name, None); self.ic_cmp.masks.pop(name, None)
        self.S.add_roi(name, "rect", (x0, y0, x1, y1))
        self.ic_cmp.rects[name] = (x0, y0, x1, y1, self.color_of_roi(name))
        self.ic_cmp.sel = name
        self.ic_cmp.redraw()
        self.ic_cmp.set_mode("edit")
        self.refresh_roi_list(name)

    def roi_edited(self, name, rect):
        self.S.add_roi(name, "rect", rect)

    def roi_selected(self, name):
        self.refresh_roi_list(name)

    def delete_roi(self, name):
        if not name or name not in self.S.roi_names():
            return
        self.S.remove_roi(name); self.ic_cmp.rects.pop(name, None); self.ic_cmp.masks.pop(name, None)
        self.ic_cmp.sel = None; self.ic_cmp.redraw(); self.refresh_roi_list()

    def draw_ref(self):
        if not self.need_data():
            return
        self.status.set("Ref ROI: 이미지 위를 드래그하세요 (기존 Ref는 교체됩니다)")
        self.ic_cmp.set_mode("rect", lambda x0, y0, x1, y1: self.add_roi_rect("Ref", x0, y0, x1, y1))

    def draw_fail(self):
        if not self.need_data():
            return
        name = self.next_fail()
        self.status.set(f"{name}: 이미지 위를 드래그하세요")
        self.ic_cmp.set_mode("rect", lambda x0, y0, x1, y1: self.add_roi_rect(name, x0, y0, x1, y1))

    def place_fail(self):
        if not self.need_data() or "Ref" not in self.S.roi_names():
            return messagebox.showinfo("Ref 필요", "먼저 Ref ROI를 그리세요")
        if "Ref" in self.S.mask_store:
            ys, xs = np.nonzero(self.S.mask_store["Ref"]); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        else:
            x0, y0, x1, y1 = self.S.rois["Ref"]["pts"]
        w, h = abs(x1 - x0), abs(y1 - y0)
        name = self.next_fail()
        self.status.set(f"{name}을 놓을 위치(중심)를 클릭하세요")
        self.ic_cmp.set_mode("click", lambda x, y: self.add_roi_rect(name, x - w / 2, y - h / 2, x + w / 2, y + h / 2))

    def load_k(self):
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if p:
            self.k_var.set(fmt_k(json.load(open(p, encoding="utf-8"))))

    def need_rois(self):
        if "Ref" not in self.S.roi_names() or not self.fail_names():
            messagebox.showinfo("ROI", "Ref ROI와 Fail ROI(1개 이상)를 지정하세요")
            return False
        return True

    def estimate_k(self):
        if not (self.need_data() and self.need_elements()) or "Ref" not in self.S.roi_names():
            return messagebox.showinfo("필요", "원소 목록과 Ref ROI가 필요합니다")
        txt = simpledialog.askstring("k 추정", "Ref 영역의 알려진 조성(at%)을 입력 (예: Si=70 Ge=30):", parent=self)
        if not txt:
            return
        known = parse_k(txt)
        ref_el = simpledialog.askstring("기준 원소", "기준 원소(k=1로 둘 원소):", initialvalue=next(iter(known)), parent=self)
        fit = cp.fit_region(self.S.si, self.S.mask("Ref"), self.S.elements, self.S.nuisance)
        try:
            k = cp.kfactors_from_known(fit, known, ref_el.strip().capitalize())
        except ValueError as e:
            return messagebox.showerror("k 추정 실패", str(e))
        self.k_var.set(fmt_k({**self.kf(), **k}))

    def run_compare(self):
        if not (self.need_data() and self.need_elements() and self.need_rois()):
            return
        self.sync()
        fails = self.fail_names()
        masks = {n: self.S.mask(n) for n in ["Ref"] + fails}
        kf = self.kf(); low = self.low_e.get()

        def work():
            fits = {n: cp.fit_region(self.S.si, m, self.S.elements, self.S.nuisance) for n, m in masks.items()}
            rows = {f: cp.compare(fits["Ref"], fits[f], kf, low) for f in fails}
            fig, _ = viz.plot_compare_multi(rows, "", "Ref")
            png = save_fig(fig, os.path.join(self.out, "compare_at.png"))
            return rows, png, {n: int(m.sum()) for n, m in masks.items()}

        def done(r):
            rows, png, npx = r
            notes = [" / ".join(f"{n} {v}px" for n, v in npx.items()) + ". 오차는 포아송 통계 기반(±1σ). * = |z|>3 이고 |Δat%|>0.5 (z는 at% 기준)."]
            notes.append("k-factor 미지정: at%/wt% 는 강도 비율(k=1)일 뿐이며 절대값 신뢰 불가. Δ의 방향과 유의성은 비교적 안정적."
                         if not self.kf() else "Cliff-Lorimer(지정 k). 흡수/두께 보정 없음: 절대값은 k와 시료 두께에 의존.")
            if not self.low_e.get():
                notes.append("C/N/O/B/F 는 정량 불가 원소로 조성에서 제외(체크하면 포함).")
            notes.append("수 nm 이하 얇은 층은 박편 두께/빔 퍼짐으로 인접 물질과 섞여 보임: 상대 비교로만 해석.")
            self.cmp = dict(rows=rows, png=png, notes=notes, fails=fails)
            self.c_note.delete("1.0", "end"); self.c_note.insert("end", "\n".join(notes))
            self.render_cmp()
            self.show_png(self.c_img, png, 800)
        self.bg(work, done, "Ref/Fail 피팅 중...")

    def cmp_table(self, kind):
        """표 행 생성(화면/리포트 공용). kind='at' 또는 'wt'"""
        c = self.cmp
        by = {f: {r["element"]: r for r in c["rows"][f]} for f in c["fails"]}
        mx = {}
        for f in c["fails"]:
            for e, r in by[f].items():
                mx[e] = max(mx.get(e, 0), abs(r["d_at"]))
        els = sorted(mx, key=lambda e: -mx[e])
        u = "at%" if kind == "at" else "wt%"
        head = ["Element", f"Ref {u}"]
        for f in c["fails"]:
            head += [f"{f} {u}", f"{f} Δ{u}"] + ([f"{f} z"] if kind == "at" else [])
        rows = [head]
        for e in els:
            r0 = by[c["fails"][0]][e]
            row = [e, (f"{r0['ref_at']:.1f} ± {r0['ref_at_sd']:.1f}" if kind == "at" else f"{r0['ref_wt']:.1f}")]
            for f in c["fails"]:
                r = by[f][e]
                star = " *" if r["flag"] else ""
                if kind == "at":
                    row += [f"{r['fail_at']:.1f} ± {r['fail_at_sd']:.1f}", f"{r['d_at']:+.1f}{star}", f"{r['z_at']:+.0f}"]
                else:
                    row += [f"{r['fail_wt']:.1f}", f"{r['d_wt']:+.1f}{star}"]
            rows.append(row)
        return rows

    def render_cmp(self):
        if not self.cmp:
            return
        rows = self.cmp_table(self.c_kind.get())
        self.c_tree.configure(columns=tuple(f"c{i}" for i in range(len(rows[0]))))
        for i, h in enumerate(rows[0]):
            self.c_tree.heading(f"c{i}", text=h); self.c_tree.column(f"c{i}", width=90 if i else 60, anchor="center")
        self.c_tree.delete(*self.c_tree.get_children())
        for r in rows[1:]:
            self.c_tree.insert("", "end", values=r)

    def show_spectra(self):
        if not (self.need_data() and self.need_elements() and self.need_rois()):
            return
        sel = self.list_sel()
        name = sel if sel and sel.startswith("Fail") else self.fail_names()[0]
        fam = parse_elements(self.S.elements + [n for n in self.S.nuisance if n not in self.S.elements])
        fig, _ = viz.plot_spectra_labeled(self.S.si, self.S.mask("Ref"), self.S.mask(name), fam, "", ("Ref", name))
        p = save_fig(fig, os.path.join(self.out, "spectra_compare.png"))
        w = tk.Toplevel(self); w.title(f"스펙트럼 비교 Ref vs {name} (참고용)")
        lab = ttk.Label(w); lab.pack(); self.show_png(lab, p, 1100)

    def add_compare_item(self):
        if not self.cmp:
            return messagebox.showinfo("비교", "먼저 비교를 실행하세요")
        self.S.upsert_item("Ref / Fail 조성 비교 (at%)", self.cmp["png"], self.cmp["notes"], self.cmp_table("at"))
        self.S.upsert_item("Ref / Fail 조성 비교 (wt%)", None, ["wt% 는 at% 와 원자량으로 환산(같은 k 가정)"], self.cmp_table("wt"))
        self.refresh_report()

    # ------------------------------------------------------------ 탭4 라인스캔
    def _tab_line(self):
        f = ttk.Frame(self.nb, padding=8); self.nb.add(f, text="5 라인스캔")
        left = ttk.Frame(f); left.pack(side="left", fill="y", padx=(0, 8))
        ttk.Button(left, text="선 그리기 (드래그, Ctrl=직선 0/45/90°)", command=self.draw_line).pack(fill="x", pady=2)
        self.ic_line = ImageCanvas(left, size=(4.6, 4.2)); self.ic_line.widget.pack()
        self.l_w = tk.StringVar(value="5"); self.l_s = tk.StringVar(value="1.0"); self.l_mode = tk.StringVar(value="at")
        row = ttk.Frame(left); row.pack(anchor="w", pady=4)
        ttk.Label(row, text="폭(px)").pack(side="left"); ttk.Entry(row, textvariable=self.l_w, width=4).pack(side="left", padx=3)
        ttk.Label(row, text="평활(px)").pack(side="left"); ttk.Entry(row, textvariable=self.l_s, width=4).pack(side="left", padx=3)
        row2 = ttk.Frame(left); row2.pack(anchor="w")
        ttk.Radiobutton(row2, text="at%", variable=self.l_mode, value="at").pack(side="left")
        ttk.Radiobutton(row2, text="net counts", variable=self.l_mode, value="counts").pack(side="left")
        self.l_pca = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="PCA 노이즈 제거 후 사용", variable=self.l_pca).pack(anchor="w")
        ttk.Button(left, text="라인스캔 실행 (선택 원소, 없으면 전체)", command=self.run_line).pack(fill="x", pady=4)
        ttk.Button(left, text="표 저장 (CSV)", command=self.save_line_csv).pack(fill="x")
        ttk.Button(left, text="리포트에 추가", command=self.add_line_item).pack(fill="x", pady=2)
        ttk.Separator(left).pack(fill="x", pady=4)
        ttk.Label(left, text="계면/층 분석 (층 경계, 두께, 층별 조성, 10-90% 계면폭)").pack(anchor="w")
        ttk.Button(left, text="그린 선으로 계면/층 분석", command=lambda: self.run_iface(False)).pack(fill="x", pady=1)
        ttk.Button(left, text="자동 회전으로 분석 (평면 적층 영역 전체)", command=lambda: self.run_iface(True)).pack(fill="x", pady=1)
        self.ref_name = tk.StringVar(value="stack_A")
        self.ref_path = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "velox_post_ref.json"))
        rr_ = ttk.Frame(left); rr_.pack(anchor="w", pady=2)
        ttk.Label(rr_, text="기준 이름").pack(side="left"); ttk.Entry(rr_, textvariable=self.ref_name, width=12).pack(side="left", padx=3)
        ttk.Entry(left, textvariable=self.ref_path, width=44).pack(anchor="w")
        rb = ttk.Frame(left); rb.pack(anchor="w", pady=2)
        ttk.Button(rb, text="정상 기준으로 등록", command=self.ref_register).pack(side="left", padx=2)
        ttk.Button(rb, text="기준과 비교", command=self.ref_compare).pack(side="left", padx=2)
        ttk.Button(left, text="계면/기준 비교 리포트에 추가", command=self.add_iface_item).pack(fill="x", pady=2)
        right = ttk.Frame(f); right.pack(side="left", fill="both", expand=True)
        self.l_img = ttk.Label(right); self.l_img.pack()
        self.l_tree = ttk.Treeview(right, columns=("d",), show="headings", height=8); self.l_tree.pack(fill="x", pady=4)
        self.i_text = tk.Text(right, height=9); self.i_text.pack(fill="x")

    def draw_line(self):
        if not self.need_data():
            return
        self.status.set("이미지에서 라인스캔 선을 드래그하세요 (Ctrl 누르면 직선)")

        def on_line(p0, p1):
            self.line_pts = (p0, p1)
            self.ic_line.lines[:] = [(p0, p1, "yellow")]; self.ic_line.redraw()
            self.ic_line.set_mode(None, None)
        self.ic_line.set_mode("line", on_line)

    def run_line(self):
        if not (self.need_data() and self.need_elements()):
            return
        if not self.line_pts:
            return messagebox.showinfo("선", "먼저 라인스캔 선을 그리세요")
        self.sync()
        p0, p1 = self.line_pts
        w, sm, use = float(self.l_w.get() or 5), float(self.l_s.get() or 0), self.l_mode.get()
        kf = self.kf(); pca = self.l_pca.get(); low = self.low_e.get()
        els = {e.split(":")[0].capitalize() for e in self.selected_elements()}

        def work():
            fit = quant.fit_cube(self.S.denoised(pca), self.S.elements, self.S.nuisance)
            maps = {k: v for k, v in fit["maps"].items() if k.split("_")[0] in els}
            self.line_maps = maps
            res = ls.run_linescan(maps, self.S.si.haadf, p0, p1, w, self.S.si.pixel_size, self.unit_label(), kf, sm, low)
            fig, _ = viz.plot_linescan(res, "", use, self.S.si.haadf if self.S.si.haadf is not None else self.S.si.data.sum(-1), p0, p1)
            return res, save_fig(fig, os.path.join(self.out, "linescan.png"))

        def done(r):
            res, png = r
            self.line_res = dict(res=res, png=png, use=use)
            self.show_png(self.l_img, png, 820)
            rows = ls.table_rows(res, use=use)
            self.l_tree.configure(columns=tuple(f"c{i}" for i in range(len(rows[0]))))
            for i, h in enumerate(rows[0]):
                self.l_tree.heading(f"c{i}", text=h); self.l_tree.column(f"c{i}", width=90, anchor="center")
            self.l_tree.delete(*self.l_tree.get_children())
            for r_ in rows[1:]:
                self.l_tree.insert("", "end", values=r_)
        self.bg(work, done, "라인스캔 계산 중...")

    def run_iface(self, auto):
        if not (self.need_data() and self.need_elements()):
            return
        if not auto and not self.line_pts:
            return messagebox.showinfo("선", "먼저 선을 그리거나 '자동 회전' 방식을 사용하세요")
        self.sync()
        pts, w = self.line_pts, float(self.l_w.get() or 5)
        kf = self.kf(); pca = self.l_pca.get()
        els = {e.split(":")[0].capitalize() for e in self.selected_elements()}
        si = self.S.si

        def work():
            fit = self.S.fit(pca)
            maps = {k: v for k, v in fit["maps"].items() if k.split("_")[0] in els}
            ref = "HAADF" if si.haadf is not None else list(maps)[0]
            if auto:
                ch = ({"HAADF": si.haadf} if si.haadf is not None else {}); ch.update(maps)
                src = ip.auto_profiles(ch, ref=ref)
                prof, rot, ang = src["profiles"], (src["rotated"].get("HAADF") if src["rotated"] else None), src["angle"]
            else:
                prof = ({"HAADF": ls.sample_line(si.haadf, pts[0], pts[1], w)} if si.haadf is not None else {})
                prof.update({k: ls.sample_line(m, pts[0], pts[1], w) for k, m in maps.items()})
                rot, ang = None, 0.0
            res = ip.analyze_profiles(prof, si.pixel_size, self.unit_label(), ref=ref, smooth_px=1.0, min_rel_prom=0.2,
                                      min_layer_px=2, kfactors=kf)
            png = ip.plot_profiles(res, rot, os.path.join(self.out, "interface.png"), ang)
            return res, png, ang

        def done(x):
            res, png, ang = x
            self.iface = dict(res=res, png=png, auto=auto)
            self.show_png(self.l_img, png, 820)
            u = res["unit"]
            lines = [f"층 {len(res['layers'])}개, 계면 {len(res['interfaces'])}개" + (f" (자동 회전 {ang:.1f}°)" if auto else "") + "  (* = 선/영역 끝에 걸린 부분 층)"]
            for L in res["layers"]:
                comp = " ".join(f"{k.split('_')[0]} {v:.0f}" for k, v in sorted(L["composition"].items(), key=lambda kv: -kv[1]) if v >= 3)
                lines.append(f"  L{L['idx']}{'*' if L['partial'] else ''} {L['thickness']:.2f} {u}  {L['dominant'].split('_')[0]:3s} {comp}")
            for i in res["interfaces"]:
                lines.append(f"  IF{i['idx']} z={i['z'] * res['pixel_size']:.2f} {u}  10-90% 폭 " +
                             ("n/a" if i["width"] != i["width"] else f"{i['width']:.2f} {u}") + f"  ({i['channel']})")
            lines.append("※ 계면폭은 EDS 공간분해능/박편 두께 한계로 실제보다 크게 나옵니다. 샘플 간 상대 비교용.")
            self.i_text.delete("1.0", "end"); self.i_text.insert("end", "\n".join(lines))
        self.bg(work, done, "계면/층 분석 중...")

    def ref_register(self):
        if not self.iface:
            return messagebox.showinfo("분석", "먼저 계면/층 분석을 실행하세요")
        n = refc.ReferenceDB(self.ref_path.get()).add(self.ref_name.get(), self.iface["res"])
        self.status.set(f"기준 '{self.ref_name.get()}' 에 샘플 등록 (n={n}). 정상 시료를 3개 이상 등록하면 비교가 안정적입니다")

    def ref_compare(self):
        if not self.iface:
            return messagebox.showinfo("분석", "먼저 계면/층 분석을 실행하세요")
        try:
            r = refc.compare(refc.ReferenceDB(self.ref_path.get()), self.ref_name.get(), self.iface["res"])
        except KeyError as e:
            return messagebox.showinfo("기준 없음", str(e))
        self.ref_cmp = r
        fl = sorted([x for x in r["rows"] if x["flag"]], key=lambda x: -abs(x["z"]))
        t = [f"기준 '{self.ref_name.get()}' (n={r['n_ref']}) 대비: 층 수 현재 {r['layer_count'][0]} / 기준 {r['layer_count'][1]}, 플래그 {len(fl)}건 (|z|>3)"]
        t += [f"  {x['item']}: {x['value']:.2f} (기준 {x['ref']:.2f}, z={x['z']:+.1f})" for x in fl[:14]]
        if r["extra_layers"]:
            t.append(f"  기준에 없는 층: {r['extra_layers']}")
        if r["missing_layers"]:
            t.append(f"  기준 대비 누락된 층: {r['missing_layers']}")
        t.append("※ 같은 층 구성(같은 방향/영역)의 정상 시료끼리만 의미가 있고, 위치/크기가 다른 2D 구조에는 적합하지 않습니다.")
        self.i_text.delete("1.0", "end"); self.i_text.insert("end", "\n".join(t))

    def add_iface_item(self):
        if not self.iface:
            return messagebox.showinfo("분석", "먼저 계면/층 분석을 실행하세요")
        res = self.iface["res"]; u = res["unit"]
        rows = [["Layer", f"두께({u})", "지배 원소", "조성 at%", "비고"]] + [
            [f"L{L['idx']}", f"{L['thickness']:.2f}", L["dominant"].split("_")[0],
             " ".join(f"{k.split('_')[0]} {v:.0f}" for k, v in sorted(L["composition"].items(), key=lambda kv: -kv[1]) if v >= 3),
             "경계에 걸림" if L["partial"] else ""] for L in res["layers"]]
        rows += [["IF", "z", "10-90% 폭", "채널", ""]] + [[f"IF{i['idx']}", f"{i['z'] * res['pixel_size']:.2f}",
                  "n/a" if i["width"] != i["width"] else f"{i['width']:.2f}", i["channel"], ""] for i in res["interfaces"]]
        self.S.upsert_item("계면/층 분석", self.iface["png"], ["층 경계는 프로파일 기울기 피크로 검출. 계면폭은 분해능 한계로 상대 비교용"], rows)
        if self.ref_cmp:
            fl = [["항목", "값", "기준", "z"]] + [[x["item"], f"{x['value']:.2f}", f"{x['ref']:.2f}", f"{x['z']:+.1f}"]
                                                  for x in sorted(self.ref_cmp["rows"], key=lambda x: -abs(x["z"])) if x["flag"]]
            self.S.upsert_item("정상 기준 대비 층 비교", None, [f"기준 n={self.ref_cmp['n_ref']}, |z|>3 플래그만 표시"], fl)
        self.refresh_report()

    def save_line_csv(self):
        if not self.line_res:
            return
        import csv
        p = filedialog.asksaveasfilename(defaultextension=".csv")
        if p:
            res = self.line_res["res"]
            full = ls.table_rows(res, step=1, use=self.line_res["use"])
            with open(p, "w", newline="", encoding="utf-8-sig") as fh:
                csv.writer(fh).writerows(full)

    def add_line_item(self):
        if not self.line_res:
            return messagebox.showinfo("라인스캔", "먼저 실행하세요")
        res = self.line_res["res"]
        self.S.upsert_item("라인스캔", self.line_res["png"],
                        [f"길이 {res['length']:.1f} {res['unit']}, 폭 {res['width']:.0f} px", "k-factor 미지정 시 at%는 강도 비율"],
                        ls.table_rows(res, use=self.line_res["use"]))
        self.refresh_report()

    # ------------------------------------------------------------ 탭6 계면 프로파일 (Ref/Fail)
    def _tab_interface(self):
        f = ttk.Frame(self.nb, padding=6); self.nb.add(f, text="6 계면 프로파일")
        left = ttk.Frame(f); left.pack(side="left", fill="y", padx=(0, 8))
        ttk.Button(left, text="Ref 선 그리기 (계면을 가로지르게, Ctrl=직선)", command=lambda: self.if_draw("Ref")).pack(fill="x", pady=1)
        ttk.Button(left, text="Fail 선 추가 (Fail1, Fail2 ...)", command=self.if_draw_fail).pack(fill="x", pady=1)
        self.ic_if = ImageCanvas(left, size=(4.6, 4.0)); self.ic_if.widget.pack()
        self.if_list = tk.Listbox(left, height=4, exportselection=False); self.if_list.pack(fill="x")
        self.if_list.bind("<<ListboxSelect>>", lambda e: self.if_select())
        ttk.Button(left, text="선택 프로파일 삭제", command=self.if_delete).pack(fill="x", pady=1)
        self.if_w = tk.StringVar(value="6"); self.if_step = tk.StringVar(value="1.5"); self.if_npar = tk.StringVar(value="3"); self.if_idx = tk.StringVar(value="1")
        pr = ttk.Frame(left); pr.pack(anchor="w", pady=2)
        for lab, var in (("폭(px)", self.if_w), ("구간(px)", self.if_step), ("평행 측정 수", self.if_npar), ("기준 계면 번호", self.if_idx)):
            ttk.Label(pr, text=lab).pack(side="left", padx=(4, 1)); ttk.Entry(pr, textvariable=var, width=4).pack(side="left")
        self.if_pos = tk.StringVar()
        ttk.Label(left, text="계면 위치 (선 시작점에서 nm, 쉼표 구분)").pack(anchor="w")
        ttk.Entry(left, textvariable=self.if_pos, width=36).pack(anchor="w")
        pb = ttk.Frame(left); pb.pack(anchor="w", pady=2)
        ttk.Button(pb, text="위치 적용", command=self.if_apply).pack(side="left", padx=2)
        ttk.Button(pb, text="자동 검출", command=self.if_auto).pack(side="left", padx=2)
        ttk.Button(pb, text="이미지 클릭으로 추가", command=self.if_click_mode).pack(side="left", padx=2)
        ttk.Button(left, text="분석 실행 (Ref/Fail 계면 비교)", command=self.if_run).pack(fill="x", pady=3)
        ttk.Button(left, text="리포트에 추가", command=self.add_ifp_item).pack(fill="x")
        right = ttk.Frame(f); right.pack(side="left", fill="both", expand=True)
        self.if_txt = tk.Text(right, height=14); self.if_txt.pack(fill="x")
        self.if_img = ttk.Label(right); self.if_img.pack()

    def if_names(self):
        return (["Ref"] if "Ref" in self.ifp else []) + sorted([n for n in self.ifp if n != "Ref"], key=lambda n: int(n[4:]) if n[4:].isdigit() else 0)

    def if_color(self, n):
        pal = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b"]
        return "#1f77b4" if n == "Ref" else pal[(int(n[4:]) - 1) % len(pal)] if n[4:].isdigit() else "#d62728"

    def if_refresh(self, select=None):
        self.if_list.delete(0, "end")
        for n in self.if_names():
            self.if_list.insert("end", n)
        names = self.if_names()
        if select in names:
            self.if_list.selection_set(names.index(select))
        self.ic_if.lines[:] = [(d["p0"], d["p1"], self.if_color(n)) for n, d in self.ifp.items()]
        pts = []
        for n, d in self.ifp.items():
            (x0, y0), (x1, y1) = d["p0"], d["p1"]
            L = float(np.hypot(x1 - x0, y1 - y0)); ux, uy = (x1 - x0) / L, (y1 - y0) / L
            for pos in d["positions"]:
                t = pos / max(self.S.si.pixel_size, 1e-9)
                pts.append((x0 + ux * t, y0 + uy * t, self.if_color(n)))
        self.ic_if.points[:] = pts
        self.ic_if.redraw()

    def if_sel_name(self):
        s_ = self.if_list.curselection()
        return self.if_list.get(s_[0]) if s_ else (self.if_names()[0] if self.if_names() else None)

    def if_select(self):
        n = self.if_sel_name()
        if n:
            self.if_pos.set(", ".join(f"{p:.2f}" for p in self.ifp[n]["positions"]))

    def if_draw(self, name):
        if not self.need_data():
            return
        self.status.set(f"{name} 선: 계면을 가로지르도록 드래그하세요 (Ctrl: 직선)")

        def cb(p0, p1):
            old = self.ifp.get(name, {})
            self.ifp[name] = dict(p0=p0, p1=p1, positions=[])
            self.ic_if.set_mode(None); self.if_refresh(name)
        self.ic_if.set_mode("line", cb)

    def if_draw_fail(self):
        i = 1
        while f"Fail{i}" in self.ifp:
            i += 1
        self.if_draw(f"Fail{i}")

    def if_delete(self):
        n = self.if_sel_name()
        if n:
            self.ifp.pop(n, None); self.if_refresh()

    def if_apply(self):
        n = self.if_sel_name()
        if not n:
            return messagebox.showinfo("프로파일", "먼저 선을 그리고 목록에서 선택하세요")
        try:
            self.ifp[n]["positions"] = sorted(float(x) for x in self.if_pos.get().replace(";", ",").split(",") if x.strip())
        except ValueError:
            return messagebox.showerror("입력 오류", "숫자를 쉼표로 구분해 입력하세요 (예: 6.9, 12.9)")
        self.if_refresh(n)

    def if_click_mode(self):
        n = self.if_sel_name()
        if not n:
            return messagebox.showinfo("프로파일", "먼저 선을 그리고 목록에서 선택하세요")
        self.status.set(f"{n}: 이미지에서 계면 위치를 클릭하세요 (선에 투영됩니다)")

        def cb(x, y):
            (x0, y0), (x1, y1) = self.ifp[n]["p0"], self.ifp[n]["p1"]
            L = float(np.hypot(x1 - x0, y1 - y0)); ux, uy = (x1 - x0) / L, (y1 - y0) / L
            t = float(np.clip((x - x0) * ux + (y - y0) * uy, 0, L)) * self.S.si.pixel_size
            self.ifp[n]["positions"] = sorted(self.ifp[n]["positions"] + [t])
            self.if_pos.set(", ".join(f"{p:.2f}" for p in self.ifp[n]["positions"])); self.if_refresh(n)
        self.ic_if.set_mode("click", cb)

    def if_params(self):
        return float(self.if_w.get() or 6), float(self.if_step.get() or 1.5), int(self.if_npar.get() or 3), max(1, int(self.if_idx.get() or 1))

    def if_auto(self):
        n = self.if_sel_name()
        if not (self.need_data() and self.need_elements()) or not n:
            return messagebox.showinfo("프로파일", "선을 그리고 원소 목록을 확인하세요")
        self.sync(); w, step, _, _ = self.if_params(); d = self.ifp[n]; kf = self.kf(); low = self.low_e.get()

        def work():
            pr = ia.extract_profile(self.S.si, d["p0"], d["p1"], w, self.S.elements, self.S.nuisance, kf, step, include_low_e=low)
            return ia.detect_interfaces(pr)

        def done(pos):
            d["positions"] = pos; self.if_pos.set(", ".join(f"{p:.2f}" for p in pos)); self.if_refresh(n)
            self.status.set(f"{n}: 계면 후보 {len(pos)}개 검출. 틀리면 위치를 직접 수정하세요")
        self.bg(work, done, "계면 자동 검출 중...")

    def if_run(self):
        if not (self.need_data() and self.need_elements()):
            return
        names = self.if_names()
        if not names:
            return messagebox.showinfo("선", "Ref(및 Fail) 선을 그리세요")
        self.sync(); w, step, npar, idx = self.if_params(); kf = self.kf(); low = self.low_e.get(); si = self.S.si
        els, nuis = list(self.S.elements), list(self.S.nuisance)

        def work():
            out = {}
            for n in names:
                d = self.ifp[n]
                pr = ia.extract_profile(si, d["p0"], d["p1"], w, els, nuis, kf, step, include_low_e=low)
                pos = sorted(d["positions"]) or ia.detect_interfaces(pr)
                m = ia.interface_metrics(pr, pos) if pos else []
                x0 = pos[idx - 1] if len(pos) >= idx else (pos[0] if pos else float(pr["dist"][len(pr["dist"]) // 2]))
                uni = ia.uniformity(si, d["p0"], d["p1"], w, els, nuis, kf, x0, n_par=npar, step_px=step, include_low_e=low) if (npar > 1 and pos) else {}
                out[n] = dict(prof=pr, pos=pos, metrics=m, x0=x0, uni=uni)
            comps = {}
            if "Ref" in out:
                rm = [r for r in out["Ref"]["metrics"] if r["interface"] == min(idx, max([r2["interface"] for r2 in out["Ref"]["metrics"]] or [1]))]
                for n in names:
                    if n != "Ref":
                        fm = [r for r in out[n]["metrics"] if r["interface"] == min(idx, max([r2["interface"] for r2 in out[n]["metrics"]] or [1]))]
                        comps[n] = ia.compare_interfaces(rm, fm)
            fig, _ = viz.plot_interface_compare({n: (out[n]["prof"], out[n]["x0"]) for n in names}, "", title=f"계면 {idx} 기준 정렬 (0 = 계면)")
            return out, comps, save_fig(fig, os.path.join(self.out, "interface_compare.png"))

        def done(r):
            out, comps, png = r
            self.ifp_res = dict(out=out, comps=comps, png=png, idx=idx)
            for n in names:
                self.ifp[n]["positions"] = out[n]["pos"]
            self.if_refresh(names[0])
            self.show_png(self.if_img, png, 900)
            self.if_txt.delete("1.0", "end")
            self.if_txt.insert("end", "\n".join(self.if_text_lines()))
        self.bg(work, done, "계면 프로파일 추출 + 분석 중...")

    def if_text_lines(self):
        R = self.ifp_res; u = self.S.si.pixel_unit
        L = [f"기준 계면 번호 {R['idx']} 정렬 (0 = 계면). 폭 = 10-90% 전이 폭(구간 평균/평활 기여를 제곱합으로 보정). ±는 포아송 통계 MC."]
        for n, o in R["out"].items():
            L.append(f"[{n}] 계면 {len(o['pos'])}개: " + ", ".join(f"{p:.1f}{u}" for p in o["pos"]))
            for r in o["metrics"]:
                if r["interface"] != min(R["idx"], max([x["interface"] for x in o["metrics"]] or [1])):
                    continue
                if "width" in r:
                    ws = f"{r['width']:.2f}±{r['width_sd']:.2f}{u}" + ("" if r.get("resolved") else " (분해능 이하: 상한값)")
                    L.append(f"   {r['element']:3s} 좌 {r['L']:5.1f} → 우 {r['R']:5.1f} at%  폭 {ws}  구배 {r.get('grad', float('nan')):.1f}/{u}  비대칭 {r.get('asym', float('nan')):+.2f}")
                elif r.get("excess", 0) > 5:
                    L.append(f"   {r['element']:3s} 계면 혼합/반응층 의심: 양쪽 수준 대비 +{r['excess']:.0f} at%")
            for e, v in o["uni"].items():
                if v["n"] > 1:
                    L.append(f"   균일도 {e}: 폭 {v['mean']:.2f}±{v['sd']:.2f}{u} (CV {v['cv']:.0f}%, 평행 {v['n']}회)")
        for n, rows in R["comps"].items():
            L.append(f"[Ref vs {n}]")
            for c in rows:
                if "dw" in c:
                    L.append(f"   {c['element']:3s} 폭 Ref {c['ref_w']:.2f} / {n} {c['fail_w']:.2f} (Δ{c['dw']:+.2f}{u}, z={c['z_w']:+.1f}), 우측 수준 Δ{c['dR']:+.1f} at%" + ("  ★유의" if c["flag"] else ""))
                else:
                    L.append(f"   {c['element']:3s} 좌 Δ{c['dL']:+.1f} / 우 Δ{c['dR']:+.1f} at%" + ("  ★" if c["flag"] else ""))
        L.append("※ 폭이 구간 폭(step)의 약 2배 미만이면 분해능 이하입니다. 박편 두께/빔 퍼짐으로 폭은 부풀어 보이므로 같은 조건의 Ref/Fail 상대 비교로만 해석하세요.")
        return L

    def add_ifp_item(self):
        if not self.ifp_res:
            return messagebox.showinfo("계면", "먼저 분석을 실행하세요")
        R = self.ifp_res; u = self.S.si.pixel_unit
        rows = [["프로파일", "계면", "원소", "좌 at%", "우 at%", f"폭({u})", "±", "비대칭"]]
        for n, o in R["out"].items():
            for r in o["metrics"]:
                if "width" in r:
                    rows.append([n, r["interface"], r["element"], f"{r['L']:.1f}", f"{r['R']:.1f}",
                                 f"{r['width']:.2f}" + ("" if r.get("resolved") else "*"), f"{r['width_sd']:.2f}", f"{r.get('asym', float('nan')):+.2f}"])
        crow = [["비교", "원소", "Ref 폭", "Fail 폭", "Δ폭", "z", "우측 Δat%", "플래그"]]
        for n, rr in R["comps"].items():
            for c in rr:
                if "dw" in c:
                    crow.append([f"Ref vs {n}", c["element"], f"{c['ref_w']:.2f}", f"{c['fail_w']:.2f}", f"{c['dw']:+.2f}", f"{c['z_w']:+.1f}", f"{c['dR']:+.1f}", "★" if c["flag"] else ""])
        self.S.upsert_item("계면 프로파일 (계면 기준 정렬, Ref/Fail)", R["png"], [l for l in self.if_text_lines()][-1:] + ["* = 분해능 이하(상한값)"], rows)
        if len(crow) > 1:
            self.S.upsert_item("계면 프로파일 Ref/Fail 비교", None, ["폭 z>3 이고 상대 변화>30% 이면 유의"], crow)
        self.refresh_report()

    # ------------------------------------------------------------ 탭5 리포트
    def _tab_report(self):
        f = ttk.Frame(self.nb, padding=8); self.nb.add(f, text="7 리포트")
        self.r_list = tk.Listbox(f, height=14, width=80); self.r_list.pack(anchor="w")
        bar = ttk.Frame(f); bar.pack(anchor="w", pady=6)
        for t, cmd in (("삭제", self.r_del), ("위로", lambda: self.r_move(-1)), ("아래로", lambda: self.r_move(1)),
                       ("현재 결과 전부 담기", self.collect_items), ("PPT 생성", self.r_ppt), ("Excel 저장(표)", self.r_xlsx)):
            ttk.Button(bar, text=t, command=cmd).pack(side="left", padx=3)

    def collect_items(self):
        """원클릭 리포트: 지금까지 계산된 결과(탐지/구조/shell/Ref-Fail/라인스캔)를 전부 항목으로 담는다. 같은 제목은 갱신."""
        if self.det:
            self.add_detect_item()
        if self.seg or self.shell or self.recipe or self.nmf_png:
            self.add_struct_items()
        if self.cmp:
            self.add_compare_item()
        if self.line_res:
            self.add_line_item()
        if self.iface:
            self.add_iface_item()
        if self.ifp_res:
            self.add_ifp_item()
        self.refresh_report()
        self.status.set(f"리포트 항목 {len(self.S.items)}개 (PPT 생성 가능)")

    def refresh_report(self):
        self.r_list.delete(0, "end")
        for i, it in enumerate(self.S.items):
            self.r_list.insert("end", f"{i + 1}. {it['title']}")

    def r_del(self):
        s = self.r_list.curselection()
        if s:
            self.S.items.pop(s[0]); self.refresh_report()

    def r_move(self, d):
        s = self.r_list.curselection()
        if s and 0 <= s[0] + d < len(self.S.items):
            i, j = s[0], s[0] + d
            self.S.items[i], self.S.items[j] = self.S.items[j], self.S.items[i]
            self.refresh_report(); self.r_list.selection_set(j)

    def r_ppt(self):
        if not self.S.items:
            return messagebox.showinfo("리포트", "추가된 항목이 없습니다")
        p = filedialog.asksaveasfilename(defaultextension=".pptx", initialfile=f"report_{self.sample.get()}.pptx")
        if p:
            pptx_report.build_from_items(p, self.sample.get(), self.S.items)
            messagebox.showinfo("완료", p)

    def r_xlsx(self):
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile=f"tables_{self.sample.get()}.xlsx")
        if p:
            try:
                messagebox.showinfo("완료", export.export_tables(p, self.S.items))
            except ValueError as e:
                messagebox.showinfo("표 없음", str(e))


if __name__ == "__main__":
    setup_logging()
    App().mainloop()
