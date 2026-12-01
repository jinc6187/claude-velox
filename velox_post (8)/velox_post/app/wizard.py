"""가이드 모드: 단계별(Step) 마법사. 파일(또는 데모) → 원소 확인 → 분석 선택 → 영역/선 지정 → 결과 → 리포트.
전문가용 전체 기능은 gui.py (run_gui.bat). 실행: python -m velox_post.app.wizard (run_wizard.bat)"""
from __future__ import annotations
import math, os, queue, tempfile, threading, traceback
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from ..core.session import Session
from ..core.loader import load_any
from ..core.demo import make_demo, DEMO_K
from ..core.utils import ensure_dir, save_fig, setup_logging
from ..core import viz
from ..core.xray_db import parse_elements
from ..modules import composition as cp, element_detect as ed, linescan as ls, quant, recipes as rcp, overlap
from ..report import pptx_report, export
from .imgcanvas import ImageCanvas

BLUE = "#1f6feb"
TITLES = {"file": "파일 선택", "elements": "원소 확인", "choose": "분석 선택", "define": "영역 지정", "result": "결과"}
NUM = {"file": 1, "elements": 2, "choose": 3, "define": 4, "result": 5}


def parse_k(text):
    out = {}
    for tok in text.replace(",", " ").split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip().capitalize()] = float(v)
    return out


class Wizard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Velox EDS 후처리 - 가이드 모드")
        self.geometry("1020x780")
        self.S = Session(); self.q = queue.Queue(); self.hist = []; self.step = "start"
        self.out = ensure_dir(os.path.join(tempfile.gettempdir(), "velox_post_wizard"))
        self.demo = False; self.det = []; self.mode = tk.StringVar(value="compare")
        self.path_var = tk.StringVar(); self.k_var = tk.StringVar(); self.recipe_var = tk.StringVar()
        self.width_var = tk.StringVar(value="5"); self.use_var = tk.StringVar(value="at")
        self.add_var = tk.StringVar(); self.status = tk.StringVar()
        self.presets = overlap.load_presets()
        self.line_pts = None; self.result = None; self.ic = None; self.busy = False
        self.content = ttk.Frame(self); self.content.pack(fill="both", expand=True, padx=20, pady=10)
        self.pb_frame = ttk.Frame(self)
        self.pb_label = ttk.Label(self.pb_frame, text="처리 중..."); self.pb_label.pack()
        self.pb = ttk.Progressbar(self.pb_frame, length=520, mode="determinate", maximum=100); self.pb.pack(pady=3)
        self.pb_pct = ttk.Label(self.pb_frame, text="0%"); self.pb_pct.pack()
        self.nav = ttk.Frame(self); self.nav.pack(side="bottom", fill="x", pady=12)
        self.back_btn = ttk.Button(self.nav, text="◀ 이전", command=self.go_back)
        self.next_btn = ttk.Button(self.nav, text="다음 ▶", command=self.go_next)
        ttk.Label(self, textvariable=self.status, foreground="gray").pack(side="bottom", fill="x")
        self.after(150, self.poll)
        self.goto("start", push=False)

    # ------------------------------------------------------------ 공통
    def clear(self):
        for w in self.content.winfo_children():
            w.destroy()
        self.ic = None

    def header(self, step):
        ttk.Label(self.content, text=f"Step {NUM[step]}   {TITLES[step]}", font=("", 26, "bold"), foreground=BLUE).pack(anchor="w", pady=(0, 6))

    def hint(self, text, color="gray"):
        ttk.Label(self.content, text=text, foreground=color, wraplength=940, justify="left", font=("", 11)).pack(anchor="w", pady=(0, 8))

    def goto(self, step, push=True):
        if push and self.step:
            self.hist.append(self.step)
        self.step = step
        self.clear()
        getattr(self, f"page_{step}")()
        for b in (self.back_btn, self.next_btn):
            b.pack_forget()
        if step not in ("start",):
            if step != "file" or self.hist:
                self.back_btn.pack(side="left", padx=20)
            if step != "result":
                self.next_btn.configure(text="실행 ▶" if step == "define" and self.mode.get() != "recipe" else "다음 ▶")
                self.next_btn.pack(side="right", padx=20)

    def go_back(self):
        if self.busy:
            return
        if self.hist:
            prev = self.hist.pop()
            self.goto(prev, push=False)

    def go_next(self):
        if self.busy:
            return
        getattr(self, f"next_{self.step}")()

    def bg(self, fn, done, msg="처리 중..."):
        self.busy = True
        self.pb_frame.pack(side="bottom", pady=6); self.pb["value"] = 0; self.pb_label.configure(text=msg); self.pb_pct.configure(text="0%")
        self.next_btn.configure(state="disabled")

        def report(p, m=""):
            self.q.put(("prog", p, m))

        def work():
            try:
                self.q.put(("done", done, fn(report), None))
            except Exception:
                self.q.put(("done", done, None, traceback.format_exc()))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        while not self.q.empty():
            item = self.q.get()
            if item[0] == "prog":
                self.pb["value"] = item[1]; self.pb_pct.configure(text=f"{int(item[1])}%")
                if item[2]:
                    self.pb_label.configure(text=item[2])
            else:
                _, done, res, err = item
                self.busy = False
                self.pb_frame.pack_forget(); self.next_btn.configure(state="normal")
                if err:
                    messagebox.showerror("처리 오류", "처리 중 문제가 발생했습니다.\n\n" + err[-1200:])
                else:
                    done(res)
        self.after(150, self.poll)

    def show_png(self, label, path, max_w=900):
        img = tk.PhotoImage(file=path)
        k = max(1, math.ceil(img.width() / max_w))
        if k > 1:
            img = img.subsample(k, k)
        label.configure(image=img); label.image = img

    # ------------------------------------------------------------ 시작
    def page_start(self):
        ttk.Label(self.content, text="Velox EDS 후처리", font=("", 40, "bold")).pack(pady=(120, 4))
        ttk.Label(self.content, text="원소 확인 → Ref/Fail 조성 비교 · 라인스캔 · 구조 분석 → 리포트", font=("", 14), foreground="gray").pack()
        ttk.Button(self.content, text="▶  시작하기", command=lambda: self.goto("file")).pack(pady=(50, 8), ipadx=40, ipady=8)
        ttk.Button(self.content, text="데모 데이터로 체험하기 (파일 불필요)", command=self.start_demo).pack(pady=4)
        ttk.Label(self.content, text="※ 전체 기능(전문가용)은 run_gui.bat", foreground="gray").pack(side="bottom", pady=10)

    def start_demo(self):
        self.demo = True; self.path_var.set(""); self.k_var.set(" ".join(f"{k}={v:g}" for k, v in DEMO_K.items()))
        self.load_and_detect()

    # ------------------------------------------------------------ Step 1 파일
    def page_file(self):
        self.header("file")
        self.hint("EDS 데이터 파일(.emd 또는 .npz)을 선택하세요. 파일이 없으면 [데모 데이터 사용]으로 체험할 수 있습니다.")
        row = ttk.Frame(self.content); row.pack(fill="x", pady=10)
        ttk.Entry(row, textvariable=self.path_var, width=70).pack(side="left", padx=(0, 8))
        ttk.Button(row, text="찾아보기", command=self.browse).pack(side="left")
        ttk.Button(self.content, text="데모 데이터 사용 (합성 NS 구조)", command=self.start_demo).pack(anchor="w", pady=10)
        self.hint("다음 단계에서 이 파일의 원소를 자동으로 탐지합니다. (대용량 파일은 시간이 걸릴 수 있습니다)")

    def browse(self):
        p = filedialog.askopenfilename(title="파일 선택", filetypes=[("EDS 데이터", "*.emd *.npz"), ("all", "*.*")])
        if p:
            self.path_var.set(p); self.demo = False

    def next_file(self):
        p = self.path_var.get().strip()
        if not p or not os.path.isfile(p):
            return messagebox.showwarning("경고", "유효한 파일을 선택하거나 [데모 데이터 사용]을 누르세요.")
        self.demo = False
        self.load_and_detect()

    def load_and_detect(self):
        demo, p = self.demo, self.path_var.get().strip()

        def task(report):
            report(5, "데이터 읽는 중...")
            si = make_demo()[0] if demo else load_any(p)
            report(45, "원소 자동 탐지 중...")
            det = ed.detect_elements(si)
            report(100, "완료")
            return si, det

        def done(r):
            si, det = r
            self.S.set_si(si); self.S.rois.clear(); self.S.mask_store.clear()
            self.det = det
            self.S.sample_id = "demo" if demo else os.path.splitext(os.path.basename(p))[0]
            if self.step == "start":
                self.hist = []
            self.goto("elements")
        self.hist = self.hist if self.step != "start" else []
        self.bg(task, done, "시작하는 중...")

    # ------------------------------------------------------------ Step 2 원소
    def page_elements(self):
        self.header("elements")
        self.hint("자동으로 탐지한 원소 후보입니다. 신뢰도 high/medium 이면서 의심 플래그가 없는 후보가 미리 선택되어 있습니다. "
                  "확인 후 제외하거나 추가하세요. (Ctrl+A: 전체 선택)")
        self.el_lb = tk.Listbox(self.content, selectmode="extended", height=11, width=100, exportselection=False, font=("", 12))
        self.el_lb.pack(anchor="w")
        self.el_lb.bind("<Control-a>", lambda e: (self.el_lb.select_set(0, "end"), "break")[1])
        self.el_items = []
        for i, d in enumerate(self.det):
            fl = f"  [{d['flag']}]" if d["flag"] else ""
            self.el_lb.insert("end", f"{d['element']:3s} ({d['family']}선)   신뢰도 {d['confidence']:6s}  SNR {d['snr']:7.1f}{fl}")
            self.el_items.append(f"{d['element']}:{d['family']}")
            if d["confidence"] in ("high", "medium") and not d["flag"]:
                self.el_lb.selection_set(i)
        row = ttk.Frame(self.content); row.pack(anchor="w", pady=8)
        ttk.Entry(row, textvariable=self.add_var, width=16).pack(side="left")
        ttk.Button(row, text="직접 추가 (예: W:L)", command=self.add_element).pack(side="left", padx=6)
        ttk.Label(row, text="공백/쉼표 없이 하나씩. 'W:M'처럼 선(K/L/M)을 지정할 수 있습니다.", foreground="gray").pack(side="left", padx=6)
        self.hint("• artifact-suspect: FIB/홀더에서 흔한 원소(Cu, Ga 등)가 주신호 대비 약함  • 국소 분포: 작은 영역에만 존재(이물/결함 가능)\n"
                  "• 이 탐지는 '추천'이며 최종 판단은 사람이 합니다. 저에너지(C,N,O)는 정성만 가능합니다.")

    def add_element(self):
        t = self.add_var.get().strip()
        if not t:
            return
        try:
            parse_elements([t])
        except ValueError as e:
            return messagebox.showwarning("원소 오류", str(e))
        self.el_lb.insert("end", f"{t}   (직접 추가)"); self.el_items.append(t)
        self.el_lb.selection_set(len(self.el_items) - 1); self.add_var.set("")

    def next_elements(self):
        sel = [self.el_items[i] for i in self.el_lb.curselection()]
        if not sel:
            return messagebox.showwarning("경고", "분석할 원소를 하나 이상 선택하세요.")
        self.S.elements = sel
        self.goto("choose")

    # ------------------------------------------------------------ Step 3 분석 선택
    def page_choose(self):
        self.header("choose")
        self.hint("무엇을 하고 싶으세요?")
        opts = (("compare", "Ref(정상) vs Fail(불량) 조성 비교", "두 영역(여러 개 가능)을 지정해 at%/wt% 차이와 유의성을 표로 확인"),
                ("line", "라인스캔", "선을 그려 선을 따라 원소 분포/조성 변화를 그래프와 표로 확인"),
                ("recipe", "구조 자동 분석 (레시피)", "영역을 자동 분할해 코어별 CD + 둘레 shell 두께 + 코어끼리 이상 비교 (영역 지정 불필요)"))
        for v, t, d in opts:
            ttk.Radiobutton(self.content, text=t, variable=self.mode, value=v).pack(anchor="w", pady=(8, 0))
            ttk.Label(self.content, text="      " + d, foreground="gray").pack(anchor="w")
        names = [k for k, v in self.presets.items() if isinstance(v, dict) and "core_element" in v]
        r = ttk.Frame(self.content); r.pack(anchor="w", pady=(12, 0))
        ttk.Label(r, text="레시피 선택(구조 자동 분석용):").pack(side="left")
        ttk.Combobox(r, textvariable=self.recipe_var, values=names, width=24).pack(side="left", padx=6)
        k = ttk.Frame(self.content); k.pack(anchor="w", pady=(14, 0))
        ttk.Label(k, text="k-factor (선택):").pack(side="left")
        ttk.Entry(k, textvariable=self.k_var, width=44).pack(side="left", padx=6)
        self.hint("예: Si=1 W=2.0   비워 두면 조성(%)은 '강도 비율'일 뿐 절대값이 아닙니다. Velox 정량표와 같은 영역으로 대조해 보세요. "
                  "(데모는 합성에 쓴 값이 자동 입력됨)")

    def next_choose(self):
        try:
            self.S.kfactors = parse_k(self.k_var.get())
        except ValueError:
            return messagebox.showwarning("경고", "k-factor 형식이 올바르지 않습니다. 예: Si=1 W=2.0")
        if self.mode.get() == "recipe":
            rec = self.presets.get(self.recipe_var.get())
            if not rec or "core_element" not in rec:
                return messagebox.showwarning("경고", "레시피를 선택하세요.")
            have = {e.split(":")[0].capitalize() for e in self.S.elements}
            need = [rec["core_element"].capitalize()] + [e.capitalize() for e in rec.get("shell_elements", [])]
            miss = [e for e in need if e not in have]
            if miss:
                return messagebox.showwarning("원소 부족", f"레시피에 필요한 원소가 선택되지 않았습니다: {', '.join(miss)}\n[이전]으로 돌아가 원소를 추가하세요.")
            return self.goto("result")
        self.goto("define")

    # ------------------------------------------------------------ Step 4 영역 지정
    def page_define(self):
        self.header("define")
        si = self.S.si
        img = si.haadf if si.haadf is not None else si.data.sum(-1)
        if self.mode.get() == "compare":
            self.hint("이미지 위를 마우스로 드래그해 영역을 지정하세요.  영역을 끌면 이동, 모서리를 끌면 크기 조절, Delete 키로 삭제  "
                      "(Ctrl+드래그: 정사각형)")
            bar = ttk.Frame(self.content); bar.pack(anchor="w")
            ttk.Button(bar, text="Ref(정상) 영역 그리기", command=self.draw_ref).pack(side="left", padx=3)
            ttk.Button(bar, text="Fail(불량) 영역 추가", command=self.draw_fail).pack(side="left", padx=3)
            ttk.Button(bar, text="선택 영역 삭제", command=lambda: self.del_roi(self.ic.sel)).pack(side="left", padx=3)
        else:
            self.hint("이미지 위를 드래그해 라인스캔 선을 그리세요.  Ctrl 키를 누른 채 드래그하면 0/45/90° 직선이 됩니다.")
            bar = ttk.Frame(self.content); bar.pack(anchor="w")
            ttk.Button(bar, text="선 그리기", command=self.draw_line).pack(side="left", padx=3)
            ttk.Label(bar, text="폭(px)").pack(side="left", padx=(12, 2)); ttk.Entry(bar, textvariable=self.width_var, width=4).pack(side="left")
            ttk.Radiobutton(bar, text="at%", variable=self.use_var, value="at").pack(side="left", padx=(12, 2))
            ttk.Radiobutton(bar, text="net counts", variable=self.use_var, value="counts").pack(side="left")
        self.ic = ImageCanvas(self.content, size=(6.2, 5.0)); self.ic.widget.pack(pady=6)
        self.ic.show(img, "HAADF" if si.haadf is not None else "합산 이미지")
        self.ic.on_edit = lambda n, r: self.S.add_roi(n, "rect", r)
        self.ic.on_delete = self.del_roi
        self.ic.set_mode("edit")
        if self.mode.get() == "compare":
            for n in self.S.roi_names():
                x0, y0, x1, y1 = self.S.rois[n]["pts"]
                self.ic.rects[n] = (x0, y0, x1, y1, self.roi_color(n))
            self.ic.redraw()
        elif self.line_pts:
            self.ic.lines[:] = [(self.line_pts[0], self.line_pts[1], "yellow")]; self.ic.redraw()

    def roi_color(self, n):
        pal = ["#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
        return "#1f77b4" if n == "Ref" else pal[(int(n[4:]) - 1) % len(pal)] if n[4:].isdigit() else "#d62728"

    def next_fail_name(self):
        i = 1
        while f"Fail{i}" in self.S.roi_names():
            i += 1
        return f"Fail{i}"

    def add_roi(self, name, x0, y0, x1, y1):
        x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        self.S.add_roi(name, "rect", (x0, y0, x1, y1))
        self.ic.rects[name] = (x0, y0, x1, y1, self.roi_color(name)); self.ic.sel = name; self.ic.redraw(); self.ic.set_mode("edit")

    def draw_ref(self):
        self.status.set("Ref 영역: 이미지 위를 드래그하세요 (기존 Ref는 교체)")
        self.ic.set_mode("rect", lambda x0, y0, x1, y1: self.add_roi("Ref", x0, y0, x1, y1))

    def draw_fail(self):
        name = self.next_fail_name(); self.status.set(f"{name}: 이미지 위를 드래그하세요")
        self.ic.set_mode("rect", lambda x0, y0, x1, y1: self.add_roi(name, x0, y0, x1, y1))

    def del_roi(self, name):
        if name and name in self.S.rois:
            self.S.remove_roi(name); self.ic.rects.pop(name, None); self.ic.sel = None; self.ic.redraw()

    def draw_line(self):
        self.status.set("선을 드래그하세요 (Ctrl: 직선)")

        def cb(p0, p1):
            self.line_pts = (p0, p1); self.ic.lines[:] = [(p0, p1, "yellow")]; self.ic.redraw(); self.ic.set_mode(None)
        self.ic.set_mode("line", cb)

    def next_define(self):
        if self.mode.get() == "compare":
            fails = [n for n in self.S.rois if n.startswith("Fail")]
            if "Ref" not in self.S.rois or not fails:
                return messagebox.showwarning("경고", "Ref 영역 1개와 Fail 영역 1개 이상을 지정하세요.")
        elif not self.line_pts:
            return messagebox.showwarning("경고", "라인스캔 선을 먼저 그리세요.")
        self.goto("result")

    # ------------------------------------------------------------ Step 5 결과
    def page_result(self):
        self.header("result")
        self.hint("분석 중입니다...", "gray")
        self.run_analysis()

    def run_analysis(self):
        mode, S = self.mode.get(), self.S
        si, kf = S.si, S.kfactors
        els, nuis = list(S.elements), list(S.nuisance)
        if mode == "compare":
            fails = sorted([n for n in S.rois if n.startswith("Fail")], key=lambda n: int(n[4:]) if n[4:].isdigit() else 0)
            masks = {n: S.mask(n) for n in ["Ref"] + fails}

            def task(report):
                report(10, "영역 스펙트럼 피팅 (피크 중첩 분리)...")
                fits = {n: cp.fit_region(si, m, els, nuis) for n, m in masks.items()}
                report(60, "조성(at%, wt%) 계산 중...")
                rows = {f: cp.compare(fits["Ref"], fits[f], kf, False) for f in fails}
                report(85, "그래프 작성 중...")
                fig, _ = viz.plot_compare_multi(rows, "", "Ref")
                png = save_fig(fig, os.path.join(self.out, "wiz_compare.png"))
                report(100, "완료")
                return rows, png
            self.bg(task, self.show_compare, "Ref/Fail 비교 중...")
        elif mode == "line":
            p0, p1 = self.line_pts; w = float(self.width_var.get() or 5); use = self.use_var.get()

            def task(report):
                report(10, "원소 맵 계산 (피크 중첩 분리)...")
                fit = quant.fit_cube(si, els, nuis)
                report(65, "라인 프로파일 계산 중...")
                res = ls.run_linescan(fit["maps"], si.haadf, p0, p1, w, si.pixel_size, si.pixel_unit, kf, 1.0, False)
                fig, _ = viz.plot_linescan(res, "", use, si.haadf if si.haadf is not None else si.data.sum(-1), p0, p1)
                png = save_fig(fig, os.path.join(self.out, "wiz_line.png"))
                report(100, "완료")
                return res, png, use
            self.bg(task, self.show_line, "라인스캔 중...")
        else:
            rec = dict(self.presets[self.recipe_var.get()]); rec["elements"] = els

            def task(report):
                report(10, "구조 자동 분할 중...")
                rr = rcp.run_recipe(si, rec, nuis, kf)
                report(80, "그래프 작성 중...")
                fig, _ = viz.plot_recipe(rr, "") if rr["cores"] else (None, None)
                png = save_fig(fig, os.path.join(self.out, "wiz_recipe.png")) if fig is not None else None
                report(100, "완료")
                return rr, png
            self.bg(task, self.show_recipe, "레시피 실행 중...")

    def table(self, rows, height=9):
        tv = ttk.Treeview(self.content, columns=tuple(f"c{i}" for i in range(len(rows[0]))), show="headings", height=height)
        for i, h in enumerate(rows[0]):
            tv.heading(f"c{i}", text=h); tv.column(f"c{i}", width=100 if i else 70, anchor="center")
        for r in rows[1:]:
            tv.insert("", "end", values=r)
        tv.pack(fill="x", pady=4)
        return tv

    def finish_buttons(self, items):
        self.items = items
        bar = ttk.Frame(self.content); bar.pack(pady=8)
        for t, c in (("PPT 저장", self.save_ppt), ("Excel 저장(표)", self.save_xlsx), ("처음으로", self.restart), ("종료", self.destroy)):
            ttk.Button(bar, text=t, command=c).pack(side="left", padx=8)

    def result_head(self, text):
        self.clear(); self.header("result"); self.hint(text, "black")

    def show_compare(self, r):
        rows, png = r
        self.result_head("Ref 대비 Fail 조성 차이 (* = |z|>3 이고 |Δat%|>0.5). 오차는 포아송 통계 ±1σ.")
        at, wt = cp.compare_table(rows, "at"), cp.compare_table(rows, "wt")
        self.table(at)
        lab = ttk.Label(self.content); lab.pack(); self.show_png(lab, png, 880)
        note = ("k-factor 미지정: at%/wt%는 강도 비율(k=1)이며 절대값은 신뢰할 수 없습니다. Δ의 방향과 유의성은 비교적 안정적입니다."
                if not self.S.kfactors else "Cliff-Lorimer(지정 k), 흡수/두께 보정 없음: 절대값은 k와 시료 두께에 의존합니다.")
        self.hint(note + "  C/N/O/B/F는 조성에서 제외. 수 nm 이하 얇은 층은 인접 물질과 섞여 보여 상대 비교로만 해석하세요.")
        self.finish_buttons([dict(title="Ref / Fail 조성 비교 (at%)", png=png, notes=[note], table=at),
                             dict(title="Ref / Fail 조성 비교 (wt%)", png=None, notes=["wt%는 at%와 원자량으로 환산"], table=wt)])

    def show_line(self, r):
        res, png, use = r
        self.result_head(f"라인스캔 결과 (길이 {res['length']:.1f} {res['unit']}, 폭 {res['width']:.0f} px)")
        lab = ttk.Label(self.content); lab.pack(); self.show_png(lab, png, 880)
        rows = ls.table_rows(res, use=use)
        self.table(rows, 6)
        self.hint("k-factor 미지정 시 at%는 강도 비율입니다.")
        self.finish_buttons([dict(title="라인스캔", png=png, notes=[f"길이 {res['length']:.1f} {res['unit']}, 폭 {res['width']:.0f} px"], table=rows)])

    def show_recipe(self, r):
        rr, png = r
        self.result_head(f"구조 자동 분석: 코어 {rr['n_cores']}개 (코어 3개 미만이면 이상 비교 불가)")
        if not rr["cores"]:
            self.hint("코어 영역을 찾지 못했습니다. [이전]으로 돌아가 원소/레시피를 확인하세요.", "red")
            return self.finish_buttons([])
        rows = rcp.recipe_table(rr)
        self.table(rows, 6)
        if png:
            lab = ttk.Label(self.content); lab.pack(); self.show_png(lab, png, 880)
        self.hint("shell 두께는 표면 거리 기준 FWHM이며 수 nm 이하는 상대 비교로만 해석하세요. 이상 = 코어끼리 robust z>3.5.")
        self.finish_buttons([dict(title=f"구조 자동 분석 ({self.recipe_var.get()})", png=png,
                                  notes=["코어별 CD, shell 두께, 이상 비교"], table=rows)])

    def save_ppt(self):
        p = filedialog.asksaveasfilename(defaultextension=".pptx", initialfile=f"report_{self.S.sample_id}.pptx")
        if p:
            pptx_report.build_from_items(p, self.S.sample_id, self.items)
            messagebox.showinfo("완료", f"저장했습니다:\n{p}")

    def save_xlsx(self):
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile=f"tables_{self.S.sample_id}.xlsx")
        if p:
            try:
                messagebox.showinfo("완료", f"저장했습니다:\n{export.export_tables(p, self.items)}")
            except ValueError as e:
                messagebox.showinfo("표 없음", str(e))

    def restart(self):
        self.S = Session(); self.hist = []; self.det = []; self.line_pts = None; self.demo = False
        self.path_var.set(""); self.k_var.set(""); self.mode.set("compare")
        self.goto("start", push=False)


if __name__ == "__main__":
    setup_logging()
    Wizard().mainloop()
