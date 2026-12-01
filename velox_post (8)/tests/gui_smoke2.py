"""v2 GUI 스모크 테스트(가짜 tkinter). 마우스 이벤트(Ctrl+드래그 포함)를 시뮬레이션해 핸들러 흐름을 점검한다. 렌더링은 검증 못 함."""
import sys, types, warnings, os
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude")
import numpy as np


class W:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n):
        if n == "get_children": return lambda *a, **k: ()
        if n in ("selection", "curselection"): return lambda *a, **k: self.__dict__.get("_sel", ())
        if n in ("width", "height"): return lambda: 100
        return lambda *a, **k: None
    def mainloop(self): pass


class LB(W):
    def __init__(self, *a, **k): self.items = []; self.sel = []
    def insert(self, i, t): self.items.append(t)
    def delete(self, a, b=None): self.items = []; self.sel = []
    def get(self, a, b=None): return tuple(self.items) if b is not None else self.items[a]
    def curselection(self): return tuple(self.sel)
    def selection_set(self, a, b=None): self.sel = [a] if b is None else list(range(a, len(self.items)))
    def select_set(self, a, b=None): self.sel = list(range(len(self.items)))


class Var:
    def __init__(self, value="", **k): self.v = value
    def get(self): return self.v
    def set(self, v): self.v = v


tk = types.ModuleType("tkinter"); ttk = types.ModuleType("tkinter.ttk")
for n in ("Tk", "Frame", "Toplevel", "Text", "Label", "PhotoImage"): setattr(tk, n, W)
tk.Listbox = LB
tk.StringVar = Var; tk.BooleanVar = Var
for n in ("Frame", "Label", "Entry", "Button", "Combobox", "Checkbutton", "Radiobutton", "Notebook", "Treeview", "LabelFrame", "Separator"): setattr(ttk, n, W)
dlg = {"float": 10.0, "str": None}
mods = dict(filedialog=types.SimpleNamespace(askopenfilename=lambda **k: "", asksaveasfilename=lambda **k: ""),
            messagebox=types.SimpleNamespace(showinfo=lambda *a, **k: print("  [info]", a[-1][:80]), showwarning=lambda *a, **k: print("  [warn]", a[-1][:80]),
                                             showerror=lambda *a, **k: print("  [error]", a[-1][:300])),
            simpledialog=types.SimpleNamespace(askfloat=lambda *a, **k: dlg["float"], askstring=lambda *a, **k: dlg["str"]))
for n, m in mods.items(): setattr(tk, n, m); sys.modules[f"tkinter.{n}"] = m
tk.ttk = ttk; sys.modules["tkinter"] = tk; sys.modules["tkinter.ttk"] = ttk
bk = types.ModuleType("matplotlib.backends.backend_tkagg")
class FCA:
    def __init__(self, fig, master=None): self.fig = fig; self.h = {}
    def get_tk_widget(self): return W()
    def draw_idle(self): pass
    def draw(self): pass
    def mpl_connect(self, ev, fn): self.h[ev] = fn
bk.FigureCanvasTkAgg = FCA; sys.modules["matplotlib.backends.backend_tkagg"] = bk

from velox_post.app import gui
from velox_post.modules import recipes as rcp_t
gui.App.show_png = lambda self, label, path, max_w=0: None
app = gui.App()
app.bg = lambda fn, done, msg="": done(fn())
app.out = "/home/claude/test_out/gui2"; os.makedirs(app.out, exist_ok=True)


def mouse(ic, p_start, p_end, ctrl=False):
    class Ev: pass
    def ev(xy):
        e = Ev(); e.inaxes = ic.ax; e.button = 1; e.xdata, e.ydata = xy; e.key = "control" if ctrl else None; e.guiEvent = None; return e
    h = ic.canvas.h
    h["button_press_event"](ev(p_start)); h["motion_notify_event"](ev(p_end)); h["button_release_event"](ev(p_end))


app.open_demo(); print("1 데모 로드:", app.S.si.shape, app.k_var.get())
# 보정: Ctrl+드래그 직선
app.start_calib(); dlg["float"] = 20.0; mouse(app.ic_data, (10, 10), (90, 14), ctrl=True)
print("1 보정 nm/px:", app.nm_var.get(), "(80px=20nm -> 0.25 기대: Ctrl 직선이면 x길이만)")
app.nm_var.set("0.4"); app.apply_nm()
# 원소 탐지
app.run_detect(); print("2 탐지 후보:", [(d["element"], d["confidence"], d["flag"] or "-") for d in app.det])
app.d_tree._sel = tuple(str(i) for i, d in enumerate(app.det) if d["confidence"] in ("high", "medium") and not d["flag"])
app.adopt(); print("2 원소 목록:", app.S.elements)
# 판정 UI: 거절 / 선 이름 변경 / 재승인
iw = [i for i, d in enumerate(app.det) if d["element"] == "W"][0]
app.d_tree._sel = (str(iw),); app.show_evidence()
app.reject(); print("2 W 거절 후 원소:", app.S.elements, "| 판정:", app.dec_label("W"))
dlg["str"] = "W:M"; app.relabel(); print("2 W 선 변경 후:", app.S.elements)
dlg["str"] = "W:L"; app.relabel(); print("2 W 선 복원:", app.S.elements)
app.show_maps(); print("2 맵 png:", os.path.basename(app.maps_png))
app.check_overlap()
# Ref/Fail ROI: 드래그, 같은 크기 클릭 배치, 편집(이동/크기조절/삭제)
def key(ic, k):
    class Ev: pass
    e = Ev(); e.key = k; ic.canvas.h["key_press_event"](e)
app.draw_ref(); mouse(app.ic_cmp, (75, 46), (100, 62))
app.draw_fail(); mouse(app.ic_cmp, (45, 46), (70, 62))
app.place_fail()
class E2: pass
e = E2(); e.inaxes = app.ic_cmp.ax; e.button = 1; e.xdata, e.ydata = 30, 90; e.key = None; e.guiEvent = None
app.ic_cmp.canvas.h["button_press_event"](e)
print("3 ROI:", {k: [round(x) for x in v["pts"]] for k, v in app.S.rois.items()})
# 편집: Fail2 이동(+10,-5) -> 모서리 크기조절 -> 삭제
r0 = app.S.rois["Fail2"]["pts"]
mouse(app.ic_cmp, (30, 90), (40, 85))
r1 = app.S.rois["Fail2"]["pts"]; print("3 이동:", [round(x) for x in r0], "->", [round(x) for x in r1])
x0, y0, x1, y1 = r1
mouse(app.ic_cmp, (x1, y1), (x1 + 8, y1 + 6))
r2 = app.S.rois["Fail2"]["pts"]; print("3 크기조절:", [round(x) for x in r2], "(폭", round(r2[2]-r2[0]), "->", round(r1[2]-r1[0]) + 8, "기대)")
key(app.ic_cmp, "delete"); print("3 삭제 후:", list(app.S.rois))
app.place_fail(); app.ic_cmp.canvas.h["button_press_event"](e)     # Fail2 다시 추가 (번호 재사용 확인)
print("3 재추가:", list(app.S.rois))
app.run_compare()
print("3 비교(Fail 수):", app.cmp["fails"])
for kind in ("at", "wt"):
    app.c_kind.set(kind); app.render_cmp(); t = app.cmp_table(kind); print(f"3 표({kind}):", t[0]); print("   ", t[1])
app.add_compare_item()
# ---- 구조 분할 탭 ----
app.sg_method.set("elements"); app.run_segment()
print("3 분할 영역 수:", len(app.seg["regions"]), "| 이상 후보:", [(r["id"], r["dominant"]) for r in app.seg["regions"] if app.seg["out"][r["id"]]])
app.seg_tree._sel = ("3",); app.seg_click(60, 40); app.seg_highlight(3)
app.seg_assign("Ref"); app.seg_assign("Fail")
print("3 영역→ROI:", app.S.roi_names())
app.seg_auto(); print("3 자동 지정:", app.S.roi_names())
app.run_compare(); print("3 자동 지정 후 비교 Fail:", app.cmp["fails"])
ns = [r for r in app.seg["regions"] if r["dominant"] == "Si" and not r["border"] and 400 < r["area_px"] < 900]
app.seg_tree._sel = (str(ns[0]["id"]),); app.run_shell(); print("3 shell 결과:", [(r["element"], round(r["thickness"], 2)) for r in app.shell["res"]["rows"] if r["thickness"] == r["thickness"]])
app.db_path.set("/tmp/gui_db.json"); import os as _os
if _os.path.exists("/tmp/gui_db.json"): _os.remove("/tmp/gui_db.json")
app.db_add(); app.db_compare()
app.apply_preset(); app.preset.set("NS 게이트 (HK/MG)"); app.apply_preset(); print("2 프리셋 원소:", app.S.elements)
app.S.elements = ["Si:K", "Hf:L", "Ti:K", "W:L"]
app.add_detect_item(); app.collect_items()
print("6 자동 수집 항목:", [i["title"] for i in app.S.items])
app.S.save_state(app.out + "/state2.json"); from velox_post.core.session import Session as _S
_t = _S(); _t.load_state(app.out + "/state2.json"); print("상태 복원 마스크:", list(_t.mask_store))
# ---- 레시피 / NMF ----
app.presets["TEST_NS"] = {"elements": ["Si", "Hf", "Ti", "W"], "core_element": "Si", "shell_elements": ["Hf", "Ti"], "tag": "NS_gate"}
app.recipe_var.set("TEST_NS"); app.run_recipe()
print("3 레시피 코어 수:", app.recipe["rr"]["n_cores"], "| 표:", [r[:3] for r in rcp_t.recipe_table(app.recipe["rr"])][:3])
app.run_nmf(); print("3 NMF png:", os.path.basename(app.nmf_png))
app.sg_pca.set(True); app.run_segment(); print("3 PCA 분할 영역 수:", len(app.seg["regions"])); app.sg_pca.set(False)
# k 추정 흐름
dlg["str"] = "Hf=10 Ti=40 W=50"
dlg["str"] = "Hf=10 Ti=40 W=50"; app.estimate_k(); print("3 k 추정 호출 완료(두 번째 질문에도 같은 문자열을 반환하는 가짜 대화상자라 오류 메시지 정상):", app.k_var.get()[:30])
# 라인스캔: Ctrl+드래그 (거의 수직 -> 정확히 수직으로 스냅)
app.draw_line(); mouse(app.ic_line, (60, 20), (64, 120), ctrl=True)
print("4 선:", [tuple(round(float(v), 1) for v in p) for p in app.line_pts], "(Ctrl 스냅이면 x 동일)")
app.k_var.set("Si=1 Hf=1.8 Ti=1.2 W=2.0")
app.run_line(); print("4 라인스캔 길이:", round(app.line_res["res"]["length"], 1), "nm 원소:", list(app.line_res["res"]["counts"]))
app.add_line_item()
# ---- 계면/층 분석 + 기준 등록/비교 ----
app.run_iface(False); print("4 계면 분석(선): 층", len(app.iface["res"]["layers"]), "계면", len(app.iface["res"]["interfaces"]))
app.ref_path.set("/tmp/gui_ref.json")
if os.path.exists("/tmp/gui_ref.json"): os.remove("/tmp/gui_ref.json")
for _ in range(3): app.ref_register()
app.ref_compare(); print("4 기준 비교 행:", len(app.ref_cmp["rows"]), "플래그:", sum(1 for r in app.ref_cmp["rows"] if r["flag"]))
app.add_iface_item()
app.run_iface(True); print("4 계면 분석(자동 회전): 층", len(app.iface["res"]["layers"]))
print("5 리포트 항목:", [i["title"] for i in app.S.items])
from velox_post.report import pptx_report, export
pptx_report.build_from_items(app.out + "/v2.pptx", "demo", app.S.items); print("5 pptx ok")
print("5 표 저장:", export.export_tables(app.out + "/tables.xlsx", app.S.items))
# ---- 계면 프로파일 탭 (Ref/Fail) ----
app.S.elements = ["Si:K", "Hf:L", "Ti:K", "W:L"]; app.k_var.set("Si=1 Hf=1.8 Ti=1.2 W=2.0")
app.if_draw("Ref"); mouse(app.ic_if, (85, 30), (86, 75), ctrl=True)
app.if_draw_fail(); mouse(app.ic_if, (60, 30), (61, 75), ctrl=True)
print("6 프로파일:", app.if_names(), "| Ref 선:", [tuple(round(float(v), 1) for v in p) for p in (app.ifp["Ref"]["p0"], app.ifp["Ref"]["p1"])])
app.if_list.sel = [0]; app.if_auto(); print("6 자동 검출 위치(nm):", [round(x, 1) for x in app.ifp["Ref"]["positions"]])
app.if_pos.set("6.9, 12.9"); app.if_apply(); app.if_click_mode()
e3 = type("E", (), {})(); e3.inaxes = app.ic_if.ax; e3.button = 1; e3.xdata, e3.ydata = 85, 45; e3.key = None; e3.guiEvent = None
app.ic_if.canvas.h["button_press_event"](e3); print("6 클릭 추가 후 위치:", [round(x, 1) for x in app.ifp["Ref"]["positions"]])
app.if_pos.set("6.9, 12.9"); app.if_apply()
app.if_idx.set("1"); app.if_run()
print("6 계면 분석 결과 프로파일:", list(app.ifp_res["out"]), "| 비교:", {n: len(r) for n, r in app.ifp_res["comps"].items()})
print("\n".join("   " + l for l in app.if_text_lines()[:6]))
app.add_ifp_item()
app.collect_items(); print("6 최종 자동 수집:", [i["title"] for i in app.S.items])
pptx_report.build_from_items(app.out + "/final.pptx", "demo", app.S.items); print("final pptx ok", len(app.S.items), "항목")
