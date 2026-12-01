"""v2 GUI 스모크 테스트(가짜 tkinter). 마우스 이벤트(Ctrl+드래그 포함)를 시뮬레이션해 핸들러 흐름을 점검한다. 렌더링은 검증 못 함."""
import sys, types, warnings, os
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude")
import numpy as np


class W:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n):
        if n == "get_children": return lambda *a, **k: ()
        if n == "winfo_children": return lambda: []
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
    def selection_set(self, a, b=None):
        if b is None: self.sel.append(a)
        else: self.sel = list(range(a, len(self.items)))
    def select_set(self, a, b=None): self.sel = list(range(len(self.items)))


class Var:
    def __init__(self, value="", **k): self.v = value
    def get(self): return self.v
    def set(self, v): self.v = v


tk = types.ModuleType("tkinter"); ttk = types.ModuleType("tkinter.ttk")
for n in ("Tk", "Frame", "Toplevel", "Text", "Label", "PhotoImage"): setattr(tk, n, W)
tk.Listbox = LB
tk.StringVar = Var; tk.BooleanVar = Var
for n in ("Frame", "Label", "Entry", "Button", "Combobox", "Checkbutton", "Radiobutton", "Notebook", "Treeview", "LabelFrame", "Separator", "Progressbar"): setattr(ttk, n, W)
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


from velox_post.app import wizard
wizard.messagebox = mods["messagebox"]
w = wizard.Wizard()
w.bg = lambda fn, done, msg="": done(fn(lambda p, m="": None))
w.out = "/home/claude/test_out/wiz"; os.makedirs(w.out, exist_ok=True)
wizard.Wizard.show_png = lambda self, label, path, max_w=0: None
def mouse(ic, a, b, ctrl=False):
    class Ev: pass
    def ev(xy):
        e = Ev(); e.inaxes = ic.ax; e.button = 1; e.xdata, e.ydata = xy; e.key = "control" if ctrl else None; e.guiEvent = None; return e
    h = ic.canvas.h; h["button_press_event"](ev(a)); h["motion_notify_event"](ev(b)); h["button_release_event"](ev(b))

print("== 흐름 1: 데모 -> Ref/Fail 비교")
w.start_demo(); print("step:", w.step, "| 후보:", [i for i in w.el_items])
w.el_lb.sel = [i for i, d in enumerate(w.det) if d["confidence"] in ("high", "medium") and not d["flag"]]
w.next_elements(); print("step:", w.step, "| 원소:", w.S.elements)
w.mode.set("compare"); w.next_choose(); print("step:", w.step, "| k:", w.S.kfactors)
w.next_define()                                       # ROI 없이 실행 -> 경고
w.draw_ref(); mouse(w.ic, (75, 46), (100, 62)); w.draw_fail(); mouse(w.ic, (45, 46), (70, 62)); w.draw_fail(); mouse(w.ic, (10, 80), (30, 90))
print("ROI:", w.S.roi_names())
w.next_define(); print("step:", w.step, "| 결과 항목:", [i["title"] for i in w.items])
print("   표 머리:", w.items[0]["table"][0]); print("   첫 행:", w.items[0]["table"][1])
from velox_post.report import pptx_report as pr, export as ex
pr.build_from_items(w.out + "/wiz1.pptx", "demo", w.items); print("pptx ok;", ex.export_tables(w.out + "/wiz1.xlsx", w.items))
w.go_back(); print("뒤로:", w.step)

print("== 흐름 2: 라인스캔")
w.restart(); w.start_demo(); w.el_lb.sel = [0, 1, 2, 3]; w.next_elements()
w.mode.set("line"); w.next_choose(); w.draw_line(); mouse(w.ic, (60, 20), (63, 120), ctrl=True)
print("선:", [tuple(round(float(v), 1) for v in p) for p in w.line_pts])
w.next_define(); print("step:", w.step, "| 항목:", [i["title"] for i in w.items])

print("== 흐름 3: 레시피")
w.restart(); w.start_demo(); w.el_lb.sel = [0, 1, 2, 3]; w.next_elements()
w.presets["TEST_NS"] = {"elements": ["Si", "Hf", "Ti", "W"], "core_element": "Si", "shell_elements": ["Hf", "Ti"]}
w.mode.set("recipe"); w.recipe_var.set("TEST_NS"); w.next_choose()
print("step:", w.step, "| 항목:", [i["title"] for i in w.items]); print("   표:", w.items[0]["table"][0], w.items[0]["table"][1] if len(w.items[0]["table"]) > 1 else "")
print("== 파일 단계 경고(없는 경로):"); w.restart(); w.goto("file"); w.path_var.set("/nonexistent.emd"); w.next_file()
