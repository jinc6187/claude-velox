"""tkinter가 없는 환경용 스모크 테스트: 가짜 tkinter로 GUI 로직(핸들러)을 호출해 이름/흐름 오류를 잡는다. (렌더링은 검증 못 함)"""
import sys, types, warnings, os
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude")
import numpy as np


class W:
    def __init__(self, *a, **k): self._items = []; self.image = None
    def __getattr__(self, n):
        if n in ("get_children",): return lambda *a, **k: ()
        if n in ("selection", "curselection"): return lambda *a, **k: self.__dict__.get("_sel", ())
        if n in ("width", "height"): return lambda: 100
        return lambda *a, **k: None
    def after(self, *a, **k): return None
    def mainloop(self): pass


class Var:
    def __init__(self, value="", **k): self.v = value
    def get(self): return self.v
    def set(self, v): self.v = v


tk = types.ModuleType("tkinter"); ttk = types.ModuleType("tkinter.ttk")
for n in ("Tk", "Frame", "Toplevel", "Text", "Listbox", "Label", "PhotoImage"):
    setattr(tk, n, W)
tk.StringVar = Var; tk.BooleanVar = Var
for n in ("Frame", "Label", "Entry", "Button", "Combobox", "Checkbutton", "Notebook", "Treeview"):
    setattr(ttk, n, W)
for name, mod in (("filedialog", types.SimpleNamespace(askopenfilename=lambda **k: "", asksaveasfilename=lambda **k: "")),
                  ("messagebox", types.SimpleNamespace(showinfo=print, showwarning=print, showerror=print)),
                  ("simpledialog", types.SimpleNamespace(askstring=lambda *a, **k: "Fe_Ka"))):
    setattr(tk, name, mod); sys.modules[f"tkinter.{name}"] = mod
tk.ttk = ttk; sys.modules["tkinter"] = tk; sys.modules["tkinter.ttk"] = ttk
bk = types.ModuleType("matplotlib.backends.backend_tkagg")
class FCA:
    def __init__(self, fig, master=None): self.fig = fig
    def get_tk_widget(self): return W()
    def draw_idle(self): pass
    def draw(self): pass
bk.FigureCanvasTkAgg = FCA; sys.modules["matplotlib.backends.backend_tkagg"] = bk

from velox_post.app import gui
from tests.make_ns import gen_ns
gui.App.show_png = lambda self, label, path, max_w=820: None   # 이미지 표시는 생략
app = gui.App()
app.bg = lambda fn, done, msg="": done(fn())                   # 동기 실행으로 대체
app.S.set_si(gen_ns(0)[0]); app.out = "/home/claude/test_out/gui"; os.makedirs(app.out, exist_ok=True)
app.sample.set("ns0"); app.elem.set("Si Hf Ti W"); app.nuis.set("Cu")
app.draw_roi_base()
app.check_overlap(); print("overlap text ok")
# 탭2: 미지 신호 + 판정
app.u_roi_var.set("(전체)"); app.run_unknown(); print("unknown rows:", len(app.u_rows))
app.u_tree._sel = ("1",); app.decide("accept"); app.decide("relabel"); app.decide("reject"); print("decisions:", app.S.decisions)
app.add_unknown_item()
# 탭3: 맵 + 영역 조성
app.run_maps(); app.S.add_roi("대상", "rect", (50, 52, 69, 58)); app.S.add_roi("기준", "rect", (75, 52, 94, 58))
app.S.add_roi("poly", "poly", [(10, 10), (40, 10), (40, 40), (10, 40)])
app.m_roi_var.set("대상"); app.run_roi_comp(); app.add_maps_item()
# 탭4: ROI 비교
app.c_a_var.set("대상"); app.c_b_var.set("기준"); app.run_compare(); print(app.c_text.__class__.__name__); app.add_compare_item()
print("items:", [i["title"] for i in app.S.items])
from velox_post.report import pptx_report
pptx_report.build_from_items(app.out + "/semi.pptx", "ns0", app.S.items); print("pptx ok")
app.S.save_state(app.out + "/state.json"); app.S.load_state(app.out + "/state.json"); print("state ok", list(app.S.rois))
