"""이미지 위 상호작용 캔버스: 사각형/선 그리기, Ctrl+드래그 직선(45° 스냅), 클릭 배치."""
from __future__ import annotations
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.patches import Rectangle
from ..modules.linescan import snap_point


class ImageCanvas:
    def __init__(self, master, size=(5.6, 5.0)):
        self.fig = Figure(figsize=size)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=master)
        self.widget = self.canvas.get_tk_widget()
        self.mode = None            # 'rect' | 'line' | 'click' | None
        self.cb = None              # 콜백: rect(x0,y0,x1,y1) / line(p0,p1) / click(x,y)
        self.rects = {}             # 이름 -> (x0,y0,x1,y1,color)
        self.overlay = None         # 라벨 오버레이(마스크드 배열)
        self.points = []            # [(x, y, color)] 표시용 점(예: 계면 위치)
        self.texts = []             # [(x, y, 문자열)]
        self.masks = {}             # 이름 -> (bool 배열, color)  (구조 분할로 지정한 ROI: 선택/삭제만 가능)
        self.lines = []             # [(p0,p1,color)]
        self.img = None
        self._start = None
        self._temp = None
        self.sel = None             # 선택된 ROI 이름 (edit 모드)
        self.on_edit = None         # (name, (x0,y0,x1,y1)) : 이동/크기조절 완료
        self.on_select = None       # (name|None)
        self.on_delete = None       # (name)
        self._edit = None           # 진행 중인 편집 상태
        for ev, fn in (("button_press_event", self._press), ("motion_notify_event", self._motion),
                       ("button_release_event", self._release), ("key_press_event", self._key)):
            self.canvas.mpl_connect(ev, fn)

    # ---- 표시 ----
    def show(self, img, title=""):
        self.img = img
        self.title = title
        self.redraw(title)

    def redraw(self, title=None):
        title = title if title is not None else getattr(self, "title", None)
        self.ax.clear()
        if self.img is not None:
            self.ax.imshow(self.img, cmap="gray")
        if self.overlay is not None:
            self.ax.imshow(self.overlay, cmap="tab20", alpha=0.35, interpolation="nearest")
            for (x, y, t) in self.texts:
                self.ax.text(x, y, t, color="white", fontsize=7, ha="center", va="center")
        if title is not None:
            self.ax.set_title(title, fontsize=9)
        for name, (x0, y0, x1, y1, col) in self.rects.items():
            on = (name == self.sel)
            self.ax.add_patch(Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fill=False, ec=col,
                                        lw=2.8 if on else 1.6, ls="-" if on else "-"))
            self.ax.text(min(x0, x1), min(y0, y1) - 1, name, color=col, fontsize=8, fontweight="bold" if on else "normal")
            if on:
                self.ax.plot([x0, x1, x1, x0], [y0, y0, y1, y1], "s", color="white", mec=col, ms=6)
        for name, (arr, col) in self.masks.items():
            on = (name == self.sel)
            self.ax.contour(arr.astype(float), levels=[0.5], colors=[col], linewidths=2.6 if on else 1.5)
            ys, xs = np.nonzero(arr)
            if len(xs):
                self.ax.text(xs.mean(), ys.min() - 1, name, color=col, fontsize=8, fontweight="bold" if on else "normal")
        for (px_, py_, col) in self.points:
            self.ax.plot([px_], [py_], "o", color=col, ms=6, mec="black")
        for (p0, p1, col) in self.lines:
            self.ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
        self.canvas.draw_idle()

    def set_mode(self, mode, cb=None):
        self.mode, self.cb = mode, cb

    def select(self, name):
        self.sel = name if (name in self.rects or name in self.masks) else None
        self.redraw()

    def _norm(self, name):
        x0, y0, x1, y1, c = self.rects[name]
        self.rects[name] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), c)
        return self.rects[name]

    def _hit(self, x, y):
        tol = 0.03 * (max(self.img.shape[:2]) if self.img is not None else 100)
        if self.sel in self.rects:                                   # 선택된 ROI의 모서리 핸들 우선
            x0, y0, x1, y1, _ = self._norm(self.sel)
            for k, (cx, cy) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
                if abs(x - cx) <= tol and abs(y - cy) <= tol:
                    return "resize", self.sel, k
        for name in reversed(list(self.rects)):                      # 위에 그려진 ROI 먼저
            x0, y0, x1, y1, _ = self._norm(name)
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "move", name, None
        for name, (arr, _) in reversed(list(self.masks.items())):    # 마스크 ROI는 선택만
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < arr.shape[0] and 0 <= xi < arr.shape[1] and arr[yi, xi]:
                return "select", name, None
        return None

    def _key(self, e):
        if self.mode == "edit" and e.key in ("delete", "backspace") and self.sel and self.on_delete:
            self.on_delete(self.sel)

    # ---- 이벤트 ----
    @staticmethod
    def ctrl_down(event):
        if event.key and "control" in str(event.key):
            return True
        ge = getattr(event, "guiEvent", None)
        return bool(ge is not None and getattr(ge, "state", 0) & 0x4)

    def _press(self, e):
        if e.inaxes is not self.ax or e.button != 1 or self.mode is None or e.xdata is None:
            return
        if self.mode == "click":
            if self.cb:
                self.cb(e.xdata, e.ydata)
            return
        if self.mode == "edit":
            hit = self._hit(e.xdata, e.ydata)
            if hit is None:
                self.sel = None; self.redraw()
                if self.on_select:
                    self.on_select(None)
                return
            kind, name, corner = hit
            self.sel = name
            if kind == "select":
                self.redraw()
                if self.on_select:
                    self.on_select(name)
                return
            x0, y0, x1, y1, _ = self.rects[name]
            self._edit = dict(kind=kind, name=name, corner=corner, press=(e.xdata, e.ydata), orig=(x0, y0, x1, y1))
            self.redraw()
            if self.on_select:
                self.on_select(name)
            return
        self._start = (e.xdata, e.ydata)

    def _end_point(self, e):
        x, y = (e.xdata, e.ydata) if e.xdata is not None else self._last
        self._last = (x, y)
        if self.mode == "line" and self.ctrl_down(e):
            return snap_point(self._start, (x, y))                         # Ctrl: 45° 배수 직선
        if self.mode == "rect" and self.ctrl_down(e):                      # Ctrl: 정사각형
            s = max(abs(x - self._start[0]), abs(y - self._start[1]))
            return (self._start[0] + np.sign(x - self._start[0] or 1) * s, self._start[1] + np.sign(y - self._start[1] or 1) * s)
        return (x, y)

    def _edit_motion(self, e):
        ed = self._edit
        if ed is None or e.xdata is None:
            return
        x0, y0, x1, y1 = ed["orig"]
        dx, dy = e.xdata - ed["press"][0], e.ydata - ed["press"][1]
        col = self.rects[ed["name"]][4]
        if ed["kind"] == "move":
            self.rects[ed["name"]] = (x0 + dx, y0 + dy, x1 + dx, y1 + dy, col)
        else:                                   # 반대쪽 모서리를 고정하고 크기 조절 (Ctrl: 정사각형)
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            fx, fy = corners[(ed["corner"] + 2) % 4]
            nx_, ny_ = e.xdata, e.ydata
            if self.ctrl_down(e):
                s_ = max(abs(nx_ - fx), abs(ny_ - fy))
                nx_ = fx + np.sign(nx_ - fx or 1) * s_; ny_ = fy + np.sign(ny_ - fy or 1) * s_
            self.rects[ed["name"]] = (fx, fy, nx_, ny_, col)
        self.redraw()

    def _motion(self, e):
        if self._edit is not None:
            return self._edit_motion(e)
        if self._start is None:
            return
        if not hasattr(self, "_last"):
            self._last = self._start
        x1, y1 = self._end_point(e)
        self._remove_temp()
        x0, y0 = self._start
        if self.mode == "rect":
            self._temp = Rectangle((min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0), fill=False, ec="yellow", ls="--")
            self.ax.add_patch(self._temp)
        else:
            self._temp = self.ax.plot([x0, x1], [y0, y1], color="yellow", ls="--", lw=1.4)[0]
        self.canvas.draw_idle()

    def _remove_temp(self):
        if self._temp is not None:
            try:
                self._temp.remove()
            except Exception:
                pass
            self._temp = None

    def _release(self, e):
        if self._edit is not None:
            ed, self._edit = self._edit, None
            x0, y0, x1, y1, _ = self._norm(ed["name"])
            if (x1 - x0) < 3 or (y1 - y0) < 3:                      # 너무 작아지면 원복
                o = ed["orig"]; self.rects[ed["name"]] = (*o, self.rects[ed["name"]][4])
            self.redraw()
            if self.on_edit:
                self.on_edit(ed["name"], tuple(self.rects[ed["name"]][:4]))
            return
        if self._start is None:
            return
        if not hasattr(self, "_last"):
            self._last = self._start
        end = self._end_point(e)
        start, self._start = self._start, None
        self._remove_temp()
        if np.hypot(end[0] - start[0], end[1] - start[1]) < 2 or self.cb is None:
            return
        if self.mode == "rect":
            self.cb(start[0], start[1], end[0], end[1])
        elif self.mode == "line":
            self.cb(start, end)
