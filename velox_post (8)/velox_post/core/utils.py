from __future__ import annotations
import logging, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 한글 폰트 (Windows: Malgun Gothic / macOS: AppleGothic / Linux: Nanum). 없으면 기본 폰트로 대체
plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

log = logging.getLogger("velox_post")


def setup_logging(level=logging.INFO, handler=None):
    if not log.handlers:
        h = handler or logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    log.setLevel(level)
    return log


def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def save_fig(fig, path: str, dpi: int = 160) -> str:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
