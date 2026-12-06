"""Architecture diagrams for orchestrator/docs/inference-approaches.md.  uv run --with matplotlib python orchestrator/docs/make_diagrams.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
BLUE, RED, GREY, INK = "#0a5cff", "#e6261f", "#8a909c", "#1b1f27"

def box(ax, x, w, text, color, y=0.5, h=0.34):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                                fc="white", ec=color, lw=2.5))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=12, color=INK, linespacing=1.4)

def arrow(ax, x0, x1, label, color, y=0.5):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5))
    ax.text((x0 + x1) / 2, y + 0.26, label, ha="center", va="center", fontsize=10.5, color=GREY, linespacing=1.3)

def make(name, title, color, boxes, arrows, note):
    fig, ax = plt.subplots(figsize=(11, 3.2)); ax.set_xlim(-0.03, 1.03); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0, 0.95, title, fontsize=14, fontweight="bold", color=color, va="top")
    for b in boxes: box(ax, *b[:2], b[2], color)
    for a in arrows: arrow(ax, *a, color)
    ax.text(0.5, 0.06, note, ha="center", fontsize=11, color=GREY, style="italic")
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", dpi=150); plt.close(fig); print("wrote", name)

make("diagram-http.png", "HTTP server (push)", RED,
     [(0.00, 0.17, "Clients"), (0.43, 0.22, "vLLM waiting\nqueue"), (0.80, 0.20, "KV cache\n+ GPU")],
     [(0.17, 0.43, "10 requests\nper image"), (0.65, 0.80, "vLLM decides\nwhat runs")],
     "The queue is unbounded and lives inside vLLM: overload becomes evictions and timeouts")

make("diagram-orchestrator.png", "Orchestrator (pull)", BLUE,
     [(0.00, 0.14, "Clients"), (0.24, 0.15, "Job queue"), (0.49, 0.19, "Admission\ngate"), (0.82, 0.18, "KV cache\n+ GPU")],
     [(0.14, 0.24, "1 job\nper image"), (0.39, 0.49, "waiting\nis free"), (0.68, 0.82, "Q1 first,\nthen the rest")],
     "The queue lives outside the GPU; only what fits in the cache budget is admitted")
