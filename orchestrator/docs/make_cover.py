"""Cover image for orchestrator/docs/inference-approaches.md (1200x630).  uv run --with matplotlib python orchestrator/docs/make_cover.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
BLUE, RED, INK, GREY = "#0a5cff", "#e6261f", "#14171c", "#8a909c"
fig = plt.figure(figsize=(12, 6.3), dpi=100); fig.patch.set_facecolor("#f6f7f9")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 6.3); ax.axis("off")
ax.text(0.6, 5.5, "HTTP server vs orchestrator", fontsize=40, fontweight="bold", color=INK, va="center")
ax.text(0.6, 4.75, "Serving a vision-language model when every image has ten questions", fontsize=19, color=GREY, va="center")
for x, c, big, label, sub in [(0.6, RED, "15", "answers / s", "HTTP server at 4× load\n81% of requests failed"),
                              (6.4, BLUE, "67", "answers / s", "Orchestrator at 4× load\nzero failures")]:
    ax.add_patch(plt.Rectangle((x, 1.0), 5.0, 3.0, fc="white", ec=c, lw=4))
    ax.text(x + 0.4, 2.95, big, fontsize=84, fontweight="bold", color=c, va="center")
    ax.text(x + 2.1, 2.7, label, fontsize=22, color=INK, va="center")
    ax.text(x + 0.4, 1.7, sub, fontsize=17, color=INK, va="center", linespacing=1.5)
ax.text(0.6, 0.45, "Qwen3-VL-4B · one RTX 6000 Ada · vLLM 0.34 · KV prefix-cache hit rate 51% vs 84%", fontsize=14, color=GREY, va="center")
fig.savefig(os.path.join(OUT, "cover.png")); print("ok")
