"""Chart for orchestrator/docs/inference-approaches.md: prompt tokens computed per image, 10 questions each.
No-reuse and perfect-reuse come from the token arithmetic in the post (~690 tokens per prompt,
~1,050-1,100 with perfect reuse); push/pull at 500 images in flight are measured (push-vs-pull-serving.md).
  uv run --with matplotlib python orchestrator/docs/make_approach_chart.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
BLUE, RED, GREY = "#0a5cff", "#e6261f", "#8a909c"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e8ec", "axes.axisbelow": True, "figure.dpi": 150})
rows = [("No reuse (arithmetic)", 6900, GREY), ("HTTP push at 500 images (measured)", 1768, RED),
        ("Orchestrated pull at 500 images (measured)", 1043, BLUE), ("Perfect reuse (ceiling)", 1075, GREY)]
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh([n for n, _, _ in rows][::-1], [v for _, v, _ in rows][::-1], color=[c for _, _, c in rows][::-1])
for i, (_, v, _) in enumerate(rows[::-1]): ax.text(v + 80, i, f"{v:,}", va="center", fontsize=11)
ax.set_xlim(0, 8000); ax.set_xlabel("prompt tokens computed per image (lower is better)")
ax.set_title("Same ten questions, 6× difference in work", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "tokens-per-image.png"), bbox_inches="tight"); print("ok")

# Measured values from push-vs-pull-serving.md section 5 (125 / 500 / 2,000 images in flight)
load = ["125", "500", "2,000"]
pull_t, push_t = [17, 72, 196], [50, 61, 98]
pull_h, push_h = [84.3, 83.9, 85.0], [82.5, 51.2, 54.4]
push_err = ["2%", "81%", "90%"]

def lines(ax, pull, push, fmt):
    ax.plot(load, pull, "-o", color=BLUE, lw=3, ms=8, label="Orchestrated pull")
    ax.plot(load, push, "-o", color=RED, lw=3, ms=8, label="HTTP push")
    for x, y in zip(load, pull): ax.annotate(fmt(y), (x, y), textcoords="offset points", xytext=(0, 10), ha="center", color=BLUE)
    for i, (x, y) in enumerate(zip(load, push)):
        if not (fmt(y) == "50 s"): ax.annotate(fmt(y), (x, y), textcoords="offset points", xytext=(0, -20), ha="center", color=RED)
    ax.set_xlabel("images in flight"); ax.legend(frameon=False)

fig, ax = plt.subplots(figsize=(9, 4.6))
lines(ax, pull_t, push_t, lambda v: f"{v} s")
ax.set_ylabel("median job time, s"); ax.set_ylim(0, 230)
ax.set_xticks(range(3), [f"{l}\npush: {e} timed out" for l, e in zip(load, push_err)])
ax.annotate("50 s", (0, 50), textcoords="offset points", xytext=(0, 10), ha="center", color=RED)
ax.set_title("Response time per image (ten questions)", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "response-time.png"), bbox_inches="tight")

fig, ax = plt.subplots(figsize=(9, 4.6))
lines(ax, pull_h, push_h, lambda v: f"{v:g}%")
ax.axhline(85, color=GREY, ls="--", lw=1); ax.text(2.45, 86.5, "ceiling ~85%", color=GREY, ha="right", fontsize=11)
ax.set_ylabel("prefix-cache hit rate, %"); ax.set_ylim(0, 100)
ax.set_title("KV prefix-cache hit rate", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "hit-rate.png"), bbox_inches="tight"); print("ok2")

# Failure rate (push-vs-pull-serving.md section 5): requests that got no answer within 60 s
push_fail, push_n = [1.8, 81, 90], [367, 16292, 18066]
fig, ax = plt.subplots(figsize=(9, 4.6))
w = 0.36; xs = range(3)
ax.bar([x - w / 2 for x in xs], [0, 0, 0], w, color=BLUE, label="Orchestrator")
ax.bar([x + w / 2 for x in xs], push_fail, w, color=RED, label="HTTP server")
for x in xs:
    ax.text(x - w / 2, 2, "0", ha="center", color=BLUE, fontweight="bold")
    ax.text(x + w / 2, push_fail[x] + 2, f"{push_fail[x]:g}%\n({push_n[x]:,})", ha="center", color=RED, fontsize=11)
ax.set_xticks(list(xs), load); ax.set_xlabel("images in flight"); ax.set_ylabel("failed requests, %")
ax.set_ylim(0, 110); ax.legend(frameon=False, loc="upper left")
ax.set_title("Failure rate: requests with no answer after 60 s", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "failure-rate.png"), bbox_inches="tight"); print("ok3")
