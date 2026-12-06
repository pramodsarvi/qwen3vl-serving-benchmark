"""Charts for orchestrator/docs/push-vs-pull-serving.md, from the run records (results/results.jsonl and the
5-second vLLM samples in results/ramp/ and results/limits/). Decode numbers are the outputs of the
scripts in blog/decode/ (see the post's "Reproduce" section).
  .venv/bin/python orchestrator/docs/make_charts.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "orchestrator", "docs", "img")
BLUE, RED, GREY, AMBER = "#0a5cff", "#e6261f", "#8a909c", "#ffb400"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e8ec", "axes.axisbelow": True, "figure.dpi": 150})

recs = {}
for line in open(os.path.join(ROOT, "results", "results.jsonl")):
    r = json.loads(line)
    recs[r.get("tag", "")] = r  # last record per tag wins
LEVELS = [125, 500, 2000]
orch = [recs[f"ramp-orch-{l}"] for l in LEVELS]
http = [recs[f"ramp-http-{l}"] for l in LEVELS]


def series(path):
    S = []
    for line in open(path):
        f = line.split()
        if len(f) > 1:
            S.append((int(f[0]), dict(kv.split("=") for kv in f[1:])))
    t0, out = S[0][0], []
    for (a, x), (b, y) in zip(S, S[1:]):
        out.append((a - t0, (float(y["done"]) - float(x["done"])) / (b - a)))
    return out


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# 1. throughput vs load
fig, ax = plt.subplots(figsize=(9, 5))
x = range(len(LEVELS))
for data, col, name in [(orch, BLUE, "Orchestrator (pull)"), (http, RED, "HTTP clients (push)")]:
    y = [r["pairs_per_s"] for r in data]
    ax.plot(x, y, "-o", color=col, lw=4, ms=10, label=name)
    for i, v in enumerate(y):
        ax.annotate(f"{v:.0f}", (i, v), textcoords="offset points", xytext=(0, 12 if col == BLUE else -22),
                    ha="center", color=col, fontweight="bold")
for i, r in enumerate(http):
    n = r["images"] * r["questions"]
    ax.annotate(f"{r['errors'] / n:.0%} timed out", (i, r["pairs_per_s"]), textcoords="offset points",
                xytext=(0, -40), ha="center", color=GREY, fontsize=11)
ax.set_xticks(list(x), [f"{l:,} images\n({l * 10:,} requests)" for l in LEVELS])
ax.set_ylim(0, 80); ax.set_ylabel("answered pairs / s")
ax.set_title("Throughput as offered load multiplies by 4", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper right")
save(fig, "throughput-vs-load.png")

# 2. cache hit rate and tokens computed per image
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
for data, col, name in [(orch, BLUE, "Orchestrator"), (http, RED, "HTTP clients")]:
    a1.plot(x, [r["prefix_cache_hit_rate"] * 100 for r in data], "-o", color=col, lw=3, ms=8, label=name)
    a2.plot(x, [r["prefill_tokens_per_image"] for r in data], "-o", color=col, lw=3, ms=8, label=name)
a1.axhline(85, color=GREY, ls="--", lw=1); a1.text(2, 87, "ceiling ≈ 85%", ha="right", color=GREY, fontsize=11)
a1.set_ylim(0, 100); a1.set_ylabel("prefix-cache hit rate (%)"); a1.set_title("Cache hit rate", loc="left", fontweight="bold")
a2.set_ylim(0, 2000); a2.set_ylabel("prompt tokens computed / image")
a2.set_title("Prompt work per image (ideal ≈ 1,100)", loc="left", fontweight="bold")
a2.annotate("90% of requests aborted\nbefore full prefill", (2, http[2]["prefill_tokens_per_image"]),
            textcoords="offset points", xytext=(-10, -45), ha="right", color=GREY, fontsize=10)
for a in (a1, a2):
    a.set_xticks(list(x), [f"{l:,}" for l in LEVELS]); a.set_xlabel("images in flight")
a1.legend(frameon=False, loc="lower left")
save(fig, "cache-vs-load.png")

# 3. steadiness at the same load (500 images in flight)
fig, ax = plt.subplots(figsize=(10, 4.5))
for path, col, name in [("results/ramp/vllm-orch-500.txt", BLUE, "Orchestrator"),
                        ("results/ramp/vllm-http-500.txt", RED, "HTTP clients")]:
    s = series(os.path.join(ROOT, path))
    ax.plot([t for t, _ in s], [min(v, 120) for _, v in s], color=col, lw=2.5, label=name)
ax.set_ylim(0, 125); ax.set_xlim(0, 300)
ax.set_xlabel("seconds into the run"); ax.set_ylabel("answered pairs / s (5 s windows)")
ax.set_title("Same load (5,000 requests in flight): steady vs stalling", loc="left", fontweight="bold")
ax.legend(frameon=False, loc="upper right")
save(fig, "steadiness-500.png")

# 4. capacity search
fr = [0.2, 0.3, 0.4, 0.6, 0.8]
L = [recs[f"limits-b32768-f{f}"] for f in fr]
fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar([f"{int(f * 100)}%" for f in fr], [r["pairs_per_s"] for r in L],
              color=[BLUE if f < 0.8 else "#7fa6ff" for f in fr], width=0.55)
for b, r in zip(bars, L):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{r['pairs_per_s']:.1f}", ha="center", fontweight="bold")
    ax.text(b.get_x() + b.get_width() / 2, 4, f"{r['peak_images_in_flight']} img", ha="center", color="white", fontsize=11)
ax.set_ylim(0, 75); ax.set_xlabel("KV cache budget for images in flight"); ax.set_ylabel("answered pairs / s")
ax.set_title("Orchestrator capacity search: flat at 50–59 pairs/s", loc="left", fontweight="bold")
ax.text(4, 66, "142 preemptions", ha="center", color=RED, fontsize=11)
save(fig, "capacity-search.png")

# 5. decode and preprocessing cost per image (from blog/decode/*.py on this machine)
items = [("PIL decode (1 core)", 5.7, GREY), ("PIL decode + resize (1 core)", 12.1, GREY),
         ("HF processor, PIL backend (CPU)", 70.5, RED), ("HF processor, torchvision (CPU, 64 threads)", 53.0, RED),
         ("decode + HF processor, torchvision (CPU, 1 thread)", 14.5, GREY),
         ("torchvision nvJPEG decode (GPU, 1 at a time)", 0.67, AMBER),
         ("DALI decode, CUDA cores (batch 128)", 1000 / 3576, AMBER),
         ("DALI decode, hardware JPEG engine (batch 128)", 1000 / 6637, AMBER),
         ("HF processor, torchvision (GPU)", 0.3, BLUE)]
fig, ax = plt.subplots(figsize=(10, 5))
ax.barh([n for n, _, _ in items][::-1], [v for _, v, _ in items][::-1], color=[c for _, _, c in items][::-1])
ax.set_xscale("log"); ax.set_xlabel("milliseconds per image (log scale, lower is better)")
for i, (n, v, c) in enumerate(items[::-1]):
    ax.text(v * 1.15, i, f"{v:.2f} ms" if v < 1 else f"{v:.1f} ms", va="center", fontsize=11)
ax.axvline(1000 / 6, color=GREY, ls="--", lw=1)
ax.text(1000 / 6 * 1.08, 4, "GPU time\nper image\nat 6 img/s\n≈ 167 ms", ha="left", va="center", color=GREY, fontsize=10)
ax.set_xlim(0.1, 900)
ax.set_title("Getting a 1280×720 JPEG ready for Qwen3-VL", loc="left", fontweight="bold")
save(fig, "decode-cost.png")
