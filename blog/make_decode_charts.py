"""Charts for blog/gpu-image-decoding.md. The numbers are the printed outputs of the scripts in
blog/decode/ on the test machine (RTX 6000 Ada, 128 CPU cores, 2,000 1280x720 JPEGs of ~140 KB);
rerun those scripts and update the lists below to chart another machine.
  .venv/bin/python blog/make_decode_charts.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
BLUE, RED, GREY, AMBER, GREEN = "#0a5cff", "#e6261f", "#8a909c", "#ffb400", "#00a05a"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e8ec", "axes.axisbelow": True, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig); print("wrote", name)


# 1. JPEG decode throughput by method (cpu_decode.py, dali_bench.py, tv_batch.py)
dec = [("PIL, 1 core", 176, GREY), ("PIL, 16 processes", 1146, GREY), ("DALI CPU, 16 threads", 2305, GREY),
       ("torchvision GPU, 1 at a time", 1498, AMBER), ("DALI GPU, CUDA cores", 3576, AMBER),
       ("torchvision GPU, batch 128", 7088, AMBER), ("DALI GPU, hardware JPEG engine", 6637, BLUE)]
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.barh([n for n, _, _ in dec][::-1], [v for _, v, _ in dec][::-1], color=[c for _, _, c in dec][::-1])
for i, (_, v, _) in enumerate(dec[::-1]):
    ax.text(v + 80, i, f"{v:,}", va="center", fontsize=11)
ax.set_xlim(0, 8200); ax.set_xlabel("JPEG decodes per second (1280×720, higher is better)")
ax.set_title("Decoding: the GPU is 6–40× faster than CPU paths", loc="left", fontweight="bold")
save(fig, "decode-throughput.png")

# 2. Full CPU preparation (decode + Qwen3-VL image processor), scaling with processes (cpu_prep_scaling.py)
procs = [1, 4, 16, 32]  # 64 processes left out: ~15 images each, so start-up overhead dominates
pil = [11, 35, 61, 116]
tv = [69, 201, 400, 382]
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(procs, tv, "-o", color=BLUE, lw=3, ms=8, label="torchvision backend")
ax.plot(procs, pil, "-o", color=RED, lw=3, ms=8, label="PIL backend (default)")
for x, y in zip(procs, tv): ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", color=BLUE)
for x, y in zip(procs, pil): ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", color=RED)
ax.set_xscale("log", base=2); ax.set_xticks(procs, [str(p) for p in procs])
ax.set_xlabel("CPU worker processes (1 thread each)"); ax.set_ylabel("images prepared / s")
ax.set_ylim(0, 460); ax.legend(frameon=False, loc="upper left")
ax.set_title("CPU preparation: the processor backend matters more than cores", loc="left", fontweight="bold")
save(fig, "cpu-prep-scaling.png")

# 3. DALI batch size: throughput and GPU memory (dali_sweep.py, decode + resize)
bs = [8, 32, 128, 256]
rate = [4938, 5768, 5176, 5875]
mem = [744, 1416, 2012, 4856]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
lab = [str(b) for b in bs]
a1.bar(lab, rate, color=BLUE, width=0.55)
for k, v in enumerate(rate): a1.text(k, v + 100, f"{v:,}", ha="center", fontsize=11)
a1.set_ylim(0, 7000); a1.set_xlabel("batch size"); a1.set_ylabel("images / s")
a1.set_title("Throughput (decode + resize)", loc="left", fontweight="bold")
a2.bar(lab, [m / 1024 for m in mem], color=RED, width=0.55)
for k, m in enumerate(mem): a2.text(k, m / 1024 + 0.1, f"{m / 1024:.1f} GB", ha="center", fontsize=11)
a2.set_ylim(0, 6); a2.set_xlabel("batch size"); a2.set_ylabel("extra GPU memory (GB)")
a2.set_title("GPU memory taken from vLLM", loc="left", fontweight="bold")
save(fig, "dali-batch.png")
