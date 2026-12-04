"""Comparison table for one sweep: max frames/s per method within the latency budget.

  python summarize.py                    # latest sweep
  python summarize.py sweep-20261205-2100
Writes results/compare-<tag>.md (and a .png chart if matplotlib is installed).
"""
import json, sys

rows = [json.loads(l) for l in open("results/results.jsonl") if l.strip()]
tags = [r["tag"] for r in rows if r.get("kind") == "max"]
if not tags:
    sys.exit("no sweep results in results/results.jsonl")
tag = sys.argv[1] if len(sys.argv) > 1 else tags[-1]
maxes = {r["method"]: r for r in rows if r.get("kind") == "max" and r["tag"] == tag}
moe = {r["method"]: r["moe_tuned"] for r in rows if r.get("kind") == "moe_check" and r["tag"] == tag}
if not maxes:
    sys.exit(f"no sweep results for tag {tag}")
steps = [r for r in rows if r.get("kind") == "step" and r["tag"] == tag]

NAMES = {"M1": "independent calls", "M2": "5 calls at once", "M2b": "prime then fan out",
         "M3": "one combined call", "M4": "in-process micro-batch"}
fmt = lambda v, f="{}": "-" if v is None else f.format(v)

any_r = next(iter(maxes.values()))
lines = [f"# Method comparison: {tag}", "",
         f"Variant `{any_r['variant']}`, overrides `{any_r['overrides'] or 'none'}`, "
         f"latency budget p95 ≤ {any_r['slo_s']} s, one frame per camera every {any_r['period_s']} s.", "",
         "| Method | Max frames/s | Cameras per GPU | p95 at max (s) | Cache hit rate | Prefill tokens / frame | Output tokens / frame | MoE tuned |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
best = max(maxes.values(), key=lambda r: r["max_frames_per_s"])
for m in ["M1", "M2", "M2b", "M3", "M4"]:
    r = maxes.get(m)
    if not r:
        continue
    s = r.get("at_max") or {}
    hit = s.get("prefix_cache_hit_rate")
    lines.append(f"| {m} {NAMES[m]}{' ⭐' if r is best else ''} | {r['max_frames_per_s']:.2f} | {r['cameras_per_gpu']} | "
                 f"{fmt(s.get('p95_s'))} | {fmt(None if hit is None else round(hit * 100), '{}%')} | "
                 f"{fmt(s.get('prefill_tokens_per_frame'), '{:,}')} | {fmt(s.get('out_tokens_per_frame'))} | "
                 f"{ {True: 'yes', False: 'NO', None: '?'}[moe.get(m)] } |")
lines += ["", f"Best: **{best['method']}** at {best['max_frames_per_s']:.2f} frames/s "
          f"≈ {best['cameras_per_gpu']} cameras per GPU at this camera rate.",
          "", "Prefill tokens per frame: lower = image computed fewer times. "
          "Compare output tokens per frame before comparing speed (M3 answers in one JSON).", "",
          "## All steps", "", "| Method | Rate | Frames/s done | p95 (s) | Hit rate | Meets budget |", "|---|---:|---:|---:|---:|---|"]
for s in steps:
    hit = s.get("prefix_cache_hit_rate")
    lines.append(f"| {s['method']} | {s['rate']} | {s['frames_per_s']} | {fmt(s['p95_s'])} | "
                 f"{fmt(None if hit is None else round(hit * 100), '{}%')} | {'yes' if s['meets_slo'] else 'no'} |")

text = "\n".join(lines)
print(text)
with open(f"results/compare-{tag}.md", "w") as f:
    f.write(text + "\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in ["M1", "M2", "M2b", "M3", "M4"] if m in maxes]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    vals = [maxes[m]["max_frames_per_s"] for m in ms]
    ax.barh([f"{m} {NAMES[m]}" for m in ms], vals, color=["#ff2e7e" if maxes[m] is best else "#7a8b93" for m in ms])
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v:.1f}", va="center")
    ax.invert_yaxis(); ax.set_xlabel(f"max frames/s with p95 ≤ {any_r['slo_s']} s")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"results/compare-{tag}.png", dpi=150)
    print(f"\nchart: results/compare-{tag}.png")
except ImportError:
    pass
print(f"table: results/compare-{tag}.md")
