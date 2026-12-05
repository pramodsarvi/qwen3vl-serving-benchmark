"""Comparison table for one sweep: saturation throughput and cache reuse per method and pair order.

  python summarize.py                    # latest sweep
  python summarize.py sweep-20261205-2100
  python summarize.py bf16-vs-int8       # two sweeps run with the same --tag, one per --variant
Writes results/compare-<tag>.md (and a .png chart if matplotlib is installed).
"""
import json, sys

rows = [json.loads(l) for l in open("results/results.jsonl") if l.strip()]
tags = [r["tag"] for r in rows if r.get("kind") == "run" and r.get("tag")]
if not tags:
    sys.exit("no sweep results in results/results.jsonl")
tag = sys.argv[1] if len(sys.argv) > 1 else tags[-1]
runs = [r for r in rows if r.get("kind") == "run" and r["tag"] == tag]
if not runs:
    sys.exit(f"no sweep results for tag {tag}")

NAMES = {"M1": "independent pairs", "M2": "all calls at once", "M2b": "prime then fan out",
         "M3": "one combined call", "M4": "in-process, grouped", "SVC": "job service worker"}
METHOD_ORDER = ["M1", "M2", "M2b", "M3", "M4", "SVC"]
fmt = lambda v, f="{}": "-" if v is None else f.format(v)
pct = lambda v: "-" if v is None else f"{round(v * 100)}%"


def order_key(o):  # grouped, interleave:64, ..., shuffled
    if o.startswith("interleave:"):
        return (1, int(o.split(":")[1]))
    return {"grouped": (0, 0), "shuffled": (2, 0)}.get(o, (3, 0))  # "api": the job service


runs.sort(key=lambda r: (METHOD_ORDER.index(r["method"]), order_key(r["order"]), r["concurrency"], r["variant"]))
best = max(runs, key=lambda r: r["pairs_per_s"])
r0 = runs[0]
variants = sorted({r["variant"] for r in runs})
vtag = (lambda r: f" [{r['variant']}]") if len(variants) > 1 else (lambda r: "")
lines = [f"# Cache throughput comparison: {tag}", "",
         f"Variant `{'`, `'.join(variants)}`, overrides `{r0['overrides'] or 'none'}`, {r0['images']:,} images "
         f"({r0['images'] * r0.get('questions', 5):,} pairs) per run, saturated (no latency budget).", "",
         "| Method | Pair order | In flight | Pairs/s | Images/s | Cache hit rate | Prefill tokens / image | "
         "Output tokens / image | Job p95 (s) | Errors | Late prepared |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in runs:
    lines.append(f"| {r['method']} {NAMES[r['method']]}{vtag(r)}{' ⭐' if r is best else ''} | {r['order']} | {r['concurrency']} | "
                 f"{r['pairs_per_s']:.1f} | {r['images_per_s']:.2f} | {pct(r.get('prefix_cache_hit_rate'))} | "
                 f"{fmt(r.get('prefill_tokens_per_image'), '{:,}')} | {fmt(r.get('out_tokens_per_image'))} | "
                 f"{fmt(r.get('job_latency_p95_s'))} | {r['errors']} | {fmt(r.get('late_prepared'))} |")
lines += ["", f"Best: **{best['method']}**{vtag(best)} ({best['order']}, {best['concurrency']} in flight) at "
          f"{best['pairs_per_s']:.1f} pairs/s = {best['images_per_s']:.2f} images/s.", "",
          "Prefill tokens per image: about one image + its questions means the image was computed once; "
          "higher means it was evicted and computed again. Compare output tokens per image before comparing "
          "speed (M3 answers all questions in one JSON). Late prepared > 0: image preparation happened "
          "inside the timed run (raise --decode-gb)."]

text = "\n".join(lines)
print(text)
with open(f"results/compare-{tag}.md", "w") as f:
    f.write(text + "\n")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{r['method']} {r['order']}{vtag(r)}" + (f" c{r['concurrency']}" if len({x['concurrency'] for x in runs}) > 1 else "")
              for r in runs]
    vals = [r["pairs_per_s"] for r in runs]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(runs) + 1.2))
    ax.barh(labels, vals, color=["#ff2e7e" if r is best else "#7a8b93" for r in runs])
    for y, (v, r) in enumerate(zip(vals, runs)):
        ax.text(v, y, f" {v:.0f}  (hit {pct(r.get('prefix_cache_hit_rate'))})", va="center", fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("pairs/s at saturation")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"results/compare-{tag}.png", dpi=150)
    print(f"\nchart: results/compare-{tag}.png")
except ImportError:
    pass
print(f"table: results/compare-{tag}.md")
