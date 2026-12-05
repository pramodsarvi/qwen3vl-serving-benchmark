"""Answer-quality checks (offline engine, no server needed).

  python eval_quality.py fire                  # fire/smoke prompt on data/quality (fire, smoke, none)
  python eval_quality.py fire --combined       # same, but read q3 from the combined JSON answer (M3)
  python eval_quality.py combined --frames 200 # combined JSON (M3) vs 10 separate answers
  add --variant int8 / --set max_pixels-style overrides to check a tuning step
Reports go to results/quality-*.md.
"""
import argparse, csv, json, os, random, re
import config as C
from engine import make_llm, templates, load_image
from bench import parse_json, read_manifest

YES = re.compile(r"^\W*(yes|no)\b", re.I)


def yes_no(text):
    m = YES.match(text or "")
    return m.group(1).lower() if m else None


def as_text(v):
    """JSON answer value -> text; true/false count as yes/no."""
    return ("yes" if v else "no") if isinstance(v, bool) else str(v)


def generate(llm, tmpl, items, max_tokens):
    """items: [(path, question)] -> list of answer texts, in order."""
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0, max_tokens=max_tokens)
    outs = llm.generate([{"prompt": tmpl[q], "multi_modal_data": {"image": load_image(p)}} for p, q in items], sp)
    return [o.outputs[0].text for o in outs]


def fire(a, llm, model):
    with open("data/quality.csv") as f:
        rows = list(csv.DictReader(f))
    key = f"q{C.FIRE_PROMPT + 1}"
    q = C.COMBINED_PROMPT if a.combined else C.PROMPTS[C.FIRE_PROMPT]
    tmpl = templates(model, [q])
    texts = generate(llm, tmpl, [(r["path"], q) for r in rows],
                     C.MAX_TOKENS_COMBINED if a.combined else C.MAX_TOKENS_SEPARATE)
    stats = {}
    for r, t in zip(rows, texts):
        ans = yes_no(as_text((parse_json(t) or {}).get(key, "")) if a.combined else t)
        s = stats.setdefault(r["label"], {"n": 0, "yes": 0, "unparsed": 0})
        s["n"] += 1; s["yes"] += ans == "yes"; s["unparsed"] += ans is None
    lines = [f"# Fire / smoke check ({'combined JSON' if a.combined else 'separate prompt'}, {a.variant})", "",
             f"Prompt: {C.PROMPTS[C.FIRE_PROMPT]}", "",
             "| Label | Images | Answered yes | Rate | Unparsed |", "|---|---:|---:|---:|---:|"]
    for label in ["fire", "smoke", "none"]:
        s = stats.get(label)
        if s:
            lines.append(f"| {label} | {s['n']} | {s['yes']} | {s['yes'] / s['n']:.0%} | {s['unparsed']} |")
    pos = [stats[l] for l in ("fire", "smoke") if l in stats]
    if pos and "none" in stats:
        rec = sum(s["yes"] for s in pos) / sum(s["n"] for s in pos)
        fa = stats["none"]["yes"] / stats["none"]["n"]
        lines += ["", f"Detection rate (fire + smoke): **{rec:.0%}**. False alarms on look-alikes: **{fa:.0%}**."]
    return lines, f"quality-fire-{'combined' if a.combined else 'separate'}-{a.variant}"


def combined(a, llm, model):
    manifest = read_manifest()
    rows = random.Random(0).sample(manifest, min(a.frames, len(manifest)))
    tmpl = templates(model, C.PROMPTS + [C.COMBINED_PROMPT])
    sep = generate(llm, tmpl, [(r["path"], q) for r in rows for q in C.PROMPTS], C.MAX_TOKENS_SEPARATE)
    com = generate(llm, tmpl, [(r["path"], C.COMBINED_PROMPT) for r in rows], C.MAX_TOKENS_COMBINED)
    n = len(C.PROMPTS)
    bad, agree, total, examples = 0, [0] * n, [0] * n, []
    for k, r in enumerate(rows):
        j = parse_json(com[k])
        if j is None:
            bad += 1
            continue
        for i in range(n):
            s, c = sep[k * n + i], as_text(j.get(f"q{i + 1}", ""))
            a1, a2 = yes_no(s), yes_no(c)
            if a1 is None:  # not a yes/no question: compare the numbers in the answers
                a1, a2 = re.findall(r"\d+", s), re.findall(r"\d+", c)
                if not a1 and not a2:
                    continue
            total[i] += 1; agree[i] += a1 == a2
        if len(examples) < 3:
            examples.append({"path": r["path"], "separate": sep[k * n:(k + 1) * n], "combined": j})
    lines = [f"# Combined JSON (M3) vs separate answers ({a.variant}, {len(rows)} frames)", "",
             f"JSON parse failures: **{bad} / {len(rows)}**", "",
             "| Question | Comparable answers | Agreement |", "|---|---:|---:|"]
    for i, p in enumerate(C.PROMPTS):
        lines.append(f"| {p[:60]} | {total[i]} | {agree[i] / total[i]:.0%} |" if total[i] else f"| {p[:60]} | 0 | - (free text) |")
    lines += ["", "Yes/no and numeric answers are compared; free-text answers are listed below for reading.", "",
              "```json", json.dumps(examples, indent=1)[:6000], "```"]
    return lines, f"quality-combined-{a.variant}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["fire", "combined"])
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.DEFAULT_VARIANT)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--combined", action="store_true")
    ap.add_argument("--frames", type=int, default=200)
    a = ap.parse_args()
    model = C.model_path(a.variant)
    llm = make_llm(model, C.parse_overrides(a.set))
    lines, name = (fire if a.check == "fire" else combined)(a, llm, model)
    os.makedirs("results", exist_ok=True)
    with open(f"results/{name}.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]), f"\n\nreport: results/{name}.md")
