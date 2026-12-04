"""Profile a short run and report where GPU time goes (MoE, attention, GEMM, ...).

  python profile_run.py                       # 16 frames x 5 prompts, fp8
  python profile_run.py --variant int8
  python profile_run.py --analyze-only        # re-summarize the latest trace

The raw trace is saved in profiles/ (open it in https://ui.perfetto.dev).
Kernel names don't say whether a GEMM belongs to the vision encoder or the language model;
compare runs with different frame counts or prompts to separate them.
"""
import argparse, glob, gzip, json, os, re, shutil, sys
from collections import defaultdict
import config as C

PROFILE_DIR = os.path.abspath("profiles")
CATEGORIES = [  # first match wins
    ("MoE (fused experts)", r"fused_moe|moe|expert|topk|align_block|grouped"),
    ("Attention", r"flash|attn|attention|paged|fmha|mha"),
    ("Dense GEMM (FP8/INT8/BF16)", r"gemm|cutlass|cublas|matmul|sm\d+_xmma|scaled_mm|wgmma|int8|igemm"),
    ("Quantize / dequantize", r"quant|fp8|scale"),
    ("Norm / activation / rope", r"norm|silu|gelu|act_and_mul|rotary|rope"),
    ("Sampling / logits", r"sampl|softmax|argmax|topp|logit"),
    ("Copy / memory", r"memcpy|memset|copy|cat|index|gather|scatter"),
]


def categorize(name):
    n = name.lower()
    return next((cat for cat, pat in CATEGORIES if re.search(pat, n)), "Other")


def analyze():
    traces = sorted(glob.glob(f"{PROFILE_DIR}/**/*.json*", recursive=True), key=os.path.getmtime)
    if not traces:
        sys.exit(f"no trace found in {PROFILE_DIR}")
    path = traces[-1]
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    by_cat, by_kernel = defaultdict(float), defaultdict(float)
    for e in events:
        if e.get("cat") == "kernel" and "dur" in e:
            by_cat[categorize(e["name"])] += e["dur"]
            by_kernel[e["name"]] += e["dur"]
    total = sum(by_cat.values()) or 1
    print(f"\ntrace: {path}\nGPU kernel time: {total / 1e6:.2f} s\n")
    print(f"{'category':30s} {'time (s)':>9s} {'share':>7s}")
    for cat, t in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"{cat:30s} {t / 1e6:9.2f} {100 * t / total:6.1f}%")
    print("\nTop 15 kernels:")
    for name, t in sorted(by_kernel.items(), key=lambda x: -x[1])[:15]:
        print(f"  {100 * t / total:5.1f}%  {name[:110]}")
    print("\nIf 'MoE' is large and vLLM logged 'Using default MoE config', run ./tune_moe.sh.")
    print("If 'Dense GEMM' is large and vLLM logged 'Using default W8A8 Block FP8 kernel config', run ./tune_gemm.sh.")


def run(a):
    shutil.rmtree(PROFILE_DIR, ignore_errors=True)
    os.environ["VLLM_TORCH_PROFILER_DIR"] = PROFILE_DIR  # must be set before vLLM starts
    from vllm import SamplingParams
    from engine import make_llm, templates, load_image, warmup_image
    from bench import read_manifest

    model = C.model_path(a.variant)
    llm = make_llm(model, C.parse_overrides(a.set))
    tmpl = templates(model, C.PROMPTS)
    sp = SamplingParams(temperature=0, max_tokens=C.MAX_TOKENS_SEPARATE)
    reqs = lambda paths: [{"prompt": tmpl[q], "multi_modal_data": {"image": load_image(p)}}
                          for p in paths for q in C.PROMPTS]
    frames = [r["path"] for r in read_manifest()[: a.frames]]
    llm.generate(reqs([warmup_image()] * 2), sp, use_tqdm=False)  # warm up outside the trace
    llm.start_profile()
    llm.generate(reqs(frames), sp, use_tqdm=False)
    llm.stop_profile()
    del llm  # flush trace files
    analyze()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.DEFAULT_VARIANT)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()
    analyze() if a.analyze_only else run(a)
