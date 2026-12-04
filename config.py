"""Shared settings: every method, the server and the offline engine use these, so runs are comparable.

Override engine settings without editing this file:  --set max_num_batched_tokens=8192
Pick a weight format:                                 --variant fp8 | int8 | bf16
"""
import json, os

# ---------------- model variants ----------------
VARIANTS = {
    "fp8": "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8",               # official FP8 (default)
    "bf16": "Qwen/Qwen3-VL-30B-A3B-Instruct",                   # reference quality, ~61 GB
    "int8": "models/Qwen3-VL-30B-A3B-Instruct-W8A8-INT8",       # made by quantize_int8.py
}
DEFAULT_VARIANT = "fp8"


def model_path(variant=None):
    return VARIANTS[variant or os.environ.get("VARIANT", DEFAULT_VARIANT)]


# ---------------- engine settings (same for server and offline) ----------------
MAX_PIXELS = 1280 * 720  # image size cap -> ~900 image tokens per frame
ENGINE_ARGS = {
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.92,
    "kv_cache_dtype": "fp8",
    "enable_prefix_caching": True,
    "max_num_seqs": 256,
    "max_num_batched_tokens": 16384,          # prefill chunk size per step (tuned in Phase 6)
    "limit_mm_per_prompt": {"image": 1, "video": 0},
    "mm_processor_kwargs": {"max_pixels": MAX_PIXELS},
    "mm_processor_cache_gb": 8,
    "async_scheduling": False,                 # tested in Phase 6
}


def parse_overrides(items):
    """['k=v', ...] -> dict; values parsed as JSON when possible (numbers, true/false, objects)."""
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def engine_args(overrides=None):
    args = dict(ENGINE_ARGS)
    args.update(overrides or {})
    return {k: v for k, v in args.items() if v is not None}


def serve_cmd(model, overrides=None, port=8000, local_media="data"):
    """`vllm serve` command line built from the same ENGINE_ARGS as the offline engine."""
    cmd = ["vllm", "serve", model, "--port", str(port),
           "--allowed-local-media-path", os.path.abspath(local_media)]
    for k, v in engine_args(overrides).items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            cmd.append(flag)
        elif v is False:
            if k == "enable_prefix_caching":
                cmd.append("--no-enable-prefix-caching")
        else:
            cmd += [flag, json.dumps(v) if isinstance(v, (dict, list)) else str(v)]
    return cmd


def tuned_moe_env():
    """Point vLLM at tuned fused-MoE configs from tune_moe.sh, if they exist."""
    if os.path.isdir("moe_configs"):
        os.environ["VLLM_TUNED_CONFIG_FOLDER"] = os.path.abspath("moe_configs")


# ---------------- prompts ----------------
# Layout of every call: [SYSTEM_PROMPT] [image] [question]. The system prompt and the image are
# the shared prefix that the cache reuses. Anything that varies per camera goes AFTER the image.
SYSTEM_PROMPT = "You analyse frames from security cameras. Answer briefly and factually."

PROMPTS = [  # placeholders until the real 5 prompts are known
    "Describe the scene in one or two sentences.",
    "How many people and how many vehicles are visible? Answer as: people=N, vehicles=N.",
    "Is there visible fire or smoke? Answer yes or no, then where.",
    "Is anyone doing something unusual or suspicious? Answer yes or no, then why.",
    "Is any text, sign or license plate readable? If so, transcribe it; otherwise answer none.",
]
FIRE_PROMPT = 2  # index of the fire/smoke question, used by eval_quality.py

MAX_TOKENS_SEPARATE = 64    # per question (M1, M2, M2b, M4)
MAX_TOKENS_COMBINED = 320   # all 5 answers in one JSON (M3)

COMBINED_PROMPT = (
    "Answer each question about the image briefly. Respond with only a JSON object with keys "
    + ", ".join(f'"q{i + 1}"' for i in range(len(PROMPTS))) + ".\n"
    + "\n".join(f"q{i + 1}: {p}" for i, p in enumerate(PROMPTS))
)

# ---------------- workload defaults ----------------
CAMERA_PERIOD_S = 10.0   # seconds between frames from one camera (placeholder)
SLO_P95_S = 5.0          # latency budget: all answers for a frame within this time (placeholder)
