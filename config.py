"""Shared settings: every method, the server and the offline engine use these, so runs are comparable.

Override engine settings without editing this file:  --set max_num_batched_tokens=8192
Pick a weight format:                                 --variant bf16 | int8 | fp8
"""
import json, os

# ---------------- model variants ----------------
# Target GPU: RTX A6000 (Ampere, 48 GB). Ampere has INT8 tensor cores but no FP8 ones, so BF16 is
# the default, INT8 W8A8 is the format that may be faster, and FP8 runs weight-only (Marlin kernels,
# compute in BF16): it saves memory, not compute.
VARIANTS = {
    "bf16": "Qwen/Qwen3-VL-4B-Instruct",                        # official, ~9 GB (default)
    "int8": "models/Qwen3-VL-4B-Instruct-W8A8-INT8",            # made by quantize_int8.py, ~5 GB
    "fp8": "Qwen/Qwen3-VL-4B-Instruct-FP8",                     # official FP8; weight-only on Ampere
}
DEFAULT_VARIANT = "bf16"


def model_path(variant=None):
    return VARIANTS[variant or os.environ.get("VARIANT", DEFAULT_VARIANT)]


# ---------------- engine settings (same for server and offline) ----------------
MAX_PIXELS = 1280 * 720  # image size cap -> ~900 image tokens per frame
ENGINE_ARGS = {
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.92,
    "kv_cache_dtype": "auto",                  # BF16 KV, ~144 KB/token; fp8 KV is tried in tune_grid.sh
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


def serve_cmd(model, overrides=None, port=8000):
    """`vllm serve` command line built from the same ENGINE_ARGS as the offline engine.
    No --allowed-local-media-path: requests carry images as base64, never as file paths."""
    cmd = ["vllm", "serve", model, "--port", str(port)]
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


# ---------------- prompts ----------------
# Layout of every call: [SYSTEM_PROMPT] [image] [question]. The system prompt and the image are
# the shared prefix that the cache reuses. Anything that varies per camera goes AFTER the image.
SYSTEM_PROMPT = "You analyse frames from security cameras. Answer briefly and factually."

PROMPTS = [  # 10 questions per image (more image-question pairs per image computed)
    "Describe the scene in one or two sentences.",
    "How many people and how many vehicles are visible? Answer as: people=N, vehicles=N.",
    "Is there visible fire or smoke? Answer yes or no, then where.",
    "Is every visible person wearing a safety helmet (hard hat)? Answer yes, no, or no people; "
    "if no, say how many are not.",
    "Is every visible person wearing a high-visibility safety vest? Answer yes, no, or no people; "
    "if no, say how many are not.",
    "Is anyone missing other protective equipment such as gloves, safety glasses or a mask? "
    "Answer yes, no, or no people, then what.",
    "Is anyone doing something unusual or suspicious? Answer yes or no, then why.",
    "Is any person lying on the ground or appearing fallen or injured? Answer yes or no, then where.",
    "Is any text, sign or license plate readable? If so, transcribe it; otherwise answer none.",
    "Is it day or night, and what are the weather and lighting conditions? Answer in one short sentence.",
]
FIRE_PROMPT = 2  # index of the fire/smoke question, used by eval_quality.py

MAX_TOKENS_SEPARATE = 512   # per question (M1, M2, M2b, M4)
MAX_TOKENS_COMBINED = MAX_TOKENS_SEPARATE * len(PROMPTS)  # all answers in one JSON (M3); 5120 for 10

COMBINED_PROMPT = (
    "Answer each question about the image briefly. Respond with only a JSON object with keys "
    + ", ".join(f'"q{i + 1}"' for i in range(len(PROMPTS))) + ".\n"
    + "\n".join(f"q{i + 1}: {p}" for i, p in enumerate(PROMPTS))
)
