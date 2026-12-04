"""In-process vLLM engine helpers shared by bench.py (M4), eval_quality.py and profile_run.py."""
import os
import config as C


def make_llm(model, overrides=None):
    C.tuned_moe_env()
    from vllm import LLM
    return LLM(model=model, disable_log_stats=False, **C.engine_args(overrides))


def templates(model, questions):
    """Chat-formatted prompt text per question, identical to what the server builds."""
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model)
    return {q: proc.apply_chat_template(
        [{"role": "system", "content": C.SYSTEM_PROMPT},
         {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
        tokenize=False, add_generation_prompt=True) for q in questions}


def load_image(path):
    from PIL import Image
    return Image.open(path).convert("RGB")


def warmup_image():
    path = "data/warmup.jpg"
    if not os.path.exists(path):
        from PIL import Image
        import random
        rnd = random.Random(1)
        im = Image.new("RGB", (640, 360))
        im.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(640 * 360)])
        os.makedirs("data", exist_ok=True)
        im.save(path, quality=90)
    return path


WANT = ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
        "vllm:prompt_tokens", "vllm:generation_tokens")


def engine_metrics(llm):
    out = {}
    try:
        for m in llm.get_metrics():
            if m.name in WANT and hasattr(m, "value"):
                out[m.name] = out.get(m.name, 0) + m.value
    except Exception as e:  # metric API differs between vLLM versions
        print("warning: could not read engine metrics:", e)
    return out
