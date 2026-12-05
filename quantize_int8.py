"""Make an INT8 (W8A8) copy of Qwen3-VL-4B for vLLM, with llm-compressor.

  .venv-quant/bin/python quantize_int8.py   # -> models/Qwen3-VL-4B-Instruct-W8A8-INT8
Then benchmark it with --variant int8 and check answers with eval_quality.py --variant int8.

Scheme: weights INT8 per output channel, activations INT8 per token, computed on the fly
(no calibration data). Quantized: the language model's linear layers.
Kept in BF16: vision encoder and lm_head, which are small and sensitive.

Requirements: llmcompressor in its own venv (setup.sh --with-int8 makes .venv-quant), ~16 GB CPU RAM
(BF16 weights load on CPU), ~10 GB free disk. Takes a few minutes.

Note: the target GPU (RTX A6000, Ampere) has INT8 tensor cores at about twice the BF16 rate and no
FP8 ones, so INT8 is the format that may be faster than BF16 here; eval_quality.py checks the cost.
"""
import argparse, os
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=C.VARIANTS["bf16"])
ap.add_argument("--out", default=C.VARIANTS["int8"])
a = ap.parse_args()

import torch
from transformers import AutoProcessor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
try:
    from transformers import Qwen3VLForConditionalGeneration as ModelCls
except ImportError:
    raise SystemExit("this transformers version has no Qwen3-VL class; upgrade transformers")

print("loading", a.src)
model = ModelCls.from_pretrained(a.src, torch_dtype=torch.bfloat16, device_map="cpu")
processor = AutoProcessor.from_pretrained(a.src)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="W8A8",  # INT8 weights (static, per channel) + INT8 activations (dynamic, per token)
    ignore=["lm_head", "re:.*visual.*"],
)
oneshot(model=model, recipe=recipe)

os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out, save_compressed=True)
processor.save_pretrained(a.out)
print("saved", a.out)
