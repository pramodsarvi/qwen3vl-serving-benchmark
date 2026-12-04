"""Make an INT8 (W8A8) copy of Qwen3-VL-30B-A3B for vLLM, with llm-compressor.

  .venv-quant/bin/python quantize_int8.py   # -> models/Qwen3-VL-30B-A3B-Instruct-W8A8-INT8
Then benchmark it with --variant int8 and check answers with eval_quality.py --variant int8.

Scheme: weights INT8 per output channel, activations INT8 per token, computed on the fly
(no calibration data). Quantized: the language model's linear layers, including the experts.
Kept in BF16: vision encoder, lm_head and the MoE router (gate), which are small and sensitive.

Requirements: llmcompressor in its own venv (setup.sh --with-int8 makes .venv-quant), ~70 GB CPU RAM (BF16 weights load on CPU),
~65 GB free disk. Takes roughly 20-60 min.

Note: on Blackwell, INT8 and FP8 tensor cores have the same peak rate and FP8 usually keeps
accuracy better, so INT8 is benchmarked as a comparison, not as an expected speed-up.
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
    from transformers import Qwen3VLMoeForConditionalGeneration as ModelCls
except ImportError:
    raise SystemExit("this transformers version has no Qwen3-VL-MoE class; upgrade transformers")

print("loading", a.src)
model = ModelCls.from_pretrained(a.src, torch_dtype=torch.bfloat16, device_map="cpu")
processor = AutoProcessor.from_pretrained(a.src)

# Some transformers versions store each layer's experts as fused 3-D tensors instead of
# nn.Linear modules; llm-compressor provides a swap to per-expert Linear layers for those.
try:
    from llmcompressor.modeling import replace_modules_for_calibration
    model = replace_modules_for_calibration(model)
    print("expert modules converted for quantization")
except Exception as e:
    print("note: no module replacement applied:", repr(e)[:150])

n_linear = sum(isinstance(m, torch.nn.Linear) for n, m in model.named_modules() if "experts" in n)
print(f"expert Linear layers found: {n_linear}")
if n_linear == 0:
    print("WARNING: experts are not nn.Linear here, so they will stay BF16. "
          "Upgrade llmcompressor/transformers before relying on this INT8 model.")

recipe = QuantizationModifier(
    targets="Linear",
    scheme="W8A8",  # INT8 weights (static, per channel) + INT8 activations (dynamic, per token)
    ignore=["lm_head", "re:.*visual.*", "re:.*mlp.gate$"],
)
oneshot(model=model, recipe=recipe)

os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out, save_compressed=True)
processor.save_pretrained(a.out)
print("saved", a.out)
