#!/usr/bin/env bash
# One-time setup on the RTX A6000 machine (Linux, Ampere, recent NVIDIA driver).
#   ./setup.sh             # vLLM + Qwen3-VL-4B weights (BF16 and the official FP8)
#   ./setup.sh --with-int8 # also a separate .venv-quant with llm-compressor (to make the INT8 model)
#                          # (kept apart: llm-compressor can change torch/transformers versions vLLM needs)
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v ffmpeg >/dev/null || { echo "installing ffmpeg"; sudo apt-get update && sudo apt-get install -y ffmpeg; }

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv venv .venv --python 3.12 --allow-existing
source .venv/bin/activate

# Qwen3-VL needs a recent vLLM (0.11+).
# Pin the version once it works (e.g. vllm==X.Y.Z) so later runs are comparable.
uv pip install "vllm>=0.11" openai httpx pillow numpy matplotlib

mkdir -p results
python - <<'EOF' | tee results/env.txt
import torch, vllm, transformers, subprocess
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("vllm", vllm.__version__, "| transformers", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print(subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
EOF

# Pre-download weights so no benchmark includes download time.
# Newer huggingface_hub ships `hf`; older ones only `huggingface-cli`.
hfdl() { if command -v hf >/dev/null; then hf download "$@"; else huggingface-cli download "$@"; fi; }
hfdl Qwen/Qwen3-VL-4B-Instruct       # BF16 (default; also the source for INT8), ~9 GB
hfdl Qwen/Qwen3-VL-4B-Instruct-FP8   # official FP8 (weight-only on Ampere), ~5 GB
if [ "${1:-}" = "--with-int8" ]; then
  deactivate
  uv venv .venv-quant --python 3.12 --allow-existing
  VIRTUAL_ENV=.venv-quant uv pip install llmcompressor
  echo "INT8: .venv-quant/bin/python quantize_int8.py"
fi
echo "Setup done. Next: python prepare_data.py --help"
