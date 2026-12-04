#!/usr/bin/env bash
# One-time setup on the RTX PRO 6000 machine (Linux, NVIDIA driver >= 570 for Blackwell).
#   ./setup.sh             # vLLM + FP8 weights
#   ./setup.sh --with-int8 # also BF16 weights + a separate .venv-quant with llm-compressor
#                          # (kept apart: llm-compressor can change torch/transformers versions vLLM needs)
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v ffmpeg >/dev/null || { echo "installing ffmpeg"; sudo apt-get update && sudo apt-get install -y ffmpeg; }

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
uv venv .venv --python 3.12 --allow-existing
source .venv/bin/activate

# Recent vLLM wheels are built for CUDA 12.8+, which Blackwell (sm_120) needs.
# Pin the version once it works (e.g. vllm==X.Y.Z) so later runs are comparable.
uv pip install "vllm>=0.11" openai httpx pillow numpy matplotlib ray   # ray: MoE tuner (tune_moe.sh)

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
hfdl Qwen/Qwen3-VL-30B-A3B-Instruct-FP8
if [ "${1:-}" = "--with-int8" ]; then
  hfdl Qwen/Qwen3-VL-30B-A3B-Instruct   # BF16 source for INT8 (~61 GB)
  deactivate
  uv venv .venv-quant --python 3.12 --allow-existing
  VIRTUAL_ENV=.venv-quant uv pip install llmcompressor
  echo "INT8: .venv-quant/bin/python quantize_int8.py"
fi
echo "Setup done. Next: python prepare_data.py --help"
