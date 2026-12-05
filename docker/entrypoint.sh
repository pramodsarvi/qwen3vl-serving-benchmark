#!/usr/bin/env bash
# Container start: check the GPU, record the software/hardware versions (results/env.txt, which every
# run script copies into its run-info.txt), make sure the model weights are present, then run the command.
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  || { echo "no GPU visible: run with --gpus all (NVIDIA Container Toolkit)"; exit 1; }
mkdir -p results
.venv/bin/python - <<'EOF' | tee results/env.txt
import torch, vllm, transformers, subprocess
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("vllm", vllm.__version__, "| transformers", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print(subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
print("container image", __import__("os").environ.get("IMAGE_TAG", "?"))
EOF
# weights live in the mounted Hugging Face cache; download once if missing (MODELS="" to skip)
for m in ${MODELS-Qwen/Qwen3-VL-4B-Instruct}; do
  .venv/bin/hf download "$m" > /dev/null || echo "warning: could not fetch $m"
done
[ -f data/manifest.csv ] || echo "note: data/manifest.csv missing; mount data/ or run: docker/run.sh python prepare_data.py ..."
exec "$@"
