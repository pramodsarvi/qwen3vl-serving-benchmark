#!/usr/bin/env bash
# Tune vLLM's fused-MoE kernel tile sizes for this GPU, model shape and weight format.
#   ./tune_moe.sh              # fp8 (default)
#   VARIANT=int8 ./tune_moe.sh # after quantize_int8.py
# Output: moe_configs/E=128,N=768,device_name=...,dtype=...json
# serve.py, sweep.py, bench.py and profile_run.py pick it up via VLLM_TUNED_CONFIG_FOLDER.
# Takes roughly 30-90 min per format. Run with nothing else on the GPU.
set -euo pipefail
source .venv/bin/activate
VARIANT=${VARIANT:-fp8}

case "$VARIANT" in
  fp8)  DTYPE=fp8_w8a8;  MODEL=Qwen/Qwen3-VL-30B-A3B-Instruct-FP8;  TEXT_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 ;;
  int8) DTYPE=int8_w8a8; MODEL=models/Qwen3-VL-30B-A3B-Instruct-W8A8-INT8; TEXT_MODEL="" ;;
  bf16) DTYPE=auto;      MODEL=Qwen/Qwen3-VL-30B-A3B-Instruct;      TEXT_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507 ;;
  *) echo "VARIANT must be fp8, int8 or bf16"; exit 1 ;;
esac

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
VLLM_VER=$(python -c "import vllm; print(vllm.__version__)")
VLLM_DIR=$(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
echo "GPU: $GPU | vLLM $VLLM_VER | variant $VARIANT ($DTYPE)"

# 1. Is there already a tuned config for this GPU and shape (E=128 experts, N=768 expert FFN size)?
echo "Configs shipped with vLLM for E=128,N=768 on this GPU:"
ls "$VLLM_DIR/model_executor/layers/fused_moe/configs/" | grep "E=128,N=768" | grep -i "${GPU// /_}" \
  || echo "  none -> vLLM uses generic defaults; tuning should help"
if ls moe_configs 2>/dev/null | grep -qF "E=128,N=768,device_name=${GPU// /_},dtype=$DTYPE"; then
  echo "already tuned in moe_configs/ for $DTYPE (delete the file to re-tune)"; exit 0; fi

# 2. The tuner lives in the vLLM source repo, not in the pip wheel: fetch the matching version.
#    Dev builds (e.g. 0.11.1.dev12+g...) have no release tag: fall back to main.
#    One folder per installed version, so an upgrade never reuses an old tuner.
SRC="vllm-src-$VLLM_VER"
[ -d "$SRC" ] || git clone --depth 1 --branch "v${VLLM_VER%%+*}" https://github.com/vllm-project/vllm.git "$SRC" \
  || git clone --depth 1 https://github.com/vllm-project/vllm.git "$SRC"
python -c "import ray" 2>/dev/null || uv pip install ray   # benchmark_moe.py runs its workers with ray
HELP=$(python "$SRC"/benchmarks/kernels/benchmark_moe.py --help 2>&1 || true)
grep -q -- "$DTYPE" <<<"$HELP" || [ "$DTYPE" = auto ] || {
  echo "WARNING: this vLLM's benchmark_moe.py does not list --dtype $DTYPE."
  echo "         vLLM will use its generic config for $VARIANT; the sweep log records this (MoE tuned = NO)."
  exit 0; }

# 3. Tune. Qwen3-VL-30B-A3B's MoE layers have the same shapes as the text-only Qwen3-30B-A3B
#    (128 experts, top-8, hidden 2048, expert FFN 768). If the tuner can't parse the VL config,
#    retry with the text model: the resulting config file is identical.
mkdir -p moe_configs
cd moe_configs
tune() {
  python "../$SRC"/benchmarks/kernels/benchmark_moe.py --model "$1" --tp-size 1 --dtype "$DTYPE" --tune \
    --batch-size 1 8 16 32 64 128 256 512 1024 2048 4096 8192 16384
}
if ! tune "$MODEL"; then
  [ -n "$TEXT_MODEL" ] || { echo "tuning failed and there is no text-model fallback for $VARIANT"; exit 1; }
  echo "retrying with $TEXT_MODEL"; tune "$TEXT_MODEL"
fi
cd ..
echo "Tuned configs:"; ls moe_configs/*.json
echo "Next: python profile_run.py --variant $VARIANT, then python sweep.py --variant $VARIANT"
