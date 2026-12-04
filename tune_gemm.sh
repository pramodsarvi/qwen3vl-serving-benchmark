#!/usr/bin/env bash
# Tune vLLM's Triton block-FP8 GEMM kernel (the dense, non-expert FP8 layers) for this GPU.
#   ./tune_gemm.sh
# Only worth it if the server log says "Using default W8A8 Block FP8 kernel config" (the sweep
# records this as "GEMM tuned = NO") and profile_run.py shows a meaningful "Dense GEMM" share.
# If the log has neither that warning nor "for W8A8 Block FP8 kernel", vLLM uses another
# backend (CUTLASS / DeepGEMM) on this GPU and there is nothing to tune ("GEMM tuned = n/a").
#
# vLLM's tuner (benchmarks/kernels/benchmark_w8a8_block_fp8.py) has DeepSeek-V3 shapes built
# in, so this script reads the real FP8 layer shapes from the checkpoint and tunes those.
# vLLM reads these configs only from its own install folder, so the results are copied there;
# a copy is kept in gemm_configs/ (reinstalling vLLM removes the installed copy: re-run this).
# Takes roughly 10-30 min per shape. Run with nothing else on the GPU.
set -euo pipefail
source .venv/bin/activate
MODEL=${MODEL:-Qwen/Qwen3-VL-30B-A3B-Instruct-FP8}

VLLM_VER=$(python -c "import vllm; print(vllm.__version__)")
VLLM_DIR=$(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))")
CFG_DIR="$VLLM_DIR/model_executor/layers/quantization/utils/configs"
echo "vLLM $VLLM_VER | model $MODEL"

# 1. FP8 dense layer shapes (N, K) from the checkpoint headers, merged the way vLLM merges them
#    (q/k/v -> qkv_proj, gate/up -> gate_up_proj). MoE experts are excluded: tune_moe.sh covers them.
SHAPES=$(python - "$MODEL" <<'EOF'
import glob, json, os, re, struct, sys
from collections import defaultdict
path = sys.argv[1]
if not os.path.isdir(path):
    from huggingface_hub import snapshot_download
    path = snapshot_download(path, allow_patterns=["*.json", "*.safetensors"])
fused = defaultdict(lambda: [0, None])
for f in glob.glob(f"{path}/*.safetensors"):
    with open(f, "rb") as fh:
        header = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    for name, t in header.items():
        if name == "__metadata__" or t["dtype"] != "F8_E4M3" or ".experts." in name or len(t["shape"]) != 2:
            continue
        key = re.sub(r"\.(q|k|v)_proj\.", ".qkv_proj.", name)
        key = re.sub(r"\.(gate|up)_proj\.", ".gate_up_proj.", key)
        n, k = t["shape"]
        fused[key][0] += n; fused[key][1] = k
shapes = sorted({(n, k) for n, k in fused.values()})
if not shapes:
    sys.exit("no FP8 dense layers found in the checkpoint")
print(json.dumps(shapes))
EOF
)
echo "FP8 dense GEMM shapes (N, K): $SHAPES"

# 2. The tuner from the matching vLLM source (dev builds have no tag: fall back to main).
SRC="vllm-src-$VLLM_VER"
[ -d "$SRC" ] || git clone --depth 1 --branch "v${VLLM_VER%%+*}" https://github.com/vllm-project/vllm.git "$SRC" \
  || git clone --depth 1 https://github.com/vllm-project/vllm.git "$SRC"
TUNER="$SRC/benchmarks/kernels/benchmark_w8a8_block_fp8.py"
[ -f "$TUNER" ] || { echo "this vLLM has no $TUNER; nothing to tune"; exit 0; }

# 3. A copy of the tuner whose built-in shape list returns this model's shapes instead.
mkdir -p gemm_configs
PATCHED=gemm_configs/benchmark_w8a8_block_fp8_qwen.py
python - "$TUNER" "$PATCHED" "$SHAPES" <<'EOF'
import re, sys
src, dst, shapes = sys.argv[1], sys.argv[2], sys.argv[3]
code = open(src).read()
m = re.search(r"^def get_weight_shapes\([^)]*\):\n", code, re.M)
if not m:
    sys.exit("tuner has no get_weight_shapes(); its layout changed, update tune_gemm.sh")
code = code[:m.end()] + f"    return [tuple(s) for s in {shapes}]\n" + code[m.end():]
open(dst, "w").write(code)
EOF

# 4. Tune, then install where vLLM looks. The model computes in BF16.
python "$PATCHED" --tp-size 1 --out-dtype bfloat16 --block-n 128 --block-k 128 --save-path gemm_configs/
shopt -s nullglob
files=(gemm_configs/N=*,dtype=fp8_w8a8,block_shape=*.json)
[ ${#files[@]} -gt 0 ] || { echo "tuner wrote no configs"; exit 1; }
cp "${files[@]}" "$CFG_DIR/"
echo "Installed ${#files[@]} configs into $CFG_DIR (copies in gemm_configs/)."
echo "Next: re-run the sweep; its log should say 'Using configuration from ... W8A8 Block FP8 kernel'."
