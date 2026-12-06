#!/usr/bin/env bash
# Run a benchmark command in the container, with the host's data, results and model cache mounted.
#   docker/run.sh orchestrator/ramp.sh                                   # push vs pull load ramp
#   LEVELS="125 500" IMAGES=1000 docker/run.sh orchestrator/ramp.sh      # settings pass through as env vars
#   docker/run.sh orchestrator/limits.sh                                 # orchestrator capacity search
#   docker/run.sh orchestrator/e2e.sh
#   docker/run.sh python prepare_data.py --source ...         # build data/ inside the container
#   docker/run.sh dali/bin/python blog/decode/dali_bench.py   # DALI decode benchmark
#   docker/run.sh                                             # interactive shell
# Env: IMAGE (default qwen3vl-bench:latest), HF_CACHE (default ~/.cache/huggingface), SRC (extra
# read-only mount for raw datasets, seen as /src).
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${IMAGE:-qwen3vl-bench:latest}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
mkdir -p data results "$HF_CACHE"
envs=()
for v in TAG IMAGES CLIENTS PER_CLIENT LEVELS TIMEOUT BUDGET_FRAC SETS FRACS BATCH SEQS OFFSET0 PART2 \
         VARIANT MODELS HF_TOKEN; do
  [ -n "${!v+x}" ] && envs+=(-e "$v")
done
mounts=(-v "$PWD/data:/app/data" -v "$PWD/results:/app/results" -v "$HF_CACHE:/root/.cache/huggingface")
[ -n "${SRC:-}" ] && mounts+=(-v "$SRC:/src:ro")
tty=(); [ -t 0 ] && tty=(-it)
# --ipc=host: vLLM and the client worker processes share memory; --network host: the scripts talk to
# localhost:8000 (vllm serve), :8080 (job API), :9101 (worker metrics) and Redis inside the container
exec docker run --rm "${tty[@]}" --gpus all --ipc=host --network host \
  "${mounts[@]}" "${envs[@]}" -e IMAGE_TAG="$IMAGE" "$IMAGE" "$@"
