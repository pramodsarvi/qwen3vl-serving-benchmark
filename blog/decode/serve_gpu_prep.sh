#!/usr/bin/env bash
# End to end: does moving vLLM's image preprocessing to the GPU change serving throughput?
# Runs the orchestrator (in-process vLLM, timed mode) twice on the same 1,000 images (the orchestrator/limits.sh
# 40% point's slice): CPU preprocessing (default) vs mm_processor_kwargs device=cuda. Reports pairs/s
# and the CPU seconds the whole run used (worker + engine processes).
# Note: vLLM 0.34 refuses device=cuda when the instance also runs the language model (start-up error,
# recorded in cuda.log); it is allowed only on encoder-only instances of a split deployment.
#   blog/decode/serve_gpu_prep.sh
set -u
cd "$(dirname "$0")/../.."
LOG=results/${TAG:-gpu-prep}; mkdir -p "$LOG"; PY=.venv/bin/python
OFF=${OFF:-22000}; N=${N:-1000}
{ echo "commit $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"; date; cat results/env.txt; } > "$LOG/run-info.txt"
for mode in cpu cuda; do
  mm='{"max_pixels": 921600}'; [ "$mode" = cuda ] && mm='{"max_pixels": 921600, "device": "cuda"}'
  for i in $(seq 120); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 200 ] && break; sleep 1; done
  echo "=== $(date +%T) preprocessing on $mode" | tee -a "$LOG/steps.txt"
  t0=$SECONDS
  # `times` must not run in a pipe (a subshell has no children): write it to a file, keep its 2nd line
  cpu=$( bash -c '"$@" > "$0" 2>&1; times > "$0.times"; sed -n 2p "$0.times"' "$LOG/$mode.log" \
    $PY orchestrator/worker.py --images "$N" --offset "$OFF" --concurrency 1000000 --max-images 1000000 \
      --budget-frac 0.4 --set max_num_batched_tokens=32768 --set max_num_seqs=2048 \
      --set "mm_processor_kwargs=$mm" --tag "gpu-prep-$mode" --progress 60 )
  echo "    cpu time of all processes (user sys): $cpu, wall $((SECONDS - t0)) s" | tee -a "$LOG/steps.txt"
  grep -h '^{' "$LOG/$mode.log" | tail -1 | $PY -c 'import sys,json
r=json.loads(sys.stdin.read()); print("   ", {k: r.get(k) for k in ["pairs_per_s","wall_s","prefix_cache_hit_rate","prefill_tokens_per_image","peak_images_in_flight"]})' | tee -a "$LOG/steps.txt"
  grep -h -A3 Traceback "$LOG/$mode.log" | tail -4 | tee -a "$LOG/steps.txt"
done
tail -n 8 "$LOG/steps.txt"
