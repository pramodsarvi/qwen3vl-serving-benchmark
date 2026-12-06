#!/usr/bin/env bash
# Capacity search for the orchestrator (orchestrator/worker.py timed mode: in-process vLLM, M4
# schedule, all IMAGES offered at once, so offered load always exceeds capacity). The worker admits
# images while their tokens fit in BUDGET_FRAC of the KV cache (no image-count cap); too little
# starves the GPU, too much evicts images before their questions run. Each point uses its own IMAGES
# manifest images. Prints pairs/s, steadiness (pairs/s per 5 s window) and GPU/vLLM use per point;
# the best point is the limit for these engine settings.
#   orchestrator/limits.sh
#   FRACS="0.3 0.5" BATCH="16384 65536" IMAGES=1000 orchestrator/limits.sh
set -u
cd "$(dirname "$0")/.."
TAG=${TAG:-limits}; IMAGES=${IMAGES:-1000}; FRACS=${FRACS:-"0.2 0.3 0.4 0.6 0.8"}
BATCH=${BATCH:-32768}; SEQS=${SEQS:-2048}; OFFSET0=${OFFSET0:-20000}
LOG=results/$TAG; mkdir -p "$LOG"
PY=.venv/bin/python
{ echo "commit $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty, see code.patch)')"; date; cat results/env.txt
  echo "images/point=$IMAGES fracs=$FRACS max_num_batched_tokens=$BATCH max_num_seqs=$SEQS offset0=$OFFSET0"
} > "$LOG/run-info.txt"
git diff HEAD > "$LOG/code.patch"; cp "$0" "$LOG/script.used"

step() { echo "=== $(date +%T) $*" | tee -a "$LOG/steps.txt"; }
gpu_free() { for i in $(seq 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 200 ] && return 0; sleep 1; done; echo "GPU still busy"; }

off=$OFFSET0
for B in $BATCH; do
  for F in $FRACS; do
    name="b$B-f$F"
    step "budget $F of KV, max_num_batched_tokens=$B, max_num_seqs=$SEQS, $IMAGES images from $off"; gpu_free
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 1 > "$LOG/gpu-$name.csv" 2>/dev/null &
    G=$!
    ( while true; do
        m=$(curl -sf http://localhost:9101/metrics) && echo "$(date +%s) $(echo "$m" | awk '
          /^vllm:num_requests_running\{/ {r=$NF} /^vllm:num_requests_waiting\{/ {w=$NF}
          /^vllm:kv_cache_usage_perc\{/ {k=$NF} /^vllm:num_preemptions_total\{/ {p=$NF}
          /^vllm:request_success_total\{/ {d+=$NF}
          END {printf "running=%d waiting=%d kv=%.3f preempt=%d done=%d", r, w, k, p, d}')"
        sleep 5
      done > "$LOG/vllm-$name.txt" ) &
    V=$!
    $PY orchestrator/worker.py --images "$IMAGES" --offset "$off" --concurrency 1000000 --max-images 1000000 \
      --budget-frac "$F" --set "max_num_batched_tokens=$B" --set "max_num_seqs=$SEQS" --tag "$TAG-$name" \
      --progress 30 > "$LOG/$name.log" 2>&1
    kill $G $V 2>/dev/null
    $PY - "$LOG/$name.log" "$LOG/gpu-$name.csv" "$LOG/vllm-$name.txt" <<'EOF' | tee -a "$LOG/steps.txt"
import csv, json, sys, statistics as st
rec = [json.loads(l) for l in open(sys.argv[1]) if l.startswith("{")]
u = [float(r[1]) for r in list(csv.reader(open(sys.argv[2])))[1:] if len(r) > 3 and r[1].strip().isdigit()]
busy = [i for i, x in enumerate(u) if x > 0]; u = u[busy[0]: busy[-1] + 1] if busy else u
S = [(int(f[0]), dict(kv.split("=") for kv in f[1:])) for f in (l.split() for l in open(sys.argv[3])) if len(f) > 1]
rates = [(float(b["done"]) - float(a["done"])) / (t1 - t0) for (t0, a), (t1, b) in zip(S, S[1:])
         if float(b["done"]) > 0 and float(a["done"]) < float(S[-1][1]["done"])]
mid = rates[len(rates) // 10: len(rates) - len(rates) // 10] or rates or [0]
kv = [float(x["kv"]) for _, x in S] or [0]
pre = [float(x["preempt"]) for _, x in S] or [0]
r = rec[-1] if rec else {}
print(f"    pairs/s {r.get('pairs_per_s')} | 5 s windows mean {st.mean(mid):.1f} min {min(mid):.1f} max {max(mid):.1f} | "
      f"GPU {st.mean(u) if u else 0:.0f}% ({sum(x >= 95 for x in u) / max(1, len(u)):.0%} s >=95) | KV avg {st.mean(kv):.0%} max {max(kv):.0%} | "
      f"preempt {max(pre) - min(pre):.0f} | hit {r.get('prefix_cache_hit_rate')} | prefill tok/img {r.get('prefill_tokens_per_image')} | "
      f"peak images {r.get('peak_images_in_flight')} | failed {r.get('failed')}")
EOF
    grep -h -A3 Traceback "$LOG/$name.log" | tail -4 | tee -a "$LOG/steps.txt"
    off=$((off + IMAGES))
  done
done
step "done"
