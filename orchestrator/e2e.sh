#!/usr/bin/env bash
# Two runs on the same first IMAGES manifest images (each image x the 10 config.PROMPTS):
#   1. orchestrator: orchestrator/worker.py timed mode, in-process vLLM with the M4 schedule
#      (question 1 first, the other 9 once its prefill is done), CONC requests in flight.
#   2. http clients: vllm serve + CLIENTS client processes, each keeping PER_CLIENT requests in
#      flight; a client takes the next image and sends its 10 questions at once (bench.py M2).
# Both get the same engine settings (SETS) and save their answers. While each runs, gpu-<run>.csv
# samples GPU utilisation/power every second and vllm-<run>.txt samples vLLM's running/waiting
# requests, KV cache use and preemptions every 5 s, to check the hardware is kept full.
#   orchestrator/e2e.sh                                    # 5000 images, 25 clients x 200 requests
#   IMAGES=1000 CLIENTS=10 PER_CLIENT=100 SETS="max_num_seqs=512" orchestrator/e2e.sh
set -u
cd "$(dirname "$0")/.."
TAG=${TAG:-e2e}; IMAGES=${IMAGES:-5000}; CLIENTS=${CLIENTS:-25}; PER_CLIENT=${PER_CLIENT:-200}
SETS=${SETS:-max_num_seqs=1024}
CONC=$((CLIENTS * PER_CLIENT))
LOG=results/$TAG; mkdir -p "$LOG"
PY=.venv/bin/python; export PATH=$PWD/.venv/bin:$PATH
SETARGS=(); for s in $SETS; do SETARGS+=(--set "$s"); done

{ echo "commit $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"; date; cat results/env.txt
  echo "images=$IMAGES clients=$CLIENTS per_client=$PER_CLIENT concurrency=$CONC sets=$SETS"; } > "$LOG/run-info.txt"

step() { echo "=== $(date +%T) $*" | tee -a "$LOG/steps.txt"; }
gpu_free() { for i in $(seq 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 200 ] && return 0; sleep 1; done; echo "GPU still busy"; }
result() { grep -h '^{' "$1" | tail -1 | $PY -c 'import sys,json
for l in sys.stdin:
    r=json.loads(l); print("   ", {k:r.get(k) for k in ["method","pairs_per_s","images_per_s","wall_s","prefix_cache_hit_rate","prefill_tokens_per_image","errors","failed","job_latency_p50_s"]})' | tee -a "$LOG/steps.txt"
  grep -h -A3 Traceback "$1" | tail -4 | tee -a "$LOG/steps.txt"; }

# samplers: start <run> <metrics url>, stop
sample_start() {
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv,nounits -l 1 \
    > "$LOG/gpu-$1.csv" 2>/dev/null & GPU_PID=$!
  ( while true; do
      m=$(curl -sf "$2" | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)\{' \
          | sed -E 's/^vllm:([a-z_]+)\{[^}]*\} /\1=/' | tr '\n' ' ')
      [ -n "$m" ] && echo "$(date +%T) $m"; sleep 5
    done > "$LOG/vllm-$1.txt" ) & VLLM_PID=$!
}
sample_stop() {
  kill "$GPU_PID" "$VLLM_PID" 2>/dev/null
  # busy-period averages: drop the load/warmup and tail samples where the GPU is idle
  $PY - "$LOG/gpu-$1.csv" "$LOG/vllm-$1.txt" <<'EOF' | tee -a "$LOG/steps.txt"
import csv, sys, statistics as st
rows = [r for r in csv.reader(open(sys.argv[1]))][1:]
u = [float(r[1]) for r in rows if r[1].strip().isdigit()]
p = [float(r[3]) for r in rows if r[1].strip().isdigit()]
busy = [i for i, x in enumerate(u) if x > 0]
if busy:
    s = slice(busy[0], busy[-1] + 1)
    print(f"    GPU while running: util {st.mean(u[s]):.0f}% (min {min(u[s]):.0f}), power {st.mean(p[s]):.0f} W, "
          f"{sum(x >= 95 for x in u[s]) / len(u[s]):.0%} of seconds at >=95% util")
vals = {}
for line in open(sys.argv[2]):
    for kv in line.split()[1:]:
        k, v = kv.split("="); vals.setdefault(k, []).append(float(v))
if vals:
    run, wait, kv = vals.get("num_requests_running", [0]), vals.get("num_requests_waiting", [0]), vals.get("kv_cache_usage_perc", [0])
    print(f"    vLLM: running avg {st.mean(run):.0f} (max {max(run):.0f}), waiting avg {st.mean(wait):.0f}, "
          f"KV cache avg {st.mean(kv):.0%} (max {max(kv):.0%}), preemptions {max(vals.get('num_preemptions_total', [0])):.0f}")
EOF
}

# ---- run 1: orchestrator (M4 schedule, in-process engine) ----
step "1. orchestrator (M4 schedule, $CONC requests in flight, $SETS)"; gpu_free
sample_start orchestrator http://localhost:9101/metrics
$PY orchestrator/worker.py --images "$IMAGES" --concurrency "$CONC" "${SETARGS[@]}" --tag "$TAG" --progress 60 \
  --answers "$LOG/answers-orchestrator.jsonl" > "$LOG/orchestrator.log" 2>&1
sample_stop orchestrator
result "$LOG/orchestrator.log"

# ---- run 2: HTTP clients against vllm serve ----
step "2. http clients ($CLIENTS clients x $PER_CLIENT requests, 10 questions per image at once, $SETS)"; gpu_free
$PY serve.py "${SETARGS[@]}" > "$LOG/server.log" 2>&1 &
for i in $(seq 600); do curl -sf localhost:8000/health >/dev/null && break; sleep 1; done
sample_start http-clients http://localhost:8000/metrics
rm -rf results/full-M2-grouped-bf16  # bench.py full resumes from here; start clean
$PY bench.py full --method M2 --images "$IMAGES" --concurrency "$CONC" --workers "$CLIENTS" \
  --tag "$TAG" --progress 60 > "$LOG/http-clients.log" 2>&1
sample_stop http-clients
cp results/full-M2-grouped-bf16/answers.jsonl "$LOG/answers-http-clients.jsonl" 2>/dev/null
pgrep -f "[v]llm serve Qwen" | xargs -r kill; gpu_free
result "$LOG/http-clients.log"

step "done"
