#!/usr/bin/env bash
# Load ramp: offered load doubles each level (images in flight: 125, 250, 500, 1000, 2000 =
# 10x that many requests). Each level uses its own IMAGES manifest images (same ones for both systems).
#   A. orchestrator service: 25 client threads submit jobs (image + 10 questions) to the API/Redis
#      queue; the GPU worker admits images only while their tokens fit in BUDGET_FRAC of the KV cache
#      (no image-count cap), so extra load waits in the queue and the GPU should run at a steady rate.
#   B. HTTP clients: vllm serve + 25 client processes, each image's 10 questions sent at once (M2);
#      a request with no response for TIMEOUT s fails.
# Per level: gpu-*.csv (GPU util/power each second), vllm-*.txt (running/waiting/KV/preemptions and
# finished requests every 5 s -> steadiness), the bench/loadtest log; summary in steps.txt.
#   orchestrator/ramp.sh
#   LEVELS="125 500 2000" IMAGES=1000 TIMEOUT=30 orchestrator/ramp.sh
set -u
cd "$(dirname "$0")/.."
TAG=${TAG:-ramp}; IMAGES=${IMAGES:-2500}; CLIENTS=${CLIENTS:-25}; LEVELS=${LEVELS:-"125 250 500 1000 2000"}
TIMEOUT=${TIMEOUT:-60}; BUDGET_FRAC=${BUDGET_FRAC:-0.4}
SETS=${SETS:-"max_num_seqs=2048 max_num_batched_tokens=32768"}
LOG=results/$TAG; mkdir -p "$LOG"
PY=.venv/bin/python; export PATH=$PWD/.venv/bin:$PATH
SETARGS=(); for s in $SETS; do SETARGS+=(--set "$s"); done
{ echo "commit $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"; date; cat results/env.txt
  echo "levels(images in flight)=$LEVELS images/level=$IMAGES clients=$CLIENTS timeout=${TIMEOUT}s budget_frac=$BUDGET_FRAC sets=$SETS"
} > "$LOG/run-info.txt"

step() { echo "=== $(date +%T) $*" | tee -a "$LOG/steps.txt"; }
gpu_free() { for i in $(seq 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 200 ] && return 0; sleep 1; done; echo "GPU still busy"; }
result() { grep -h '^{' "$1" | tail -1 | $PY -c 'import sys,json
for l in sys.stdin:
    r=json.loads(l); print("   ", {k:r.get(k) for k in ["method","pairs_per_s","wall_s","prefix_cache_hit_rate","prefill_tokens_per_image","errors","failed","job_latency_p50_s","job_latency_p95_s","latency_p50_s","latency_p95_s"] if k in r})' | tee -a "$LOG/steps.txt"
  grep -h -A3 Traceback "$1" | tail -4 | tee -a "$LOG/steps.txt"; }

sample_start() {  # name metrics-url
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,nounits -l 1 > "$LOG/gpu-$1.csv" 2>/dev/null &
  GPU_PID=$!
  ( while true; do
      m=$(curl -sf "$2") && echo "$(date +%s) $(echo "$m" | awk '
        /^vllm:num_requests_running\{/ {r=$NF} /^vllm:num_requests_waiting\{/ {w=$NF}
        /^vllm:kv_cache_usage_perc\{/ {k=$NF} /^vllm:num_preemptions_total\{/ {p=$NF}
        /^vllm:request_success_total\{/ {d+=$NF}
        END {printf "running=%d waiting=%d kv=%.3f preempt=%d done=%d", r, w, k, p, d}')"
      sleep 5
    done > "$LOG/vllm-$1.txt" ) &
  VLLM_PID=$!
}
sample_stop() {  # name
  kill "$GPU_PID" "$VLLM_PID" 2>/dev/null
  $PY - "$LOG/gpu-$1.csv" "$LOG/vllm-$1.txt" <<'EOF' | tee -a "$LOG/steps.txt"
import csv, sys, statistics as st
rows = list(csv.reader(open(sys.argv[1])))[1:]
u = [float(r[1]) for r in rows if len(r) > 3 and r[1].strip().isdigit()]
p = [float(r[3]) for r in rows if len(r) > 3 and r[1].strip().isdigit()]
busy = [i for i, x in enumerate(u) if x > 0]
if busy:
    s = slice(busy[0], busy[-1] + 1)
    print(f"    GPU: util {st.mean(u[s]):.0f}%, {sum(x >= 95 for x in u[s]) / len(u[s]):.0%} of seconds >=95%, power {st.mean(p[s]):.0f} W")
S = []
for line in open(sys.argv[2]):
    f = line.split(); S.append((int(f[0]), dict(kv.split("=") for kv in f[1:])))
if len(S) > 2:
    # pairs/s in each 5 s window between the first and last finished request -> steadiness
    rates, d0 = [], float(S[0][1]["done"])
    for (t0, a), (t1, b) in zip(S, S[1:]):
        if float(b["done"]) > d0 and float(a["done"]) < float(S[-1][1]["done"]):
            rates.append((float(b["done"]) - float(a["done"])) / (t1 - t0))
    mid = rates[len(rates) // 10: len(rates) - len(rates) // 10] or rates  # drop ramp-up/drain tails
    g = lambda k: [float(x[k]) for _, x in S]
    if mid:
        print(f"    rate per 5 s (middle 80%): mean {st.mean(mid):.1f} pairs/s, min {min(mid):.1f}, max {max(mid):.1f}, "
              f"cv {st.pstdev(mid) / st.mean(mid):.0%}" if st.mean(mid) else "    rate: 0")
    print(f"    vLLM: running avg {st.mean(g('running')):.0f} (max {max(g('running')):.0f}), waiting avg {st.mean(g('waiting')):.0f}, "
          f"KV avg {st.mean(g('kv')):.0%} (max {max(g('kv')):.0%}), preemptions {max(g('preempt')) - min(g('preempt')):.0f}")
EOF
}

i=0; OFFS=(); for L in $LEVELS; do OFFS+=($((i * IMAGES))); i=$((i + 1)); done

# ---- A. orchestrator service ----
step "A. orchestrator service (budget ${BUDGET_FRAC} of KV, $SETS)"; gpu_free
redis-cli --scan --pattern 'svc:*' | xargs -r redis-cli del >/dev/null
SVC_LOG_DIR=$LOG/svc orchestrator/run.sh --budget-frac "$BUDGET_FRAC" --max-images 1000000 "${SETARGS[@]}" \
  > "$LOG/svc-start.log" 2>&1 || { step "service failed to start"; tail "$LOG/svc-start.log"; }
i=0
for L in $LEVELS; do
  step "A. orchestrator, offered load $L images ($((L * 10)) requests) in flight, $IMAGES images from ${OFFS[$i]}"
  sample_start "orch-$L" http://localhost:9101/metrics
  $PY orchestrator/loadtest.py --images "$IMAGES" --offset "${OFFS[$i]}" --clients "$CLIENTS" \
    --per-client $(( (L + CLIENTS - 1) / CLIENTS )) --tag "$TAG-orch-$L" --progress 60 > "$LOG/orch-$L.log" 2>&1
  sample_stop "orch-$L"; result "$LOG/orch-$L.log"; i=$((i + 1))
done
SVC_LOG_DIR=$LOG/svc orchestrator/run.sh stop > /dev/null 2>&1

# ---- B. HTTP clients against vllm serve ----
step "B. http clients (vllm serve, $SETS, timeout ${TIMEOUT}s)"; gpu_free
$PY serve.py "${SETARGS[@]}" > "$LOG/server.log" 2>&1 &
for _ in $(seq 600); do curl -sf localhost:8000/health >/dev/null && break; sleep 1; done
i=0
for L in $LEVELS; do
  step "B. http clients, $L images ($((L * 10)) requests) in flight, $IMAGES images from ${OFFS[$i]}"
  sample_start "http-$L" http://localhost:8000/metrics
  $PY bench.py run --method M2 --images "$IMAGES" --offset "${OFFS[$i]}" --concurrency $((L * 10)) \
    --workers "$CLIENTS" --timeout "$TIMEOUT" --tag "$TAG-http-$L" --progress 60 > "$LOG/http-$L.log" 2>&1
  sample_stop "http-$L"; result "$LOG/http-$L.log"; i=$((i + 1))
  for _ in $(seq 600); do  # let vLLM finish requests the clients gave up on before the next level
    [ "$(curl -sf localhost:8000/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ {s+=$NF} END {print s+0}')" = 0 ] && break; sleep 1
  done
done
pgrep -f "[v]llm serve Qwen" | xargs -r kill; gpu_free
step "done"
