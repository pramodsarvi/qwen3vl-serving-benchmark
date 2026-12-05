#!/usr/bin/env bash
# End-to-end benchmark: every method on the same first IMAGES manifest images with fixed settings,
# a fresh vLLM server / engine per run, then summarize.py, then (part 2) all images through the
# job service with answers saved.
#   ./e2e.sh            # part 1 + part 2
#   PART2=0 ./e2e.sh    # part 1 only
# Load: 25 HTTP clients x 50 requests in flight (= --concurrency 1250, split evenly by bench.py);
# M4 and the worker get the same total (1250 requests = 125 images); the service gets 25 clients x
# 50 outstanding jobs, its worker admits 125 images.
set -u
cd "$(dirname "$0")"
TAG=${TAG:-e2e}; IMAGES=${IMAGES:-5000}; CLIENTS=25; PER_CLIENT=50; CONC=$((CLIENTS * PER_CLIENT))
LOG=results/$TAG; mkdir -p "$LOG"
PY=.venv/bin/python; export PATH=$PWD/.venv/bin:$PATH

{ echo "commit $(git rev-parse HEAD)$(git diff --quiet || echo ' (dirty)')"; date; cat results/env.txt
  echo "images=$IMAGES clients=$CLIENTS per_client=$PER_CLIENT concurrency=$CONC"; } > "$LOG/run-info.txt"

step() { echo "=== $(date +%T) $*" | tee -a "$LOG/steps.txt"; }
gpu_free() { for i in $(seq 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 200 ] && return 0; sleep 1; done; echo "GPU still busy"; }
result() { grep -h '^{' "$1" | tail -1 | $PY -c 'import sys,json
for l in sys.stdin:
    r=json.loads(l); print("   ", {k:r.get(k) for k in ["method","order","pairs_per_s","prefix_cache_hit_rate","prefill_tokens_per_image","errors","job_latency_p50_s"]})' | tee -a "$LOG/steps.txt"
  grep -h -A3 Traceback "$1" | tail -4 | tee -a "$LOG/steps.txt"; }

server_up() {
  gpu_free
  $PY serve.py > "$LOG/server-$1.log" 2>&1 &
  for i in $(seq 600); do curl -sf localhost:8000/health >/dev/null && return 0; sleep 1; done
  echo "server did not start"; return 1
}
server_down() { pgrep -f "[v]llm serve Qwen" | xargs -r kill; gpu_free; }

online() {  # method [order]
  local name=$1${2:+-$2}
  step "$name (HTTP, $CLIENTS clients x $PER_CLIENT)"
  server_up "$name" && $PY bench.py run --method "$1" ${2:+--order "$2"} --images "$IMAGES" \
    --concurrency "$CONC" --workers "$CLIENTS" --tag "$TAG" --progress 120 > "$LOG/$name.log" 2>&1
  server_down; result "$LOG/$name.log"
}

# ---- part 1: methods ----
for o in grouped interleave:128 shuffled; do online M1 "$o"; done
online M2; online M2b; online M3

step "M4 (bench.py offline engine, concurrency $CONC)"; gpu_free
$PY bench.py run --method M4 --images "$IMAGES" --concurrency "$CONC" --tag "$TAG" --progress 120 > "$LOG/M4.log" 2>&1
result "$LOG/M4.log"

step "worker timed mode (concurrency $CONC)"; gpu_free
$PY orchestrator/worker.py --images "$IMAGES" --concurrency "$CONC" --tag "$TAG" --progress 120 > "$LOG/worker.log" 2>&1
result "$LOG/worker.log"

svc() {  # tag images answers
  gpu_free
  redis-cli --scan --pattern 'svc:*' | xargs -r redis-cli del >/dev/null  # empty queue, fresh stats
  SVC_LOG_DIR=$LOG/svc-$1 orchestrator/run.sh --concurrency "$CONC" > "$LOG/svc-$1-start.log" 2>&1 \
    && $PY orchestrator/loadtest.py --images "$2" --clients "$CLIENTS" --per-client "$PER_CLIENT" --tag "$1" \
         --progress 120 ${3:+--answers "$3"} > "$LOG/svc-$1.log" 2>&1
  SVC_LOG_DIR=$LOG/svc-$1 orchestrator/run.sh stop >/dev/null 2>&1
  result "$LOG/svc-$1.log"
}
step "service end to end (API + Redis + worker, $CLIENTS clients x $PER_CLIENT jobs)"
svc "$TAG" "$IMAGES"

step "summarize"; $PY summarize.py "$TAG" 2>&1 | tail -3 | tee -a "$LOG/steps.txt"

# ---- part 2: all images through the service ----
if [ "${PART2:-1}" = 1 ]; then
  step "part 2: all images through the service, answers saved"
  svc "$TAG-full" 0 "$LOG/full-answers.jsonl"
fi
step "done"
