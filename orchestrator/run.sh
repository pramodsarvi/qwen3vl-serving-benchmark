#!/usr/bin/env bash
# Start the job service: Redis (if not running), the GPU worker, then the API.
#   orchestrator/run.sh [worker args, e.g. --variant fp8 --priority --budget-frac 0.5]
#   orchestrator/run.sh stop
# Env: SVC_PORT (API, 8080), SVC_LOG_DIR (results/svc), SVC_REDIS_DIR (/data/redis), plus store.py's SVC_*.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=${SVC_LOG_DIR:-results/svc}; mkdir -p "$LOG"
PORT=${SVC_PORT:-8080}
REDIS_DIR=${SVC_REDIS_DIR:-/data/redis}

if [ "${1:-}" = stop ]; then
  for f in api worker; do  # API first; the worker finishes the jobs it has taken (SIGTERM)
    if [ -f "$LOG/$f.pid" ] && kill "$(cat "$LOG/$f.pid")" 2>/dev/null; then
      echo "stopping $f"; while kill -0 "$(cat "$LOG/$f.pid")" 2>/dev/null; do sleep 1; done
    fi
    rm -f "$LOG/$f.pid"
  done
  exit 0
fi

if curl -sf localhost:8000/health >/dev/null; then
  echo "a vLLM server (serve.py) is using the GPU on :8000; stop it first"; exit 1
fi
if ! redis-cli ping >/dev/null 2>&1; then  # append-only file: the queue survives restarts
  mkdir -p "$REDIS_DIR"
  redis-server --daemonize yes --dir "$REDIS_DIR" --appendonly yes --appendfsync everysec --logfile "$REDIS_DIR/redis.log"
  sleep 1
fi

.venv/bin/python orchestrator/worker.py --serve "$@" > "$LOG/worker.log" 2>&1 &
echo $! > "$LOG/worker.pid"
echo "worker starting (log: $LOG/worker.log) ..."
until grep -q "ready |" "$LOG/worker.log"; do
  kill -0 "$(cat "$LOG/worker.pid")" 2>/dev/null || { echo "worker exited:"; tail -20 "$LOG/worker.log"; exit 1; }
  sleep 2
done

.venv/bin/python orchestrator/api.py --port "$PORT" > "$LOG/api.log" 2>&1 &
echo $! > "$LOG/api.pid"
until curl -sf "localhost:$PORT/v1/health" >/dev/null; do sleep 0.5; done
grep "ready |" "$LOG/worker.log"
echo "API on :$PORT (log: $LOG/api.log). Stop with: orchestrator/run.sh stop"
