# Orchestrator (pull-based job service)

A queue-fronted service around the M4 scheduler: clients submit one job per image (image + its questions); a worker admits
an image only while its tokens fit a KV-cache budget, sends question 1 first, then the rest. Compared against plain HTTP
clients sending every request straight to `vllm serve` (push).

## Code
| File | Role |
|---|---|
| `api.py` | HTTP API for submitting jobs and reading results (FastAPI, Redis, Prometheus metrics) |
| `store.py` | job and result storage |
| `worker.py` | admission gate and in-process vLLM engine (M4 schedule); `--budget-frac` sets the KV budget |
| `client.py`, `loadtest.py` | client and load generator (25 client threads by default) |
| `run.sh` | start / stop the service |

Shared code stays in the repo root and is imported (`config.py`, `engine.py`, `bench.py`).

## Experiments (run from anywhere; each script cd's to the repo root)
```bash
LEVELS="125 500 2000" IMAGES=2000 orchestrator/ramp.sh   # push vs pull, offered load x4 per level
orchestrator/limits.sh                                   # capacity search over --budget-frac
orchestrator/e2e.sh                                      # simple two-run comparison
docker/run.sh orchestrator/ramp.sh                       # same, in the pinned container
```
Results go to `results/<tag>/` at the repo root.

## Docs (`docs/`)
- `inference-approaches.md`: the two approaches, results, failure rate (Medium-ready; cover `img/cover.png`)
- `push-vs-pull-serving.md` and `push-vs-pull.html`: the full experiment write-up
- `make_charts.py`, `make_approach_chart.py`, `make_diagrams.py`, `make_cover.py`: generate everything in `docs/img/`
