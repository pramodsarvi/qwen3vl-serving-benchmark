# Qwen3-VL-4B serving benchmark

Measures the serving method that answers the most image–question pairs per second on one
NVIDIA RTX A6000 (48 GB), by computing each image once and reusing it from vLLM's prefix cache for its
5 questions. Throughput experiment: each job is one image + 5 questions, the GPU is kept
saturated, there is no latency budget. Uses vLLM's kernels as shipped (no kernel tuning) and
compares BF16 vs INT8 weights.

The full plan, phases and commands are in [PLAN.md](PLAN.md).

## Methods compared
| ID | Method |
|---|---|
| M1 | each question its own request; pair order grouped → interleaved → shuffled (online) |
| M2 | an image's 5 requests at the same moment (online) |
| M2b | 1 request, then the other 4 after its prefill (online) |
| M3 | 1 combined request, JSON answer (online) |
| M4 | in-process engine, images in order, question 1 then the other 4 (offline engine) |

Online requests carry the image as base64 JPEG and are sent from 25 client processes in parallel
(`--workers`), so the client never limits the server.

## Quick start (on the GPU machine)
```bash
./setup.sh                                   # add --with-int8 for INT8
python prepare_data.py --source virat:video:/data/VIRAT/videos_original:45000 ...   # see PLAN.md
python profile_run.py                        # optional: where GPU time goes
python sweep.py && python summarize.py       # compare M1-M4
```

Placeholders to replace in `config.py`: the 5 prompts.

## Push vs pull under load
```bash
LEVELS="125 500 2000" IMAGES=2000 orchestrator/ramp.sh  # HTTP clients (push) vs orchestrator (pull), load x4 per level
orchestrator/limits.sh                                  # orchestrator capacity search over its KV-cache budget
orchestrator/e2e.sh                                     # simple two-run comparison
```
Each run writes `results/<tag>/`: commit, code patch, settings, versions, per-second GPU and 5-second
vLLM samples. Write-ups with the measured results: `orchestrator/docs/push-vs-pull-serving.md` and
`blog/gpu-image-decoding.md` (charts: `orchestrator/docs/make_charts.py`, `blog/make_decode_charts.py`).

## Docker (reproducible runs)
```bash
docker/build.sh                              # image = code at the current commit + exact package lock
docker/run.sh orchestrator/ramp.sh                      # data/, results/ and the HF cache are mounted from the host
LEVELS="125 500" docker/run.sh orchestrator/ramp.sh     # script settings pass through as env vars
docker/run.sh dali/bin/python blog/decode/dali_bench.py
```
Needs the NVIDIA driver (>= 580, CUDA 13.0) and the NVIDIA Container Toolkit on the host.
`docker/requirements.lock` is the `uv pip freeze` of the tested environment (vLLM 0.34.0, torch 2.14.0).

Status: run on one RTX 6000 Ada (48 GB) with vLLM 0.34.0; results in the blog posts above.
