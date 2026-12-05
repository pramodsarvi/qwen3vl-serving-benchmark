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

Status: scripts are tested against a mock server; not yet run on the GPU.
