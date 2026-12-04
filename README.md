# Qwen3-VL-30B-A3B serving benchmark

Measures the serving method that answers the most image–question pairs per second on one
NVIDIA RTX PRO 6000, by computing each image once and reusing it from vLLM's prefix cache for its
5 questions. Throughput experiment: each job is one image + 5 questions, the GPU is kept
saturated, there is no latency budget. Also covers MoE and dense GEMM kernel tuning and FP8 vs
INT8 weights.

The full plan, phases and commands are in [PLAN.md](PLAN.md).

## Methods compared
| ID | Method |
|---|---|
| M1 | each question its own request; pair order grouped → interleaved → shuffled (online) |
| M2 | an image's 5 requests at the same moment (online) |
| M2b | 1 request, then the other 4 after its prefill (online) |
| M3 | 1 combined request, JSON answer (online) |
| M4 | in-process engine, images in order, question 1 then the other 4 (offline engine) |

Online requests carry the image as base64 JPEG.

## Quick start (on the GPU machine)
```bash
./setup.sh                                   # add --with-int8 for INT8
python prepare_data.py --source virat:video:/data/VIRAT/videos_original:45000 ...   # see PLAN.md
python profile_run.py && ./tune_moe.sh       # profile, tune MoE kernels (./tune_gemm.sh if needed)
python sweep.py && python summarize.py       # compare M1-M4
```

Placeholders to replace in `config.py`: the 5 prompts.

Status: scripts are tested against a mock server; not yet run on the GPU.
