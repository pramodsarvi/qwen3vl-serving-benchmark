# Qwen3-VL-30B-A3B serving benchmark

Finds the serving method that handles the most camera frames per second on one
NVIDIA RTX PRO 6000 while each frame's answers (5 prompts per frame) stay within a latency budget,
by computing each image once and reusing it from vLLM's prefix cache. Also covers MoE kernel tuning
and FP8 vs INT8 weights.

The full plan, phases and commands are in [PLAN.md](PLAN.md).

## Methods compared
| ID | Method |
|---|---|
| M1 | 5 independent calls per frame (online) |
| M2 | 5 calls at the same moment (online) |
| M2b | 1 call, then the other 4 after its prefill (online) |
| M3 | 1 combined call, JSON answer (online) |
| M4 | in-process micro-batch worker (offline engine) |

## Quick start (on the GPU machine)
```bash
./setup.sh                                   # add --with-int8 for INT8
python prepare_data.py --source virat:video:/data/VIRAT/videos_original:45000 ...   # see PLAN.md
python profile_run.py && ./tune_moe.sh       # profile, tune MoE kernels
python sweep.py && python summarize.py       # compare M1-M4
```

Placeholders to replace in `config.py`: the 5 prompts, `CAMERA_PERIOD_S`, `SLO_P95_S`.

Status: scripts are written and tested against a mock server; not yet run on the GPU.
