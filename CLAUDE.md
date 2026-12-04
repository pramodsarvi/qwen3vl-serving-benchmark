# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A benchmark harness (plain Python scripts, no package, no test suite) that finds which serving method gets the most camera frames/s through Qwen3-VL-30B-A3B on one RTX PRO 6000 while each frame's 5 answers meet a p95 latency budget. The core idea: compute each frame's image once and reuse it via vLLM's prefix cache. `PLAN.md` is the source of truth for phases, commands and open questions; tick its checkboxes as phases complete.

Status: scripts tested only against a mock server on a Mac; never run with real vLLM. Expect small fixes for the installed vLLM version on first GPU run (engine API, metric names, CLI flags). The mock server is not in the repo.

## Commands (on the GPU machine, Linux + CUDA 12.8+)

```bash
./setup.sh [--with-int8]                      # uv venv in .venv, vLLM, weights, results/env.txt
python serve.py [--variant fp8|int8|bf16] [--set k=v] [--print]   # vLLM server; --print shows the command only
python bench.py step --method M2b --rate 16 [--duration 120]       # one load step (online methods need serve.py running)
python bench.py step --method M4 --rate 16                         # offline in-process engine, no server
python bench.py confirm --method <winner> --rate <r>               # full dataset, resumable
python sweep.py [--methods M2b M3] [--variant int8] [--set k=v]    # max frames/s per method
python summarize.py                                                # results/compare-<tag>.md/.png
python profile_run.py ; ./tune_moe.sh ; VARIANT=int8 ./tune_moe.sh # profile + MoE kernel tuning
.venv-quant/bin/python quantize_int8.py ; python eval_quality.py fire|combined   # INT8 (own venv); quality checks
METHOD=<winner> ./tune_grid.sh                                     # Phase 6 settings grid
```

## Architecture

- **`config.py` is the single source of settings.** `ENGINE_ARGS` feeds both the online server (`serve_cmd()` turns it into `vllm serve` flags) and the offline engine (`engine.make_llm`), so online and offline methods are comparable. Every entry point accepts `--variant` and repeated `--set key=value` (values parsed as JSON) instead of editing the file. Keep new engine settings in `ENGINE_ARGS` so both paths get them; booleans map to bare flags, and `False` is only emitted for `enable_prefix_caching`.
- **Prompt layout is load-bearing:** every call is `[SYSTEM_PROMPT][image][question]`. Anything per-camera must go after the image or the prefix cache cannot reuse it. `PROMPTS`, `CAMERA_PERIOD_S`, `SLO_P95_S` are placeholders awaiting real values. `FIRE_PROMPT` indexes the fire question used by `eval_quality.py`; `COMBINED_PROMPT` (M3) is derived from `PROMPTS`.
- **`bench.py`**: camera simulator (rate × period cameras, frames from `data/manifest.csv`, cameras in a fixed shuffled order so sources mix, time order within a camera) plus methods M1, M2, M2b, M3 (OpenAI-compatible HTTP to the server) and M4 (`M4Worker`, in-process vLLM engine with micro-batching). Decoding stays outside the timed loop: M4's `Predecoder` decodes a step's frames before the clock starts (up to `--decode-gb`, then keeps decoding ahead on background threads; any decode that happens inside the timed loop is counted as `late_decodes` in the step record), and online steps build each frame's base64 JPEG payload the same way. Online requests always carry the image inline as a base64 data URL, never a file path (the server is started without `--allowed-local-media-path`); request bodies are pre-serialized around the image (`body_parts`) and sent with plain httpx, so the client is not the bottleneck. The server still decodes the JPEG per request, as in production. `Tracker` collects per-frame latency; records go to `results/results.jsonl`, with prefix-cache hit rate and prefill tokens from server/engine metrics.
- **`sweep.py`** runs each method in its own child process (`--_one`), with a fresh vLLM server for online methods, so caches and GPU memory never carry over. It doubles the rate until the budget is missed, then bisects, using fresh frames per step. It also checks the server log for vLLM's "Using default MoE config" warning and records `moe_check` rows.
- **MoE tuning**: `tune_moe.sh` writes GPU-specific configs to `moe_configs/`; `config.tuned_moe_env()` points vLLM at them through `VLLM_TUNED_CONFIG_FOLDER`.
- **`engine.py`**: shared offline helpers (LLM construction, chat templates, image loading, warmup, engine metrics) used by bench M4, profile_run and eval_quality.

Generated and ignored: `data/`, `models/` (INT8 output), `profiles/`, `results/`, `moe_configs/`, `.venv/`. `explainer.html` describes an earlier 10-prompt version and is out of date.
