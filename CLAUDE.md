# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A benchmark harness (plain Python scripts, no package, no test suite) that measures which serving method answers the most image–question pairs per second through Qwen3-VL-30B-A3B on one RTX PRO 6000, by computing each image once and reusing it via vLLM's prefix cache. It is a saturation throughput experiment: a job is one image + 5 questions, the GPU is kept full, and there is no latency budget and no camera/arrival model. `PLAN.md` is the source of truth for phases, commands and open questions; tick its checkboxes as phases complete.

Status: scripts tested only against a mock server on a Mac; never run with real vLLM. Expect small fixes for the installed vLLM version on first GPU run (engine API, metric names, CLI flags). The mock server is not in the repo.

## Commands (on the GPU machine, Linux + CUDA 12.8+)

```bash
./setup.sh [--with-int8]                      # uv venv in .venv, vLLM, weights, results/env.txt
python serve.py [--variant fp8|int8|bf16] [--set k=v] [--print]   # vLLM server; --print shows the command only
python bench.py run --method M1 --order interleave:512 --images 5000  # one run (online methods need serve.py)
python bench.py run --method M4 --images 5000                      # offline in-process engine, no server
python bench.py full --method <winner>                             # all images, resumable, answers saved
python sweep.py [--methods M1 M2b] [--orders ...] [--concurrency 256 512] [--variant int8] [--set k=v]
python summarize.py                                                # results/compare-<tag>.md/.png
python profile_run.py ; ./tune_moe.sh ; ./tune_gemm.sh             # profile; MoE and block-FP8 GEMM tuning
.venv-quant/bin/python quantize_int8.py ; python eval_quality.py fire|combined   # INT8 (own venv); quality checks
METHOD=<winner> ./tune_grid.sh                                     # Phase 6 settings grid
```

## Architecture

- **`config.py` is the single source of settings.** `ENGINE_ARGS` feeds both the online server (`serve_cmd()` turns it into `vllm serve` flags) and the offline engine (`engine.make_llm`), so online and offline methods are comparable. Every entry point accepts `--variant` and repeated `--set key=value` (values parsed as JSON) instead of editing the file. Keep new engine settings in `ENGINE_ARGS` so both paths get them; booleans map to bare flags, and `False` is only emitted for `enable_prefix_caching`.
- **Prompt layout is load-bearing:** every call is `[SYSTEM_PROMPT][image][question]`. Anything per-image must go after the image or the prefix cache cannot reuse it. `PROMPTS` are placeholders awaiting the real 5 questions. `FIRE_PROMPT` indexes the fire question used by `eval_quality.py`; `COMBINED_PROMPT` (M3) is derived from `PROMPTS`.
- **`bench.py`**: `run_once` submits N images (from `FramePool`, never reused within a process, so only the system prompt is pre-cached) at saturation, keeping `--concurrency` requests in flight. M1 submits each question as its own request in a pair order (`pair_order`: grouped, `interleave:D`, shuffled) to measure cache reuse vs reuse distance; M2/M2b/M3 keep an image's questions together; M4 (`M4Worker`) drives the in-process vLLM `LLMEngine` with `add_request`/`step`, priming question 1 and fanning out the other 4 on its first output. Records go to `results/results.jsonl` with pairs/s, prefix-cache hit rate and prefill tokens per image from server/engine counters (vLLM does its own cache eviction; nothing here manages a cache).
- **Images are prepared before the clock starts** by `Predecoder` (background threads, first-use order, kept until last use, budget `--decode-gb`): decoded PIL images for M4, base64 JPEG payloads for online methods. Anything prepared inside the timed run is reported as `late_prepared`. Online requests always carry the image inline as a base64 data URL, never a file path (the server is started without `--allowed-local-media-path`); request bodies are pre-serialized around the image (`body_parts`) and sent with plain httpx, so the client is not the bottleneck.
- **`sweep.py`** runs each method in its own child process (`--_one`), with a fresh vLLM server for online methods (own process group, cleaned up on Ctrl-C/SIGTERM/SIGHUP, exit code 128+signal), over every M1 order and every `--concurrency` value. It also reads the server log for vLLM's "Using default MoE config" and "Using default W8A8 Block FP8 kernel config" warnings and records `moe_tuned` / `gemm_tuned` (`n/a` = the Triton block-FP8 kernel was not used).
- **Kernel tuning**: `tune_moe.sh` writes GPU-specific configs to `moe_configs/`; `config.tuned_moe_env()` points vLLM at them through `VLLM_TUNED_CONFIG_FOLDER`. vLLM reads block-FP8 GEMM configs only from its own install folder, so `tune_gemm.sh` reads the FP8 dense layer shapes from the checkpoint (vLLM's tuner hard-codes DeepSeek-V3 shapes), tunes a patched copy of the tuner, and copies the results there (copies in `gemm_configs/`; reinstalling vLLM removes them).
- **`engine.py`**: shared offline helpers (LLM construction, chat templates, image loading, warmup, engine metrics) used by bench M4, profile_run and eval_quality.

Generated and ignored: `data/`, `models/` (INT8 output), `profiles/`, `results/`, `moe_configs/`, `gemm_configs/`, `vllm-src*/`, `.venv/`. `explainer.html` describes an earlier 10-prompt camera version and is out of date.
