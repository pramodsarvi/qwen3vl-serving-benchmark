# Qwen3-VL-30B-A3B serving plan: max frames per GPU with near-real-time results

## 1. Goal
Find the serving method that processes the most camera frames per second on one
NVIDIA RTX PRO 6000 (96 GB) while each frame's answers are ready within a latency budget,
by computing each frame's image **once** and reusing it for all of that frame's prompts
(maximum prefix-cache hits, minimum repeated prefill). Then tune the winner's kernels
(MoE) and weight format (FP8 vs INT8).

**Deliverable:** a measured comparison of the serving methods, the winning configuration,
and how many cameras one GPU can handle.

## 2. Scenario
| Item | Value |
|---|---|
| Model | Qwen/Qwen3-VL-30B-A3B-Instruct (MoE: 30B total, ~3B active; 128 experts, top-8) |
| Weight formats | FP8 (default, official checkpoint), INT8 W8A8 (made locally), BF16 (reference) |
| Engine | vLLM (recent release with Blackwell / CUDA 12.8+ support) |
| GPU | 1 × RTX PRO 6000, 96 GB |
| Sources | hundreds of cameras sending frames (not continuous video) |
| Prompts | 5 per frame |
| Requirement | near-real-time: results within a few seconds of a frame arriving |
| Dataset | 100K frames → 500K image–prompt pairs |

## 3. Open questions
| # | Question | Why it matters | Placeholder in `config.py` |
|---|---|---|---|
| Q1 | Peak frame arrival rate across all cameras? | load range; camera capacity | sweep 4 → 256 frames/s |
| Q2 | Latency budget per frame (all 5 answers)? | defines "keeps up" | `SLO_P95_S = 5.0` |
| Q3 | Same 5 prompts for every camera? | shared prefix layout | same for all |
| Q4 | The real 5 prompts | answer length drives throughput | `PROMPTS` (incl. fire/smoke) |
| Q5 | Seconds between frames per camera | frames/s → cameras per GPU | `CAMERA_PERIOD_S = 10` |

## 4. Key ideas
- **Shared prefix:** every call is `[system prompt] [image] [question]`. Anything that varies
  per camera goes **after** the image, or the cache can't reuse the image.
- **Timing decides reuse:** prompts spread out in time lose the cache; prompts sent at the
  same instant may all compute the image before it is cached; prime-then-fan-out should reuse
  reliably. Measured, not assumed.
- **KV cache capacity:** ~48 KB/token (FP8 KV) and ~60 GB free → ~1,300 images cached at once.
- **Continuous batching** inside vLLM does GPU-level batching in every method.
- **One GPU:** expert parallelism does not apply; with more GPUs, run one model copy per GPU
  (data parallel). PRO 6000 cards use PCIe, which makes expert parallelism slow.
- **Speculative decoding:** little expected gain at peak load (busy GPU, short answers,
  prefill-heavy); tested once as an n-gram option in Phase 6.

## 5. Methods compared
| ID | Method | Path | How a frame's 5 prompts reach the GPU | Image computed per frame (expected) |
|---|---|---|---|---|
| M1 | Independent calls | online | 5 prompt services, each polling its own queue every 1 s | up to 5× |
| M2 | Grouped calls | online | 5 calls at the same moment | 1–5×, measured |
| M2b | Prime then fan out | online | 1 call; the other 4 when its first token arrives | ~1× |
| M3 | Combined call | online | 1 call with all 5 questions, JSON answer | exactly 1× |
| M4 | Micro-batch worker | offline (in-process) | frames collected ≤ 0.5 s; prompt 1 first, other 4 after prefill | ~1×, + window |

## 6. Phases and commands

### Phase 0 — Environment (~30–45 min)
- [x] Script: `setup.sh` (venv, vLLM, ffmpeg, FP8 weights, versions to `results/env.txt`)
- [ ] Run `./setup.sh` (add `--with-int8` for Phase 3), then pin the vLLM version that works.
- [ ] Smoke test: `python serve.py`, one request.

### Phase 1 — Data (~2–4 h, mostly downloads)
Downloads are manual (each dataset has its own agreement page). Licences are research /
non-commercial: fine for internal benchmarking, check before commercial use.
- [x] Script: `prepare_data.py` (multi-source quotas, ffmpeg sampling, parallel resize ≤ 1280 px,
      `data/manifest.csv`, fire quality set). Tested on synthetic sources.
- [ ] Benchmark set, 100K frames: each video / sequence becomes one simulated camera.
```bash
python prepare_data.py \
  --source virat:video:/data/VIRAT/videos_original:45000 \
  --source detrac:frames:/data/UA-DETRAC/Insight-MVT_Annotation_Train:45000 \
  --source ucf_fire:video:/data/UCF-Crime/Arson:2500 \
  --source ucf_expl:video:/data/UCF-Crime/Explosion:2500 \
  --source dfire:images:/data/D-Fire/train/images:5000
```
- [ ] Fire quality set, ~500 images in `fire/ smoke/ none/` (incl. look-alikes):
      `python prepare_data.py --quality /data/fire_quality`

### Phase 2 — Profile and MoE kernel tuning (~1.5–2.5 h)
The fused-MoE kernels do most of the compute (128 experts, ~3B active). vLLM picks their tile
sizes from per-GPU config files; a new GPU like the PRO 6000 usually has none, so vLLM falls
back to generic settings and logs "Using default MoE config".
- [x] Scripts: `profile_run.py` (GPU time by category), `tune_moe.sh` (per weight format).
- [ ] Baseline: `python profile_run.py` → note the MoE share.
- [ ] Tune FP8: `./tune_moe.sh` → `moe_configs/E=128,N=768,device_name=...,dtype=fp8_w8a8...json`
      (searches tile sizes for batch sizes 1–16384; ~30–90 min; GPU otherwise idle).
- [ ] Verify: the server log no longer says "Using default MoE config"
      (the sweep records this per method: column "MoE tuned").
- [ ] Re-profile; keep the tuned config only if the MoE share / throughput improves.
- [ ] After Phase 3: `VARIANT=int8 ./tune_moe.sh` (if this vLLM's tuner supports `int8_w8a8`;
      the script says so if not).

### Phase 3 — INT8 quantization (~1–1.5 h)
On Blackwell, INT8 and FP8 tensor cores have the same peak rate and FP8 usually keeps
accuracy better, so INT8 is a measured comparison, not an expected speed-up. It also makes the
result portable to GPUs without FP8 (e.g. Ampere).
- [x] Script: `quantize_int8.py` (llm-compressor, W8A8: INT8 weights per channel, INT8
      activations per token, no calibration data; vision encoder, lm_head and MoE router kept BF16).
- [ ] `./setup.sh --with-int8`, then `.venv-quant/bin/python quantize_int8.py` (~70 GB CPU RAM, ~65 GB disk).
- [ ] Check the script's "expert Linear layers found" line: 0 means experts stayed BF16 →
      upgrade llm-compressor / transformers first.
- [ ] Tune its MoE kernels (Phase 2 last step), profile it (`--variant int8`).
- [ ] Compare in Phase 5 (`--variant int8`) and in Phase 7 (quality).

### Phase 4 — Benchmark code
- [x] Shared settings for server and offline engine (`config.py`, `serve.py`, `--set` overrides).
- [x] Prompt layout: system → image → question; placeholders for the 5 prompts.
- [x] Camera simulator: rate × period cameras, frames in time order, staggered.
- [x] Methods M1, M2, M2b, M3 (online) and M4 (in-process worker) in `bench.py`.
- [x] Metrics: frames/s, pairs/s, p50/p95/p99 per frame, prefix-cache hit rate, prefill tokens
      per frame, output tokens per frame, errors, JSON failures (M3).
- [x] Long runs: progress line every minute, abort when overloaded, resumable confirmation run
      with answers saved to JSONL.
- [x] `sweep.py`: per method in its own process with a fresh server; doubles the rate until the
      budget is missed, then bisects. `summarize.py`: table + chart.
- [x] Tested on a Mac against a mock server (scheduling, methods, metrics, search, summary).
      Not yet run with vLLM: expect small fixes for the installed version on first run.

### Phase 5 — Method comparison (~2–3.5 h, unattended)
- [ ] `python sweep.py` (all methods, FP8, tuned MoE) → `python summarize.py`
- [ ] `python sweep.py --variant int8` → compare with FP8.
- [ ] Output: `results/compare-<tag>.md` / `.png`, raw `results/results.jsonl`.

### Phase 6 — Tune the winner (~1–1.5 h)
- [x] Script: `tune_grid.sh` (async scheduling, prefill chunk size, max sequences, image size
      cap, n-gram speculative decoding).
- [ ] `METHOD=<winner> ./tune_grid.sh`; adopt settings that raise max frames/s.
- [ ] Optional later: NVFP4 weights (Blackwell FP4) as another variant, with a quality check.

### Phase 7 — Quality checks (~30 min)
- [x] Script: `eval_quality.py`.
- [ ] Fire: `python eval_quality.py fire` (detection rate, false alarms on look-alikes);
      repeat with `--variant int8` and with `--combined` if M3 wins.
- [ ] M3: `python eval_quality.py combined` (JSON failures, agreement with separate answers).
- [ ] Any setting that changes answers (image size, INT8) is rechecked before adoption.

### Phase 8 — Confirmation run (~1.5 h at an assumed ~100 pairs/s)
- [ ] `python bench.py confirm --method <winner> --rate <target>` on all 100K frames
      (resumable; answers in `results/confirm-*/answers.jsonl`).
- [ ] Confirm stable throughput, p95 within budget, no memory growth, no errors.

### Phase 9 — Decision and production design
- [ ] Recommendation: method, weight format, settings, frames/s, cameras per GPU, GPUs needed.
- [ ] Production pipeline: ingest (skip unchanged frames, resize) → queue (live priority) →
      worker with the winning method → vLLM → results; chunk-level tracking in Postgres,
      answers in object storage; one model copy per GPU when scaling out.

## 7. Timeline
| Phase | Time | Attended? |
|---|---|---|
| 0 Environment | 30–45 min | yes |
| 1 Data | 2–4 h | start downloads, then unattended |
| 2 Profile + MoE tuning | 1.5–2.5 h | mostly unattended |
| 3 INT8 quantization + its MoE tuning | 1–2 h | unattended |
| 5 Method comparison (FP8 + INT8) | 3–5 h | unattended (overnight) |
| 6 Tuning | 1–1.5 h | unattended |
| 7 Quality checks | ~30 min | review results |
| 8 Confirmation run | ~1.5 h | unattended |
| **Total** | **~11–17 h over 1–2 days** | |

## 8. Success criteria
- Each method's max frames/s within the latency budget is measured, for FP8 and INT8.
- The winner computes the image ≈ once per frame (prefill tokens per frame ≈ one image + 5 questions).
- MoE kernels run with tuned configs (no "default MoE config" warning) for the chosen format.
- Fire detection and false-alarm rates are reported for the chosen format and settings.
- The confirmation run holds throughput and latency for 100K frames without errors.

## 9. Risks and mitigations
| Risk | Mitigation |
|---|---|
| vLLM API differences (engine API, metrics, flags) | pin the version; fix on first run |
| MoE tuner can't parse the VL config | `tune_moe.sh` retries with the text model (same MoE shapes) |
| INT8 experts not quantized (fused expert tensors) | script counts expert layers and warns |
| INT8 accuracy loss | Phase 7 checks; FP8 stays default |
| Simultaneous prompts don't share the cache (M2) | M2b and M3 cover this |
| Answer length differs between methods (M3) | output tokens per frame reported |
| Dataset sites unavailable / licences | mirrors; internal benchmarking only |
| Out of memory at high load | lower `max_num_seqs` via `--set` |

## 10. Files
| File | Purpose |
|---|---|
| `config.py` | model variants, engine settings, prompts, defaults |
| `serve.py` | starts vLLM with the same settings as the offline engine |
| `engine.py` | in-process engine helpers |
| `bench.py` | camera simulator, methods M1–M4, one step or a confirmation run |
| `sweep.py`, `summarize.py` | max frames/s per method; comparison table and chart |
| `prepare_data.py` | benchmark frames and fire quality set |
| `profile_run.py`, `tune_moe.sh` | GPU time breakdown; MoE kernel tuning |
| `quantize_int8.py` | INT8 W8A8 model |
| `tune_grid.sh` | Phase 6 settings grid |
| `eval_quality.py` | fire detection and M3 answer checks |
| `setup.sh` | environment |
| `explainer.html` | explainer of online vs offline serving (earlier 10-prompt version) |
