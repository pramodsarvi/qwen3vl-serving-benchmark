# Qwen3-VL-30B-A3B serving plan: maximum throughput with the image prefix cache

## 1. Goal
Find the serving method that answers the most image–question pairs per second on one
NVIDIA RTX PRO 6000 (96 GB) by computing each image **once** and reusing it from vLLM's prefix
cache for all 5 of its questions. This is a throughput experiment: images are submitted as jobs
(one image + 5 questions), the GPU is kept saturated, and there is no latency budget. Then tune
the winner's kernels (MoE, dense GEMM) and weight format (FP8 vs INT8).

**Deliverable:** a measured comparison of the serving methods (pairs/s, cache hit rate, prefill
tokens per image), how cache reuse falls as an image's questions are spread apart, and the
winning configuration.

## 2. Scenario
| Item | Value |
|---|---|
| Model | Qwen/Qwen3-VL-30B-A3B-Instruct (MoE: 30B total, ~3B active; 128 experts, top-8) |
| Weight formats | FP8 (default, official checkpoint), INT8 W8A8 (made locally), BF16 (reference) |
| Engine | vLLM (recent release with Blackwell / CUDA 12.8+ support) |
| GPU | 1 × RTX PRO 6000, 96 GB |
| Input | still images only (frames extracted from the datasets); no video input to the model |
| Job | one image with its 5 questions, submitted as fast as vLLM accepts (saturation) |
| Requests | image inline as base64 JPEG, never a file path |
| Dataset | 100K images → 500K image–question pairs |

## 3. Open questions
| # | Question | Why it matters | Placeholder in `config.py` |
|---|---|---|---|
| Q1 | Same 5 questions for every image? | shared prefix layout | same for all |
| Q2 | The real 5 questions | answer length drives throughput | `PROMPTS` (incl. fire/smoke) |

## 4. Key ideas
- **Shared prefix:** every call is `[system prompt] [image] [question]`. Anything that varies
  per image goes **after** the image, or the cache can't reuse the image.
- **What the cache keeps:** vLLM's prefix cache evicts least-recently-used blocks when KV memory
  is full. Every run uses images no earlier run used, so only the shared system prompt is already
  cached; image prefills are what is kept or evicted. Measured by `prefill tokens per image`
  (≈ one image + 5 questions means the image was computed once).
- **Reuse distance decides reuse:** an image's questions that arrive far apart (other images in
  between) find it evicted. M1 measures this with pair orders from grouped to shuffled.
- **KV cache capacity:** ~48 KB/token (FP8 KV) and ~60 GB free → ~1,300 images cached at once.
- **Continuous batching** inside vLLM does GPU-level batching in every method.
- **One GPU:** expert parallelism does not apply; with more GPUs, run one model copy per GPU.
- **Speculative decoding:** little expected gain at saturation (busy GPU, short answers,
  prefill-heavy); tested once as an n-gram option in Phase 6.

## 5. Methods compared
| ID | Method | Path | How a job's 5 questions reach the GPU | Image computed per job (expected) |
|---|---|---|---|---|
| M1 | Independent pairs | online | each question its own request; all pairs submitted in a chosen order | 1× (grouped) → up to 5× (shuffled) |
| M2 | Grouped calls | online | 5 requests at the same moment | 1–5×, measured |
| M2b | Prime then fan out | online | 1 request; the other 4 when its first token arrives | ~1× |
| M3 | Combined call | online | 1 request with all 5 questions, JSON answer | exactly 1× |
| M4 | Organised schedule | offline (in-process) | images in order; question 1 first, the other 4 after its prefill | ~1× |

M1 pair orders: `grouped` (an image's 5 pairs back to back), `interleave:D` (question 1 for D
images, then question 2 for the same D, …), `shuffled`. M2–M4 always keep an image's questions
together, so the order of jobs does not change their reuse.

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
- [ ] Benchmark set, 100K images (still frames extracted from the videos and sequences):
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

### Phase 2 — Profile and kernel tuning (~1.5–3 h)
The fused-MoE kernels do most of the compute (128 experts, ~3B active). vLLM picks their tile
sizes from per-GPU config files; a new GPU like the PRO 6000 usually has none, so vLLM falls
back to generic settings and logs "Using default MoE config". The dense FP8 layers (attention
projections) may use a Triton block-FP8 kernel with the same kind of per-GPU configs
("Using default W8A8 Block FP8 kernel config"), or another backend that needs no tuning.
- [x] Scripts: `profile_run.py` (GPU time by category), `tune_moe.sh`, `tune_gemm.sh`.
- [ ] Baseline: `python profile_run.py` → note the MoE and Dense GEMM shares.
- [ ] Tune FP8 MoE: `./tune_moe.sh` → `moe_configs/E=128,N=768,device_name=...,dtype=fp8_w8a8...json`
      (searches tile sizes for batch sizes 1–16384; ~30–90 min; GPU otherwise idle).
- [ ] Dense GEMM: only if the server log has "Using default W8A8 Block FP8 kernel config" and
      Dense GEMM is a meaningful share: `./tune_gemm.sh` (reads the FP8 layer shapes from the
      checkpoint, tunes them, installs the configs into vLLM's own config folder).
- [ ] Verify: the sweep records "MoE tuned" and "GEMM tuned" per method (n/a = kernel not used).
- [ ] Re-profile; keep a tuned config only if the share / throughput improves.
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
- [x] Prompt layout: system → image → question; placeholders for the 5 questions.
- [x] Jobs: one image + 5 questions; saturation with `--concurrency` requests in flight;
      fresh images per run; images prepared before the clock starts (`--decode-gb`).
- [x] Methods M1 (pair orders), M2, M2b, M3 (online, base64 images) and M4 (in-process) in `bench.py`.
- [x] Metrics: pairs/s, images/s, prefix-cache hit rate, prefill tokens per image, output
      tokens per image, job latency (information only), errors, JSON failures (M3), late images.
- [x] `sweep.py`: per method in its own process with a fresh server; every M1 order and every
      concurrency level. `summarize.py`: table + chart.
- [x] Tested on a Mac against a mock server. Not yet run with vLLM.

### Phase 5 — Method comparison (~2–3 h, unattended)
- [ ] `python sweep.py` (all methods, M1 in every order, FP8, tuned kernels) → `python summarize.py`
- [ ] Check saturation once: `python sweep.py --methods M2b --concurrency 256 512 1024`
      (throughput should level off; use the smallest level that reaches it).
- [ ] `python sweep.py --variant int8` → compare with FP8.
- [ ] Output: `results/compare-<tag>.md` / `.png`, raw `results/results.jsonl`.

### Phase 6 — Tune the winner (~1–1.5 h)
- [x] Script: `tune_grid.sh` (async scheduling, prefill chunk size, max sequences, image size
      cap, n-gram speculative decoding).
- [ ] `METHOD=<winner> ./tune_grid.sh`; adopt settings that raise pairs/s.
- [ ] Optional later: NVFP4 weights (Blackwell FP4) as another variant, with a quality check.

### Phase 7 — Quality checks (~30 min)
- [x] Script: `eval_quality.py`.
- [ ] Fire: `python eval_quality.py fire` (detection rate, false alarms on look-alikes);
      repeat with `--variant int8` and with `--combined` if M3 wins.
- [ ] M3: `python eval_quality.py combined` (JSON failures, agreement with separate answers).
- [ ] Any setting that changes answers (image size, INT8) is rechecked before adoption.

### Phase 8 — Full run (~1.5 h at an assumed ~100 pairs/s)
- [ ] `python bench.py full --method <winner>` on all 100K images
      (resumable; answers in `results/full-*/answers.jsonl`).
- [ ] Confirm stable throughput, cache reuse as in the sweep, no memory growth, no errors.

### Phase 9 — Decision
- [ ] Recommendation: method, weight format, settings, pairs/s per GPU, GPUs needed for the
      target volume, and how close together an image's questions must arrive to reuse its prefill.

## 7. Timeline
| Phase | Time | Attended? |
|---|---|---|
| 0 Environment | 30–45 min | yes |
| 1 Data | 2–4 h | start downloads, then unattended |
| 2 Profile + MoE / GEMM tuning | 1.5–3 h | mostly unattended |
| 3 INT8 quantization + its MoE tuning | 1–2 h | unattended |
| 5 Method comparison (FP8 + INT8) | 3–5 h | unattended (overnight) |
| 6 Tuning | 1–1.5 h | unattended |
| 7 Quality checks | ~30 min | review results |
| 8 Full run | ~1.5 h | unattended |
| **Total** | **~11–17 h over 1–2 days** | |

## 8. Success criteria
- Each method's saturation throughput (pairs/s) is measured, for FP8 and INT8.
- The winner computes the image ≈ once per job (prefill tokens per image ≈ one image + 5 questions).
- M1's hit rate and throughput are measured from grouped to shuffled order.
- MoE kernels run with tuned configs, and dense GEMMs tuned or confirmed not to need it.
- Fire detection and false-alarm rates are reported for the chosen format and settings.
- The full run holds throughput for 100K images without errors.

## 9. Risks and mitigations
| Risk | Mitigation |
|---|---|
| vLLM API differences (engine API, metrics, flags) | pin the version; fix on first run |
| MoE tuner can't parse the VL config | `tune_moe.sh` retries with the text model (same MoE shapes) |
| INT8 experts not quantized (fused expert tensors) | script counts expert layers and warns |
| INT8 accuracy loss | Phase 7 checks; FP8 stays default |
| Simultaneous prompts don't share the cache (M2) | M2b and M3 cover this |
| Client-side preparation in the timed run | images prepared before the start; `late_prepared` reported |
| Answer length differs between methods (M3) | output tokens per frame reported |
| Dataset sites unavailable / licences | mirrors; internal benchmarking only |
| Out of memory at high load | lower `max_num_seqs` via `--set` |

## 10. Files
| File | Purpose |
|---|---|
| `config.py` | model variants, engine settings, prompts, defaults |
| `serve.py` | starts vLLM with the same settings as the offline engine |
| `engine.py` | in-process engine helpers |
| `bench.py` | saturation runs of methods M1–M4 (M1 pair orders), or a full run |
| `sweep.py`, `summarize.py` | every method and M1 order; comparison table and chart |
| `prepare_data.py` | benchmark frames and fire quality set |
| `profile_run.py`, `tune_moe.sh`, `tune_gemm.sh` | GPU time breakdown; MoE and block-FP8 GEMM kernel tuning |
| `quantize_int8.py` | INT8 W8A8 model |
| `tune_grid.sh` | Phase 6 settings grid |
| `eval_quality.py` | fire detection and M3 answer checks |
| `setup.sh` | environment |
| `explainer.html` | explainer of online vs offline serving (earlier 10-prompt camera version; out of date) |
