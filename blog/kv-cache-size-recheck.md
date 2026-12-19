# Does a bigger KV cache change the results? A re-check on RTX PRO 4500 Blackwell

Date: 2026-12-19. Raw data: `results/results.jsonl` (tags `kv-base`, `kv-smoke`, `kvt-bf16`, `kvt-fp8`, `kvt-fp8-1600`), logs in `results/logs/`.

## Question

The earlier results were measured with a KV pool of about 240k tokens (about 220 images) on a 48 GB RTX 6000 Ada. Two suggestions came in:

1. Raise the KV pool, and read vLLM's startup line "Maximum concurrency for N tokens per request" using a realistic per-request context instead of 128k or 256k.
2. Use a smaller weight format (NVFP4 was suggested) to free memory for KV.

The check: do the conclusions (M2b/M4 fastest, M3 not competitive, M1 only competitive when its reuse distance fits the cache) still hold with a larger pool?

## Setup and what differs from the original runs

| | Original blog | This re-check |
|---|---|---|
| GPU | RTX 6000 Ada, 48 GB | RTX PRO 4500 Blackwell, 32 GB (sm_120) |
| vLLM | 0.34.0 | 0.34.0 (same pin) |
| Model | Qwen3-VL-4B-Instruct, BF16 weights | same |
| Images | camera/fire sets | 5,000 COCO test2017 frames (100 pseudo-cameras), 2,000 per run |
| Questions per image | 5 (as described in the blog) | **10** (what `config.py` currently has; runs log `questions: 10`) |
| Attention backend | vLLM default | **Triton** (see below) |
| Concurrency | | 512 in flight, 25 client workers |

Methods run: M1 (`interleave:128`, `interleave:512`), M2b, M4. **M2 and M3 were not re-run**, so their conclusions are not re-verified here.

### Environment workarounds (needed for fp8 KV on this GPU)

On Blackwell, fp8 KV makes vLLM pick FlashInfer, which compiles kernels at start-up. The machine has no `nvcc`; the pip `nvcc` (13.5) was newer than torch's CUDA 13.0 headers, and after matching it to 13.0.88 `ptxas` still disagreed. Rather than keep fighting the JIT, the runs use `VLLM_USE_FLASHINFER_SAMPLER=0` and `--attention-backend TRITON_ATTN`.

Because Triton is not the default backend, the earlier default-backend baseline (`kv-base`) is not comparable to the fp8 runs. A **bf16-KV control on Triton (`kvt-bf16`)** was run with identical settings, and all comparisons below are against it. The venv's `nvidia-cuda-nvcc` was changed from 13.5.79 to 13.0.88 along the way; nothing else was modified.

`gpu_memory_utilization` was 0.90 (not the 0.92 default) because another process held about 2.3 GB at the start.

## Configurations

| Tag | KV dtype | `gpu_memory_utilization` | `max_model_len` |
|---|---|---|---|
| `kvt-bf16` (control) | bf16 (`auto`) | 0.90 | 8192 |
| `kvt-fp8` | fp8 | 0.90 | 8192 |
| `kvt-fp8-1600` | fp8 | 0.93 | 1600 |

## Results

2,000 images per run, 0 errors in every run.

| Config | KV pool (tokens) | "Max concurrency" in log | M1 `interleave:128` | M1 `interleave:512` | M2b | M4 |
|---|---|---|---|---|---|---|
| bf16 KV | 121,856 | 14.88x (at 8,192) | 79.0 pairs/s | 43.2 pairs/s | 127.2 pairs/s | 123.9 pairs/s |
| fp8 KV | 245,760 | 30.00x (at 8,192) | 76.0 pairs/s | 63.4 pairs/s | 131.8 pairs/s | 126.8 pairs/s |
| fp8 KV, ctx 1600, 0.93 | 259,071 | 161.92x (at 1,600) | 75.8 pairs/s | 65.0 pairs/s | 132.3 pairs/s | 128.0 pairs/s |

Prefix-cache hit rate and prefill tokens per image:

| Config | M1 d=128 hit / prefill per image | M1 d=512 hit / prefill per image | M2b | M4 |
|---|---|---|---|---|
| bf16 KV | 76.4% / 747 | **42.7% / 1,797** | 76.6% / 738 | 76.6% / 738 |
| fp8 KV | 76.5% / 743 | **74.5% / 799** | 76.6% / 738 | 76.6% / 738 |
| fp8 KV, ctx 1600 | 76.4% / 746 | **75.1% / 781** | 76.6% / 738 | 76.6% / 738 |

(The first `kvt-bf16` M1 `interleave:128` attempt, 76.28 pairs/s, was interrupted and re-run; the table uses the re-run, 78.97.)

For reference, the first baseline on the default attention backend (`kv-base`, bf16 KV, 121,856-token pool) gave 65.95 / 39.58 / 104.78 / 103.55 pairs/s for M1 d=128 / M1 d=512 / M2b / M4. The Triton backend is faster than the default on this card, which is why it must not be mixed with the fp8 numbers.

Smoke test (`kv-smoke`: fp8 KV, Triton, 300 images, M1 d=128 only): 245,760-token pool, 72.97 pairs/s, hit 75.9%. It confirmed fp8 KV doubles the pool and was superseded by the full runs.

## What the results say

1. **A bigger pool repairs M1 at long reuse distance, and only there.** At distance 512 the bf16 pool thrashes (hit rate 43%, the image is prefilled about 2.4 times per job: 1,797 prefill tokens per image against about 740 ideal). With the pool doubled, the hit rate is 75% and prefill per image is about 790, so images are computed about once. Throughput rises about 47% (43.2 to 63.4) and about 50% with the extra context/memory tweaks (65.0). At distance 128 the working set already fit, so nothing moves.
2. **The method ranking still holds.** M2b and M4 are the fastest, within about 3% of each other in every config. M1 at distance 128 is about 40% slower than M2b/M4, and M1 at distance 512 with the large pool is still about half their rate. M1 can recover its cache hits when the pool is big enough, but it does not overtake the methods that keep an image's questions together.
3. **M2b and M4 gain only 3–4% from fp8 KV (127.2 to 131.8; 123.9 to 126.8).** They already computed each image once, so pool size never limited them. This is within what run-to-run noise could produce; there is one run per cell here, so do not read it as a measured speed-up.
4. **The "maximum concurrency" log line is not a capacity measure.** It is pool tokens divided by `max_model_len`. Lowering `max_model_len` from 8192 to 1600 moves it from 30x to 162x, while the pool itself grew only 5% (245,760 to 259,071, from the extra 0.03 of memory). A realistic per-request context is about 1.5k tokens (about 900 image tokens, about 60 for system prompt and question, up to 512 output), so 1,600 is a reasonable value, but it changes what the log prints, not what the server can hold.
5. **Hit rate stays at about 76.6% for M2b/M4/M1-d128 in every config.** With 10 questions per image and one prefill, the ceiling is set by the prompt layout, not the pool.

## Ways to get a bigger pool, and what they are worth

| Lever | Effect on KV tokens | Status |
|---|---|---|
| fp8 KV cache | about 2x (measured: 121,856 to 245,760) | measured; quality not yet checked |
| `gpu_memory_utilization` 0.90 to 0.93 | about 5% here (measured) | measured |
| INT8 / FP8 weights | frees about 4–5 GB, estimated +28–35k tokens | not run |
| NVFP4 weights | frees about 6–7 GB, estimated +45k tokens; needs Blackwell (works on this GPU, not on Ada) | not run; would need an accuracy check |
| Lower `max_model_len` | none (changes the log figure only) | measured |

With only about 9 GB of weights, weight quantization buys much less KV than fp8 KV does. On the original 48 GB card the pool was already about 240k tokens in bf16; fp8 KV there would give roughly 480k.

## Limitations

- **Different hardware.** This is a 32 GB Blackwell card, not the 48 GB Ada card, so absolute numbers do not compare to the original blog. Only the within-report comparisons are valid.
- **Single run per cell.** There is no variance estimate, so differences of a few percent (notably fp8 KV on M2b/M4) are not established.
- **Triton attention backend**, chosen to avoid the FlashInfer JIT failure. Default-backend results may differ (`kv-base` shows the default is slower here).
- **10 questions per image**, not the 5 the blog describes.
- **COCO images**, not camera frames. Cache behavior depends on token counts and reuse distance, so this should not matter for the cache effects, but output content and token counts differ from real camera data.
- **M2 and M3 not re-run. NVFP4 and INT8 not tested.**
- **No quality check on fp8 KV.** `eval_quality.py` needs the fire/smoke quality set, which is not on this machine.

## Reproduce

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
A="--methods M1 M2b M4 --orders interleave:128 interleave:512 --images 2000 --set attention_backend=TRITON_ATTN"
python sweep.py $A --set gpu_memory_utilization=0.90 --tag kvt-bf16
python sweep.py $A --set gpu_memory_utilization=0.90 --set kv_cache_dtype=fp8 --tag kvt-fp8
python sweep.py $A --set gpu_memory_utilization=0.93 --set kv_cache_dtype=fp8 --set max_model_len=1600 --tag kvt-fp8-1600
grep "GPU KV cache size" results/logs/kvt-*-M1-server.log
```

## Suggested follow-ups

1. Repeat each cell three times to see whether the fp8 gain on M2b/M4 is real.
2. Run M2 and M3 under the same three configs to complete the re-verification.
3. Run the fp8-KV quality check (`eval_quality.py`) before adopting it.
4. On the original 48 GB Ada card, repeat with fp8 KV and on the default backend; try INT8 weights. Try NVFP4 only on Blackwell.
