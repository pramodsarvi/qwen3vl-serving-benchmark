# Is Image Decoding Your Bottleneck? GPU JPEG Decoding with NVIDIA DALI for Vision-Language Serving

*We measured every step between a JPEG on disk and a vision-language model's input: CPU decoding, GPU decoding with NVIDIA DALI and the GPU's hardware JPEG engine, and the model's own image preprocessing. The biggest win was not where we expected.*

---

**TL;DR**

- On an RTX 6000 Ada, **DALI decoded 6,637 JPEGs per second** on the GPU's dedicated hardware JPEG engine, about 38× one CPU core. Batched torchvision GPU decoding did 7,088/s.
- But **decoding was never the expensive step.** Turning a decoded image into Qwen3-VL's input (resize, normalise, cut into patches) costs far more on the CPU.
- The single biggest saving was a setting: the **torchvision backend of the Hugging Face image processor with one thread per worker** prepares an image (decode included) in **~14.5 ms**. The default PIL backend takes **~90 ms**. Leaving PyTorch's default thread count makes the torchvision backend slow again (~53 ms) because 64 threads fight over one image.
- DALI costs GPU memory: **0.7–4.7 GB** depending on batch size. On an inference server that memory comes straight out of the KV cache. Batch 32 gets nearly full speed for 1.4 GB.
- **For our workload (10 questions per image, ~6 images/s) none of this raises throughput**: the GPU's model compute is the limit. It starts to matter at tens of images per second: fewer questions per image, smaller models, video, or few CPU cores.

---

## 1. Where an image spends its time

A vision-language request goes through these stages:

```
JPEG bytes ─▶ decode ─▶ resize ─▶ normalise + patchify ─▶ vision encoder ─▶ language model
             (CPU)      (CPU)     (CPU: "image processor")     (GPU)        (GPU: prefill, decode)
```

By default only the last two run on the GPU. Everything before them runs on the CPU, inside the serving process. If the CPU stages are slower than the GPU stages, the GPU waits and more GPU does not help.

**Does vLLM already decode on the GPU?** Not for images. In vLLM 0.34 every image, whether sent as base64, bytes or a URL, is opened and decoded with Pillow on the CPU (`vllm/multimodal/media/image.py`); there is no DALI or nvJPEG in that path. Video is different: vLLM ships GPU video decoders (PyNvVideoCodec, which uses the GPU's hardware video decoder, and DeepStream) alongside torchcodec and OpenCV. There is an option, `--mm-processor-device cuda`, to run the image processor (not the decode) on the GPU, but vLLM 0.34 refuses this when the same instance also runs the language model: we tried, and it stops at start-up because the processor's GPU memory would sit outside what the engine reserved for its KV cache. It is allowed only on encoder-only instances of a split encode/prefill/decode deployment. The open door is precomputed image embeddings: vLLM accepts them, so an external GPU pipeline can decode and encode images itself and hand vLLM the result.

This post comes from a throughput benchmark of **Qwen3-VL-4B** on one **NVIDIA RTX 6000 Ada (48 GB)** with **vLLM 0.34**, answering ten questions about each security-camera frame. The companion post, *Push vs Pull*, covers the serving side. There the GPU topped out at about **55–65 answered questions per second, roughly 6 images/s**. Here we ask whether image handling could ever be the limit, and what the fastest way to do it is.

**Test data and machine.** 2,000 JPEG frames, 1280×720, about 140 KB each, already in the OS page cache, so disk is not measured. 128 CPU cores. Pillow 13, torchvision 0.29 with nvJPEG, transformers 5.22, **DALI 2.4.0** (`nvidia-dali-cuda130`). Qwen3-VL turns a 1280×720 frame into a 1280×704 image, 80×44 patches of 16 pixels, about 880 tokens.

---

## 2. Stage one: decoding

We tried five decoders.

- **PIL** (libjpeg-turbo) on the CPU: the default almost everywhere.
- **DALI on the CPU** (also libjpeg-turbo), with DALI's own thread pool.
- **torchvision `decode_jpeg(device="cuda")`**, which uses NVIDIA's nvJPEG library, one image at a time and in batches.
- **DALI `fn.decoders.image(device="mixed")` on CUDA cores.** "Mixed" means the JPEG header is parsed on the CPU and the heavy work runs on the GPU.
- **DALI on the hardware JPEG engine.** Many data-centre and professional NVIDIA GPUs (A100, H100, L4, L40 and others) carry a fixed-function JPEG decoder, separate from the CUDA cores. `nvidia-smi -q` reports its use under "JPEG". DALI controls how much work it sends there with `hw_decoder_load` (0 = CUDA cores only, 1 = as much as possible on the engine).

![Decode throughput by method](img/decode-throughput.png)

| Decoder | Images/s | Per image |
|---|---:|---:|
| PIL, 1 core | 176 | 5.7 ms |
| PIL, 16 processes | 1,146 | |
| DALI CPU, 16 threads | 2,305 | |
| torchvision GPU, 1 at a time | 1,498 | 0.67 ms |
| DALI GPU, CUDA cores only, batch 128 | 3,576 | 0.28 ms |
| DALI GPU, hardware engine (`hw_decoder_load=0.65`) | 4,711 | |
| **DALI GPU, hardware engine (`hw_decoder_load=1.0`)** | **6,637** | **0.15 ms** |
| torchvision GPU, batch 128 | 7,088 | 0.14 ms |

What stood out:

- **The hardware engine is real.** At `hw_decoder_load=1.0` the engine ran at 75% while CUDA-core use peaked at 44%. It was nearly twice as fast as decoding on CUDA cores alone, which reached 58% GPU use. On an inference server that matters: the engine is separate silicon, so decoding there competes much less with the model for the GPU.
- **Batching is everything on the GPU.** torchvision goes from 1,498/s one at a time to 7,088/s in batches of 128. Batched nvJPEG may itself use the hardware engine; we didn't check.
- **DALI's CPU decoder is twice PIL's** with the same 16 workers, thanks to its own thread pool and lower overhead.
- **Adding resize on the GPU barely costs anything.** DALI decode plus resize to 1280×704 on the hardware engine ran at 5,854/s.

---

## 3. Stage two: the image processor is the hidden cost

After decoding, the model's image processor (for Qwen3-VL, Hugging Face's `Qwen2VLImageProcessor`) resizes the image to a multiple of 32 pixels, rescales and normalises it, and rearranges it into 16-pixel patches. vLLM runs it on every new image.

| Image processor | Where | Time per image |
|---|---|---:|
| PIL backend (the default here), image already decoded | CPU | 70.5 ms |
| PIL backend, decode included, 1 thread | CPU | ~90 ms |
| torchvision backend, PyTorch default threads (64) | CPU | 53 ms |
| **torchvision backend, decode included, 1 thread** | CPU | **~14.5 ms** |
| torchvision backend, tensor already on GPU | GPU | 0.3 ms |

![Image processor time per image](img/processor-cost.png)

Three surprises:

1. **The processor costs 6–15× more than decoding.** A 5.7 ms decode is followed by 50–90 ms of preprocessing with the default settings.
2. **The backend choice is worth 6×.** The torchvision backend does the same arithmetic on tensors instead of PIL images, and is about six times faster per core.
3. **More threads made it slower.** By default PyTorch uses one thread per core, 64 here. For one small image that is mostly coordination overhead: 53 ms with 64 threads against ~14.5 ms with one, decode included. Run several single-threaded workers instead.

![CPU preparation scaling with processes](img/cpu-prep-scaling.png)

With one thread per process, the torchvision backend scales to about **400 images/s at 16 processes**. The PIL backend reaches only 116 images/s even at 32 processes. Beyond 16–32 processes our short test stopped scaling; the machine's memory bandwidth and the test's small per-process sample both play a part.

On the GPU the processor takes **0.3 ms** per image. vLLM 0.34 has a `--mm-processor-device cuda` option for this, but vLLM 0.34 refuses this when the same instance also runs the language model: we tried, and it stops at start-up because the processor's GPU memory would sit outside what the engine reserved for its KV cache. It is allowed only on encoder-only instances of a split encode/prefill/decode deployment.

---

## 4. The price of GPU decoding: memory

DALI keeps buffers on the GPU for its pipeline, and they grow with batch size.

![DALI throughput and memory by batch size](img/dali-batch.png)

| Batch size | Images/s (decode + resize) | Extra GPU memory |
|---:|---:|---:|
| 8 | 4,938 | 0.7 GB |
| 32 | 5,768 | 1.4 GB |
| 128 | 5,176 | 2.0 GB |
| 256 | 5,875 | 4.7 GB |

Batch 32 is already at full speed; bigger batches only cost memory.

On a vLLM server, memory matters more than speed. vLLM claims a fixed share of the GPU (`gpu_memory_utilization`), and almost all of it beyond the weights becomes KV cache. For Qwen3-VL-4B the KV cache costs about 144 KB per token, so DALI's 1.4 GB at batch 32 is about **9,700 tokens, roughly 11 full-size images** that could otherwise stay cached. The companion post shows how much throughput depends on keeping images in that cache. Lower `gpu_memory_utilization` by DALI's footprint rather than letting the two compete.

---

## 5. So when does any of this matter?

Compare the image rate the GPU can serve with what the CPU can prepare.

**Our workload: 10 questions per image.** The GPU serves about 6 images/s, so it spends about 167 ms of compute per image. CPU preparation is 14.5 ms with the torchvision backend or about 90 ms with the default PIL backend. Either way it runs in parallel, needing **0.1–0.5 of a core**. GPU decoding would not have changed a single number in our benchmark.

**Where it starts to matter.** The GPU's cost per image falls when there are fewer questions per image, a smaller model or a faster GPU. If images per second rise tenfold, to around 60/s, the default PIL processor needs about **5–6 cores** of preparation. If that work happens in one serving process, it can cap throughput on its own. The torchvision backend needs about one core. This scenario is an extrapolation, not something we measured, because fewer questions per image also changes cache reuse.

![CPU cores needed vs image rate](img/cores-needed.png)

The lines assume perfect scaling from the measured one-process rates (11 images/s for PIL, 69 for torchvision), so they are a lower bound, not a measurement.

Other cases where GPU decoding pays:

- **Video:** every frame must be decoded, often at higher resolution. DALI also decodes video on the GPU.
- **CPU-poor hosts:** cloud instances with few cores per GPU, or CPUs shared with other services.
- **HTTP serving with many requests per image:** each request carries its own copy of the image, so the server receives and decodes it once per request. vLLM caches the processor's output for identical images, but not the transfer and decode.

---

## 6. How to adopt it, from cheapest to most work

1. **Fix the processor settings.** Use the torchvision backend and one PyTorch thread per worker process. This was the largest saving we measured and needs no new dependency.
2. **Move preprocessing to the GPU only where vLLM allows it.** `--mm-processor-device cuda` (0.3 ms per image) is refused when one instance serves the whole model, as in our setup; it applies to split deployments where separate encoder instances process images. On one GPU, step 1 is the practical fix.
3. **Decode with DALI where you control the process.** In an in-process engine (our orchestrator runs vLLM inside its own Python process), a DALI pipeline replaces the decode threads:

   ```python
   from nvidia.dali import pipeline_def, fn, types
   from nvidia.dali.plugin.pytorch import DALIGenericIterator

   @pipeline_def(batch_size=32, num_threads=4, device_id=0)
   def frames(file_list):
       jpegs, _ = fn.readers.file(file_root=".", file_list=file_list)
       img = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB, hw_decoder_load=1.0)
       return fn.resize(img, resize_x=1280, resize_y=704, interp_type=types.INTERP_CUBIC)

   pipe = frames("frames.txt"); pipe.build()
   for batch in DALIGenericIterator(pipe, ["images"], auto_reset=True):
       gpu_images = batch[0]["images"]   # uint8 HWC tensors on the GPU
       ...  # hand to GPU preprocessing / the engine
   ```

   The images arrive on the GPU, which pairs naturally with GPU preprocessing. Copying them back to the CPU would undo much of the gain.
4. **DALI behind an HTTP server** means changing how the server loads media. The image bytes arrive in requests and are decoded inside vLLM's media loader. That is real work, worth it only when measurements show decoding is the limit.

---

## 7. Checklist

- **Measure the stages separately.** Decode, resize and the model's processor have very different costs; "image loading" hides which one hurts.
- **Check the processor's backend and threads first.** 6× for free.
- **Use the hardware JPEG engine if your GPU has it** (`hw_decoder_load=1.0` in DALI), and batch your decodes.
- **Budget GPU memory for decoding** before it eats the KV cache, and keep DALI's batch modest (32 was enough here).
- **Compare against the GPU's per-image time.** If the GPU spends 150+ ms per image on the model, a 15 ms CPU step running in parallel is not your problem.

---

## Reproduce it

The scripts are in `blog/decode/`; the charts come from `blog/make_decode_charts.py`. DALI goes in its own environment so it cannot change the serving environment's packages.

```bash
.venv/bin/python blog/decode/cpu_decode.py          # PIL decode and resize, 1 / 16 / 64 processes
.venv/bin/python blog/decode/proc_bench.py          # HF image processor, default (PIL) backend
.venv/bin/python blog/decode/proc_fast.py torchvision   # torchvision processor on CPU and GPU; nvJPEG decode
.venv/bin/python blog/decode/tv_batch.py            # torchvision GPU decode, batch 1 / 32 / 128
.venv/bin/python blog/decode/cpu_prep_scaling.py    # decode + processor, 1–64 single-thread processes
BACKEND=torchvision .venv/bin/python blog/decode/cpu_prep_scaling.py

uv venv dali && VIRTUAL_ENV=dali uv pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda130 pillow
dali/bin/python blog/decode/dali_bench.py           # hardware engine vs CUDA cores vs CPU, ± resize
dali/bin/python blog/decode/dali_sweep.py           # batch size vs throughput and GPU memory
.venv/bin/python blog/make_decode_charts.py
```

**Caveats.**

- One machine, one image size (1280×720, ~140 KB). Larger images shift more work to decoding.
- Files were in the page cache; real storage adds its own cost.
- The process-scaling test gave each process few images, so its 32- and 64-process points understate what a long-running pool would do.
- We measured each stage in isolation, not DALI wired into the serving pipeline end to end. Our end-to-end attempt with GPU preprocessing stopped at vLLM's start-up check (see above); the CPU baseline it ran first matched earlier runs (55.2 pairs/s on the same 1,000 images, against 53.4 before). Wiring DALI in through precomputed image embeddings is the next experiment.
