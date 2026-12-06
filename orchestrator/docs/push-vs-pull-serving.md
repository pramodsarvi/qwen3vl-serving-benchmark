# Push vs Pull: Serving a Vision-Language Model When Every Image Has Ten Questions

*How two ways of feeding the same GPU respond to load, why one collapses and the other doesn't, what the KV cache has to do with it, and whether GPU image decoding with NVIDIA DALI would help. A companion post, "Is Image Decoding Your Bottleneck?" (`gpu-image-decoding.md`), goes deeper on decoding.*

---

**TL;DR**

- We served Qwen3-VL-4B on one 48 GB GPU with vLLM, asking 10 questions about every image, and compared two ways of sending it work: **push** (HTTP clients send every request straight to `vllm serve`) and **pull** (an orchestrator keeps the backlog in a queue and admits only as many images as fit in the KV cache).
- At light load they were identical: **~54 answered pairs/s**.
- As offered load multiplied by 4 and then 16, push **collapsed to 15–19 pairs/s with 81–90% of requests timing out**, while pull **held 58–67 pairs/s with zero errors**. Only its queueing time grew.
- The difference is the **prefix cache**. Pull kept the cache hit rate at 84–85%, which is the ceiling for this workload. Push fell to 51–54% because images were evicted before their remaining questions ran.
- The GPU was 90–100% "busy" in every run, including the ones that delivered almost nothing. **Utilisation is not throughput.**
- **Push is right when you don't control the source** of the requests. **Pull is right when you have a known set of jobs** to work through.
- GPU image decoding (NVIDIA DALI, the GPU's hardware JPEG engine) is **about 40–70× faster** than one CPU core, but in this workload it **would not raise throughput**: preprocessing is only a few per cent of the work. We explain when it would matter.

---

## 1. The workload

Every job is one still frame from a security camera plus the same ten questions:

1. Describe the scene.
2. How many people and vehicles?
3. Is there fire or smoke?
4. Is everyone wearing a hard hat?
5. A high-visibility vest?
6. Other protective equipment?
7. Anything unusual or suspicious?
8. Is anyone lying on the ground?
9. Any readable text or plates?
10. Day or night, weather and lighting?

Answers are short, about 13–18 tokens each.

Each prompt is laid out as `[system prompt][image][question]`. A full 1280×720 frame becomes about 880 image tokens (650 on average in our image mix). The question is a few dozen. So for one image the ten prompts add up to about **6,900 tokens**, and about 6,000 of them are the same image repeated ten times.

That makes the whole game **compute each image once and answer the other nine questions from the cache**. Done perfectly, the GPU computes about **1,050–1,100 prompt tokens per image** (the image once, plus ten short questions) instead of 6,900. That is a prefix-cache hit rate of about **84–85%**, and it is the ceiling: the questions themselves are different every time and must always be computed.

**Setup.** Qwen3-VL-4B-Instruct in BF16, one NVIDIA RTX 6000 Ada (48 GB), vLLM 0.34.0, 128 CPU cores. Images are pre-extracted JPEG frames, at most 1280×720.

---

## 2. A short primer on the KV cache and the prefix cache

A transformer turns every prompt token into key and value vectors at every layer and keeps them while the request generates its answer. That memory is the **KV cache**. For Qwen3-VL-4B it costs about **144 KB per token** (36 layers × 8 KV heads × 128 dims × key and value × 2 bytes). After weights and working memory, vLLM had **28.5 GB** for it on this GPU: **207,360 tokens**, in 3,240 blocks of 64 tokens.

vLLM's **prefix cache** reuses those blocks across requests. Each full block is identified by a hash of its tokens and everything before it. When a request arrives, vLLM finds the longest run of its leading blocks already in memory and skips computing them. Because our layout puts the system prompt and image first, nine of an image's ten questions can skip about 650 tokens each.

Three mechanics decide whether that reuse survives:

- **Eviction.** When the cache is full and a request needs blocks, vLLM reuses the least recently used blocks that no running request holds. A finished image's blocks stay cached until something else claims them. vLLM doesn't know that the image will be needed again in two seconds by its sixth question.
- **Simultaneous misses.** An image's blocks become reusable only after its prefill has computed them. If all ten questions arrive in the same scheduling window, several can be scheduled before the image is cached and each computes it again.
- **Preemption.** vLLM starts requests before knowing how long their answers will be. If running requests then need more blocks than are free, vLLM pauses some, frees their blocks and recomputes them later.

With ~207K tokens and ~650 per image, only a few hundred images fit at once, and they share that space with every running request's question and answer. So reuse depends almost entirely on **how many different images are in flight at the same time**. That is exactly where the two philosophies differ.

---

## 3. Two philosophies

```
PUSH   25 clients ──(10 HTTP requests per image)──▶ vLLM waiting queue ──▶ KV cache + GPU
                                                     (grows without bound,     (evicts, preempts)
                                                      requests time out)

PULL   25 clients ──(1 job per image)──▶ API ──▶ Redis queue ──▶ admission gate ──▶ KV cache + GPU
                                                (waiting is free)   (image tokens ≤ budget;
                                                                     Q1 first, then Q2–Q10)
```

### Push: "the engine will sort it out"

- The unit is the **request**. Each client keeps N requests open; an image's ten questions go out at once.
- All waiting happens **inside vLLM**, which sees ten unrelated requests, not one job.
- The cache's working set is decided by **how much the clients send**, not by what fits.
- Overload shows up as **timeouts**, often after the GPU has already worked on the request.

### Pull: "admit only what you can finish"

- The unit is the **job**: one image and its ten questions, tracked together.
- Waiting happens in a **Redis queue outside the GPU**, where it costs nothing.
- A worker admits a new image only while the image tokens in flight fit a **KV token budget** (40% of the cache in the ramp, about 83K tokens). It releases the image's share when all ten answers are in.
- Per image it sends **question 1 first**, and the other nine once question 1 produces output. That proves the image is in the cache.
- Overload shows up as **longer queueing**, never as failed work.

Note that the pull system in this test also has HTTP at its edge: clients submit jobs to an API. The difference is not HTTP versus no HTTP. It is **where the queue lives and what the unit of work is**.

---

## 4. The experiment

Both systems got the same 25 client processes, the same engine settings (vLLM allowed 2,048 running sequences and 32K-token prefill chunks), and the same images. Each load level used its own fresh slice of 2,000 images, the same slice for both systems.

Offered load multiplied by 4 at each step: **125, 500 and 2,000 images in flight**, which is 1,250, 5,000 and 20,000 requests. HTTP requests failed after 60 seconds with no response from the server.

For each level we recorded answered pairs per second, errors, the prefix-cache hit rate, prompt tokens actually computed per image, and median job time. We also sampled GPU utilisation every second and vLLM's own gauges every 5 seconds: running and waiting requests, KV-cache use, preemptions and finished requests. The finished-request counter gives throughput in 5-second windows, so we can see whether a system is steady or just busy.

---

## 5. How each responds to load

![Throughput as offered load multiplies by 4](img/throughput-vs-load.png)

| Images in flight | System | Pairs/s | Errors | Hit rate | Tokens computed / image | GPU busy | Preemptions | Median job time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 125 | Orchestrator | 54.4 | 0 | 84.3% | 1,086 | 93% | 0 | 17 s |
| 125 | HTTP clients | 54.2 | 367 (1.8%) | 82.5% | 1,215 | 100% | 249 | 50 s |
| 500 | Orchestrator | **66.9** | 0 | 83.9% | 1,043 | 96% | 0 | 72 s |
| 500 | HTTP clients | 15.1 | 16,292 (81%) | 51.2% | 1,768 | 99% | 162 | 61 s |
| 2,000 | Orchestrator | 58.1 | 0 | 85.0% | 1,109 | 96% | 0 | 196 s |
| 2,000 | HTTP clients | 19.4 | 18,066 (90%) | 54.4% | 905\* | 91% | 348 | 98 s |

\* Low only because 90% of requests were aborted before they were fully prefilled. It is not a sign of reuse.

**Light load (125 images).** The two systems tie at about 54 pairs/s. Push already shows strain: the KV cache averaged 93% full, vLLM preempted requests 249 times, and it computed 12% more prompt tokens per image, because all ten questions arriving together sometimes miss the cache.

**4× load (500 images).** Push collapses to 15 pairs/s and loses 81% of its requests. Pull is at its best, 67 pairs/s.

**16× load (2,000 images).** Push loses 90% of its requests. Pull holds 58 pairs/s with zero errors; jobs simply wait longer, a median of 196 s.

![Cache hit rate and prompt work per image](img/cache-vs-load.png)

The cache tells the story. Pull stays at the 84–85% ceiling at every load. Push drops to about half, and computes the average image almost twice.

![Throughput in 5-second windows at the same load](img/steadiness-500.png)

At the same offered load, pull settles into a steady band within about 30 seconds. Push spends long stretches at zero: the GPU is busy on requests that will time out, and gaps appear where the overloaded server did not even answer its own metrics endpoint.

---

## 6. Why push collapses: a feedback loop

1. **The queue outgrows the cache.** Thousands of requests for hundreds of distinct images wait inside vLLM, far more images than the ~300 that fit.
2. **Images are evicted before their questions run.** An image's siblings wait behind other images; by the time they run, its blocks have been claimed. The hit rate falls, and each eviction costs a whole image prefill again.
3. **Requests time out after the GPU has worked on them.** Queue time passes 60 s, the client gives up, vLLM aborts the request, and any prefill already done is wasted.
4. **Wasted work means longer queues**, which means more timeouts.

This is congestion collapse. The GPU stays 91–100% busy, but **goodput**, the work that turns into answers, falls to a quarter of what the hardware can do.

## 7. Why pull holds

- **Admission is measured in the scarce resource.** The worker knows each image's token cost before it starts and admits by KV tokens, not by request or image count. The working set never exceeds what the cache can hold, so eviction never throws away an image that is still needed.
- **Prime, then fan out.** One question first, the other nine only after its first output token. Nine of ten requests are guaranteed hits.
- **The backlog waits where waiting is free.** Jobs in Redis hold no KV blocks, cause no eviction or preemption, and cannot time out half-computed.

We learned the first point the hard way. Our first orchestrator limited **images in flight** (count), not tokens. At 125 images it ran at about 51 pairs/s. At 1,000 images (about 720,000 image tokens, 3.5 times the whole cache) it collapsed: 7 images finished in two and a half minutes, about 0.6 pairs/s, with the GPU 100% busy. It had turned itself into a push system. Switching to a token budget fixed it.

---

## 8. Finding the ceiling

To find the orchestrator's real peak, we removed the API and clients, offered 1,000 images at once and varied the KV budget from 20% to 80%. Each point used a fresh set of 1,000 images.

![Capacity search](img/capacity-search.png)

Every budget landed between **50 and 59 pairs/s**, although images in flight ranged from 81 to 324. Once the cache is protected, the bottleneck is the GPU's compute, not the cache. Image sets differ between points, which adds about ±10% noise, larger than any trend here. At 80% the cache peaked at 99% full and vLLM preempted 142 times, the first sign of push's problems, so we would run at 20–60%.

Our reading: **about 55–65 pairs/s, roughly 6 images per second**, is this GPU's ceiling for ten short questions per image.

---

## 9. When each approach is better

The results do not mean "always use an orchestrator". They mean the right design depends on **who controls the work**.

### HTTP push is better when you do not know or control the source

- **Unknown, open-ended callers.** Many independent apps, users or services call you. You cannot make them batch, coordinate or wait in your queue; you just answer requests.
- **Interactive latency matters.** Each caller waits for its own answer. A job queue that can hold work for minutes is the wrong behaviour.
- **Requests are unrelated.** Different prompts and different images: there is little shared prefix to protect, so the orchestrator's main advantage disappears.
- **Standard interfaces and scaling.** An OpenAI-compatible endpoint behind a load balancer is simple, stateless and works with every client library and autoscaler.
- **Load usually stays below capacity.** In our test push matched pull at light load. If you can keep offered load under the knee, push costs you nothing.

To make push safe under overload, add **admission control at the edge**: limit queue depth, return `429` early, and keep timeouts consistent with what the GPU can actually deliver. Rejecting a request before it reaches the GPU is far cheaper than aborting it halfway.

### The orchestrated approach is better when you have a known set of jobs

- **A fixed or known backlog.** A day of camera frames, a dataset, a nightly batch. The work exists up front, so the only goal is to finish it all as fast as possible.
- **Work comes in groups that share a prefix.** One image and ten questions, one document and many extractions. The orchestrator keeps the group together and computes the shared part once.
- **Throughput and completeness beat latency.** Nothing may be lost, and it is fine if an individual job waits.
- **Load always exceeds capacity.** In a throughput job it does by definition, and that is exactly where push collapses and pull holds.
- **You can see the cost of each job.** The orchestrator admits by tokens because it knows each image's size before it starts.

### At a glance

| Question | Push (HTTP) | Pull (orchestrator) |
|---|---|---|
| Who generates the work? | Unknown, external callers | You: a known set of jobs |
| Unit of work | Single request | Job (image + all its questions) |
| Where does work wait? | Inside the inference engine | In a queue outside the GPU |
| Behaviour under overload | Timeouts, wasted GPU work, falling throughput | Longer queueing, steady throughput, no errors |
| Prefix-cache reuse under load | Falls (51–54% here) | Held at the ceiling (84–85%) |
| Latency at light load | Lowest, no extra hop | Slightly higher (queue + scheduler) |
| Complexity | Low: one server | Higher: queue, worker, job state |
| Best for | Interactive, multi-tenant APIs | Batch pipelines, backfills, datasets |

A common hybrid: an **HTTP API at the edge that accepts jobs**, backed by an **orchestrator that pulls from a queue**. That is how our pull system was built: clients still use HTTP, but the GPU sees only what it can finish.

---

## 10. What about image decoding? A look at NVIDIA DALI

Every image has to be decoded from JPEG and turned into model input before the GPU can use it. If that were slow, it would cap throughput no matter how well the cache is managed. NVIDIA DALI moves decoding to the GPU, including the dedicated **hardware JPEG decoder** that many data-centre and professional GPUs carry. We measured each stage on the same 1280×720 frames.

![Getting a JPEG ready for Qwen3-VL](img/decode-cost.png)

| Stage | Where | Time per image | Images/s |
|---|---|---:|---:|
| JPEG decode (PIL) | 1 CPU core | 5.7 ms | 176 |
| JPEG decode + resize (PIL) | 1 CPU core | 12.1 ms | 83 |
| JPEG decode + resize (PIL) | 16 processes | | 579 |
| Hugging Face image processor, PIL backend | CPU | 70.5 ms | |
| Hugging Face image processor, torchvision backend, 64 threads | CPU | 53.0 ms | |
| JPEG decode + image processor, torchvision backend, 1 thread | CPU | 14.5 ms | 69 |
| torchvision nvJPEG decode, one image at a time | GPU | 0.67 ms | 1,498 |
| DALI decode, CPU (libjpeg-turbo, 16 threads) | CPU | | 2,305 |
| DALI decode, CUDA cores only (batch 128) | GPU | 0.28 ms | 3,576 |
| DALI decode, hardware JPEG engine (batch 128) | GPU | 0.15 ms | **6,637** |
| DALI decode + resize, hardware JPEG engine | GPU | 0.17 ms | 5,854 |
| Hugging Face image processor, torchvision backend | GPU | 0.3 ms | |

What we found:

- **vLLM does not use DALI.** vLLM 0.34 decodes every image with Pillow on the CPU; GPU decoding in vLLM exists only for video (PyNvVideoCodec, DeepStream).
- **The hardware JPEG engine is real and fast.** On the RTX 6000 Ada, DALI decoded **6,637 images/s** with the JPEG engine at 75% and the CUDA cores mostly free. That is nearly twice as fast as decoding on CUDA cores, about 38× a single CPU core for decoding alone, and about 70× for decoding plus resizing.
- **Decoding is not the expensive step; preprocessing is.** Turning a decoded image into Qwen3-VL's input (resize to a multiple of 32, normalise, cut into 16-pixel patches) takes **50–70 ms on the CPU** with default settings, about ten times longer than decoding. The torchvision backend with one thread per worker cuts decode plus preprocessing to **about 14.5 ms**. On the GPU the step takes **0.3 ms**, but vLLM 0.34 will not run it there when the same instance runs the model (see below).
- **In this workload, neither is the bottleneck.** At the ceiling of ~6 images/s the GPU spends about 167 ms of compute per image. CPU preparation, 15–90 ms per image depending on settings, runs in parallel on a 128-core machine, needing well under one core in total. Faster decoding would not have changed any number in this post.

**When GPU decoding and preprocessing would matter:**

- **Fewer questions per image.** With one question instead of ten, the same GPU would need roughly ten times as many images per second, and CPU preprocessing with default settings would need several cores. A single server front-end process could become the bottleneck.
- **Smaller or faster models**, or a bigger GPU, which raise images per second for the same reason.
- **Video**, where every frame must be decoded, often at higher resolution (DALI also does GPU video decoding).
- **CPU-poor hosts**, where cores are shared or few.
- **Push-style serving.** Each of the ten HTTP requests carries its own copy of the image, so the server receives and decodes it ten times. vLLM's multimodal processor cache avoids repeating the expensive processing step for an identical image, but not the per-request transfer and decode.

**How you would use it, from easiest to hardest:**

1. **Speed up CPU preprocessing.** Use the image processor's torchvision backend with one thread per worker: about 14.5 ms per image instead of 50–90 ms. vLLM 0.34 also has `--mm-processor-device cuda`, but vLLM 0.34 refuses this when the same instance also runs the language model: we tried, and it stops at start-up because the processor's GPU memory would sit outside what the engine reserved for its KV cache. It is allowed only on encoder-only instances of a split encode/prefill/decode deployment.
2. **Decode with DALI in the orchestrator.** The orchestrator runs vLLM in-process and already decodes images in a thread pool, so swapping in a DALI pipeline is contained. The decoded tensors already sit on the GPU, which pairs naturally with GPU preprocessing.
3. **Decode with DALI behind HTTP.** The server receives JPEG bytes and decodes them inside vLLM's media loader, so using DALI there means changing vLLM itself.

Two cautions. DALI needs its own GPU memory, which must come out of vLLM's `gpu_memory_utilization` share and therefore out of the KV cache, the resource this whole post is about protecting. And the hardware JPEG engine is separate silicon, but resizing and colour conversion still run on the CUDA cores.

**Our conclusion on DALI.** It is impressive and worth keeping in mind, but for ten questions per image on a 4B model it would not raise throughput, because the GPU's compute is the limit. The next experiment is to pass precomputed image embeddings from a DALI pipeline, and to rerun the ceiling test with fewer questions per image, to find where preprocessing starts to matter.

---

## 11. Lessons

1. **Measure goodput, not utilisation.** Answered pairs per second, prompt tokens computed per image and errors show whether the GPU is doing useful work. Utilisation looked the same in our best and worst runs.
2. **Know your cache ceiling.** For one image and ten short questions it is about 85%. At the ceiling there is nothing left to gain from caching.
3. **Put the queue where waiting is free.** A request waiting inside the engine competes for the cache and can time out after being partly computed. A job waiting in a queue costs nothing.
4. **Admit by the scarce resource.** Here that is KV-cache tokens, not requests or images. A count that is safe for small images is a disaster for large ones.
5. **Prime, then fan out.** Send one question, wait for its first token, then send the rest.
6. **Leave room in the cache.** Budgets up to 60% ran without preemptions; at 80% they began.
7. **Decide how you want to fail.** Push fails with errors; pull fails with latency. For a batch job, latency is the right failure. For an interactive API, reject early at the edge.
8. **Check where the time goes before optimising preprocessing.** GPU decoding is dramatically faster, but only matters once the GPU's compute is no longer the limit.

---

## 12. Reproduce it

Everything is scripted, with settings as environment variables. Each run writes its git commit, hardware and software versions, settings, code patch, per-second GPU samples and 5-second vLLM samples to `results/<tag>/`. Each load level uses its own fixed slice of the image manifest, so reruns see the same images.

```bash
./setup.sh                                   # venv, vLLM 0.34.0, model weights
LEVELS="125 500 2000" IMAGES=2000 orchestrator/ramp.sh  # push vs pull as load multiplies by 4
orchestrator/limits.sh                                  # orchestrator capacity search over the KV budget
.venv/bin/python orchestrator/docs/make_charts.py         # the charts in this post, from the run records

# decode and preprocessing measurements
.venv/bin/python blog/decode/cpu_decode.py   # PIL decode / resize, 1 and 16 processes
.venv/bin/python blog/decode/proc_bench.py   # Hugging Face image processor (default)
.venv/bin/python blog/decode/proc_fast.py torchvision   # torchvision processor, CPU and GPU
uv venv dali && VIRTUAL_ENV=dali uv pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda130 pillow
dali/bin/python blog/decode/dali_bench.py    # DALI 2.4.0: hardware engine, CUDA cores, CPU
```

**Caveats.**

- One GPU, one model, one prompt set and short answers. Longer answers move the bottleneck toward decoding tokens and give push more slack.
- The HTTP timeout is a read timeout (no data for 60 s), not a cap on total time.
- Each capacity-search point used different images, which adds about ±10% noise.
- The 1,000-image count-based failure is from the first 2.5 minutes of a run we stopped.
- Decode timings are single-machine measurements on 1280×720 JPEGs of about 140 KB, with files already in memory.
