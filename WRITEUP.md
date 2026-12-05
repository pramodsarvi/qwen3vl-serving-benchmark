# What this benchmark is trying to prove

*Qwen3-VL-30B-A3B on one RTX PRO 6000: the most image–question answers per second, by computing each image once.*

Status: the harness is written and has only been tested against a mock server on a Mac. None of the numbers below are measurements; they are the estimates the experiment is designed to check.

---

## 1. The problem in one paragraph

We have a large set of still images (100K in the benchmark set) and a fixed list of **5 questions** to ask about every image, for 500K image–question pairs in total. The model is Qwen3-VL-30B-A3B, a vision-language Mixture-of-Experts model, served with vLLM on a single 96 GB RTX PRO 6000 (Blackwell). The goal is plain throughput: **how many image–question pairs per second can one GPU answer?** There is no latency target and no live camera feed. Images are submitted as jobs (one image + its 5 questions) as fast as the server accepts them, and the GPU is kept saturated.

## 2. The central claim

> **Most of the work in answering a question about an image is reading the image. If the image is read once and that work is reused for all 5 questions, throughput rises sharply. How the questions are submitted decides whether that reuse actually happens.**

The rest of the project measures that claim and the conditions under which it holds or fails.

### Why the image dominates the cost

Every request has the same shape:

```
[system prompt]  [image]  [question]
   ~tens of tok   ~900 tok   ~tens of tok        → answer: ≤ 64 tokens
```

- Images are capped at 1280×720 (`MAX_PIXELS`), which comes to **about 900 image tokens**.
- The system prompt and each question are a few dozen tokens. Answers are short (at most 64 tokens per question).

So the image is roughly 90% of each prompt. If each of the 5 questions is sent as an unrelated request, the model prefills the image 5 times:

| | Image tokens prefilled per job | Total prefill per job (approx.) |
|---|---|---|
| No reuse (image computed for every question) | 5 × ~900 = ~4,500 | ~4,800 |
| Full reuse (image computed once) | 1 × ~900 | ~1,050 |

That is **about 4–5× less prefill work per image** with full reuse. Since decode is short (small answers), prefill is the larger share of GPU time, and cutting it should translate into a large throughput gain. How large is what the benchmark measures.

### How reuse works: vLLM's prefix cache

vLLM's automatic prefix caching stores the KV cache (the model's processed form of the prompt) in fixed-size blocks, keyed by the exact token prefix. A later request whose prompt starts with the same tokens reuses those blocks and skips computing them. Two consequences shape the whole design:

1. **Prompt layout is load-bearing.** The cache only matches a *prefix*. That is why every call is `[system prompt][image][question]`: the system prompt + image are identical across an image's 5 questions, and only the question at the end differs. If anything per-image or per-question were placed *before* the image, the image could never be reused.
2. **The cache is finite and evicts least-recently-used blocks.** With FP8 KV (~48 KB per token) and ~60 GB free for KV, the cache holds about **1.25M tokens ≈ 1,300 images** at once, shared with the requests currently running. If an image's later questions arrive after ~1,300 other images have gone through, its blocks are gone and it is computed again.

This repo writes no cache code. vLLM manages the cache; the benchmark controls *what order and timing* the requests arrive in and reads vLLM's counters to see how much was reused.

## 3. The hypotheses being tested

### H1: Reuse multiplies throughput
Serving methods that compute each image ~once will answer substantially more pairs/s than ones that recompute it. The evidence is the pair of numbers measured for every run: **pairs/s** and **prefill tokens per image** (prompt tokens vLLM actually computed, i.e. cache queries minus cache hits, divided by images). A value near ~1,050 means "image computed once"; near ~4,800 means "computed every time".

### H2: Reuse depends on reuse distance, and falls off a cliff past cache capacity
If the 5 questions of an image are spread apart by other work, reuse should hold while the gap is well under the cache capacity (~1,300 images, less what in-flight requests occupy) and collapse beyond it. Method M1 measures this directly by varying the order of all pairs:

| Order | What it looks like | Expected reuse |
|---|---|---|
| `grouped` | img1 q1..q5, img2 q1..q5, ... | high |
| `interleave:64` | q1 for 64 images, then q2 for the same 64, ... | high |
| `interleave:512` | the same with 512 images | high to partial |
| `interleave:2048` | the same with 2,048 images (beyond capacity) | low |
| `shuffled` | all 500K pairs in random order | near zero |

This curve is the practical answer to "**how close together must an image's questions arrive for its prefill to be reused?**", which matters for any real system where questions come from different places or at different times.

### H3: Submitting the questions together is not automatically enough
It is tempting to think "send all 5 at the same moment and they'll share the image". But a prefix block is only reusable once it has been *computed*. Requests scheduled in the same step with the same uncached prefix may each compute it. The methods differ exactly in how they handle this:

| ID | Method | How a job's 5 questions reach the GPU | Expected image computations per job |
|---|---|---|---|
| M1 | Independent pairs (online) | each question its own request, in a chosen global order | 1× (grouped) up to 5× (shuffled) |
| M2 | Grouped calls (online) | 5 requests sent at the same moment | 1–5×, unknown: this is what M2 tests |
| M2b | Prime then fan out (online) | question 1 first; the other 4 once its first token arrives (i.e. its prefill is done and cached) | ~1× |
| M3 | Combined call (online) | one request asking all 5 questions, answered as one JSON object | exactly 1× |
| M4 | Organised schedule (offline, in-process engine) | images in order; question 1 first, the other 4 fanned out on its first output | ~1× |

What each comparison isolates:

- **M2 vs M2b**: does waiting for the prefill before fanning out pay for itself? M2b gives up a little parallelism per image to guarantee reuse.
- **M2b vs M3**: is it better to run 5 short decodes that share a cached image, or one longer decode with all answers? M3 has the least prefill but one long sequential answer (up to 320 tokens) and a risk of malformed JSON, and its answers may differ in quality from asking separately (checked in the quality phase).
- **M2b vs M4**: how much does the HTTP server path cost compared with driving vLLM's engine in-process with full control of scheduling? M4 is the "ideal scheduler" reference point.

### H4: INT8 is a portability question, not a speed-up
On Blackwell, FP8 and INT8 tensor cores have the same peak rate, and FP8 usually keeps accuracy better. So the expectation is that **INT8 will not be faster** than the official FP8 checkpoint. It is measured anyway because an INT8 result carries over to GPUs without FP8 (e.g. Ampere), and because the expectation should be checked rather than assumed. Because no speed-up is expected, it gets a small A/B rather than a full sweep: the winning method only, on the same 5,000 images (25K pairs) with FP8 and with INT8.

## 4. Guardrails: what keeps the comparison honest

A throughput number is only meaningful if it measures the GPU and the serving method, not the harness. The design choices below exist to rule out the usual ways such a benchmark misleads:

| Risk | What the harness does |
|---|---|
| Online and offline runs use different settings | One `ENGINE_ARGS` dict in `config.py` drives both `vllm serve` and the in-process engine. Overrides go through `--set` for both. |
| The cache is warm from an earlier run, inflating hit rates | Every run uses images no earlier run in that process used. Only the shared system prompt is cached beforehand. Each method gets a fresh server in `sweep.py`. |
| The client is the bottleneck, not the GPU | Images are decoded/base64-encoded **before** the clock starts (`Predecoder`); request bodies are pre-serialized around the image and sent with plain httpx. Any image prepared during the timed run is counted as `late_prepared`. |
| The server cheats by reading files from disk | Images are always sent inline as base64 JPEG; the server is started without local-file access. This is how a real client would send them. |
| The GPU isn't actually saturated | Runs keep `--concurrency` requests in flight; a check at 256/512/1024 confirms throughput levels off. |
| One method produces longer answers and looks slower (or shorter and looks faster) | Output tokens per image is recorded per run. |
| A faster setting quietly hurts answers | Quality phase: fire/smoke detection rate and false alarms on look-alikes (`eval_quality.py fire`); JSON failures and agreement with separate answers for M3 (`eval_quality.py combined`). Any setting that changes answers (INT8, image size) is rechecked before adoption. |
| A short run hides instability | Final full run over all 100K images, checking throughput holds, no memory growth, no errors. |

## 5. What this is *not* trying to prove

- **Latency.** Job latency is recorded for information only. There is no SLO and no arrival model; an earlier camera-based version with a latency budget was dropped in favour of pure saturation throughput. (`explainer.html` still describes that older version.)
- **Multi-GPU scaling.** One model copy on one GPU. Expert parallelism does not apply here; with more GPUs the plan is one copy per GPU, so the per-GPU number scales directly to "GPUs needed".
- **Model quality in general.** Quality is checked only enough to make sure a faster setting doesn't break the answers we care about (fire/smoke in particular).
- **Kernel tuning.** vLLM's MoE and GEMM kernels are used as shipped. On a GPU this new, vLLM may fall back to generic MoE tile sizes ("Using default MoE config"); that is accepted. The results measure vLLM out of the box, so some throughput may be left on the table.
- **Speculative decoding as a win.** At saturation, with short answers and a prefill-heavy workload, it is expected to help little or hurt. It is tried once (n-gram) in the tuning grid to confirm, not pursued.

## 6. How the experiment runs

1. **Environment** (`setup.sh`): vLLM, FP8 weights, versions recorded.
2. **Data** (`prepare_data.py`): 100K still frames from VIRAT, UA-DETRAC, UCF-Crime (arson/explosion) and D-Fire, resized to ≤ 1280 px; plus a ~500-image fire/smoke/look-alike quality set.
3. **Baseline profile, optional** (`profile_run.py`): see where GPU time goes, for context only. Kernels are not tuned.
4. **INT8 model** (`quantize_int8.py`): W8A8, vision encoder/router/lm_head kept BF16.
5. **Method comparison** (`sweep.py` → `summarize.py`): every method, every M1 order, FP8 → `results/compare-<tag>.md/.png`. Then a small FP8 vs INT8 A/B: the winning method on the same 5,000 images with each format.
6. **Tune the winner's engine settings** (`tune_grid.sh`): prefill chunk size, max sequences, async scheduling, image size cap, n-gram speculation.
7. **Quality checks** (`eval_quality.py`).
8. **Full run** (`bench.py full`): all 100K images with the winning configuration, answers saved.
9. **Decision.**

## 7. What a result looks like, and what would change our minds

Each run is one line in `results/results.jsonl` with, among others: `pairs_per_s`, `images_per_s`, `prefix_cache_hit_rate`, `prefill_tokens_per_image`, `prompt_tokens_per_image`, `out_tokens_per_image`, `errors`, `late_prepared`, and `json_failures` (M3).

**The central claim is supported if:**
- the methods that compute the image once (M2b, M3, M4, M1-grouped) show prefill tokens per image near one image's worth, and clearly higher pairs/s than M1-shuffled;
- M1's hit rate falls as interleave distance grows, with the drop near the estimated cache capacity.

**It would be weakened or overturned if:**
- pairs/s barely differs between M1-grouped and M1-shuffled despite very different prefill. That would mean decode or something else, not image prefill, limits throughput, and the effort should go elsewhere (e.g. batch size, decode settings);
- M2 already reuses the image as well as M2b. Then the extra prime-then-fan-out step is unnecessary;
- the reuse cliff sits far from ~1,300 images. That would mean the KV-capacity estimate, or our understanding of what else occupies the cache at saturation, is wrong.

## 8. The decision this feeds

The end product is a recommendation:

- **Which serving method** to use and the measured **pairs/s per GPU**;
- **Which weight format** (FP8 vs INT8) and **which settings**, with quality checked;
- **How many GPUs** are needed for a target volume;
- **How close together an image's questions must arrive** for its prefill to be reused. This is the rule any production pipeline has to respect, whatever method it uses.

## 9. Open items before the GPU run

- **The real 5 questions.** `PROMPTS` in `config.py` are placeholders. Answer length directly drives decode time, so the real questions can shift the balance between methods (especially M3 vs M2b).
- **Whether every image gets the same 5 questions.** The shared-prefix layout assumes it.
- **First contact with real vLLM.** Expect small fixes for the installed version (engine API, metric names, CLI flags).
