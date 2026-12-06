# HTTP Server vs Orchestrator: Serving a Vision-Language Model When Every Image Has Ten Questions

*Same GPU, same model, same work. Only the way requests reach the GPU differs. Qwen3-VL-4B, one RTX 6000 Ada (48 GB), vLLM 0.34.*

---

## The short version

- We compared two ways of feeding a GPU: **HTTP server** (clients send every request straight to vLLM) and **orchestrator** (a queue holds the work and admits only what fits in the GPU's cache).
- At light load they tie at about **54 answers per second**.
- At 4× and 16× the load, the HTTP server **collapses to 15–19 answers per second and loses 81–90% of its requests**. The orchestrator **holds 58–67 with zero errors**.
- The cause is the **KV prefix cache**: the orchestrator keeps its hit rate at the 85% ceiling, while the HTTP server falls to about 51–54%.
- Use the HTTP server when you don't control the senders. Use the orchestrator when you have a known batch of work.

---

## 1. The problem

You have a pile of camera frames, and you need the same ten answers for each: what is in the scene, how many people, is there fire or smoke, is everyone wearing a hard hat, and so on. There is no latency target. You want the pile done as fast as possible on one GPU.

Each prompt is `[system prompt][image][question]`. A frame becomes roughly 650–880 image tokens, and the question is a few dozen. Ten prompts for one image come to about **6,900 tokens**, and about 6,000 of them are the same image repeated.

vLLM's **prefix cache** skips tokens it has already computed. Compute the image once, answer the other nine questions from the cache, and the work drops to about **1,050–1,100 tokens per image**, an 84–85% hit rate. That is the ceiling, because the questions are always different.

![Prompt tokens computed per image](img/tokens-per-image.png)

*Perfect reuse is six times less work than none.*

The cache is finite: 28.5 GB, or 207,360 tokens, which holds a few hundred images. So the real question is: **how do we send the work so each image is still cached when its ten questions run?**

---

## 2. Approach one: HTTP server (push)

![HTTP server architecture](img/diagram-http.png)

Clients send every question as its own request straight to `vllm serve`.

- The unit of work is the **request**.
- All waiting happens **inside vLLM**, which sees ten unrelated requests, not one job.
- How many images are alive in the cache depends on how much the clients send, not on what fits.
- Overload shows up as **timeouts**, often after the GPU has already worked on the request.

---

## 3. Approach two: orchestrator (pull)

![Orchestrator architecture](img/diagram-orchestrator.png)

Clients submit one job per image. A queue outside the GPU holds the backlog.

- The unit of work is the **job**: one image and its ten questions.
- Waiting happens **outside the GPU**, where it is free.
- A worker admits a new image only while the image tokens in flight fit a KV budget (40% of the cache here).
- It sends **question 1 first**, then the other nine once question 1 produces output, which proves the image is cached.
- Overload shows up as **longer queueing**, never as failed work.

Both put HTTP at the edge. The difference is where the queue lives and what the unit of work is.

---

## 4. Results

We multiplied the offered load by 4 at each step: **125, 500 and 2,000 images in flight**.

### Throughput

![Throughput as offered load multiplies by 4](img/throughput-vs-load.png)

*Identical at light load. At 4× the load the HTTP server falls to a quarter of the orchestrator's throughput.*

- **125 images:** orchestrator 54.4 answers/s, HTTP server 54.2.
- **500 images:** orchestrator **66.9**, HTTP server 15.1, with 81% of its requests timing out.
- **2,000 images:** orchestrator 58.1, HTTP server 19.4, with 90% timing out.

The GPU was 90–100% busy in every run, including the ones that delivered almost nothing. Utilisation is not throughput.

### KV cache hit rate

![KV prefix-cache hit rate](img/hit-rate.png)

*The orchestrator stays at the ceiling. The HTTP server loses a third of its hit rate.*

- **Orchestrator:** 84.3%, 83.9%, 85.0%. It computes about 1,050–1,100 tokens per image at every load.
- **HTTP server:** 82.5%, 51.2%, 54.4%. At 500 images it computes **1,768** tokens per image, almost twice as much.

Each point of hit rate lost means a whole image prefilled again.

### Response time

![Median response time per image](img/response-time.png)

*Read with the timeout labels: the HTTP server's lower median at high load covers only its survivors.*

- **Light load:** the orchestrator is three times faster (17 s against 50 s) because the cache is working for it.
- **High load:** the orchestrator's median rises to 196 s because jobs wait in a queue where waiting is free. Every job finishes.
- **The HTTP server's 98 s at 2,000 images** looks better, but 90% of its requests timed out. The median covers only the 10% that finished.

Judge response time together with the error rate and the hit rate, never alone.

---

## 5. Failure rate

![Failure rate: requests with no answer after 60 s](img/failure-rate.png)

*The orchestrator never failed a request. The HTTP server failed most of them once load grew.*

A request counts as failed when the server gives no response within 60 seconds.

- **Orchestrator:** 0 failures at every load. Overload only made jobs wait longer in the queue.
- **HTTP server at 125 images:** 367 failed requests, 1.8%.
- **HTTP server at 500 images:** 16,292 failed, **81%**.
- **HTTP server at 2,000 images:** 18,066 failed, **90%**.

Failures are expensive, not just missing answers. The GPU had already spent work on many of those requests, and a client that retries sends the same load again. The jump from 1.8% to 81% happens when the load quadruples.

---

## 6. Why the HTTP server collapses

1. **The queue outgrows the cache.** Thousands of requests for hundreds of distinct images wait inside vLLM, far more images than fit.
2. **Images are evicted before their questions run.** An image's other questions wait behind other images, and by the time they run its blocks have been claimed.
3. **Each eviction costs a whole image prefill again.** The hit rate falls and throughput with it.
4. **Timeouts waste work.** The GPU already spent effort on requests that are then abandoned, and retries add load.

The orchestrator breaks this loop by limiting how many images are alive at once, so the cache never overflows.

---

## 7. Which one should you use?

**Use the HTTP server when**
- you don't control the senders, or
- latency per request matters.
- Put a limit on in-flight requests.

**Use the orchestrator when**
- you have a known batch of jobs, and
- throughput is what matters.

The prefix cache is a shared, finite resource, so someone has to decide how much work is alive at once. With a plain request stream nobody does, and the engine decides badly when it is overloaded. The orchestrator moves that decision to a place that can see the whole job.

---

## 8. Limits of this test

- One model, one GPU, one image mix. The cache size, and so the load at which the HTTP server starts to fail, will move with other hardware.
- The 6,900 against about 1,050 token figures are derived from prompt sizes. Everything in the results section is measured.
