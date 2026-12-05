"""Main worker: owns the GPU and answers every job's questions the cache-friendly way.

A job is one image; its questions are the fixed config.PROMPTS. The worker runs vLLM's AsyncLLM in
this process and schedules like bench.py's M4:
  - admission: a new image starts only while the in-flight images' tokens fit in TOKEN_BUDGET
    (a share of the KV cache) and fewer than --max-images are in flight, so images are not evicted
    before all their questions are answered;
  - per image: question 1 first; questions 2..N once question 1 has its first output (its prefill,
    and so the image, is in the prefix cache by then).
Jobs come from a source: the manifest (Phase 2, a timed run like bench.py) or Redis (the service).

  python orchestrator/worker.py --images 5000                 # timed run on the first 5,000 manifest images
  python orchestrator/worker.py --images 5000 --priority      # fan-outs ahead of new images in vLLM's queue
  python orchestrator/worker.py --serve                       # service: jobs from Redis (orchestrator/api.py)
"""
import argparse, asyncio, itertools, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # config/engine/bench use paths relative to the repo
import config as C
from engine import templates, load_image, warmup_image

N_Q = len(C.PROMPTS)
UNIT = 32  # Qwen3-VL: 16-px patches merged 2x2 -> one image token per 32x32 pixels
COUNTERS = ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits", "vllm:prompt_tokens", "vllm:generation_tokens")


@dataclass
class Job:
    id: str
    path: str
    meta: dict = field(default_factory=dict)


class ImageCost:
    """Image tokens after the processor's resize (same rule and limits vLLM applies)."""
    def __init__(self, model):
        from transformers import AutoProcessor
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        size = AutoProcessor.from_pretrained(model).image_processor.size
        self.min_pixels = getattr(size, "shortest_edge", None) or 65536
        self.max_pixels = C.ENGINE_ARGS.get("mm_processor_kwargs", {}).get("max_pixels", C.MAX_PIXELS)
        self.resize = smart_resize

    def __call__(self, w, h):
        rh, rw = self.resize(h, w, factor=UNIT, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        return (rh // UNIT) * (rw // UNIT)


def engine_counters():
    """vLLM's Prometheus counters from this process (AsyncLLM registers them in the default registry)."""
    from prometheus_client import REGISTRY
    out = {}
    for fam in REGISTRY.collect():
        if fam.name in COUNTERS:
            out[fam.name] = sum(s.value for s in fam.samples if s.name.endswith("_total"))
    return out


class Scheduler:
    def __init__(self, llm, model, token_budget, max_images, priority, prep_workers, ready):
        from vllm import SamplingParams
        self.llm, self.priority = llm, priority
        self.tmpl = templates(model, C.PROMPTS)
        self.sp = SamplingParams(temperature=0, max_tokens=C.MAX_TOKENS_SEPARATE)
        self.cost = ImageCost(model)
        self.budget, self.max_images = token_budget, max_images
        self.pool = ThreadPoolExecutor(prep_workers)
        self.prep_workers, self.ready_n = prep_workers, ready
        self.used, self.inflight, self.tasks = 0, set(), {}
        self.cv = asyncio.Condition()
        self.seq = itertools.count()
        self.stats = {"done": 0, "failed": 0, "pairs": 0, "out_tokens": 0, "peak_images": 0, "peak_tokens": 0}

    def _load(self, path):
        img = load_image(path)
        return img, self.cost(img.width, img.height)

    async def _prep_one(self, job, ready, sem):
        try:
            img, tok = await asyncio.get_running_loop().run_in_executor(self.pool, self._load, job.path)
            await ready.put((job, img, tok, None))
        except Exception as e:
            await ready.put((job, None, 0, f"image_unreadable: {e!r}"[:300]))
        finally:
            sem.release()

    async def _prep(self, source, ready):
        """Read jobs and decode their images ahead of admission (bounded by --ready)."""
        sem, pending = asyncio.Semaphore(self.prep_workers), set()
        while True:
            job = await source.get()
            if job is None:
                break
            await sem.acquire()
            t = asyncio.create_task(self._prep_one(job, ready, sem))
            pending.add(t); t.add_done_callback(pending.discard)
        if pending:
            await asyncio.gather(*pending)
        await ready.put(None)

    def _fits(self, tok):
        if not self.inflight:  # always admit one image, even one larger than the budget
            return True
        return len(self.inflight) < self.max_images and (not self.budget or self.used + tok <= self.budget)

    async def run(self, source):
        ready = asyncio.Queue(maxsize=self.ready_n)
        prep = asyncio.create_task(self._prep(source, ready))
        active = set()
        while True:
            item = await ready.get()
            if item is None:
                break
            job, img, tok, err = item
            if err:
                self.stats["failed"] += 1
                await source.fail(job, err)
                continue
            async with self.cv:
                await self.cv.wait_for(lambda: self._fits(tok))
                self.used += tok; self.inflight.add(job.id)
                self.stats["peak_images"] = max(self.stats["peak_images"], len(self.inflight))
                self.stats["peak_tokens"] = max(self.stats["peak_tokens"], self.used)
            t = asyncio.create_task(self._job(job, img, tok, source))
            active.add(t); t.add_done_callback(active.discard)
            self.tasks[job.id] = t
        await prep
        if active:
            await asyncio.gather(*active)

    async def _ask(self, job, img, qi, primed=None):
        rid = f"{job.id}:{qi}:{next(self.seq)}"
        kw = {"priority": 1 if qi == 0 else 0} if self.priority else {}
        final = None
        async for out in self.llm.generate({"prompt": self.tmpl[C.PROMPTS[qi]], "multi_modal_data": {"image": img}},
                                           self.sp, rid, **kw):
            if primed is not None and not primed.is_set():
                primed.set()  # first output: question 1's prefill is done, the image is cached
            final = out
        o = final.outputs[0]
        return o.text, len(o.token_ids)

    async def _job(self, job, img, tok, source):
        started = time.time()
        tasks = []
        try:
            primed = asyncio.Event()
            first = asyncio.create_task(self._ask(job, img, 0, primed))
            tasks.append(first)
            waiter = asyncio.create_task(primed.wait())
            await asyncio.wait({first, waiter}, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if first.done() and first.exception():
                raise first.exception()
            tasks += [asyncio.create_task(self._ask(job, img, qi)) for qi in range(1, N_Q)]
            res = await asyncio.gather(*tasks)
            out_tok = sum(n for _, n in res)
            self.stats["done"] += 1; self.stats["pairs"] += N_Q; self.stats["out_tokens"] += out_tok
            await source.finish(job, {"answers": [t for t, _ in res], "out_tokens": out_tok,
                                      "started_at": started, "finished_at": time.time()})
        except asyncio.CancelledError:  # job cancelled by the client (RedisSource.watch_cancel)
            for t in tasks:  # cancelling a generate() task aborts its vLLM request
                t.cancel()
            await source.fail(job, "cancelled")
        except Exception as e:
            for t in tasks:
                t.cancel()
            self.stats["failed"] += 1
            await source.fail(job, f"engine_error: {e!r}"[:300])
        finally:
            self.tasks.pop(job.id, None)
            async with self.cv:
                self.used -= tok; self.inflight.discard(job.id)
                self.cv.notify_all()


class ManifestSource:
    """Phase 2: the first N manifest images as jobs (same images bench.py uses for --images N)."""
    def __init__(self, rows, answers_path=None):
        self.it = iter(rows)
        self.lat, self.out = [], open(answers_path, "a") if answers_path else None
        self.t0 = None

    async def get(self):
        if self.t0 is None:
            self.t0 = time.time()
        r = next(self.it, None)
        return Job(id=str(r["_i"]), path=r["path"]) if r else None

    async def finish(self, job, res):
        self.lat.append(res["finished_at"] - self.t0)
        if self.out:
            self.out.write(json.dumps({"path": job.path, "answers": res["answers"]}) + "\n")

    async def fail(self, job, err):
        print(f"  job {job.id} failed: {err}"[:300], flush=True)


class RedisSource:
    """Service: jobs from the Redis stream (see store.py). At-least-once: an entry is XACKed only when
    its job has ended, so jobs held by a crashed worker are re-read (own pending entries) or claimed
    (other consumers' entries idle > --reclaim-s) at start-up. Answers are deterministic (temperature
    0), so a re-run job gives the same result."""
    def __init__(self, url, consumer, reclaim_s):
        import redis.asyncio as aioredis
        import store as S
        self.S, self.r = S, aioredis.from_url(url, decode_responses=True)
        self.consumer, self.reclaim_ms = consumer, int(reclaim_s * 1000)
        self.buf, self.backlog, self.backlog_id, self.stopping = [], True, "0", False
        self.ended_at = []  # completion times, for the rate the API uses for eta / Retry-After
        self.counts = {"done": 0, "failed": 0, "cancelled": 0, "retried": 0, "reclaimed": 0}

    async def setup(self):
        S = self.S
        try:
            await self.r.xgroup_create(S.STREAM, S.GROUP, id="0", mkstream=True)
        except Exception as e:
            if "BUSYGROUP" not in str(e):
                raise
        # Redis 6.0: no XPENDING IDLE / XAUTOCLAIM, so filter idle time here (XCLAIM re-checks it)
        pend = await self.r.xpending_range(S.STREAM, S.GROUP, min="-", max="+", count=100_000)
        others = [p["message_id"] for p in pend
                  if p["consumer"] != self.consumer and p["time_since_delivered"] >= self.reclaim_ms]
        if others:
            await self.r.xclaim(S.STREAM, S.GROUP, self.consumer, self.reclaim_ms, others)
        mine = await self.r.xpending_range(S.STREAM, S.GROUP, min="-", max="+", count=100_000, consumername=self.consumer)
        self.counts["reclaimed"] = len(mine)
        print(f"redis: {await self.r.xlen(S.STREAM):,} jobs queued or running; {len(mine):,} pending for "
              f"{self.consumer} (re-run first, {len(others):,} claimed from other consumers)", flush=True)

    def stop(self):
        print("stopping: no new jobs are read; finishing the jobs already taken", flush=True)
        self.stopping = True

    async def get(self):
        S = self.S
        while not self.stopping:
            if not self.buf:
                start = self.backlog_id if self.backlog else ">"
                resp = await self.r.xreadgroup(S.GROUP, self.consumer, {S.STREAM: start}, count=64,
                                               block=None if self.backlog else 1000)
                entries = resp[0][1] if resp else []
                if self.backlog and not entries:
                    self.backlog = False  # own pending entries done; now new entries
                    continue
                self.buf = entries
                continue
            eid, fields = self.buf.pop(0)
            if self.backlog:
                self.backlog_id = eid
            job = await self._take(eid, fields)
            if job:
                return job
        return None

    async def _take(self, eid, fields):
        S = self.S
        job_id = (fields or {}).get("job_id")
        h = await self.r.hgetall(S.job_key(job_id)) if job_id else {}
        if not h or h.get("status") in S.ENDED:  # expired, or ended just before a crash
            await self._ack(eid)
            return None
        job = Job(id=job_id, path=h["path"], meta={"entry": eid, "attempts": int(h.get("attempts", 0)),
                                                   "queued_at": float(h.get("queued_at", 0))})
        if h.get("cancel"):
            await self.fail(job, "cancelled")
            return None
        if h.get("deadline") and float(h["deadline"]) < S.now():
            await self.fail(job, "expired: deadline passed while queued")
            return None
        try:
            S.check_path(job.path)
        except ValueError as e:
            await self.fail(job, f"image_unreadable: {e}")
            return None
        await self.r.hset(S.job_key(job_id), mapping={"status": S.RUNNING, "started_at": S.now()})
        return job

    async def _ack(self, eid):
        async with self.r.pipeline(transaction=True) as p:
            p.xack(self.S.STREAM, self.S.GROUP, eid)
            p.xdel(self.S.STREAM, eid)
            await p.execute()

    async def _end(self, job, mapping):
        S = self.S
        async with self.r.pipeline(transaction=True) as p:
            p.hset(S.job_key(job.id), mapping=mapping)
            p.expire(S.job_key(job.id), S.TTL_S)
            p.xack(S.STREAM, S.GROUP, job.meta["entry"])
            p.xdel(S.STREAM, job.meta["entry"])
            p.publish(S.DONE, job.id)
            await p.execute()
        self.ended_at.append(time.time())

    async def finish(self, job, res):
        self.counts["done"] += 1
        await self._end(job, {"status": self.S.DONE_S, "answers": json.dumps(res["answers"]),
                              "out_tokens": res["out_tokens"], "started_at": res["started_at"],
                              "finished_at": res["finished_at"], "error": ""})

    async def fail(self, job, err):
        S = self.S
        if err.startswith("engine_error") and job.meta["attempts"] < 1:  # retry once, at the back of the queue
            self.counts["retried"] += 1
            async with self.r.pipeline(transaction=True) as p:
                p.hset(S.job_key(job.id), mapping={"status": S.QUEUED, "attempts": job.meta["attempts"] + 1, "error": err})
                p.xadd(S.STREAM, {"job_id": job.id})
                p.xack(S.STREAM, S.GROUP, job.meta["entry"])
                p.xdel(S.STREAM, job.meta["entry"])
                await p.execute()
            return
        status = S.CANCELLED if err.startswith("cancelled") else S.FAILED
        self.counts["cancelled" if status == S.CANCELLED else "failed"] += 1
        print(f"  job {job.id} {status}: {err}"[:300], flush=True)
        await self._end(job, {"status": status, "error": err, "finished_at": S.now()})

    async def watch_cancel(self, sched, every=2.0):
        """Abort running jobs whose cancel flag the API set."""
        while True:
            await asyncio.sleep(every)
            ids = list(sched.tasks)
            if not ids:
                continue
            async with self.r.pipeline(transaction=False) as p:
                for i in ids:
                    p.hget(self.S.job_key(i), "cancel")
                flags = await p.execute()
            for i, f in zip(ids, flags):
                t = sched.tasks.get(i)
                if f and t:
                    t.cancel()

    async def publish_stats(self, sched, every=2.0, window=30.0):
        while True:
            t = time.time()
            self.ended_at = [x for x in self.ended_at if x > t - window]
            await self.r.hset(self.S.STATS, mapping={
                "rate": round(len(self.ended_at) / window, 3), "in_flight": len(sched.inflight),
                "tokens_in_flight": sched.used, "updated_at": t, **{f"{k}_total": v for k, v in self.counts.items()}})
            await asyncio.sleep(every)


async def serve(a):
    """Service mode: take jobs from Redis until SIGTERM/SIGINT."""
    import signal
    from prometheus_client import Gauge, start_http_server
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    model = C.model_path(a.variant)
    overrides = C.parse_overrides(a.set)
    llm = make_engine(model, overrides, a.priority)
    try:
        kv = kv_tokens(llm)
        budget, max_images = limits(a, kv)
        sched = Scheduler(llm, model, budget, max_images, a.priority, a.prep_workers, a.ready)
        await sched.run(ManifestSource([{"_i": "warm", "path": warmup_image()}]))
        Gauge("svc_images_in_flight", "images being answered").set_function(lambda: len(sched.inflight))
        Gauge("svc_tokens_in_flight", "image tokens of the images in flight").set_function(lambda: sched.used)
        Gauge("svc_token_budget", "admission token budget (0 = off)").set(budget)
        start_http_server(a.metrics_port)
        src = RedisSource(a.redis, a.consumer, a.reclaim_s)
        await src.setup()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, src.stop)
        bg = [asyncio.create_task(src.watch_cancel(sched)), asyncio.create_task(src.publish_stats(sched))]
        print(f"worker {a.consumer} ready | KV cache {kv:,} tokens | concurrency {a.concurrency} requests = "
              f"{max_images} images | token budget {budget or 'off'} | priority {'on' if a.priority else 'off'} | metrics :{a.metrics_port}", flush=True)
        await sched.run(src)
        for t in bg:
            t.cancel()
        print(f"worker stopped: {src.counts}", flush=True)
    finally:
        llm.shutdown()


def make_engine(model, overrides, priority):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    args = C.engine_args(overrides)
    if priority:
        args["scheduling_policy"] = "priority"
    return AsyncLLM.from_engine_args(AsyncEngineArgs(model=model, disable_log_stats=False, **args))


def limits(a, kv):
    """-> (token budget or 0 = off, max images in flight). Default: like bench.py, --concurrency
    requests in flight with an image's N_Q requests counted from its admission (M4 / fixed M2b)."""
    budget = a.token_budget or (int(kv * a.budget_frac) if a.budget_frac else 0)
    return budget, a.max_images or max(1, a.concurrency // N_Q)


def kv_tokens(llm):
    cc = llm.vllm_config.cache_config
    return (cc.num_gpu_blocks or 0) * cc.block_size


async def progress(s, src, every):
    t0 = time.time()
    while True:
        await asyncio.sleep(every)
        el = time.time() - t0
        print(f"  [{time.strftime('%H:%M:%S')}] images done {s.stats['done']:,} | {s.stats['pairs'] / el:.1f} pairs/s | "
              f"in flight {len(s.inflight)} images, {s.used:,} tokens | failed {s.stats['failed']}", flush=True)


async def timed_run(a):
    from bench import read_manifest, save, pct
    model = C.model_path(a.variant)
    overrides = C.parse_overrides(a.set)
    rows = read_manifest()[a.offset: a.offset + a.images]
    for i, r in enumerate(rows):
        r["_i"] = i
    llm = make_engine(model, overrides, a.priority)
    try:
        if a.metrics_port:  # watch vLLM's counters (cache hits, prompt tokens) during the run
            from prometheus_client import start_http_server
            start_http_server(a.metrics_port)
        kv = kv_tokens(llm)
        budget, max_images = limits(a, kv)
        print(f"SVC: {len(rows):,} images ({len(rows) * N_Q:,} pairs) | KV cache {kv:,} tokens | concurrency "
              f"{a.concurrency} requests = {max_images} images | token budget {budget or 'off'} | "
              f"priority {'on' if a.priority else 'off'}", flush=True)
        sched = Scheduler(llm, model, budget, max_images, a.priority, a.prep_workers, a.ready)
        warm = ManifestSource([{"_i": "warm", "path": warmup_image()}])
        await sched.run(warm)
        sched.stats.update(done=0, failed=0, pairs=0, out_tokens=0, peak_images=0, peak_tokens=0)
        await asyncio.sleep(1)
        before = engine_counters()
        src = ManifestSource(rows, a.answers)
        rep = asyncio.create_task(progress(sched, src, a.progress))
        start = time.perf_counter()
        await sched.run(src)
        wall = time.perf_counter() - start
        rep.cancel()
        await asyncio.sleep(2)  # let the last stats reach the Prometheus counters
        after = engine_counters()
    finally:
        llm.shutdown()
    st, done = sched.stats, sched.stats["done"]
    d = {k: after.get(k, 0) - before.get(k, 0) for k in COUNTERS}
    rec = {"kind": "run", "tag": a.tag, "method": "SVC", "order": "grouped", "variant": a.variant,
           "overrides": overrides, "concurrency": a.concurrency, "max_images": max_images, "token_budget": budget, "kv_tokens": kv,
           "priority": a.priority, "images": len(rows), "images_done": done, "questions": N_Q,
           "wall_s": round(wall, 1), "pairs_per_s": round(st["pairs"] / wall, 2), "images_per_s": round(done / wall, 2),
           "errors": st["failed"], "out_tokens_per_image": round(st["out_tokens"] / max(done, 1), 1),
           "job_latency_p50_s": round(pct(src.lat, 0.5), 2) if src.lat else None,
           "job_latency_p95_s": round(pct(src.lat, 0.95), 2) if src.lat else None,
           "peak_images_in_flight": st["peak_images"], "peak_tokens_in_flight": st["peak_tokens"], "late_prepared": 0}
    q, h = d["vllm:prefix_cache_queries"], d["vllm:prefix_cache_hits"]
    if q:
        rec.update({"prefix_cache_hit_rate": round(h / q, 3), "prefill_tokens_per_image": round((q - h) / len(rows)),
                    "prompt_tokens_per_image": round(q / len(rows))})
    else:
        print("warning: no prefix-cache counters read from the engine", flush=True)
    save(rec)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=5000)
    ap.add_argument("--offset", type=int, default=0, help="timed mode: skip this many manifest images")
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.DEFAULT_VARIANT)
    ap.add_argument("--set", action="append", default=[], help="engine override key=value")
    ap.add_argument("--concurrency", type=int, default=512,
                    help="requests in flight, an image's questions counted from its admission (as bench.py)")
    ap.add_argument("--max-images", type=int, default=0, help="images in flight (default: concurrency // questions)")
    ap.add_argument("--budget-frac", type=float, default=0, help="optional extra limit: image tokens in flight "
                    "as a share of the KV cache (0 = off)")
    ap.add_argument("--token-budget", type=int, default=0, help="optional extra limit in tokens (overrides --budget-frac)")
    ap.add_argument("--priority", action="store_true", help="vLLM priority scheduling: fan-outs before new images")
    ap.add_argument("--prep-workers", type=int, default=16, help="image decode threads")
    ap.add_argument("--ready", type=int, default=1024, help="decoded images kept ready ahead of admission")
    ap.add_argument("--answers", help="also append answers to this JSONL file")
    ap.add_argument("--progress", type=float, default=30)
    ap.add_argument("--tag", default="svc")
    ap.add_argument("--serve", action="store_true", help="service mode: take jobs from Redis")
    ap.add_argument("--redis", default=os.environ.get("SVC_REDIS", "redis://localhost:6379/0"))
    ap.add_argument("--consumer", default="gpu0", help="consumer name (one per GPU)")
    ap.add_argument("--reclaim-s", type=float, default=60, help="claim other consumers' jobs idle this long")
    ap.add_argument("--metrics-port", type=int, default=9101)
    a = ap.parse_args()
    asyncio.run(serve(a) if a.serve else timed_run(a))
