"""Maximum throughput of vLLM's image prefix cache, per serving method.

No cameras and no latency budget: a job is one image with its 10 questions (100K images = 1M
image-question pairs). A run submits N images that no earlier run of the process used, as fast as
vLLM accepts them, keeping --concurrency requests in flight, and measures pairs/s and how often
an image's prefill was reused from the prefix cache. Only the shared system prompt stays cached
from before the run, so image prefills are the cached content that is kept or evicted.

Methods (how a job's 10 questions reach vLLM):
  M1   10 independent pair requests; the order of all pairs is set by --order   (online server)
  M2   a job's 10 requests sent at the same moment                              (online server)
  M2b  question 1, then the other 9 once its first token arrives               (online server)
  M3   1 combined request, all 10 answers as JSON                               (online server)
  M4   in-process engine, jobs in image order: question 1 first, the other 9
       after its prefill (an organised schedule)                               (offline engine)

Pair order (M1 only; M2-M4 always keep an image's questions together):
  grouped        img1 q1..q10, img2 q1..q10, ...
  interleave:D   q1 for D images, then q2 for the same D images, ...: an image is needed again
                 after about D other pairs
  shuffled       all pairs in random order (no planned reuse)

Requests carry the image inline as base64 JPEG (never a file path). Base64 payloads (online) and
decoded images (M4) are prepared before the clock starts, within --decode-gb.

Online methods (M1-M3) send from --workers client processes (default 25) so the client is never the
limit; --concurrency is the total in flight, split across them. M1 deals the global pair order out
round-robin (pair k to worker k mod N), M2-M3 deal images round-robin, so all workers advance through
the order together and reuse distances are kept. Workers report every answer to this process, which
counts them and times the run.

  python bench.py run  --method M1 --order interleave:512 --images 5000   (online: python serve.py first)
  python bench.py run  --method M4 --images 5000
  python bench.py full --method M2b             (all images, resumable, answers saved)
Results are appended to results/results.jsonl; sweep.py runs every method and order.
"""
import argparse, asyncio, base64, csv, json, multiprocessing as mp, os, queue, random, re, resource, threading, time, urllib.request
import config as C
from engine import WANT, warmup_image

ONLINE = ("M1", "M2", "M2b", "M3")
METHODS = ONLINE + ("M4",)
RESULTS = "results"
N_Q = len(C.PROMPTS)
# around the ~220-image cache of the 4B model on a 48 GB card (BF16 KV): two well inside it, one past it
DEFAULT_ORDERS = ["grouped", "interleave:32", "interleave:128", "interleave:512", "shuffled"]


# ---------------- images and pair order ----------------
def read_manifest(path="data/manifest.csv"):
    """Images in a fixed order that mixes all sources (cameras shuffled with a fixed seed, frames in
    time order within one), so the images a run uses are not all from one dataset."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert rows, f"{path} is empty; run prepare_data.py"
    cams = sorted({r["camera"] for r in rows})
    random.Random(0).shuffle(cams)
    order = {c: k for k, c in enumerate(cams)}
    rows.sort(key=lambda r: (order[r["camera"]], float(r["ts"])))
    return rows


class FramePool:
    """Hands out images in manifest order; each run gets images not used before (until it wraps)."""
    def __init__(self, rows):
        self.rows, self.i, self.wrapped = rows, 0, False

    def take(self, n):
        out = []
        for _ in range(n):
            if self.i >= len(self.rows):
                self.i = 0
                if not self.wrapped:
                    print("note: image pool wrapped; later runs reuse images (cache hits across runs)")
                self.wrapped = True
            out.append(self.rows[self.i]); self.i += 1
        return out


def check_order(order):
    if order in ("grouped", "shuffled") or re.fullmatch(r"interleave:[1-9]\d*", order):
        return order
    raise argparse.ArgumentTypeError(f"order must be grouped, shuffled or interleave:D, not {order!r}")


def pair_order(n_images, order, seed=0):
    """[(image index, question index)] in submission order (M1)."""
    if order == "shuffled":
        pairs = [(i, q) for i in range(n_images) for q in range(N_Q)]
        random.Random(seed).shuffle(pairs)
        return pairs
    d = 1 if order == "grouped" else int(order.split(":")[1])
    out = []
    for b in range(0, n_images, d):
        block = range(b, min(b + d, n_images))
        out += [(i, q) for q in range(N_Q) for i in block]
    return out


# ---------------- per-job tracking ----------------
def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class Tracker:
    """Counts each job's answers. Job latency (first request sent -> last answer) is recorded for
    information only; throughput is the result."""
    def __init__(self, n_parts, sink=None, is_json=False, progress_every=60):
        self.n_parts, self.sink, self.is_json = n_parts, sink, is_json
        self.jobs, self.lat = {}, []
        self.ok_pairs, self.out_tok, self.errors, self.json_bad = 0, 0, 0, 0
        self.progress_every, self.last_report, self.window_pairs = progress_every, time.perf_counter(), 0

    def start(self, key, row, t=None):
        t = time.perf_counter() if t is None else t
        if key not in self.jobs:
            self.jobs[key] = {"row": row, "t": t, "left": self.n_parts, "ans": [None] * self.n_parts}
        else:  # M1: an image's pairs may come from several workers; its job starts at the first
            self.jobs[key]["t"] = min(self.jobs[key]["t"], t)

    def part(self, key, i, text, toks, err=False, t=None):
        f = self.jobs.get(key)
        if f is None:
            return
        f["ans"][i] = text
        self.out_tok += toks
        self.errors += bool(err)
        if not err:  # M3 answers all questions in one request
            n = N_Q if self.n_parts == 1 else 1
            self.ok_pairs += n; self.window_pairs += n
        f["left"] -= 1
        if f["left"] == 0:
            self.lat.append((time.perf_counter() if t is None else t) - f["t"])
            del self.jobs[key]
            if self.is_json and parse_json(text) is None:
                self.json_bad += 1
            if self.sink:
                self.sink(f["row"], f["ans"], self.lat[-1])
        self.progress()

    def progress(self, force=False):
        now = time.perf_counter()
        if force or now - self.last_report >= self.progress_every:
            rate = self.window_pairs / max(now - self.last_report, 1e-9)
            print(f"  [{time.strftime('%H:%M:%S')}] images done {len(self.lat):,} | {rate:.1f} pairs/s | "
                  f"jobs in flight {len(self.jobs)} | errors {self.errors}", flush=True)
            self.last_report, self.window_pairs = now, 0


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


# ---------------- online methods ----------------
def raise_fd_limit():
    """Thousands of concurrent requests need thousands of sockets; the default soft limit is often 1024."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = hard if hard != resource.RLIM_INFINITY else 65536
    if soft < want:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ValueError, OSError) as e:
            print(f"warning: open-file limit stays {soft} ({e}); high rates may fail with 'Too many open files'")


def make_client(timeout):
    """Plain httpx client without a connection cap (a cap would queue requests client-side at high load
    and count that queueing as server latency)."""
    import httpx
    raise_fd_limit()
    return httpx.AsyncClient(timeout=timeout,
                             limits=httpx.Limits(max_connections=None, max_keepalive_connections=None))


def image_payload(path):
    """The frame as it goes into a request: a base64 data URL of the JPEG bytes (no file paths)."""
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        return f"data:{mime};base64,".encode() + base64.b64encode(f.read())


_IMG = "@@IMAGE@@"
_BODIES = {}


def body_parts(model, q, max_tokens, stream):
    """Request JSON split around the image, serialized once; a request is then pre + image + post
    (one byte copy) instead of JSON-encoding a ~270 KB string per request on the client."""
    key = (model, q, max_tokens, stream)
    if key not in _BODIES:
        body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "messages": [
            {"role": "system", "content": C.SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _IMG}},
                                         {"type": "text", "text": q}]}]}
        if stream:
            body.update(stream=True, stream_options={"include_usage": True})
        pre, post = json.dumps(body).encode().split(_IMG.encode())
        _BODIES[key] = (pre, post)
    return _BODIES[key]


async def call(http, base_url, model, img, q, max_tokens, on_first=None):
    """One request with the image inline (base64). With on_first, streams and calls on_first() when the
    first token arrives (the image prefix has been prefilled and cached by then)."""
    pre, post = body_parts(model, q, max_tokens, on_first is not None)
    kw = {"content": pre + img + post, "headers": {"Content-Type": "application/json"}}
    url = base_url.rstrip("/") + "/chat/completions"
    if on_first is None:
        r = await http.post(url, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        d = r.json()
        return d["choices"][0]["message"]["content"] or "", d["usage"]["completion_tokens"]
    parts, toks, fired = [], 0, False
    async with http.stream("POST", url, **kw) as r:
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:200]!r}")
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = json.loads(data)
            if "error" in ch:
                raise RuntimeError(str(ch["error"])[:200])
            if ch.get("choices") and ch["choices"][0].get("delta", {}).get("content") is not None:
                if not fired:
                    fired = True; on_first()
                parts.append(ch["choices"][0]["delta"]["content"])
            if ch.get("usage"):
                toks = ch["usage"]["completion_tokens"]
    if not fired:
        on_first()
    return "".join(parts), toks


def server_metrics(url, names=WANT):
    out = {}
    try:
        text = urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/metrics", timeout=10).read().decode()
    except Exception as e:
        print("warning: could not read /metrics:", e)
        return out
    for line in text.splitlines():
        m = re.match(r"^(vllm:[a-z_]+?)(?:_total)?(?:\{.*\})?\s+(\S+)$", line)
        if m and m.group(1) in names:
            out[m.group(1)] = out.get(m.group(1), 0) + float(m.group(2))
    return out


def wait_server_idle(url, timeout=300):
    """After an aborted step the server may still be finishing or aborting requests; start the next
    step only when nothing is running or waiting, so steps don't overlap."""
    t0 = time.time()
    names = ("vllm:num_requests_running", "vllm:num_requests_waiting")
    while time.time() - t0 < timeout:
        m = server_metrics(url, names)
        if not m or sum(m.values()) == 0:
            return
        time.sleep(2)
    print(f"warning: server still busy after {timeout}s; next step may be affected")


async def run_online(a, method, rows, pre, tracker, model, pairs=None):
    """Saturation: submit as fast as --concurrency request slots free up."""
    client = make_client(a.timeout)
    sem = asyncio.Semaphore(a.concurrency)
    if method == "M2b" and a.concurrency < N_Q:
        raise SystemExit(f"M2b needs at least {N_Q} request slots per client worker (has {a.concurrency})")
    tasks = set()

    def spawn(coro):
        t = asyncio.create_task(coro); tasks.add(t); t.add_done_callback(tasks.discard)

    async def image(i, parts):
        """The prepared payload; a late one is prepared off the event loop. None if unreadable."""
        try:
            return pre.get(i) if pre.ready(i) else await asyncio.to_thread(pre.get, i)
        except Exception as e:
            print(f"  image error: {rows[i]['path']}: {e!r}"[:200])
            tracker.start(i, rows[i])
            for qi in parts:
                tracker.part(i, qi, None, 0, err=True)

    async def request(i, qi, img, on_first):
        q, mt = (C.COMBINED_PROMPT, C.MAX_TOKENS_COMBINED) if method == "M3" else (C.PROMPTS[qi], C.MAX_TOKENS_SEPARATE)
        try:
            text, toks = await call(client, a.url, model, img, q, mt, on_first)
            tracker.part(i, qi, text, toks)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print("  request error:", repr(e)[:200])
            tracker.part(i, qi, None, 0, err=True)
            if on_first:
                on_first()
        finally:
            sem.release()

    async def submit(i, qi, img, on_first=None, reserved=False):
        if not reserved:
            await sem.acquire()
        tracker.start(i, rows[i])
        spawn(request(i, qi, img, on_first))

    async def fan_out(i, img, primed):
        await primed.wait()
        for qi in range(1, N_Q):
            await submit(i, qi, img, reserved=True)  # slots reserved when question 1 was sent

    start = time.perf_counter()
    if method == "M1":
        for i, qi in pairs:
            img = await image(i, [qi])
            if img is not None:
                await submit(i, qi, img)
    else:
        for i in range(len(rows)):
            img = await image(i, range(tracker.n_parts))
            if img is None:
                continue
            if method == "M2b":
                # Reserve the slots of the other questions before starting a new image (as M4 does), so
                # new images cannot crowd out fan-outs and push primed images out of the prefix cache.
                for _ in range(N_Q - 1):
                    await sem.acquire()
                primed = asyncio.Event()
                await submit(i, 0, img, primed.set)
                spawn(fan_out(i, img, primed))
            else:  # M2: all requests at once; M3: 1 combined request
                for qi in range(tracker.n_parts):
                    await submit(i, qi, img)
    while tasks:
        await asyncio.wait(list(tasks))
    wall = time.perf_counter() - start
    await client.aclose()
    return wall


async def online_warmup(a, model):
    client = make_client(600)
    await call(client, a.url, model, image_payload(warmup_image()), C.PROMPTS[0], 8)
    await client.aclose()


class _Reporter:
    """Stands in for the Tracker inside a client worker: sends each event, with its time and the
    image's index in the whole run, to the main process."""
    def __init__(self, q, gidx, n_parts):
        self.q, self.g, self.n_parts = q, gidx, n_parts

    def start(self, i, row):
        self.q.put(("s", self.g[i], time.perf_counter()))

    def part(self, i, qi, text, toks, err=False):
        self.q.put(("p", self.g[i], qi, text, toks, err, time.perf_counter()))


def _online_worker(wid, a, method, rows, gidx, pairs, uses, budget_gb, n_parts, model, q, go, parent):
    """One client process: prepare its images, wait for the start signal, send its share of requests."""
    def watchdog():  # the main process died (e.g. SIGKILL): stop sending to the server
        while True:
            time.sleep(2)
            if os.getppid() != parent:
                os._exit(1)
    threading.Thread(target=watchdog, daemon=True).start()
    pre = None
    try:
        pre = Predecoder([r["path"] for r in rows], image_payload, budget_gb, uses=uses, size=len,
                         workers=2, quiet=True)
        n_ready = pre.wait_ready()
        q.put(("ready", wid, n_ready))
        go.wait()
        asyncio.run(run_online(a, method, rows, pre, _Reporter(q, gidx, n_parts), model, pairs))
        q.put(("done", wid, pre.stats(n_ready)))
    except BaseException as e:
        q.put(("fail", wid, repr(e)[:300]))
        raise
    finally:
        if pre:
            pre.close()


def run_online_workers(a, method, rows, tracker, model, pairs=None):
    """Spread one online run over --workers client processes. Returns (wall, prep stats, metrics
    before the start). --concurrency stays the total in flight."""
    n = max(1, min(a.workers, a.concurrency))
    if pairs is not None:  # M1: pair k -> worker k mod n keeps the global order
        shards = [pairs[w::n] for w in range(n)]
    else:  # M2-M3: image i -> worker i mod n
        shards = [[(i, None) for i in range(w, len(rows), n)] for w in range(n)]
    ctx = mp.get_context("spawn")
    q, go = ctx.Queue(), ctx.Event()
    procs = []
    base, extra = divmod(a.concurrency, n)
    for w, shard in enumerate(shards):
        gidx = list(dict.fromkeys(i for i, _ in shard))  # this worker's images, in first-use order
        loc = {g: k for k, g in enumerate(gidx)}
        uses = [0] * len(gidx)
        for i, _ in shard:
            uses[loc[i]] += 1
        wa = argparse.Namespace(**vars(a)); wa.concurrency = base + (w < extra)
        local_pairs = [(loc[i], qi) for i, qi in shard] if pairs is not None else None
        p = ctx.Process(target=_online_worker, daemon=True,
                        args=(w, wa, method, [rows[g] for g in gidx], gidx, local_pairs,
                              uses if pairs is not None else 1, a.decode_gb / n, tracker.n_parts,
                              model, q, go, os.getpid()))
        procs.append(p)

    def get():
        while True:
            try:
                return q.get(timeout=2)
            except queue.Empty:
                dead = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(f"a client worker exited with code {dead[0]}")

    try:
        for p in procs:
            p.start()
        ready, n_ready = 0, 0
        t_prep = time.perf_counter()
        while ready < n:
            m = get()
            if m[0] == "fail":
                raise RuntimeError(f"client worker {m[1]} failed: {m[2]}")
            ready += 1; n_ready += m[2]
        print(f"  {n} client workers ({a.concurrency} requests in flight in total) prepared {n_ready:,} "
              f"image payloads in {time.perf_counter() - t_prep:.1f}s before the start", flush=True)
        before = server_metrics(a.url)
        start = t_end = time.perf_counter()
        go.set()
        done, stats = 0, []
        while done < n:
            m = get()
            if m[0] == "s":
                tracker.start(m[1], rows[m[1]], m[2])
            elif m[0] == "p":
                tracker.part(m[1], m[2], m[3], m[4], m[5], m[6])
                t_end = max(t_end, m[6])
            elif m[0] == "done":
                done += 1; stats.append(m[2])
            elif m[0] == "fail":
                raise RuntimeError(f"client worker {m[1]} failed: {m[2]}")
        for p in procs:
            p.join(30)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(10)
    prep = {"prepared_before_start": sum(s["prepared_before_start"] for s in stats),
            "late_prepared": sum(s["late_prepared"] for s in stats),
            "prepare_buffer_peak_gb": round(sum(s["prepare_buffer_peak_gb"] for s in stats), 1),
            "client_workers": n}
    return t_end - start, prep, before


# ---------------- preparing images before the clock starts ----------------
class Predecoder:
    """Prepares a run's images on background threads before the timed run: decoded images (M4) or
    base64 request payloads (online). Images are prepared in first-use order and kept until their
    last use (`uses` per image). Everything is prepared up front if it fits in --decode-gb;
    otherwise the buffer is filled to the budget and the threads keep working ahead during the run.
    An image not ready in time is prepared on the spot and counted as late."""
    def __init__(self, paths, load, budget_gb, order=None, uses=1, workers=8,
                 size=lambda img: img.width * img.height * 4, quiet=False):  # Pillow: RGB is 4 bytes/pixel
        self.paths, self.load, self.budget, self.size = paths, load, budget_gb * 1e9, size
        self.quiet = quiet
        self.order = order if order is not None else list(range(len(paths)))
        self.left = {i: uses if isinstance(uses, int) else uses[i] for i in self.order}  # uses: int or per image
        self.imgs, self.used, self.next, self.late, self.peak, self.failed = {}, 0, 0, 0, 0, 0
        self.stop = False
        self.cv = threading.Condition()
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(min(workers, os.cpu_count() or 1))]
        for t in self.threads:
            t.start()

    def _store(self, i, img):  # caller holds the lock
        if i not in self.imgs and self.left[i] > 0:
            size = self.size(img)
            self.imgs[i] = (img, size); self.used += size
            self.peak = max(self.peak, self.used)
            self.cv.notify_all()

    def _work(self):
        while True:
            with self.cv:
                while not self.stop and self.next < len(self.order) and self.used >= self.budget:
                    self.cv.wait()
                if self.stop or self.next >= len(self.order):
                    return
                i = self.order[self.next]; self.next += 1
            try:
                img = self.load(self.paths[i])
            except Exception as e:  # the run retries it; a second failure counts as an error
                print(f"  prepare failed: {self.paths[i]}: {e!r}"[:200])
                with self.cv:
                    self.failed += 1; self.cv.notify_all()
                continue
            with self.cv:
                self._store(i, img)

    def wait_ready(self):
        t0 = time.perf_counter()
        with self.cv:
            while self.next < len(self.order) or len(self.imgs) + self.failed < len(self.order):
                if self.used >= self.budget:
                    break
                if self.next >= len(self.order) and all(not t.is_alive() for t in self.threads):
                    break
                self.cv.wait(1)
            n, gb = len(self.imgs), self.used / 1e9
        note = "" if n == len(self.order) else "; the rest is prepared during the run (budget --decode-gb)"
        if not self.quiet:
            print(f"  prepared {n:,} of {len(self.order):,} images ({gb:.1f} GB) in "
                  f"{time.perf_counter() - t0:.1f}s before the start{note}", flush=True)
        return n

    def ready(self, i):
        with self.cv:
            return i in self.imgs

    def _take(self, i):  # caller holds the lock; i is in imgs
        img, size = self.imgs[i]
        self.left[i] -= 1
        if self.left[i] <= 0:
            del self.imgs[i]; self.used -= size
            self.cv.notify_all()
        return img

    def get(self, i):
        with self.cv:
            if i in self.imgs:
                return self._take(i)
            self.late += 1
        img = self.load(self.paths[i])
        with self.cv:
            self._store(i, img)  # kept if it has later uses
            return self._take(i) if i in self.imgs else img

    def stats(self, n_ready):
        return {"prepared_before_start": n_ready, "late_prepared": self.late,
                "prepare_buffer_peak_gb": round(self.peak / 1e9, 1)}

    def close(self):
        with self.cv:
            self.stop = True
            self.imgs.clear(); self.used = 0
            self.cv.notify_all()
        for t in self.threads:
            t.join()


# ---------------- M4: in-process engine, organised schedule ----------------
class M4Worker:
    def __init__(self, model, overrides):
        from vllm import SamplingParams
        from engine import make_llm, templates, load_image
        self.llm = make_llm(model, overrides)
        self.eng = self.llm.llm_engine
        self.tmpl = templates(model, C.PROMPTS)
        self.sp = SamplingParams(temperature=0, max_tokens=C.MAX_TOKENS_SEPARATE)
        self.load = load_image
        self.llm.generate({"prompt": self.tmpl[C.PROMPTS[0]],
                           "multi_modal_data": {"image": self.load(warmup_image())}},
                          SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)
        self.rid = 0
        self.prep_stats = {}

    def metrics(self):
        from engine import engine_metrics
        return engine_metrics(self.llm)

    def run(self, a, rows, tracker):
        """Jobs in image order; keeps --concurrency requests in the engine (counting fan-outs still
        to come). Question 1 first; questions 2-10 once question 1 has its first output (its
        prefill, and so the image, is in the prefix cache by then)."""
        live, primed = set(), {}
        pre = Predecoder([r["path"] for r in rows], self.load, a.decode_gb)
        n_ready = pre.wait_ready()

        def add(i, qi, img):
            rid = f"{i}:{qi}:{self.rid}"; self.rid += 1
            self.eng.add_request(rid, {"prompt": self.tmpl[C.PROMPTS[qi]], "multi_modal_data": {"image": img}}, self.sp)
            live.add(rid)

        nxt = 0
        start = time.perf_counter()
        try:
            while True:
                while nxt < len(rows) and len(live) + (N_Q - 1) * len(primed) < a.concurrency:
                    i = nxt; nxt += 1
                    tracker.start(i, rows[i])
                    try:
                        img = pre.get(i)
                    except Exception as e:
                        print(f"  image error: {rows[i]['path']}: {e!r}"[:200])
                        for qi in range(N_Q):
                            tracker.part(i, qi, None, 0, err=True)
                        continue
                    if a.no_prime:
                        for qi in range(N_Q):
                            add(i, qi, img)
                    else:
                        add(i, 0, img); primed[i] = img
                if not self.eng.has_unfinished_requests():
                    if nxt >= len(rows):
                        break
                    continue
                for out in self.eng.step():
                    m = re.match(r"^(\d+):(\d+)", out.request_id)
                    if not m:
                        continue
                    i, qi = int(m.group(1)), int(m.group(2))
                    if qi == 0 and i in primed:  # first output -> prefill done -> fan out
                        img = primed.pop(i)
                        for q2 in range(1, N_Q):
                            add(i, q2, img)
                    if out.finished:
                        live.discard(out.request_id)
                        tracker.part(i, qi, out.outputs[0].text, len(out.outputs[0].token_ids))
            wall = time.perf_counter() - start
        finally:
            pre.close()
            if live:  # interrupted: clear the engine
                self.eng.abort_request(list(live))
                while self.eng.has_unfinished_requests():
                    self.eng.step()
        self.prep_stats = pre.stats(n_ready)
        if pre.late:
            print(f"  note: {pre.late:,} images were decoded inside the timed run (raise --decode-gb)")
        return wall


# ---------------- one run ----------------
def save(rec):
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def run_once(a, method, rows, worker=None, sink=None):
    n_parts = 1 if method == "M3" else N_Q
    order = a.order if method == "M1" else "grouped"
    tracker = Tracker(n_parts, sink, method == "M3", a.progress)
    model = C.model_path(a.variant)
    print(f"{method} order={order}: {len(rows):,} images ({len(rows) * N_Q:,} pairs), "
          f"concurrency {a.concurrency}" + (f", {a.workers} client workers" if method in ONLINE else ""), flush=True)
    if method in ONLINE:
        wait_server_idle(a.url)
        asyncio.run(online_warmup(a, model))
        pairs = pair_order(len(rows), order, a.seed) if method == "M1" else None
        wall, prep, before = run_online_workers(a, method, rows, tracker, model, pairs)
        after = server_metrics(a.url)
    else:
        before = worker.metrics()
        wall = worker.run(a, rows, tracker)
        after = worker.metrics()
        prep = worker.prep_stats
    tracker.progress(force=True)
    d = {k: after.get(k, 0) - before.get(k, 0) for k in WANT}
    done = len(tracker.lat)
    rec = {"kind": "run", "tag": a.tag, "method": method, "order": order, "variant": a.variant,
           "overrides": a.overrides, "concurrency": a.concurrency, "images": len(rows), "images_done": done, "questions": N_Q,
           "wall_s": round(wall, 1),
           "pairs_per_s": round(tracker.ok_pairs / wall, 2) if wall else 0,
           "images_per_s": round(tracker.ok_pairs / N_Q / wall, 2) if wall else 0,
           "errors": tracker.errors,
           "out_tokens_per_image": round(tracker.out_tok / max(done, 1), 1),
           "job_latency_p50_s": round(pct(tracker.lat, 0.5), 2) if done else None,
           "job_latency_p95_s": round(pct(tracker.lat, 0.95), 2) if done else None, **prep}
    q, h = d["vllm:prefix_cache_queries"], d["vllm:prefix_cache_hits"]
    if q:
        rec.update({"prefix_cache_hit_rate": round(h / q, 3),
                    "prefill_tokens_per_image": round((q - h) / max(len(rows), 1)),
                    "prompt_tokens_per_image": round(q / max(len(rows), 1))})
    if method == "M3":
        rec["json_failures"] = tracker.json_bad
    save(rec)
    print(json.dumps(rec), flush=True)
    return rec


# ---------------- full run: all images, resumable ----------------
def full(a):
    rows = read_manifest()[: a.images or None]
    out_dir = f"{RESULTS}/full-{a.method}-{a.order if a.method == 'M1' else 'grouped'}-{a.variant}"
    os.makedirs(out_dir, exist_ok=True)
    ans_path = f"{out_dir}/answers.jsonl"
    done = set()
    if os.path.exists(ans_path):
        with open(ans_path) as f:
            done = {json.loads(l)["path"] for l in f if l.strip()}
    todo = [r for r in rows if r["path"] not in done]
    print(f"full run: {len(done):,} images already done, {len(todo):,} to go")
    if not todo:
        return
    with open(ans_path, "a") as fh:
        def sink(row, answers, lat):
            fh.write(json.dumps({"path": row["path"], "source": row["source"],
                                 "latency_s": round(lat, 2), "answers": answers}) + "\n")
            fh.flush()
        worker = M4Worker(C.model_path(a.variant), a.overrides) if a.method == "M4" else None
        run_once(a, a.method, todo, worker, sink)


def add_args(ap, sweep=False):
    if not sweep:
        ap.add_argument("--method", choices=METHODS, default="M2b")
        ap.add_argument("--order", type=check_order, default="grouped", help="M1 pair order (see top of file)")
        ap.add_argument("--concurrency", type=int, default=512, help="requests in flight")
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.DEFAULT_VARIANT)
    ap.add_argument("--set", action="append", default=[], help="engine override key=value (M4; online: give to serve.py)")
    ap.add_argument("--seed", type=int, default=0, help="shuffled order seed")
    ap.add_argument("--no-prime", action="store_true", help="M4: add all questions at once")
    ap.add_argument("--decode-gb", type=float, default=32,
                    help="RAM for images prepared before the run: M4 decoded (~3.7 GB per 1,000 at 1280x720), "
                         "online base64 (~0.3 GB per 1,000)")
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--workers", type=int, default=25,
                    help="online methods: client processes sending requests; --concurrency is split across them")
    ap.add_argument("--progress", type=float, default=60, help="progress line every N s")
    ap.add_argument("--timeout", type=float, default=900, help="online: seconds before a request fails")
    ap.add_argument("--tag", default="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "full"])
    add_args(ap)
    ap.add_argument("--images", type=int, default=None, help="run: images (default 5000); full: limit (default all)")
    ap.add_argument("--offset", type=int, default=0, help="run: skip this many manifest images")
    a = ap.parse_args()
    a.overrides = C.parse_overrides(a.set)
    if a.cmd == "full":
        full(a)
    else:
        w = M4Worker(C.model_path(a.variant), a.overrides) if a.method == "M4" else None
        run_once(a, a.method, FramePool(read_manifest()[a.offset:]).take(a.images or 5000), w)
