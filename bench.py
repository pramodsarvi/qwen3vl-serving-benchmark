"""One benchmark step, or a long confirmation run, for one serving method.

Methods (how a frame's 5 prompts reach the GPU):
  M1   independent calls: 5 prompt services, each polling its own queue  (online server)
  M2   5 calls sent at the same moment                                   (online server)
  M2b  prime then fan out: 1 call, the other 4 once its first token arrives (online server)
  M3   1 combined call, all answers as JSON                              (online server)
  M4   in-process micro-batch worker: frames collected for --window s,
       prompt 1 for each frame first, the other 4 after its prefill     (offline engine)

Cameras: --rate frames/s spread over (rate x period) simulated cameras, each sending its next
frame every --period s. Frames come from data/manifest.csv in camera/time order.

  python bench.py step    --method M2b --rate 16           (online methods need: python serve.py)
  python bench.py step    --method M4  --rate 16
  python bench.py confirm --method M2b --rate 16           (all frames, resumable, saves answers)
Results are appended to results/results.jsonl. sweep.py drives steps to find each method's limit.
"""
import argparse, asyncio, csv, json, math, os, random, re, time, urllib.request
import config as C
from engine import WANT, warmup_image

ONLINE = ("M1", "M2", "M2b", "M3")
METHODS = ONLINE + ("M4",)
RESULTS = "results"


# ---------------- frames and arrival schedule ----------------
def read_manifest(path="data/manifest.csv"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert rows, f"{path} is empty; run prepare_data.py"
    rows.sort(key=lambda r: (r["camera"], float(r["ts"])))
    return rows


class FramePool:
    """Hands out frames in camera/time order; each step gets frames not used before (until it wraps)."""
    def __init__(self, rows):
        self.rows, self.i, self.wrapped = rows, 0, False

    def take(self, n):
        out = []
        for _ in range(n):
            if self.i >= len(self.rows):
                self.i = 0
                if not self.wrapped:
                    print("note: frame pool wrapped; later steps reuse frames")
                self.wrapped = True
            out.append(self.rows[self.i]); self.i += 1
        return out


def make_schedule(rows, rate, period, seed=0):
    """Spread rows over round(rate*period) cameras; each camera sends its frames in order,
    one every cams/rate seconds, cameras staggered. Returns [(t_offset_s, row)], cameras."""
    cams = max(1, round(rate * period))
    interval = cams / rate
    per = math.ceil(len(rows) / cams)
    rng = random.Random(seed)
    sched = []
    for c in range(cams):
        off = c * interval / cams
        for k, row in enumerate(rows[c * per:(c + 1) * per]):
            sched.append((off + k * interval + rng.uniform(0, 0.05 * interval), row))
    sched.sort(key=lambda x: x[0])
    return sched, cams


# ---------------- per-frame tracking ----------------
def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class Tracker:
    """Counts the answers of each frame; a frame's latency ends when its last answer arrives."""
    def __init__(self, n_parts, abort_after, sink=None, is_json=False, progress_every=60):
        self.n_parts, self.abort_after, self.sink, self.is_json = n_parts, abort_after, sink, is_json
        self.frames, self.next_id = {}, 0          # insertion order = arrival order
        self.lat, self.out_tok, self.errors, self.json_bad = [], 0, 0, 0
        self.aborted = False
        self.progress_every, self.last_report, self.window_lat = progress_every, time.perf_counter(), []

    def add(self, row, arrival):
        fid = self.next_id; self.next_id += 1
        self.frames[fid] = {"row": row, "t": arrival, "left": self.n_parts, "ans": [None] * self.n_parts}
        return fid

    def part(self, fid, i, text, toks, err=False):
        f = self.frames.get(fid)
        if f is None:
            return
        f["ans"][i] = text
        self.out_tok += toks
        self.errors += bool(err)
        f["left"] -= 1
        if f["left"] == 0:
            lat = time.perf_counter() - f["t"]
            self.lat.append(lat); self.window_lat.append(lat)
            del self.frames[fid]
            if self.is_json and parse_json(text) is None:
                self.json_bad += 1
            if self.sink:
                self.sink(f["row"], f["ans"], lat)
        self.progress()

    def check_abort(self):
        if self.frames and not self.aborted:
            oldest = next(iter(self.frames.values()))["t"]
            if time.perf_counter() - oldest > self.abort_after:
                self.aborted = True
                print(f"  abort: a frame waited > {self.abort_after:.0f}s, load is above capacity")
        return self.aborted

    def progress(self, force=False):
        now = time.perf_counter()
        if force or now - self.last_report >= self.progress_every:
            w = sorted(self.window_lat)
            p95 = w[int(0.95 * (len(w) - 1))] if w else float("nan")
            fps = len(w) / max(now - self.last_report, 1e-9)
            print(f"  [{time.strftime('%H:%M:%S')}] frames done {len(self.lat):,} | {fps:.2f} frames/s | "
                  f"p95 {p95:.2f}s | in flight {len(self.frames)} | errors {self.errors}", flush=True)
            self.last_report, self.window_lat = now, []


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


# ---------------- online methods ----------------
def chat(path, q):
    return [{"role": "system", "content": C.SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "file://" + os.path.abspath(path)}},
                {"type": "text", "text": q}]}]


async def call(client, model, path, q, max_tokens, on_first=None):
    """One request. With on_first, streams and calls on_first() when the first token arrives
    (the image prefix has been prefilled and cached by then)."""
    if on_first is None:
        r = await client.chat.completions.create(model=model, messages=chat(path, q),
                                                 max_tokens=max_tokens, temperature=0)
        return r.choices[0].message.content or "", r.usage.completion_tokens
    stream = await client.chat.completions.create(model=model, messages=chat(path, q), max_tokens=max_tokens,
                                                  temperature=0, stream=True, stream_options={"include_usage": True})
    parts, toks, fired = [], 0, False
    async for ch in stream:
        if ch.choices and ch.choices[0].delta.content is not None:
            if not fired:
                fired = True; on_first()
            parts.append(ch.choices[0].delta.content)
        if ch.usage:
            toks = ch.usage.completion_tokens
    if not fired:
        on_first()
    return "".join(parts), toks


def server_metrics(url):
    out = {}
    try:
        text = urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/metrics", timeout=10).read().decode()
    except Exception as e:
        print("warning: could not read /metrics:", e)
        return out
    for line in text.splitlines():
        m = re.match(r"^(vllm:[a-z_]+?)(?:_total)?(?:\{.*\})?\s+(\S+)$", line)
        if m and m.group(1) in WANT:
            out[m.group(1)] = out.get(m.group(1), 0) + float(m.group(2))
    return out


async def run_online(a, method, sched, tracker, model):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.url, api_key="x", timeout=900, max_retries=0)
    tasks = set()

    def spawn(coro):
        t = asyncio.create_task(coro); tasks.add(t); t.add_done_callback(tasks.discard)

    async def part(fid, i, path, q, mt, on_first=None):
        try:
            text, toks = await call(client, model, path, q, mt, on_first)
            tracker.part(fid, i, text, toks)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print("  request error:", repr(e)[:200])
            tracker.part(fid, i, None, 0, err=True)
            if on_first:
                on_first()

    async def frame(fid, path):
        if method == "M3":
            await part(fid, 0, path, C.COMBINED_PROMPT, C.MAX_TOKENS_COMBINED)
        elif method == "M2":
            await asyncio.gather(*(part(fid, i, path, q, C.MAX_TOKENS_SEPARATE) for i, q in enumerate(C.PROMPTS)))
        elif method == "M2b":
            primed = asyncio.Event()
            first = asyncio.create_task(part(fid, 0, path, C.PROMPTS[0], C.MAX_TOKENS_SEPARATE, primed.set))
            await primed.wait()
            await asyncio.gather(first, *(part(fid, i, path, q, C.MAX_TOKENS_SEPARATE)
                                          for i, q in enumerate(C.PROMPTS) if i > 0))

    async def service(i, queue, rng):
        """M1: one independent prompt service; polls its queue every --poll s with its own phase."""
        await asyncio.sleep(rng.uniform(0, a.poll))
        while True:
            while not queue.empty():
                fid, path = queue.get_nowait()
                spawn(part(fid, i, path, C.PROMPTS[i], C.MAX_TOKENS_SEPARATE))
            await asyncio.sleep(a.poll)

    queues = []
    if method == "M1":
        rng = random.Random(7)
        queues = [asyncio.Queue() for _ in C.PROMPTS]
        for i, q in enumerate(queues):
            spawn(service(i, q, rng))

    start = time.perf_counter()
    for t_arr, row in sched:
        delay = start + t_arr - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        if tracker.check_abort():
            break
        fid = tracker.add(row, start + t_arr)
        if method == "M1":
            for q in queues:
                q.put_nowait((fid, row["path"]))
        else:
            spawn(frame(fid, row["path"]))
    while tracker.frames and not tracker.check_abort():
        await asyncio.sleep(0.2)
    wall = time.perf_counter() - start
    pending = list(tasks)
    for t in pending:
        t.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    await client.close()
    return wall


async def online_warmup(a, model):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=a.url, api_key="x", timeout=600, max_retries=0)
    await call(client, model, warmup_image(), C.PROMPTS[0], 8)
    await client.close()


# ---------------- M4: in-process micro-batch worker ----------------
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

    def metrics(self):
        from engine import engine_metrics
        return engine_metrics(self.llm)

    def run(self, a, sched, tracker):
        live, primed = set(), {}

        def add(fid, qi, img):
            rid = f"{fid}:{qi}:{self.rid}"; self.rid += 1
            self.eng.add_request(rid, {"prompt": self.tmpl[C.PROMPTS[qi]], "multi_modal_data": {"image": img}}, self.sp)
            live.add(rid)

        buf, buf_t, i = [], None, 0
        start = time.perf_counter()
        while True:
            now = time.perf_counter() - start
            while i < len(sched) and sched[i][0] <= now:
                buf.append(tracker.add(sched[i][1], start + sched[i][0]))
                buf_t = now if buf_t is None else buf_t
                i += 1
            if buf and (now - buf_t >= a.window or len(buf) >= a.max_batch or i == len(sched)):
                for fid in buf:  # flush the collection window
                    img = self.load(tracker.frames[fid]["row"]["path"])
                    if a.no_prime:
                        for qi in range(len(C.PROMPTS)):
                            add(fid, qi, img)
                    else:
                        add(fid, 0, img); primed[fid] = img
                buf, buf_t = [], None
            if tracker.check_abort():
                break
            if i == len(sched) and not buf and not tracker.frames:
                break
            if self.eng.has_unfinished_requests():
                for out in self.eng.step():
                    m = re.match(r"^(\d+):(\d+)", out.request_id)
                    if not m:
                        continue
                    fid, qi = int(m.group(1)), int(m.group(2))
                    if qi == 0 and fid in primed:  # first token out -> prefix cached -> fan out
                        img = primed.pop(fid)
                        for q2 in range(1, len(C.PROMPTS)):
                            add(fid, q2, img)
                    if out.finished:
                        live.discard(out.request_id)
                        tracker.part(fid, qi, out.outputs[0].text, len(out.outputs[0].token_ids))
            else:
                nxt = sched[i][0] - now if i < len(sched) else 0.01
                time.sleep(min(max(nxt, 0), 0.005))
        wall = time.perf_counter() - start
        if live:  # aborted: clear the engine before the next step
            self.eng.abort_request(list(live))
            while self.eng.has_unfinished_requests():
                self.eng.step()
        return wall


# ---------------- one step ----------------
def save(rec):
    os.makedirs(RESULTS, exist_ok=True)
    with open(f"{RESULTS}/results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def step_record(a, method, rate, cams, n_sched, tracker, wall, before, after):
    d = {k: after.get(k, 0) - before.get(k, 0) for k in WANT}
    done = len(tracker.lat)
    p95 = pct(tracker.lat, 0.95)
    rec = {"kind": "step", "tag": a.tag, "method": method, "variant": a.variant, "overrides": a.overrides,
           "rate": round(rate, 3), "cameras": cams, "period_s": a.period, "frames_sent": n_sched,
           "frames_done": done, "wall_s": round(wall, 1),
           "frames_per_s": round(done / wall, 2) if wall else 0,
           "pairs_per_s": round(done * len(C.PROMPTS) / wall, 2) if wall else 0,
           "p50_s": round(pct(tracker.lat, 0.5), 2) if done else None,
           "p95_s": round(p95, 2) if done else None,
           "p99_s": round(pct(tracker.lat, 0.99), 2) if done else None,
           "slo_s": a.slo, "aborted": tracker.aborted, "errors": tracker.errors,
           "meets_slo": bool(done and not tracker.aborted and not tracker.errors and done == n_sched and p95 <= a.slo),
           "out_tokens_per_frame": round(tracker.out_tok / done, 1) if done else None}
    q, h = d["vllm:prefix_cache_queries"], d["vllm:prefix_cache_hits"]
    if q:
        rec.update({"prefix_cache_hit_rate": round(h / q, 3),
                    "prefill_tokens_per_frame": round((q - h) / max(done, 1)),
                    "prompt_tokens_per_frame": round(q / max(done, 1))})
    if method == "M3":
        rec["json_failures"] = tracker.json_bad
    return rec


def run_step(a, method, rows, rate, worker=None, sink=None, abort_after=None):
    sched, cams = make_schedule(rows, rate, a.period)
    n_parts = 1 if method == "M3" else len(C.PROMPTS)
    tracker = Tracker(n_parts, abort_after or a.abort_factor * a.slo, sink, method == "M3", a.progress)
    model = C.model_path(a.variant)
    print(f"{method} @ {rate:.2f} frames/s ({cams} cameras, {len(sched)} frames)", flush=True)
    if method in ONLINE:
        asyncio.run(online_warmup(a, model))
        before = server_metrics(a.url)
        wall = asyncio.run(run_online(a, method, sched, tracker, model))
        after = server_metrics(a.url)
    else:
        before = worker.metrics()
        wall = worker.run(a, sched, tracker)
        after = worker.metrics()
    tracker.progress(force=True)
    rec = step_record(a, method, rate, cams, len(sched), tracker, wall, before, after)
    save(rec)
    print(json.dumps(rec), flush=True)
    return rec


# ---------------- confirmation run: all frames, resumable ----------------
def confirm(a):
    rows = read_manifest()[: a.frames or None]
    out_dir = f"{RESULTS}/confirm-{a.method}-{a.variant}"
    os.makedirs(out_dir, exist_ok=True)
    ans_path = f"{out_dir}/answers.jsonl"
    done = set()
    if os.path.exists(ans_path):
        with open(ans_path) as f:
            done = {json.loads(l)["path"] for l in f if l.strip()}
    todo = [r for r in rows if r["path"] not in done]
    print(f"confirm: {len(done):,} frames already done, {len(todo):,} to go")
    if not todo:
        return
    fh = open(ans_path, "a")

    def sink(row, answers, lat):
        fh.write(json.dumps({"path": row["path"], "camera": row["camera"], "source": row["source"],
                             "latency_s": round(lat, 2), "answers": answers}) + "\n")
        fh.flush()

    worker = M4Worker(C.model_path(a.variant), C.parse_overrides(a.set)) if a.method == "M4" else None
    run_step(a, a.method, todo, a.rate, worker, sink, abort_after=float("inf"))
    fh.close()


def add_args(ap):
    ap.add_argument("--method", choices=METHODS, default="M2b")
    ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.DEFAULT_VARIANT)
    ap.add_argument("--set", action="append", default=[], help="engine override key=value (M4; online: give to serve.py)")
    ap.add_argument("--period", type=float, default=C.CAMERA_PERIOD_S, help="seconds between frames per camera")
    ap.add_argument("--slo", type=float, default=C.SLO_P95_S, help="p95 latency budget per frame (s)")
    ap.add_argument("--abort-factor", type=float, default=4, help="stop a step when a frame waits > factor x slo")
    ap.add_argument("--poll", type=float, default=1.0, help="M1: each prompt service polls every N s")
    ap.add_argument("--window", type=float, default=0.5, help="M4: collection window (s)")
    ap.add_argument("--max-batch", type=int, default=64, help="M4: flush early at this many frames")
    ap.add_argument("--no-prime", action="store_true", help="M4: add all 5 prompts at once")
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--progress", type=float, default=60, help="progress line every N s")
    ap.add_argument("--tag", default="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["step", "confirm"])
    add_args(ap)
    ap.add_argument("--rate", type=float, default=8, help="frames/s across all cameras")
    ap.add_argument("--duration", type=float, default=120, help="step: seconds of traffic")
    ap.add_argument("--frames", type=int, default=0, help="confirm: limit frames (0 = all)")
    a = ap.parse_args()
    a.overrides = C.parse_overrides(a.set)
    if a.cmd == "confirm":
        confirm(a)
    else:
        w = M4Worker(C.model_path(a.variant), a.overrides) if a.method == "M4" else None
        run_step(a, a.method, FramePool(read_manifest()).take(math.ceil(a.rate * a.duration)), a.rate, w)
