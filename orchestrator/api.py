"""Job API: clients submit image paths and collect all answers by (long-)polling. Stateless: all
state is in Redis; the GPU work is done by orchestrator/worker.py --serve.

  python orchestrator/api.py --port 8080

  POST   /v1/jobs          {"path", "client_key"?, "deadline_s"?}        -> 202 {job_id, status, queue_position, eta_s}
  POST   /v1/jobs:batch    {"jobs": [{"path", ...}, ...]} (<= 1000)      -> 202 {"jobs": [{job_id, status} | {error}]}
  GET    /v1/jobs/{id}?wait=30                                            -> job (+ results when done); waits <= 60 s
  POST   /v1/jobs:wait     {"ids": [...] (<= 1000), "wait": 30}           -> {"jobs": [ended jobs among ids]}
  DELETE /v1/jobs/{id}                                                    -> cancel
  GET    /v1/health, /metrics
"""
import argparse, asyncio, math, os, sys, uuid
from contextlib import asynccontextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)  # relative image roots (data/images) resolve against the repo
import redis.asyncio as aioredis
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Gauge, generate_latest, CONTENT_TYPE_LATEST
import config as C
import store as S

MAX_WAIT, MAX_BATCH = 60.0, 1000
SUBMITTED = Counter("svc_api_jobs_submitted", "jobs accepted")
REJECTED = Counter("svc_api_jobs_rejected", "submits rejected", ["reason"])
WAITING = Gauge("svc_api_longpolls_waiting", "long-poll requests waiting")

r = aioredis.from_url(S.REDIS_URL, decode_responses=True)
waiters = {}  # job_id -> set of futures woken when the job ends


async def listen_done():
    """One subscriber per API process: wakes the long-polls of every job that ends."""
    while True:
        try:
            ps = r.pubsub()
            await ps.subscribe(S.DONE)
            async for m in ps.listen():
                if m["type"] == "message":
                    for f in waiters.pop(m["data"], ()):
                        if not f.done():
                            f.set_result(True)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # Redis restart: resubscribe
            print("pubsub error, retrying:", repr(e)[:200], flush=True)
            await asyncio.sleep(1)


@asynccontextmanager
async def lifespan(app):
    try:
        await r.xgroup_create(S.STREAM, S.GROUP, id="0", mkstream=True)
    except aioredis.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            raise
    t = asyncio.create_task(listen_done())
    yield
    t.cancel()


app = FastAPI(title="image-question job service", lifespan=lifespan)


class SubmitIn(BaseModel):
    path: str
    client_key: str | None = Field(default=None, max_length=200)
    deadline_s: float | None = Field(default=None, gt=0)


class BatchIn(BaseModel):
    jobs: list[SubmitIn] = Field(max_length=MAX_BATCH)


class WaitIn(BaseModel):
    ids: list[str] = Field(max_length=MAX_BATCH)
    wait: float = 30


async def rate():
    st = await r.hgetall(S.STATS)
    fresh = st and S.now() - float(st.get("updated_at", 0)) < 30
    return float(st.get("rate", 0)) if fresh else 0.0


async def queue_full():
    """Seconds to wait before retrying if the queue is full, else None."""
    n = await r.xlen(S.STREAM)
    if n < S.MAX_QUEUED:
        return None
    rt = await rate()
    return min(60, max(1, math.ceil((n - S.MAX_QUEUED + 1) / rt))) if rt else 30


async def create(j: SubmitIn):
    """-> (job_id, status, new?) ; raises ValueError for a bad path."""
    real = S.check_path(j.path)
    job_id = uuid.uuid4().hex
    if j.client_key:
        if not await r.set(S.idem_key(j.client_key), job_id, nx=True, ex=S.TTL_S):
            old = await r.get(S.idem_key(j.client_key))
            if old and await r.exists(S.job_key(old)):
                return old, await r.hget(S.job_key(old), "status"), False
            await r.set(S.idem_key(j.client_key), job_id, ex=S.TTL_S)  # stale key: the old job expired
    t = S.now()
    h = {"path": real, "status": S.QUEUED, "attempts": 0, "queued_at": t}
    if j.deadline_s:
        h["deadline"] = t + j.deadline_s
    async with r.pipeline(transaction=True) as p:
        p.hset(S.job_key(job_id), mapping=h)
        p.xadd(S.STREAM, {"job_id": job_id})
        await p.execute()
    SUBMITTED.inc()
    return job_id, S.QUEUED, True


def too_many(retry):
    REJECTED.labels("queue_full").inc()
    return JSONResponse({"error": "queue full"}, status_code=429, headers={"Retry-After": str(retry)})


@app.post("/v1/jobs", status_code=202)
async def submit(j: SubmitIn):
    retry = await queue_full()
    if retry:
        return too_many(retry)
    try:
        job_id, status, _ = await create(j)
    except ValueError as e:
        REJECTED.labels("bad_path").inc()
        raise HTTPException(400, f"{j.path}: {e}")
    pos, rt = await r.xlen(S.STREAM), await rate()
    return {"job_id": job_id, "status": status, "queue_position": pos, "eta_s": round(pos / rt, 1) if rt else None}


@app.post("/v1/jobs:batch", status_code=202)
async def submit_batch(b: BatchIn):
    retry = await queue_full()
    if retry:
        return too_many(retry)
    out = []
    for j in b.jobs:
        try:
            job_id, status, _ = await create(j)
            out.append({"job_id": job_id, "status": status})
        except ValueError as e:
            REJECTED.labels("bad_path").inc()
            out.append({"path": j.path, "error": str(e)})
    return {"jobs": out}


async def read(job_id):
    h = await r.hgetall(S.job_key(job_id))
    return S.decode_job(job_id, h, C.PROMPTS) if h else None


async def wait_any(ids, wait, ended_now):
    """Wait until one of ids ends or `wait` seconds pass. `ended_now()` is re-checked after the
    waiter is registered, so a job ending in between is not missed."""
    fut = asyncio.get_running_loop().create_future()
    for i in ids:
        waiters.setdefault(i, set()).add(fut)
    WAITING.inc()
    try:
        if await ended_now():
            return
        await asyncio.wait_for(fut, wait)
    except asyncio.TimeoutError:
        pass
    finally:
        WAITING.dec()
        for i in ids:
            s = waiters.get(i)
            if s:
                s.discard(fut)
                if not s:
                    waiters.pop(i, None)


@app.get("/v1/jobs/{job_id}")
async def get_job(job_id: str, wait: float = 0):
    job = await read(job_id)
    if job is None:
        raise HTTPException(404, "unknown or expired job")
    if job["status"] in S.ENDED or wait <= 0:
        return job
    async def ended_now():
        return await r.hget(S.job_key(job_id), "status") in S.ENDED
    await wait_any([job_id], min(wait, MAX_WAIT), ended_now)
    return await read(job_id)


@app.post("/v1/jobs:wait")
async def wait_jobs(w: WaitIn):
    """Ended jobs among ids; if none has ended yet, waits up to `wait` s for the first one."""
    async def ended():
        async with r.pipeline(transaction=False) as p:
            for i in w.ids:
                p.hget(S.job_key(i), "status")
            st = await p.execute()
        done = [i for i, s in zip(w.ids, st) if s in S.ENDED]
        missing = [i for i, s in zip(w.ids, st) if s is None]
        return done, missing
    done, missing = await ended()
    if not done and w.wait > 0 and len(missing) < len(w.ids):
        async def ended_now():
            return bool((await ended())[0])
        await wait_any(w.ids, min(w.wait, MAX_WAIT), ended_now)
        done, missing = await ended()
    return {"jobs": [await read(i) for i in done], "unknown": missing}


@app.delete("/v1/jobs/{job_id}")
async def cancel(job_id: str):
    k = S.job_key(job_id)
    st = await r.hget(k, "status")
    if st is None:
        raise HTTPException(404, "unknown or expired job")
    if st in S.ENDED:
        return {"job_id": job_id, "status": st}
    await r.hset(k, "cancel", 1)  # worker: skipped when read if queued, aborted if running
    return {"job_id": job_id, "status": "cancelling"}


@app.get("/v1/health")
async def health():
    try:
        await r.ping()
    except Exception as e:
        return JSONResponse({"ok": False, "redis": repr(e)}, status_code=503)
    st = await r.hgetall(S.STATS)
    alive = bool(st) and S.now() - float(st.get("updated_at", 0)) < 30
    return {"ok": True, "queued_or_running": await r.xlen(S.STREAM), "worker_alive": alive,
            "worker": {k: float(v) for k, v in st.items()}}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
