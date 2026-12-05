"""Redis layout shared by the API and the worker.

  svc:jobs          stream, one entry {job_id} per queued job; consumer group "gpu", one consumer per GPU.
                    Entries are XACKed and XDELed when a job ends, so XLEN = jobs queued or running.
  svc:job:{id}      hash: path, status, attempts, error, answers (JSON), out_tokens, *_at times, deadline
  svc:idem:{key}    client_key -> job_id, so a repeated submit returns the same job
  svc:done          pub/sub channel: job_id of every job that ended (wakes long-polls)
  svc:stats         hash written by the worker: rate (jobs/s), in_flight, updated_at
"""
import json, os, time

REDIS_URL = os.environ.get("SVC_REDIS", "redis://localhost:6379/0")
STREAM, GROUP = "svc:jobs", "gpu"
DONE, STATS = "svc:done", "svc:stats"
TTL_S = int(os.environ.get("SVC_TTL_S", 24 * 3600))           # keep ended jobs this long
MAX_QUEUED = int(os.environ.get("SVC_MAX_QUEUED", 200_000))    # submits beyond this get 429
IMAGE_ROOTS = [os.path.realpath(p) for p in
               os.environ.get("SVC_IMAGE_ROOTS", "/data:data/images").split(":") if p]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MAX_IMAGE_BYTES = int(os.environ.get("SVC_MAX_IMAGE_BYTES", 50 * 2**20))

QUEUED, RUNNING, DONE_S, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
ENDED = (DONE_S, FAILED, CANCELLED)


def job_key(job_id):
    return f"svc:job:{job_id}"


def idem_key(client_key):
    return f"svc:idem:{client_key}"


def check_path(path):
    """Real path of an allowed image file, or raise ValueError with the reason."""
    real = os.path.realpath(path)
    if not any(real == r or real.startswith(r + os.sep) for r in IMAGE_ROOTS):
        raise ValueError(f"path not under an allowed root ({':'.join(IMAGE_ROOTS)})")
    if not real.lower().endswith(IMAGE_EXT):
        raise ValueError("not an image file extension")
    try:
        size = os.path.getsize(real)
    except OSError:
        raise ValueError("file not found")
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"file larger than {MAX_IMAGE_BYTES} bytes")
    return real


def decode_job(job_id, h, questions):
    """Job hash -> API response."""
    out = {"job_id": job_id, "status": h.get("status"), "path": h.get("path"), "error": h.get("error") or None,
           "attempts": int(h.get("attempts", 0))}
    for k in ("queued_at", "started_at", "finished_at", "deadline"):
        out[k] = float(h[k]) if h.get(k) else None
    if h.get("answers"):
        out["results"] = [{"question": q, "answer": a} for q, a in zip(questions, json.loads(h["answers"]))]
        out["out_tokens"] = int(h.get("out_tokens", 0))
    return out


def now():
    return time.time()
