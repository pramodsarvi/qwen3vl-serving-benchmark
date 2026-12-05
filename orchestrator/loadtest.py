"""End-to-end load test of the job service: --clients client threads, each keeping up to
--per-client jobs outstanding (it submits a new job when one of its jobs ends), over the first N
manifest images (the same images bench.py uses for --images N). Records pairs/s, submit-to-answer
latency and the worker's prefix-cache numbers in results/results.jsonl (method SVC, order "api").

Needs: Redis, `orchestrator/worker.py --serve` and `orchestrator/api.py` running (orchestrator/run.sh).
  python orchestrator/loadtest.py --images 5000 --clients 25 --per-client 50
  python orchestrator/loadtest.py --images 0 --answers results/full-svc/answers.jsonl   # all images
"""
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import config as C
from bench import read_manifest, save, pct, server_metrics, WANT
from client import Client

ap = argparse.ArgumentParser()
ap.add_argument("--images", type=int, default=5000, help="0 = all manifest images")
ap.add_argument("--offset", type=int, default=0, help="skip this many manifest images")
ap.add_argument("--clients", type=int, default=25, help="client threads")
ap.add_argument("--per-client", type=int, default=50, help="jobs each client keeps outstanding")
ap.add_argument("--url", default="http://localhost:8080")
ap.add_argument("--worker-metrics", default="http://localhost:9101")
ap.add_argument("--tag", default="svc-api")
ap.add_argument("--answers", help="also write every ended job to this JSONL file")
ap.add_argument("--progress", type=float, default=60)
a = ap.parse_args()

rows = read_manifest()[a.offset: a.offset + a.images if a.images else None]
paths = [os.path.abspath(r["path"]) for r in rows]
N_Q = len(C.PROMPTS)
health = Client(a.url).http.get(a.url + "/v1/health").json()
assert health.get("worker_alive"), f"worker not running: {health}"

lock = threading.Lock()
status, lat, out_tok, rejected = {}, [], [0], []
if a.answers:
    os.makedirs(os.path.dirname(os.path.abspath(a.answers)), exist_ok=True)
ans = open(a.answers, "a") if a.answers else None


def client_loop(k):
    """Client k: images k, k+clients, ... ; at most --per-client jobs outstanding."""
    c, mine, i, out = Client(a.url), paths[k::a.clients], 0, {}
    while i < len(mine) or out:
        free = a.per_client - len(out)
        if free > 0 and i < len(mine):
            batch = mine[i:i + free]; i += len(batch)
            t = time.perf_counter()
            for jid, p in zip(c.submit(batch), batch):
                if jid:
                    out[jid] = t
            with lock:
                rejected.extend(c.rejected)
        if not out:
            continue
        r = c._post("/v1/jobs:wait", {"ids": list(out), "wait": 30})
        now = time.perf_counter()
        ended = r["jobs"] + [{"job_id": u, "status": "unknown"} for u in r["unknown"]]
        with lock:
            for j in ended:
                t0 = out.pop(j["job_id"], None)
                if t0 is None:
                    continue
                status[j["status"]] = status.get(j["status"], 0) + 1
                if j["status"] == "done":
                    lat.append(now - t0); out_tok[0] += j.get("out_tokens", 0)
                if ans:
                    ans.write(json.dumps(j) + "\n")


def progress(stop, t0):
    while not stop.wait(a.progress):
        el = time.perf_counter() - t0
        with lock:
            n, done = sum(status.values()), status.get("done", 0)
        print(f"  [{time.strftime('%H:%M:%S')}] ended {n:,}/{len(paths):,} | {done * N_Q / el:.1f} pairs/s | {dict(status)}", flush=True)


print(f"SVC via API: {len(paths):,} images ({len(paths) * N_Q:,} pairs) | {a.clients} clients x "
      f"{a.per_client} jobs outstanding | worker {health.get('worker')}", flush=True)
before = server_metrics(a.worker_metrics + "/v1")
stop = threading.Event()
t0 = time.perf_counter()
threading.Thread(target=progress, args=(stop, t0), daemon=True).start()
with ThreadPoolExecutor(a.clients) as ex:
    list(ex.map(client_loop, range(a.clients)))
wall = time.perf_counter() - t0
stop.set()
if ans:
    ans.close()
time.sleep(3)  # let the worker's last stats reach its counters
after = server_metrics(a.worker_metrics + "/v1")
d = {k: after.get(k, 0) - before.get(k, 0) for k in WANT}
done = status.get("done", 0)
rec = {"kind": "run", "tag": a.tag, "method": "SVC", "order": "api", "variant": os.environ.get("VARIANT", C.DEFAULT_VARIANT),
       "overrides": {}, "concurrency": a.clients * a.per_client, "clients": a.clients, "per_client": a.per_client,
       "images": len(paths), "images_done": done, "questions": N_Q, "wall_s": round(wall, 1),
       "pairs_per_s": round(done * N_Q / wall, 2), "images_per_s": round(done / wall, 2),
       "errors": len(paths) - done, "status": status, "rejected": len(rejected),
       "out_tokens_per_image": round(out_tok[0] / max(done, 1), 1),
       "job_latency_p50_s": round(pct(lat, 0.5), 2) if lat else None,
       "job_latency_p95_s": round(pct(lat, 0.95), 2) if lat else None, "late_prepared": 0}
q, h = d.get("vllm:prefix_cache_queries", 0), d.get("vllm:prefix_cache_hits", 0)
if q:
    rec.update({"prefix_cache_hit_rate": round(h / q, 3), "prefill_tokens_per_image": round((q - h) / len(paths)),
                "prompt_tokens_per_image": round(q / len(paths))})
save(rec)
print(json.dumps(rec), flush=True)
