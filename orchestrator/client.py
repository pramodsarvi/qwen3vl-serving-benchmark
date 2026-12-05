"""Client for the job API (orchestrator/api.py).

  from client import Client
  c = Client("http://localhost:8080")
  ids = c.submit(["/data/D-Fire/test/images/x.jpg", ...])      # batched, retries on 429
  for job in c.wait(ids):                                        # yields each job as it ends
      print(job["status"], job.get("results"))

CLI:
  python orchestrator/client.py submit /data/img1.jpg /data/img2.jpg
  python orchestrator/client.py get <job_id> [--wait 30]
  python orchestrator/client.py submit-manifest data/manifest.csv --limit 100 --out answers.jsonl
"""
import argparse, csv, json, sys, time
import httpx

BATCH = 1000


class Client:
    def __init__(self, url="http://localhost:8080", timeout=90):
        self.url = url.rstrip("/")
        self.http = httpx.Client(timeout=timeout)  # > the API's 60 s long-poll cap

    def _post(self, path, body):
        """POST with retries: 429 honours Retry-After; 5xx and network errors back off."""
        delay = 1
        while True:
            try:
                resp = self.http.post(self.url + path, json=body)
                if resp.status_code == 429:
                    time.sleep(float(resp.headers.get("Retry-After", 5)))
                    continue
                if resp.status_code < 500:
                    resp.raise_for_status()
                    return resp.json()
            except (httpx.TransportError, httpx.TimeoutException):
                pass
            time.sleep(delay); delay = min(delay * 2, 30)

    def submit(self, paths, client_keys=None, deadline_s=None):
        """-> job ids in the order of paths (None where the API rejected the path; see .rejected)."""
        ids, self.rejected = [], []
        for k in range(0, len(paths), BATCH):
            jobs = [{"path": p, **({"client_key": client_keys[k + j]} if client_keys else {}),
                     **({"deadline_s": deadline_s} if deadline_s else {})} for j, p in enumerate(paths[k:k + BATCH])]
            for j in self._post("/v1/jobs:batch", {"jobs": jobs})["jobs"]:
                ids.append(j.get("job_id"))
                if "error" in j:
                    self.rejected.append(j)
        return ids

    def get(self, job_id, wait=0):
        resp = self.http.get(f"{self.url}/v1/jobs/{job_id}", params={"wait": wait})
        resp.raise_for_status()
        return resp.json()

    def cancel(self, job_id):
        resp = self.http.delete(f"{self.url}/v1/jobs/{job_id}")
        resp.raise_for_status()
        return resp.json()

    def wait(self, ids, poll=30):
        """Yield each job (dict with status and results) as it ends, until all have ended or are unknown."""
        pending = [i for i in ids if i]
        while pending:
            got = {}
            for k in range(0, len(pending), BATCH):
                r = self._post("/v1/jobs:wait", {"ids": pending[k:k + BATCH], "wait": poll if k == 0 else 0})
                for j in r["jobs"]:
                    got[j["job_id"]] = j
                for u in r["unknown"]:
                    got[u] = {"job_id": u, "status": "unknown"}
            for i in pending:
                if i in got:
                    yield got[i]
            pending = [i for i in pending if i not in got]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit"); s.add_argument("paths", nargs="+"); s.add_argument("--wait", action="store_true")
    g = sub.add_parser("get"); g.add_argument("job_id"); g.add_argument("--wait", type=float, default=0)
    m = sub.add_parser("submit-manifest"); m.add_argument("manifest"); m.add_argument("--limit", type=int)
    m.add_argument("--out", default="answers.jsonl")
    a = ap.parse_args()
    c = Client(a.url)
    if a.cmd == "submit":
        ids = c.submit(a.paths)
        for r in c.rejected:
            print("rejected:", r, file=sys.stderr)
        print(json.dumps(ids))
        if a.wait:
            for job in c.wait(ids):
                print(json.dumps(job))
    elif a.cmd == "get":
        print(json.dumps(c.get(a.job_id, a.wait), indent=2))
    else:
        rows = list(csv.DictReader(open(a.manifest)))[: a.limit]
        ids = c.submit([r["path"] for r in rows])
        n = 0
        with open(a.out, "a") as f:
            for job in c.wait(ids):
                f.write(json.dumps(job) + "\n"); n += 1
                if n % 100 == 0:
                    print(f"{n:,}/{len(ids):,} ended", flush=True)
        print(f"wrote {n:,} jobs to {a.out}")
