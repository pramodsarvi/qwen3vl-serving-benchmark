"""Find each method's highest frame rate that keeps p95 latency within the budget.

  python sweep.py                                  # M1 M2 M2b M3 M4, fp8, default settings
  python sweep.py --methods M2b M3 --variant int8
  python sweep.py --methods M3 --set max_num_batched_tokens=8192 --set async_scheduling=true

Each method runs in its own process (online methods with a fresh vLLM server), so GPU memory
and caches never carry over between methods. Search: double the rate until a step misses the
budget, then bisect. Every step uses frames not used by earlier steps of that method.
Then: python summarize.py   (prints the comparison and writes results/compare-<tag>.md)
"""
import argparse, json, math, os, subprocess, sys, time, urllib.request
import config as C
import bench

LOGS = "results/logs"


def wait_health(proc, url, log, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            sys.exit(f"server exited early; see {log}")
        try:
            urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/health", timeout=5)
            return
        except Exception:
            time.sleep(5)
    proc.terminate()
    sys.exit(f"server not healthy after {timeout}s; see {log}")


def moe_tuned(log):
    """None if unknown; False if vLLM said it is using its generic MoE config."""
    try:
        text = open(log, errors="ignore").read()
    except OSError:
        return None
    return False if "Using default MoE config" in text else True


def search(a, method):
    """Runs inside the per-method process."""
    pool = bench.FramePool(bench.read_manifest())
    worker = None
    if method == "M4":
        worker = bench.M4Worker(C.model_path(a.variant), a.overrides)

    def trial(rate):
        rows = pool.take(math.ceil(rate * a.duration))
        return bench.run_step(a, method, rows, rate, worker)

    best, best_rec, fail, r = 0.0, None, None, a.start_rate
    while fail is None and r <= a.max_rate:
        rec = trial(r)
        if rec["meets_slo"]:
            best, best_rec, r = r, rec, r * 2
        else:
            fail = r
    for _ in range(a.refine):
        if fail is None or fail - best <= max(0.25, 0.1 * best):
            break
        mid = (best + fail) / 2
        rec = trial(mid)
        if rec["meets_slo"]:
            best, best_rec = mid, rec
        else:
            fail = mid
    summary = {"kind": "max", "tag": a.tag, "method": method, "variant": a.variant, "overrides": a.overrides,
               "max_frames_per_s": round(best, 2), "first_failing_rate": fail, "period_s": a.period,
               "cameras_per_gpu": int(best * a.period), "slo_s": a.slo, "at_max": best_rec}
    bench.save(summary)
    print("RESULT", json.dumps(summary), flush=True)


def run_method(a, method):
    os.makedirs(LOGS, exist_ok=True)
    log = f"{LOGS}/{a.tag}-{method}.log"
    server = None
    if method in bench.ONLINE:
        slog = f"{LOGS}/{a.tag}-{method}-server.log"
        C.tuned_moe_env()
        cmd = C.serve_cmd(C.model_path(a.variant), a.overrides)
        print(f"== {method}: starting server ({' '.join(cmd[:3])} ...), log {slog}", flush=True)
        server = subprocess.Popen(cmd, stdout=open(slog, "w"), stderr=subprocess.STDOUT)
        wait_health(server, a.url, slog)
    else:
        slog = log
        print(f"== {method}: in-process engine, log {log}", flush=True)
    child = [sys.executable, __file__, "--_one", method] + sys.argv[1:]
    with open(log, "w") as lf:  # tee the child's output to the console and the log
        p = subprocess.Popen(child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            lf.write(line); lf.flush()
            if not line.startswith(("INFO", "WARNING", "(EngineCore")) or "RESULT" in line:
                print(line, end="", flush=True)
        p.wait()
    if server:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
    tuned = moe_tuned(slog)
    if tuned is False:
        print(f"   note: {method} ran with vLLM's generic MoE config (run tune_moe.sh)")
    with open("results/results.jsonl", "a") as f:
        f.write(json.dumps({"kind": "moe_check", "tag": a.tag, "method": method, "moe_tuned": tuned}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=bench.METHODS, default=list(bench.METHODS))
    bench.add_args(ap)
    ap.add_argument("--duration", type=float, default=120, help="seconds of traffic per step")
    ap.add_argument("--start-rate", type=float, default=4)
    ap.add_argument("--max-rate", type=float, default=256)
    ap.add_argument("--refine", type=int, default=3, help="bisection steps after the first failure")
    ap.add_argument("--_one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.overrides = C.parse_overrides(a.set)
    if a._one:
        search(a, a._one)
    else:
        if not a.tag:
            a.tag = "sweep-" + time.strftime("%Y%m%d-%H%M")
            sys.argv += ["--tag", a.tag]
        for m in a.methods:
            run_method(a, m)
        print(f"\nDone. python summarize.py {a.tag}")
