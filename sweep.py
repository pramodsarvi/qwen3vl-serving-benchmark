"""Find each method's highest frame rate that keeps p95 latency within the budget.

  python sweep.py                                  # M1 M2 M2b M3 M4, fp8, default settings
  python sweep.py --methods M2b M3 --variant int8
  python sweep.py --methods M3 --set max_num_batched_tokens=8192 --set async_scheduling=true

Each method runs in its own process (online methods with a fresh vLLM server), so GPU memory
and caches never carry over between methods. Search: double the rate until a step misses the
budget, then bisect. Every step uses frames not used by earlier steps of that method.
Then: python summarize.py   (prints the comparison and writes results/compare-<tag>.md)
"""
import argparse, json, math, os, signal, subprocess, sys, time, urllib.error, urllib.parse, urllib.request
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
    sys.exit(f"server not healthy after {timeout}s; see {log}")


def stop_server(proc):
    """Stop the server and its engine-core child processes (own process group), so GPU memory is
    free before the next method's server starts."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(90)
    except subprocess.TimeoutExpired:
        pass
    except ProcessLookupError:
        return
    try:  # anything left in the group (e.g. an engine core the parent did not reap)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    time.sleep(5)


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
        try:  # a server left running would answer the health check and get benchmarked instead
            urllib.request.urlopen(a.url.rsplit("/v1", 1)[0] + "/health", timeout=3)
            sys.exit(f"a server is already running at {a.url}; stop it first (sweep starts its own)")
        except urllib.error.HTTPError:  # any HTTP answer (e.g. 503 while loading) means the port is taken
            sys.exit(f"something is already answering at {a.url}; stop it first (sweep starts its own)")
        except OSError:
            pass
        port = urllib.parse.urlparse(a.url).port or 8000
        cmd = C.serve_cmd(C.model_path(a.variant), a.overrides, port=port)
        print(f"== {method}: starting server ({' '.join(cmd[:3])} ...), log {slog}", flush=True)
        server = subprocess.Popen(cmd, stdout=open(slog, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_health(server, a.url, slog)
        except BaseException:  # not healthy, or Ctrl-C while loading
            stop_server(server)
            raise
    else:
        slog = log
        print(f"== {method}: in-process engine, log {log}", flush=True)
    child = [sys.executable, __file__, "--_one", method] + sys.argv[1:]
    p = None
    try:
        with open(log, "w") as lf:  # tee the child's output to the console and the log
            p = subprocess.Popen(child, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                lf.write(line); lf.flush()
                if not line.startswith(("INFO", "WARNING", "(EngineCore")) or "RESULT" in line:
                    print(line, end="", flush=True)
            p.wait()
    finally:  # also when interrupted: stop the child (M4 holds the GPU) and the server (own session)
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
        if server:
            stop_server(server)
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
        def _exit(sig, _):  # kill / closed terminal: unwind so finally-blocks stop the server
            print(f"stopped by signal {sig}", file=sys.stderr)
            raise SystemExit(128 + sig)  # shell convention, so tune_grid.sh can tell "killed" from "failed"
        signal.signal(signal.SIGTERM, _exit)
        signal.signal(signal.SIGHUP, _exit)
        if not a.tag:
            a.tag = "sweep-" + time.strftime("%Y%m%d-%H%M")
            sys.argv += ["--tag", a.tag]
        for m in a.methods:
            run_method(a, m)
        print(f"\nDone. python summarize.py {a.tag}")
