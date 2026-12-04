"""Run every method at saturation and record its maximum throughput and cache reuse.

  python sweep.py                                    # M1 (each pair order), M2, M2b, M3, M4; fp8
  python sweep.py --methods M1 --orders grouped interleave:512 shuffled
  python sweep.py --concurrency 256 512 1024         # check that throughput has levelled off
  python sweep.py --methods M2b --set max_num_batched_tokens=8192

Each method runs in its own process (online methods with a fresh vLLM server), so GPU memory and
caches never carry over between methods. Within a method, every run uses images that no earlier
run used, so only the shared system prompt is already cached when a run starts.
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


def gemm_tuned(log):
    """Block-FP8 dense GEMM (Triton): False if vLLM used its default config, True if a tuned one,
    "n/a" if the Triton kernel was not used (another backend, nothing to tune), None if unknown."""
    try:
        text = open(log, errors="ignore").read()
    except OSError:
        return None
    if "Using default W8A8 Block FP8 kernel config" in text:
        return False
    return True if "for W8A8 Block FP8 kernel" in text else "n/a"


def moe_tuned(log):
    """None if unknown; False if vLLM said it is using its generic MoE config."""
    try:
        text = open(log, errors="ignore").read()
    except OSError:
        return None
    return False if "Using default MoE config" in text else True


def runs(a, method):
    """Runs inside the per-method process: every order (M1) x every concurrency, fresh images each."""
    pool = bench.FramePool(bench.read_manifest())
    worker = bench.M4Worker(C.model_path(a.variant), a.overrides) if method == "M4" else None
    for order in (a.orders if method == "M1" else ["grouped"]):
        for conc in a.concurrency:
            r = argparse.Namespace(**vars(a)); r.order, r.concurrency = order, conc
            rec = bench.run_once(r, method, pool.take(a.images), worker)
            print(f"RESULT {method} {order} c={conc}: {rec['pairs_per_s']} pairs/s, "
                  f"cache hit {rec.get('prefix_cache_hit_rate')}, "
                  f"prefill tokens/image {rec.get('prefill_tokens_per_image')}", flush=True)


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
    tuned, gemm = moe_tuned(slog), gemm_tuned(slog)
    if tuned is False:
        print(f"   note: {method} ran with vLLM's generic MoE config (run tune_moe.sh)")
    if gemm is False:
        print(f"   note: {method} ran with vLLM's generic block-FP8 GEMM config (see tune_gemm.sh)")
    with open("results/results.jsonl", "a") as f:
        f.write(json.dumps({"kind": "moe_check", "tag": a.tag, "method": method, "moe_tuned": tuned,
                            "gemm_tuned": gemm}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=bench.METHODS, default=list(bench.METHODS))
    ap.add_argument("--orders", nargs="+", type=bench.check_order, default=bench.DEFAULT_ORDERS,
                    help="M1 pair orders (M2-M4 always keep an image's questions together)")
    ap.add_argument("--concurrency", nargs="+", type=int, default=[512], help="requests in flight; several to check saturation")
    ap.add_argument("--images", type=int, default=5000, help="images per run (x5 pairs)")
    bench.add_args(ap, sweep=True)
    ap.add_argument("--_one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.overrides = C.parse_overrides(a.set)
    if a._one:
        runs(a, a._one)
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
