"""Start the vLLM server with exactly the settings the benchmark uses (from config.py).

  python serve.py                                   # fp8
  python serve.py --variant int8 --set async_scheduling=true
  python serve.py --print                           # show the command only
"""
import argparse, os
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=list(C.VARIANTS), default=C.DEFAULT_VARIANT)
ap.add_argument("--set", action="append", default=[])
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--print", action="store_true")
a = ap.parse_args()

cmd = C.serve_cmd(C.model_path(a.variant), C.parse_overrides(a.set), a.port)
print(" ".join(cmd))
if not a.print:
    C.tuned_moe_env()
    os.execvp(cmd[0], cmd)
