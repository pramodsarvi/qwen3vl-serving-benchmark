"""Full CPU preparation per image (PIL decode + Hugging Face Qwen3-VL image processor), scaling with
worker processes; each process uses 1 torch thread.
  .venv/bin/python blog/decode/cpu_prep_scaling.py"""
import csv, time, sys, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, ".")
rows = [r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
paths = rows[30000:30960]
ip = None
def init():
    global ip
    import torch; torch.set_num_threads(1)
    import config as C
    from transformers import AutoImageProcessor
    ip = AutoImageProcessor.from_pretrained(C.model_path(C.DEFAULT_VARIANT), backend=os.environ.get("BACKEND", "pil"))
def prep(p):
    from PIL import Image
    import config as C
    return ip(images=[Image.open(p).convert("RGB")], max_pixels=C.MAX_PIXELS, return_tensors="pt")["image_grid_thw"].tolist()
if __name__ == "__main__":
    for n in (1, 4, 16, 32, 64):
        k = min(len(paths), max(64, n * 16))
        with ProcessPoolExecutor(n, initializer=init) as ex:
            list(ex.map(prep, paths[:n * 2]))
            t = time.perf_counter(); list(ex.map(prep, paths[:k], chunksize=4)); dt = time.perf_counter() - t
        print(f"{os.environ.get('BACKEND', 'pil')} {n:3d} procs: {k / dt:6.0f} img/s", flush=True)
