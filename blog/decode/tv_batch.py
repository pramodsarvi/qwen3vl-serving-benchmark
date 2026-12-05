"""torchvision nvJPEG decode on GPU, one at a time vs batched lists.
  .venv/bin/python blog/decode/tv_batch.py"""
import csv, time, torch
from torchvision.io import decode_jpeg, read_file
rows = [r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
datas = [read_file(p) for p in rows[30000:31024]]
for bs in (1, 32, 128):
    for i in range(0, 256, bs): decode_jpeg(datas[i:i + bs] if bs > 1 else datas[i], device="cuda")
    torch.cuda.synchronize(); t = time.perf_counter()
    for i in range(0, len(datas), bs):
        decode_jpeg(datas[i:i + bs] if bs > 1 else datas[i], device="cuda")
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    print(f"torchvision GPU decode, batch {bs:3d}: {len(datas) / dt:6.0f} img/s", flush=True)
