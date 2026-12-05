"""DALI hardware-JPEG decode: throughput and GPU memory by batch size (+ resize to 1280x704).
  dali/bin/python blog/decode/dali_sweep.py"""
import csv, time, subprocess, os
from nvidia.dali import pipeline_def, fn, types
rows = [r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
paths = rows[30000:32000]
lst = "/tmp/dali_files.txt"
open(lst, "w").write("".join(f"{p} 0\n" for p in paths))
def gpu_mem():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])
base = gpu_mem()
for bs in (8, 32, 128, 256):
    @pipeline_def(batch_size=bs, num_threads=8, device_id=0)
    def pipe():
        j, _ = fn.readers.file(file_root=".", file_list=lst)
        img = fn.decoders.image(j, device="mixed", output_type=types.RGB, hw_decoder_load=1.0)
        return fn.resize(img, resize_x=1280, resize_y=704, interp_type=types.INTERP_CUBIC)
    p = pipe(); p.build()
    n = (len(paths) + bs - 1) // bs
    for _ in range(n): p.run()
    t = time.perf_counter()
    for _ in range(2 * n): p.run()
    dt = time.perf_counter() - t
    print(f"batch {bs:4d}: {2 * n * bs / dt:6.0f} img/s, GPU memory +{gpu_mem() - base} MiB", flush=True)
    del p
