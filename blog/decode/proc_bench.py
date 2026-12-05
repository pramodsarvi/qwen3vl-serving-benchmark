import csv, time, sys
sys.path.insert(0,".")
import config as C
from transformers import AutoProcessor
from PIL import Image
rows=[r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
paths=rows[30000:30200]
proc=AutoProcessor.from_pretrained(C.model_path(C.DEFAULT_VARIANT))
ip=proc.image_processor
print(type(ip).__name__)
imgs=[Image.open(p).convert("RGB") for p in paths]
kw=dict(max_pixels=C.MAX_PIXELS) 
for _ in range(5): ip(images=imgs[:1], return_tensors="pt", **kw)
t=time.perf_counter()
for im in imgs: out=ip(images=[im], return_tensors="pt", **kw)
dt=time.perf_counter()-t
print(f"image processor, 1 image/call: {dt/len(imgs)*1000:.1f} ms/img, pixel_values {tuple(out['pixel_values'].shape)}, grid {out['image_grid_thw'].tolist()}")
