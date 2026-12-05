import csv, time, sys, torch
sys.path.insert(0,".")
import config as C
from transformers import AutoImageProcessor
from torchvision.io import decode_jpeg, read_file
rows=[r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
paths=rows[30000:30200]
ip=AutoImageProcessor.from_pretrained(C.model_path(C.DEFAULT_VARIANT), backend=sys.argv[1])
print(type(ip).__name__)
datas=[read_file(p) for p in paths]
def bench(name, imgs, device=None):
    kw=dict(max_pixels=C.MAX_PIXELS, return_tensors="pt")
    if device: kw["device"]=device
    for _ in range(5): ip(images=imgs[:1], **kw)
    if device=="cuda": torch.cuda.synchronize()
    t=time.perf_counter()
    for im in imgs: out=ip(images=[im], **kw)
    if device=="cuda": torch.cuda.synchronize()
    dt=time.perf_counter()-t
    print(f"{name}: {dt/len(imgs)*1000:.1f} ms/img, grid {out['image_grid_thw'].tolist()}")
cpu_imgs=[decode_jpeg(d) for d in datas]
bench("fast processor, CPU tensors", cpu_imgs)
torch.cuda.synchronize(); t=time.perf_counter()
gpu_imgs=[decode_jpeg(d, device="cuda") for d in datas]; torch.cuda.synchronize()
print(f"torchvision nvJPEG decode on GPU: {(time.perf_counter()-t)/len(datas)*1000:.2f} ms/img (one at a time)")
bench("fast processor, GPU tensors", gpu_imgs, "cuda")
