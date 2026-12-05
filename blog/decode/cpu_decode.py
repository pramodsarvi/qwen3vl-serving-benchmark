import csv, time, sys, os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from PIL import Image
rows=[r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
paths=rows[30000:32000]
sizes=[]
def dec(p):
    im=Image.open(p); im=im.convert("RGB"); return im.size
def dec_resize(p):
    im=Image.open(p).convert("RGB")
    w,h=im.size; s=min(1.0,(1280*720/(w*h))**.5)
    W,H=max(32,int(w*s)//32*32),max(32,int(h*s)//32*32)
    return im.resize((W,H),Image.BICUBIC).size
# warm the page cache
for p in paths: open(p,'rb').read()
nbytes=sum(os.path.getsize(p) for p in paths)
print(f"{len(paths)} images, avg {nbytes/len(paths)/1024:.0f} KB, sizes e.g. {[dec(p) for p in paths[:3]]}")
for name,fn in [("decode",dec),("decode+resize",dec_resize)]:
    t=time.perf_counter(); [fn(p) for p in paths[:400]]; dt=time.perf_counter()-t
    print(f"{name:14s} 1 thread : {400/dt:7.0f} img/s ({dt/400*1000:.1f} ms/img)")
    for n in (16,64):
        with ProcessPoolExecutor(n) as ex:
            list(ex.map(fn,paths[:256],chunksize=8))
            t=time.perf_counter(); list(ex.map(fn,paths,chunksize=16)); dt=time.perf_counter()-t
        print(f"{name:14s} {n:3d} procs : {len(paths)/dt:7.0f} img/s")
