import csv, time, sys, subprocess, threading
from nvidia.dali import pipeline_def, fn, types
rows=[r[0] for r in csv.reader(open("data/manifest.csv"))][1:]
paths=rows[30000:32000]
lst="/tmp/dali_files.txt"
open(lst,"w").write("".join(f"{p} 0\n" for p in paths))
util=[]
def sampler(stop):
    while not stop.is_set():
        o=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,utilization.jpeg","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.strip()
        util.append(o); time.sleep(0.5)
def run(device, hw, resize, bs=128, threads=16, epochs=3):
    @pipeline_def(batch_size=bs, num_threads=threads, device_id=0, prefetch_queue_depth=2)
    def pipe():
        jpegs,_=fn.readers.file(file_root=".", file_list=lst, name="r")
        kw={"hw_decoder_load":hw} if device=="mixed" else {}
        img=fn.decoders.image(jpegs, device=device, output_type=types.RGB, **kw)
        if resize: img=fn.resize(img, resize_x=1280, resize_y=704, interp_type=types.INTERP_CUBIC)
        return img
    p=pipe(); p.build()
    n_it=(len(paths)+bs-1)//bs
    for _ in range(n_it): p.run()  # warm-up epoch
    global util; util=[]; stop=threading.Event(); th=threading.Thread(target=sampler,args=(stop,)); th.start()
    t=time.perf_counter()
    for _ in range(epochs*n_it): p.run()
    dt=time.perf_counter()-t; stop.set(); th.join()
    u=[x.split(", ") for x in util if x]
    g=max((int(a) for a,b in u),default=0); j=max((int(b) for a,b in u if b.isdigit()),default=-1)
    print(f"{device:5s} hw_load={hw if device=='mixed' else '-':<4} resize={str(bool(resize)):5s} bs={bs}: {epochs*n_it*bs/dt:6.0f} img/s | peak GPU util {g}% JPEG engine {j}%", flush=True)
    del p
for dev,hw,rs in [("mixed",1.0,False),("mixed",0.0,False),("mixed",0.65,False),("mixed",1.0,True),("mixed",0.0,True),("cpu",None,False)]:
    run(dev,hw,rs)
