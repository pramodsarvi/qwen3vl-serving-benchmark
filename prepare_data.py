"""Build the benchmark frames and the fire quality set.

Benchmark set (each --source is NAME:KIND:PATH:COUNT):
  python prepare_data.py \
    --source virat:video:/data/VIRAT/videos_original:45000 \
    --source detrac:frames:/data/UA-DETRAC/Insight-MVT_Annotation_Train:45000 \
    --source ucf_fire:video:/data/UCF-Crime/Arson:2500 \
    --source ucf_expl:video:/data/UCF-Crime/Explosion:2500 \
    --source dfire:images:/data/D-Fire/train/images:5000

  KIND video   folder of videos; each video = one camera; COUNT frames spread evenly over all
               videos and evenly in time within each (ffmpeg, in parallel)
  KIND frames  folder of sequences (one sub-folder of images per camera, e.g. UA-DETRAC)
  KIND images  folder of unrelated images, COUNT picked evenly; grouped into pseudo-cameras of 50
  --coco       quick stand-in: COCO test2017 as KIND images (downloads ~6 GB)

Quality set (folder with sub-folders fire/, smoke/, none/ that you fill from the datasets):
  python prepare_data.py --quality /data/fire_quality

Output: data/images/<source>/<camera>/<n>.jpg, data/manifest.csv (path, source, camera, ts),
        data/quality/<label>/*.jpg, data/quality.csv (path, label). All images <= 1280 px.
"""
import argparse, csv, glob, os, shutil, subprocess, urllib.request, zipfile
from concurrent.futures import ProcessPoolExecutor
from PIL import Image

MAX_SIDE = 1280
OUT = "data/images"
VIDEO_EXT = (".mp4", ".avi", ".mpg", ".mpeg", ".mov", ".mkv")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def files(root, exts):
    return sorted(p for p in glob.glob(f"{root}/**/*", recursive=True) if p.lower().endswith(exts))


def spread(total, buckets):
    """Split total into `buckets` near-equal integer counts."""
    base, extra = divmod(total, buckets)
    return [base + (i < extra) for i in range(buckets)]


def resize_save(src, dst):
    try:
        im = Image.open(src).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, quality=90)
        return True
    except Exception as e:
        print("skip", src, e)
        return False


def video_job(args):
    """Extract n frames evenly spaced in time from one video. Returns [(path, ts)]."""
    video, out_dir, n = args
    try:
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
                                   capture_output=True, text=True, check=True).stdout.strip())
    except Exception as e:
        print("skip", video, e)
        return []
    if dur <= 0:
        print("skip", video, "zero duration")
        return []
    shutil.rmtree(out_dir, ignore_errors=True)  # stale frames from an earlier run would be picked up
    os.makedirs(out_dir, exist_ok=True)
    step = dur / n
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", video, "-threads", "2",
                    "-vf", f"fps=1/{step:.4f},scale='min({MAX_SIDE},iw)':-2", "-frames:v", str(n),
                    "-q:v", "3", f"{out_dir}/%06d.jpg"], check=False)
    got = sorted(glob.glob(f"{out_dir}/*.jpg"))
    return [(p, round(i * step, 2)) for i, p in enumerate(got)]


def copy_job(args):
    src, dst, ts = args
    return (dst, ts) if resize_save(src, dst) else None


def prepare_source(name, kind, path, count, pool):
    rows = []
    if kind == "video":
        vids = files(path, VIDEO_EXT)
        assert vids, f"no videos in {path}"
        # camera folder from the path below the source root, so same-named videos in different
        # sub-folders don't write into one folder
        cam = lambda v: os.path.splitext(os.path.relpath(v, path))[0].replace(os.sep, "__")
        jobs = [(v, f"{OUT}/{name}/{cam(v)}", n)
                for v, n in zip(vids, spread(count, len(vids))) if n > 0]
        for res, (_, out_dir, _) in zip(pool.map(video_job, jobs), jobs):
            rows += [(p, name, f"{name}/{os.path.basename(out_dir)}", ts) for p, ts in res]
    elif kind == "frames":
        seqs = sorted(d for d in glob.glob(f"{path}/*") if os.path.isdir(d))
        assert seqs, f"no sequence folders in {path}"
        jobs = []
        for seq, n in zip(seqs, spread(count, len(seqs))):
            imgs = files(seq, IMAGE_EXT)
            if not imgs or n == 0:
                continue
            m = min(n, len(imgs))
            idx = sorted({round(i * (len(imgs) - 1) / max(m - 1, 1)) for i in range(m)})
            cam = f"{name}/{os.path.basename(seq)}"
            jobs += [(imgs[i], f"{OUT}/{cam}/{i:06d}.jpg", i) for i in idx]
        for r, j in zip(pool.map(copy_job, jobs, chunksize=64), jobs):
            if r:
                rows.append((r[0], name, os.path.relpath(os.path.dirname(j[1]), OUT), r[1]))
    elif kind == "images":
        imgs = files(path, IMAGE_EXT)
        if count < len(imgs):  # evenly over the sorted list, so every sub-collection is represented
            imgs = [imgs[i * len(imgs) // count] for i in range(count)]
        jobs = [(p, f"{OUT}/{name}/cam{i // 50:05d}/{i:07d}.jpg", i % 50) for i, p in enumerate(imgs)]
        for r, j in zip(pool.map(copy_job, jobs, chunksize=64), jobs):
            if r:
                rows.append((r[0], name, os.path.relpath(os.path.dirname(j[1]), OUT), r[1]))
    else:
        raise SystemExit(f"unknown kind {kind}")
    print(f"{name}: {len(rows):,} frames from {len({r[2] for r in rows})} cameras (asked {count:,})")
    return rows


def coco():
    os.makedirs("data/raw", exist_ok=True)
    zp = "data/raw/test2017.zip"
    if not os.path.exists(zp):
        print("downloading COCO test2017 (~6 GB)...")
        urllib.request.urlretrieve("http://images.cocodataset.org/zips/test2017.zip", zp)
    if not os.path.isdir("data/raw/test2017"):
        zipfile.ZipFile(zp).extractall("data/raw")
    return "data/raw/test2017"


def quality(src, pool):
    rows = []
    for label in ("fire", "smoke", "none"):
        imgs = files(f"{src}/{label}", IMAGE_EXT)
        jobs = [(p, f"data/quality/{label}/{i:05d}.jpg", 0) for i, p in enumerate(imgs)]
        rows += [(r[0], label) for r in pool.map(copy_job, jobs, chunksize=32) if r]
        print(f"quality {label}: {len(imgs)} images")
    with open("data/quality.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label"]); w.writerows(rows)
    print("wrote data/quality.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", default=[], help="NAME:KIND:PATH:COUNT")
    ap.add_argument("--coco", type=int, default=0, help="add N COCO test2017 images as a source")
    ap.add_argument("--quality", help="folder with fire/ smoke/ none/ sub-folders")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--clean", action="store_true", help="delete data/images first")
    a = ap.parse_args()
    assert a.source or a.coco or a.quality, "nothing to do; see --help"
    if any(":video:" in s for s in a.source) and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise SystemExit("ffmpeg/ffprobe not found (setup.sh installs it)")
    if a.clean:
        shutil.rmtree(OUT, ignore_errors=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = []
        specs = []
        for s in a.source:
            name, kind, rest = s.split(":", 2)
            path, count = rest.rsplit(":", 1)
            specs.append((name, kind, path, int(count)))
        if a.coco:
            specs.append(("coco", "images", coco(), a.coco))
        for name, kind, path, count in specs:
            rows += prepare_source(name, kind, path, count, pool)
        if rows:
            with open("data/manifest.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["path", "source", "camera", "ts"]); w.writerows(rows)
            print(f"wrote data/manifest.csv: {len(rows):,} frames, {len({r[2] for r in rows}):,} cameras")
        if a.quality:
            quality(a.quality, pool)
