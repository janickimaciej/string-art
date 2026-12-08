"""Turn a random subset of an image folder into 512x512 greyscale circular images."""
import argparse, random, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def convert(job):
    src, dst, size = job
    im = Image.open(src).convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    ys, xs = np.mgrid[:size, :size]
    inside = np.hypot(xs - (size - 1) / 2, ys - (size - 1) / 2) <= size / 2
    Image.fromarray(np.where(inside, a, 255).round().astype(np.uint8)).save(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train", type=int, required=True)
    p.add_argument("--val", type=int, required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    files = sorted(f for f in a.source.iterdir() if f.suffix.lower() in SUFFIXES)
    picked = random.Random(a.seed).sample(files, a.train + a.val)
    jobs = []
    for split, chunk in (("train", picked[: a.train]), ("val", picked[a.train :])):
        (a.output / split).mkdir(parents=True, exist_ok=True)
        jobs += [(f, a.output / split / f"{f.stem}.png", a.size) for f in chunk]
    with Pool(16) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, jobs, chunksize=16), 1):
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"done: {a.train} train, {a.val} val -> {a.output}")
