"""Generate greedy-solver labels (stage 1 data) from a directory of images."""
import argparse, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from oneshot.data import as_float, augment, disc_mask, load_image_dir
from solver.chord_matrix import load_chord_matrix
from solver.greedy import greedy_strings

p = argparse.ArgumentParser()
p.add_argument("--chord-matrix", type=Path, required=True)
p.add_argument("--image-dir", type=Path, required=True)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--num-images", type=int, required=True)
p.add_argument("--max-strings", type=int, default=4000)
p.add_argument("--min-gain", type=float, default=1.0)
p.add_argument("--batch-size", type=int, default=32)
p.add_argument("--shard-size", type=int, default=256)
p.add_argument("--target-scale", type=float, default=1.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-augment", action="store_true")
a = p.parse_args()

dev = torch.device("cuda")
A, _ = load_chord_matrix(a.chord_matrix)
sources = load_image_dir(a.image_dir).to(dev)
mask = disc_mask(512, dev)
a.output_dir.mkdir(parents=True, exist_ok=True)
num_shards = -(-a.num_images // a.shard_size)

for s in range(num_shards):
    path = a.output_dir / f"labels_{s:05d}.pt"
    if path.exists():
        continue
    t = time.time()
    n = min(a.shard_size, a.num_images - s * a.shard_size)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed * 100003 + s)
    imgs, chords, offsets = [], [], [0]
    for i in range(0, n, a.batch_size):
        b = min(a.batch_size, n - i)
        idx = torch.randint(len(sources), (b,), device=dev, generator=gen)
        x = as_float(sources[idx]) * mask if a.no_augment else augment(as_float(sources[idx]), gen)
        u8 = (x * a.target_scale * 255).round().clamp(0, 255).to(torch.uint8)
        chosen, _, _ = greedy_strings(A, (u8.float() / 255).reshape(b, -1), a.max_strings, min_gain=a.min_gain)
        for row in range(b):
            c = chosen[row][chosen[row] >= 0]
            chords.append(c.int().cpu()); offsets.append(offsets[-1] + len(c))
        imgs.append(u8.cpu())
    torch.save(
        {"images": torch.cat(imgs), "chords": torch.cat(chords), "offsets": offsets,
         "meta": {"max_strings": a.max_strings, "min_gain": a.min_gain, "target_scale": a.target_scale}},
        path,
    )
    mean_k = offsets[-1] / n
    print(f"shard {s + 1}/{num_shards}: {n} images, mean {mean_k:.0f} strings, {time.time() - t:.0f}s", flush=True)
