"""Evaluate a strip-model checkpoint: model threads (greedy decoding) vs the strip greedy
(and optionally the free-chord greedy) on N images. Prints a table, writes
metrics + pin sequences to <output>.json and a figure target | model | strip greedy [| free greedy].
"""
import argparse, json, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from configs.strip_config import StripConfig
from models.strip_model import StripModel
from oneshot.data import as_float, disc_mask, load_image_dir
from solver.chord_matrix import load_chord_matrix, load_pin_chord_matrix
from solver.greedy import greedy_strings
from solver.strip_greedy import strip_greedy
from strip.env import StripEnv
from strip.rollout import rollout, sequences
from strip.state import PinChords

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--chord-matrix", type=Path, default=Path("artifacts/chord_matrix_pins.pt"))
p.add_argument("--image-dir", type=Path, default=Path("artifacts/ffhq512/val"))
p.add_argument("--output", type=Path, required=True, help="figure path (.png); metrics go next to it as .json")
p.add_argument("--num-images", type=int, default=8)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--max-chords", type=int, help="override the checkpoint's max_chords")
p.add_argument("--min-gain", type=float, help="strip greedy stop gain (default: checkpoint teacher_min_gain)")
p.add_argument("--sample", action="store_true", help="sample threads instead of argmax decoding")
p.add_argument("--free-greedy-matrix", type=Path, help="endpoint-level chord matrix: also run the free-chord greedy")
a = p.parse_args()

dev = torch.device("cuda")
ck = torch.load(a.checkpoint)
cfg = StripConfig(**ck["strip_config"])
if a.max_chords:
    cfg.max_chords = a.max_chords
A, _, table = load_pin_chord_matrix(a.chord_matrix)
ch = PinChords(A, table)
H = ck["model_config"]["image_height"]
model = StripModel(cfg, ch.num_pins, H).to(dev).bind_chords(ch); model.load_state_dict(ck["model"]); model.eval()
mask = disc_mask(H, dev)[None, None]
x = (as_float(load_image_dir(a.image_dir)[: a.num_images].to(dev))[:, None] * mask) * cfg.target_scale
env = StripEnv(ch, H, cfg.blur_sigmas, cfg.string_cost, cfg.max_chords, cfg.min_chords)
min_gain = a.min_gain if a.min_gain is not None else cfg.teacher_min_gain

methods = {"model": [], "strip_greedy": []}
if a.free_greedy_matrix:
    methods["free_greedy"] = []
renders = {k: [] for k in methods}
seqs = {"model": [], "strip_greedy": []}
times = {k: 0.0 for k in methods}
for i in range(0, len(x), a.batch_size):
    xb = x[i : i + a.batch_size]
    env.set_targets(xb)
    t = time.time()
    out = rollout(model, env, sample=a.sample, amp=cfg.amp)
    torch.cuda.synchronize(); times["model"] += time.time() - t
    results = {"model": (out["state"].canvas, out["state"].n_chords)}
    seqs["model"] += [s.tolist() for s in sequences(out["chunks"], ch.num_pins)]
    t = time.time()
    gs, gc, gn = strip_greedy(ch, xb.flatten(1), cfg.max_chords, min_gain, cfg.teacher_patience)
    torch.cuda.synchronize(); times["strip_greedy"] += time.time() - t
    results["strip_greedy"] = (gc, gn)
    seqs["strip_greedy"] += [s.tolist() for s in gs]
    if a.free_greedy_matrix:
        Af, _ = load_chord_matrix(a.free_greedy_matrix)
        t = time.time()
        chosen, fc, _ = greedy_strings(Af, xb.flatten(1), cfg.max_chords, min_gain=cfg.string_cost)
        torch.cuda.synchronize(); times["free_greedy"] += time.time() - t
        results["free_greedy"] = (fc, (chosen >= 0).sum(1))
        del Af
    for k, (canvas, n) in results.items():
        methods[k] += [{"ratio": r, "chords": c, "objective": o} for r, c, o in zip(
            env.ratio(canvas).tolist(), n.tolist(), (env.error(canvas) + cfg.string_cost * n.float()).tolist())]
        renders[k].append(canvas.view_as(xb).cpu())

names = list(methods)
print("image | " + " | ".join(f"{k}: ratio (chords) objective" for k in names))
for j in range(len(x)):
    print(f"{j:5d} | " + " | ".join(
        f"{methods[k][j]['ratio']:.4f} ({methods[k][j]['chords']}) {methods[k][j]['objective']:.0f}" for k in names))
mean = {k: {m: sum(r[m] for r in methods[k]) / len(x) for m in ("ratio", "chords", "objective")} for k in names}
print(" mean | " + " | ".join(f"{mean[k]['ratio']:.4f} ({mean[k]['chords']:.0f}) {mean[k]['objective']:.0f}" for k in names))
print("time per image: " + ", ".join(f"{k} {times[k] / len(x):.2f}s" for k in names))
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.with_suffix(".json").write_text(json.dumps({"per_image": methods, "mean": mean, "sequences": seqs}))

renders = {k: torch.cat(v) for k, v in renders.items()}
n = len(x)
cols = 1 + len(names)
fig, ax = plt.subplots(n, cols, figsize=(3 * cols, 3 * n), squeeze=False)
for r in range(n):
    panels = [(x[r].cpu(), "target")] + [
        (renders[k][r], f"{k} ({methods[k][r]['chords']} chords, ratio {methods[k][r]['ratio']:.3f})") for k in names]
    for c, (im, title) in enumerate(panels):
        ax[r, c].imshow(1 - im[0], cmap="gray", vmin=0, vmax=1); ax[r, c].set_title(title, fontsize=8); ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(a.output, dpi=60)
print(f"-> {a.output}")
