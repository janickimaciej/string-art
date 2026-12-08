"""Evaluate a one-shot checkpoint on images, compare with greedy, save a figure."""
import argparse, json, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from configs.model_config import ModelConfig
from configs.oneshot_config import OneShotConfig
from models.oneshot import build_oneshot_model
from oneshot.common import blur, blurred_sse, choose_k_per_image, hard_select
from oneshot.data import as_float, disc_mask, load_image_dir
from solver.chord_matrix import load_chord_matrix
from solver.greedy import greedy_strings
from solver.render import ChordRenderer

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--chord-matrix", type=Path, required=True)
p.add_argument("--image-dir", type=Path, required=True)
p.add_argument("--output", type=Path, required=True, help="figure path (.png); metrics go next to it as .json")
p.add_argument("--num-images", type=int, default=8)
p.add_argument("--threshold", type=float, default=0.5)
p.add_argument("--max-strings", type=int, default=4000)
p.add_argument("--min-gain", type=float, help="greedy reference stop gain (default: checkpoint string_cost)")
p.add_argument("--target-scale", type=float)
a = p.parse_args()

dev = torch.device("cuda")
ck = torch.load(a.checkpoint)
mc, cfg = ModelConfig(**ck["model_config"]), OneShotConfig(**ck["head_config"])
A, _ = load_chord_matrix(a.chord_matrix); renderer = ChordRenderer(A)
model = build_oneshot_model(mc, cfg, renderer).to(dev); model.load_state_dict(ck["model"]); model.eval()
mask = disc_mask(512, dev)[None, None]
scale = a.target_scale if a.target_scale is not None else cfg.target_scale
x = (as_float(load_image_dir(a.image_dir)[: a.num_images].to(dev)) * mask[0])[:, None] * scale

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
    logits = torch.cat([model(x[i:i + 8]).float() for i in range(0, len(x), 8)])
if ck.get("stage") == 1:
    logits = logits - torch.log(torch.tensor(cfg.pos_weight))
w_thr = hard_select(logits, a.threshold, max_strings=a.max_strings)
pred_thr = renderer.render(w_thr).view_as(x)
# calibrated count: best K per image, chosen with the input image only
k_cal = choose_k_per_image(logits, x, renderer, cfg, mask)
w = hard_select(logits, top_k=k_cal)
pred = renderer.render(w).view_as(x)
chosen, gcanvas, _ = greedy_strings(A, x.flatten(1), a.max_strings, min_gain=a.min_gain if a.min_gain is not None else cfg.string_cost)
gn = (chosen >= 0).sum(1)
gren = gcanvas.view_as(x)
# same-count reference: top-K scored chords with K = greedy's count
pred_k = renderer.render(hard_select(logits, top_k=gn)).view_as(x)

def ratio(r):
    blank = blur(x, 4.0).pow(2).mul(mask).flatten(1).sum(1)
    return ((blur(r, 4.0) - blur(x, 4.0)).pow(2).mul(mask).flatten(1).sum(1) / blank.clamp_min(1e-6)).cpu()

def obj(r, n):
    return (blurred_sse(r, x, mask, cfg.blur_sigmas) + cfg.string_cost * n).cpu()

res = {
    "oneshot_threshold": {"ratio": ratio(pred_thr).tolist(), "strings": w_thr.sum(1).tolist()},
    "oneshot": {"ratio": ratio(pred).tolist(), "strings": w.sum(1).tolist(), "objective": obj(pred, w.sum(1)).tolist()},
    "oneshot_oracle_k": {"ratio": ratio(pred_k).tolist(), "strings": gn.tolist()},
    "greedy": {"ratio": ratio(gren).tolist(), "strings": gn.tolist(), "objective": obj(gren, gn.float()).tolist()},
}
mean = lambda v: sum(v) / len(v)
print("image  | one-shot calibrated ratio (strings) | one-shot @greedy-K ratio | greedy ratio (strings)")
for i in range(len(x)):
    print(f"{i:5d}  | {res['oneshot']['ratio'][i]:.4f} ({int(res['oneshot']['strings'][i])}) | "
          f"{res['oneshot_oracle_k']['ratio'][i]:.4f} | {res['greedy']['ratio'][i]:.4f} ({int(gn[i])})")
print("mean   | %.4f | %.4f | %.4f" % tuple(mean(res[k]["ratio"]) for k in ("oneshot", "oneshot_oracle_k", "greedy")))
print("threshold %.2f (no calibration): ratio %.4f, strings %.0f" % (a.threshold, mean(res["oneshot_threshold"]["ratio"]), mean(res["oneshot_threshold"]["strings"])))
a.output.with_suffix(".json").write_text(json.dumps(res, indent=1))

n = len(x)
fig, ax = plt.subplots(n, 4, figsize=(12, 3 * n))
for r in range(n):
    for c, (im, t) in enumerate(((x[r], "target"), (pred[r], f"one-shot, calibrated K ({int(w[r].sum())} strings)"), (pred_k[r], f"one-shot, top-{int(gn[r])}"), (gren[r], f"greedy ({int(gn[r])} strings)"))):
        ax[r, c].imshow(1 - im[0].cpu(), cmap="gray", vmin=0, vmax=1); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis("off")
plt.tight_layout(); plt.savefig(a.output, dpi=60)
