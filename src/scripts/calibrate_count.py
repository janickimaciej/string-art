"""Compare ways of choosing how many strings the one-shot model uses."""
import argparse, json, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from configs.model_config import ModelConfig
from configs.oneshot_config import OneShotConfig
from models.oneshot import build_oneshot_model
from oneshot.common import blur, blurred_sse, hard_select
from oneshot.data import as_float, disc_mask, load_image_dir
from solver.chord_matrix import load_chord_matrix
from solver.render import ChordRenderer

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--chord-matrix", type=Path, required=True)
p.add_argument("--image-dir", type=Path, required=True)
p.add_argument("--num-images", type=int, default=200)
p.add_argument("--output-json", type=Path)
p.add_argument("--k-grid", type=int, nargs="+", default=list(range(500, 6001, 250)))
p.add_argument("--shifts", type=float, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
a = p.parse_args()

dev = torch.device("cuda")
ck = torch.load(a.checkpoint)
mc, cfg = ModelConfig(**ck["model_config"]), OneShotConfig(**ck["head_config"])
A, _ = load_chord_matrix(a.chord_matrix); R = ChordRenderer(A)
model = build_oneshot_model(mc, cfg, R).to(dev); model.load_state_dict(ck["model"]); model.eval()
mask = disc_mask(512, dev)[None, None]
x = (as_float(load_image_dir(a.image_dir)[: a.num_images].to(dev)) * mask[0])[:, None]
N = len(x)

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
    logits = torch.cat([model(x[i:i + 8]).float() for i in range(0, N, 8)])

blank = blur(x, 4.0).pow(2).mul(mask).flatten(1).sum(1).clamp_min(1e-6)

def score(w, idx):
    """-> per-image (objective, ratio, strings) for weights w [b, C] of images idx."""
    r = R.render(w).view(len(idx), 1, 512, 512)
    xi = x[idx]
    obj = blurred_sse(r, xi, mask, cfg.blur_sigmas) + cfg.string_cost * w.sum(1)
    ratio = (blur(r, 4.0) - blur(xi, 4.0)).pow(2).mul(mask).flatten(1).sum(1) / blank[idx]
    return obj, ratio, w.sum(1)

def run(make_w, bs=8):
    objs, ratios, ns = [], [], []
    for i in range(0, N, bs):
        idx = torch.arange(i, min(i + bs, N), device=dev)
        o, r, n = score(make_w(idx), idx)
        objs.append(o); ratios.append(r); ns.append(n)
    return torch.cat(objs), torch.cat(ratios), torch.cat(ns)

def top_k_w(idx, k):
    lg = logits[idx]
    kth = lg.topk(k, dim=1).values[:, -1:]
    return (lg >= kth).float()

res = {}
def report(name, o, r, n):
    res[name] = {"objective": o.mean().item(), "ratio": r.mean().item(), "strings": n.mean().item()}
    print(f"{name:28s} objective {o.mean().item():9.0f}  ratio {r.mean().item():.4f}  strings {n.mean().item():7.0f}", flush=True)

print(f"{N} images, string_cost {cfg.string_cost}")
for s in a.shifts:
    report(f"threshold shift +{s:g}", *run(lambda idx, s=s: hard_select(logits[idx] - s)))

per_k = {}
for k in a.k_grid:
    per_k[k] = run(lambda idx, k=k: top_k_w(idx, k))
for k in (2000, 2500, 3000, 3500):
    if k in per_k:
        report(f"fixed K={k}", *per_k[k])

objs = torch.stack([per_k[k][0] for k in a.k_grid])      # [K, N]
best = objs.argmin(0)
sel = lambda t: torch.stack([torch.stack([per_k[k][t][i] for k in a.k_grid])[best[i]] for i in range(N)])
o, r, n = sel(0), sel(1), sel(2)
report("per-image best K", o, r, n)
res["per_image_k"] = [int(a.k_grid[b]) for b in best.tolist()]
print("per-image K: min %d  median %d  max %d" % (min(res["per_image_k"]), sorted(res["per_image_k"])[N // 2], max(res["per_image_k"])))
if a.output_json:
    a.output_json.write_text(json.dumps(res, indent=1))
