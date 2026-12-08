"""Train the one-shot string selector. Stage 1: imitate greedy labels. Stage 2: image-space loss."""
import argparse, json, math, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from configs.model_config import ModelConfig
from configs.oneshot_config import OneShotConfig
from models.oneshot import build_oneshot_model
from oneshot.common import blurred_sse, save_checkpoint
from oneshot.data import LabelShards, as_float, augment, disc_mask, load_image_dir
from oneshot.evaluation import evaluate_images
from solver.chord_matrix import load_chord_matrix
from solver.render import ChordRenderer

p = argparse.ArgumentParser()
p.add_argument("--model-config", type=Path, required=True)
p.add_argument("--oneshot-config", type=Path, required=True)
p.add_argument("--chord-matrix", type=Path, required=True)
p.add_argument("--stage", type=int, choices=(1, 2), required=True)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--train-labels", type=Path, help="label shards (stage 1; optional aux loss in stage 2)")
p.add_argument("--val-labels", type=Path)
p.add_argument("--image-dir", type=Path, help="source images for stage 2")
p.add_argument("--val-image-dir", type=Path)
p.add_argument("--init-checkpoint", type=Path, help="weights to start from (e.g. the stage 1 model)")
p.add_argument("--resume", type=Path, help="continue an interrupted run (restores optimizer and epoch)")
p.add_argument("--epochs", type=int)
a = p.parse_args()

mc = ModelConfig.from_json(a.model_config)
cfg = OneShotConfig.from_json(a.oneshot_config)
if a.epochs:
    cfg.epochs = a.epochs
torch.manual_seed(cfg.seed)
dev = torch.device("cuda")
a.output_dir.mkdir(parents=True, exist_ok=True)

A, _ = load_chord_matrix(a.chord_matrix)
renderer = ChordRenderer(A)
model = build_oneshot_model(mc, cfg, renderer).to(dev)
C = model.num_chords
mask = disc_mask(mc.image_height, dev)[None, None]
opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
# closed-form cosine, so resuming with a different --epochs restarts from the right lr
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * min(e, cfg.epochs) / cfg.epochs)))

start_epoch, best, history = 0, float("inf"), []
if a.init_checkpoint:
    init = torch.load(a.init_checkpoint)
    model.load_state_dict(init["model"])
    if init.get("stage") == 1 and a.stage == 2:
        # undo the logit inflation caused by the stage 1 positive weight
        bias = model.global_bias if hasattr(model, "global_bias") else model.mlp[2].bias
        bias.data -= math.log(init["head_config"]["pos_weight"])
SHIFT = math.log(cfg.pos_weight) if a.stage == 1 else 0.0
if a.resume:
    ck = torch.load(a.resume)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
    start_epoch, best, history = ck["epoch"], ck["best"], ck["history"]
    for _ in range(start_epoch):
        sched.step()

train_labels = LabelShards(a.train_labels) if a.train_labels else None
val_labels = LabelShards(a.val_labels) if a.val_labels else None
if a.stage == 1:
    assert train_labels is not None, "stage 1 needs --train-labels"
else:
    assert a.image_dir is not None, "stage 2 needs --image-dir"
    sources = load_image_dir(a.image_dir).to(dev)
    val_sources = as_float(load_image_dir(a.val_image_dir).to(dev) if a.val_image_dir else sources[:64]) * mask[0]

def label_loss(logits, target, counts):
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(cfg.pos_weight, device=dev), reduction="none"
    )
    return bce.sum(1).mean() / counts.float().mean()

def forward(x):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
        return model(x).float()

def val_metrics():
    if a.stage == 1 and val_labels is not None:
        idx = list(range(min(len(val_labels), 64)))
        x, tgt, cnt = val_labels.batch(idx, C, dev)
        with torch.no_grad():
            vl = label_loss(torch.cat([forward(x[i:i + 16]) for i in range(0, len(idx), 16)]), tgt, cnt).item()
        m = evaluate_images(model, renderer, x, cfg, mask, oracle_k=cnt, amp=cfg.amp, logit_shift=SHIFT)
        m["val_label_loss"] = vl
        return m
    x = val_sources[:64][:, None] * cfg.target_scale
    return evaluate_images(model, renderer, x, cfg, mask, amp=cfg.amp, logit_shift=SHIFT)

def step_stage1(indices):
    x, tgt, cnt = train_labels.batch(indices, C, dev)
    return label_loss(forward(x), tgt, cnt)

def step_stage2(label_weight):
    idx = torch.randint(len(sources), (cfg.batch_size,), device=dev)
    x = (augment(as_float(sources[idx])) * cfg.target_scale)[:, None]
    logits = forward(x)
    w = torch.sigmoid(logits / cfg.temperature)
    hard = (logits > 0).float()
    ste = hard + w - w.detach()
    render = renderer.render(ste).view_as(x)
    sse = blurred_sse(render, x, mask, cfg.blur_sigmas)
    loss = (sse + cfg.string_cost * ste.sum(1)).mean() / cfg.loss_scale
    if label_weight > 0 and train_labels is not None:
        j = torch.randint(len(train_labels), (cfg.batch_size,)).tolist()
        lx, tgt, cnt = train_labels.batch(j, C, dev)
        loss = loss + label_weight * label_loss(forward(lx), tgt, cnt)
    return loss

for epoch in range(start_epoch, cfg.epochs):
    model.train(); t = time.time(); losses = []
    if a.stage == 1:
        perm = torch.randperm(len(train_labels)).tolist()
        batches = [perm[i:i + cfg.batch_size] for i in range(0, len(perm) - cfg.batch_size + 1, cfg.batch_size)]
    else:
        decay = cfg.label_loss_decay_epochs
        lw = cfg.label_loss_weight * (max(0.0, 1 - epoch / decay) if decay else 1.0)
        batches = [None] * cfg.steps_per_epoch
    for b in batches:
        loss = step_stage1(b) if a.stage == 1 else step_stage2(lw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        losses.append(loss.item())
    sched.step()
    m = val_metrics()
    key = m.get("val_label_loss") if a.stage == 1 and "val_label_loss" in m else m["objective"]
    history.append({"epoch": epoch + 1, "train_loss": sum(losses) / len(losses), **m})
    print(f"epoch {epoch + 1}/{cfg.epochs} train {history[-1]['train_loss']:.4f} "
          + " ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" ({time.time() - t:.0f}s)", flush=True)
    if key < best:
        best = key
        save_checkpoint(a.output_dir / "best.pt", model, None, epoch + 1, best, history, mc, cfg, a.stage)
    save_checkpoint(a.output_dir / "last.pt", model, opt, epoch + 1, best, history, mc, cfg, a.stage)
(a.output_dir / "history.json").write_text(json.dumps(history, indent=1))
