"""Train the line-strip model.

--stage imitation : DAgger on the fly with the strip greedy as teacher.
    Environment slots run threads continuously (a finished slot gets a new
    augmented image). For every chunk, the teacher is run from the exact
    current state (canvas, current pin, used chords) for M steps; the model
    is trained with cross-entropy on those tokens (teacher-forced within
    the chunk, masked to valid moves). The executed chunk is the teacher's
    with probability beta (per slot or per batch), otherwise the model's
    own (sampled or argmax) chunk; beta decays linearly from beta_start to
    beta_end over beta_decay_epochs.

--stage rl : REINFORCE fine-tuning (init from --init-checkpoint).
    rl_images images x rl_rollouts sampled threads. Chunk reward =
    blurred-error reduction - string_cost * chords drawn in the chunk;
    discounted returns-to-go per chunk. Baseline (per chunk index):
      rloo   mean return-to-go of the other rollouts of the same image
      greedy return-to-go of a greedy-decoded rollout of the same image (self-critical)
      ema    moving average of the return-to-go at that chunk index
    Loss = -sum(adv_k * log pi(sampled tokens of chunk k)) / #tokens
           - entropy_coef * mean entropy. Memory stays bounded: the rollout
    is run without gradients, then the chunks are replayed (states rebuilt
    exactly from the tokens) and re-scored one at a time, calling backward
    per chunk to accumulate gradients.
"""
import argparse, json, math, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from configs.model_config import ModelConfig
from configs.strip_config import StripConfig
from models.strip_model import StripModel, chunk_inputs_and_masks, masked_log_probs
from oneshot.data import as_float, augment, disc_mask, load_image_dir
from solver.chord_matrix import load_pin_chord_matrix
from solver.strip_greedy import strip_greedy, strip_greedy_steps
from strip.env import StripEnv
from strip.rollout import returns_to_go, rollout
from strip.state import PinChords

p = argparse.ArgumentParser()
p.add_argument("--strip-config", type=Path, required=True)
p.add_argument("--model-config", type=Path, default=Path("configs/model/config.json"))
p.add_argument("--chord-matrix", type=Path, default=Path("artifacts/chord_matrix_pins.pt"))
p.add_argument("--stage", choices=("imitation", "rl"), required=True)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--image-dir", type=Path, default=Path("artifacts/ffhq512/train"))
p.add_argument("--val-image-dir", type=Path, default=Path("artifacts/ffhq512/val"))
p.add_argument("--init-checkpoint", type=Path, help="weights to start from (e.g. the imitation model for --stage rl)")
p.add_argument("--resume", type=Path, help="continue an interrupted run (restores optimizer, epoch, EMA baseline)")
p.add_argument("--epochs", type=int)
p.add_argument("--max-steps", type=int, help="stop after this many optimiser steps (smoke tests)")
p.add_argument("--max-train-images", type=int, help="load only the first N training images (smoke tests)")
a = p.parse_args()

mc = ModelConfig.from_json(a.model_config)
cfg = StripConfig.from_json(a.strip_config)
if a.epochs:
    cfg.epochs = a.epochs
torch.manual_seed(cfg.seed)
dev = torch.device("cuda")
a.output_dir.mkdir(parents=True, exist_ok=True)
cfg.to_json(a.output_dir / f"strip_config_{a.stage}.json")

A, _, table = load_pin_chord_matrix(a.chord_matrix)
ch = PinChords(A, table)
H = mc.image_height
model = StripModel(cfg, ch.num_pins, H).to(dev).bind_chords(ch)
opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
total_steps = cfg.epochs * cfg.steps_per_epoch


def lr_at(step):
    """Closed-form warmup + cosine (resume-safe: depends only on the global step)."""
    warm = min(1.0, (step + 1) / max(1, cfg.warmup_steps))
    return cfg.learning_rate * warm * 0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps))


start_epoch, best, history, ema = 0, float("inf"), [], None
if a.init_checkpoint:
    model.load_state_dict(torch.load(a.init_checkpoint)["model"])
if a.resume:
    ck = torch.load(a.resume)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
    start_epoch, best, history, ema = ck["epoch"], ck["best"], ck["history"], ck.get("ema")
    if ema is not None:
        ema = ema.to(dev)


def save(path, epoch):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "best": best,
                "history": history, "model_config": mc.__dict__, "strip_config": cfg.__dict__,
                "stage": a.stage, "ema": ema}, path)


sources = load_image_dir(a.image_dir)
sources = (sources[: a.max_train_images] if a.max_train_images else sources).to(dev)
mask = disc_mask(H, dev)[None, None]
val_x = (as_float(load_image_dir(a.val_image_dir)[: cfg.val_images].to(dev))[:, None] * mask) * cfg.target_scale


def sample_targets(k):
    idx = torch.randint(len(sources), (k,), device=dev)
    return (augment(as_float(sources[idx])) * cfg.target_scale)[:, None]


def make_env():
    return StripEnv(ch, H, cfg.blur_sigmas, cfg.string_cost, cfg.max_chords, cfg.min_chords)


@torch.no_grad()
def validate(policy=True):
    """Greedy-decoded threads (or the strip greedy when policy=False) on the val images."""
    model.eval()
    env = make_env()
    sums = {"objective": 0.0, "ratio": 0.0, "chords": 0.0}
    for i in range(0, len(val_x), cfg.batch_size):
        env.set_targets(val_x[i : i + cfg.batch_size])
        if policy:
            st = rollout(model, env, sample=False, amp=cfg.amp)["state"]
            canvas, n = st.canvas, st.n_chords
        else:
            _, canvas, n = strip_greedy(ch, env.targets.flatten(1), cfg.max_chords, cfg.teacher_min_gain, cfg.teacher_patience)
        sums["objective"] += (env.error(canvas) + cfg.string_cost * n.float()).sum().item()
        sums["ratio"] += env.ratio(canvas).sum().item()
        sums["chords"] += n.float().sum().item()
    model.train()
    return {k: v / len(val_x) for k, v in sums.items()}


def forward_chunk(env, state, tokens):
    """Teacher-forced log-probs of `tokens` emitted from `state`: (logp [B,M,V], allowed, targets)."""
    inp, allowed, tgt = chunk_inputs_and_masks(ch, state, tokens, cfg.max_chords, cfg.min_chords)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
        lg = model(env.targets, state.canvas, inp, state.n_chords.float() / cfg.max_chords)
    return masked_log_probs(lg.float() / (cfg.temperature if a.stage == "rl" else 1.0), allowed), allowed, tgt


# ------------------------------------------------------------------ imitation
class Imitation:
    def __init__(self):
        self.env = make_env()
        self.env.set_targets(sample_targets(cfg.batch_size))
        self.state = self.env.new_state()
        self.below = torch.zeros(cfg.batch_size, dtype=torch.long, device=dev)
        self.finished = []

    def chunk(self, beta):
        env, st = self.env, self.state
        if st.done.any():  # refill finished slots with new images
            rows = st.done.nonzero(as_tuple=True)[0]
            self.finished += st.n_chords[rows].tolist()
            env.set_targets(sample_targets(len(rows)), rows)
            st.reset_rows(rows)
            self.below[rows] = 0
        tst = st.clone()
        soft = cfg.soft_target_weight > 0
        gains = (torch.full((cfg.batch_size, cfg.chunk_size, ch.num_pins), float("-inf"), device=dev)
                 if soft else None)
        ttok, tbelow = strip_greedy_steps(ch, env.targets.flatten(1), tst, cfg.chunk_size,
                                          cfg.teacher_min_gain, cfg.teacher_patience, cfg.max_chords, self.below,
                                          gains_out=gains)
        lp, allowed, tgt = forward_chunk(env, st, ttok)
        live = tgt >= 0
        nll = -lp.gather(-1, tgt.clamp_min(0)[..., None])[..., 0]
        if soft:
            # soft target over pins where the teacher moved on to a pin; one-hot (EOS, first pin) elsewhere
            moved = live & (tgt < ch.num_pins) & torch.isfinite(gains).any(-1)
            q = torch.zeros_like(lp)
            temp = torch.full(gains.shape[:-1] + (1,), cfg.soft_target_temperature, device=dev)
            if cfg.soft_target_relative:
                top = gains.topk(10, -1).values
                gap = (top[..., :1] - top[..., 9:10]).nan_to_num(0.0, posinf=0.0, neginf=0.0)
                temp = temp * gap.clamp_min(1e-3)
            q[..., : ch.num_pins] = torch.softmax(gains / temp, -1).nan_to_num(0.0)
            q = q * allowed
            q = q / q.sum(-1, keepdim=True).clamp_min(1e-12)
            soft_nll = -(q * lp.masked_fill(~allowed, 0.0)).sum(-1)
            w = cfg.soft_target_weight
            nll = torch.where(moved, (1 - w) * nll + w * soft_nll, nll)
        if cfg.label_smoothing > 0:
            smooth = -(lp.masked_fill(~allowed, 0).sum(-1) / allowed.sum(-1))
            nll = (1 - cfg.label_smoothing) * nll + cfg.label_smoothing * smooth
        loss = nll[live].mean()
        acc = (lp.argmax(-1)[live] == tgt[live]).float().mean()
        (loss / cfg.chunks_per_update).backward()

        if cfg.beta_per == "batch":
            use_teacher = torch.full((cfg.batch_size,), bool(torch.rand(()) < beta), device=dev)
        else:
            use_teacher = torch.rand(cfg.batch_size, device=dev) < beta
        if use_teacher.all():
            self.state, self.below = tst, tbelow
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
                mem = model.encode(env.targets, st.canvas)
                mtok = model.decode_chunk(mem, st, ch, cfg.chunk_size, cfg.max_chords, cfg.min_chords,
                                          sample=cfg.sample_model)
            env.apply_pins(st, torch.where(use_teacher[:, None], ttok, mtok))
            self.below = torch.where(use_teacher, tbelow, torch.zeros_like(tbelow))
        return loss.item(), acc.item()


# ------------------------------------------------------------------ RL
def rl_update():
    """One REINFORCE update. Returns stats."""
    I, K = cfg.rl_images, cfg.rl_rollouts
    B = I * K
    env = make_env()
    env.set_targets(sample_targets(I).repeat_interleave(K, 0))
    model.eval()  # dropout off: re-scoring must see the sampling distribution
    out = rollout(model, env, sample=True, temperature=cfg.temperature, amp=cfg.amp)
    R = out["rewards"] * cfg.reward_scale
    act = out["active"]
    G = returns_to_go(R, cfg.discount)
    nK = G.shape[1]
    global ema
    if cfg.baseline == "rloo":
        assert K >= 2, "rloo needs rl_rollouts >= 2"
        g = G.view(I, K, nK)
        base = ((g.sum(1, keepdim=True) - g) / (K - 1)).view(B, nK)
    elif cfg.baseline == "greedy":
        gout = rollout(model, env, sample=False, amp=cfg.amp)
        Gg = returns_to_go(gout["rewards"] * cfg.reward_scale, cfg.discount)
        base = torch.zeros_like(G)
        k = min(nK, Gg.shape[1])
        base[:, :k] = Gg[:, :k]
    elif cfg.baseline == "ema":
        L = (cfg.max_chords + 1) // cfg.chunk_size + 3
        if ema is None:
            ema = torch.zeros(L, device=dev)
        base = ema[:nK][None].expand(B, -1)
        cnt = act.float().sum(0).clamp_min(1)
        mean_k = (G * act).sum(0) / cnt
        ema[:nK] = torch.where(act.any(0), cfg.ema_decay * ema[:nK] + (1 - cfg.ema_decay) * mean_k, ema[:nK])
    else:
        raise ValueError(cfg.baseline)
    adv = (G - base) * act
    if cfg.normalize_advantages and act.sum() > 1:
        adv = adv / adv[act].std().clamp_min(1e-6)

    # replay + re-score chunk by chunk
    model.train()
    st = env.new_state()
    ntok = sum((tok >= 0).sum() for tok in out["chunks"]).clamp_min(1)  # tokens scored (done threads emit PAD)
    ent_sum, pg_sum = 0.0, 0.0
    for k, tok in enumerate(out["chunks"]):
        lp, allowed, tgt = forward_chunk(env, st, tok)
        live = tgt >= 0
        tok_lp = lp.gather(-1, tgt.clamp_min(0)[..., None])[..., 0]
        logp = torch.where(live, tok_lp, torch.zeros_like(tok_lp)).sum(1)
        ent = -(lp.exp() * lp.masked_fill(~allowed, 0)).sum(-1)
        ent = (ent * live).sum()
        loss = (-(adv[:, k] * logp).sum() - cfg.entropy_coef * ent) / ntok
        loss.backward()
        ent_sum += ent.item(); pg_sum += -(adv[:, k] * logp).sum().item()
        env.apply_pins(st, tok)
    st_final = out["state"]
    obj = env.objective(st_final)
    return {"return": out["rewards"].sum(1).mean().item(), "objective": obj.mean().item(),
            "chords": st_final.n_chords.float().mean().item(), "entropy": ent_sum / ntok.item(),
            "pg": pg_sum / ntok.item(), "chunks": nK}


# ------------------------------------------------------------------ loop
if not history:
    ref = validate(policy=False)
    print("strip greedy reference (val): " + " ".join(f"{k} {v:.4f}" for k, v in ref.items()), flush=True)
    history.append({"epoch": 0, "reference_strip_greedy": ref})

imit = Imitation() if a.stage == "imitation" else None
step = start_epoch * cfg.steps_per_epoch
for epoch in range(start_epoch, cfg.epochs):
    model.train(); t = time.time(); stats = []
    beta = cfg.beta_start + (cfg.beta_end - cfg.beta_start) * min(1.0, epoch / max(1, cfg.beta_decay_epochs))
    for _ in range(cfg.steps_per_epoch):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        if a.stage == "imitation":
            s = [imit.chunk(beta) for _ in range(cfg.chunks_per_update)]
            stats.append({"loss": sum(x[0] for x in s) / len(s), "acc": sum(x[1] for x in s) / len(s)})
        else:
            stats.append(rl_update())
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        stats[-1]["grad_norm"] = gn.item()
        opt.step()
        step += 1
        if a.max_steps and step >= a.max_steps:
            break
    train = {f"train_{k}": sum(s[k] for s in stats) / len(stats) for k in stats[0]}
    if imit is not None:
        train["beta"] = beta
        if imit.finished:
            train["train_thread_chords"] = sum(imit.finished) / len(imit.finished)
            imit.finished = []
    m = validate()
    history.append({"epoch": epoch + 1, "step": step, **train, **m})
    print(f"epoch {epoch + 1}/{cfg.epochs} step {step} " + " ".join(f"{k} {v:.4f}" for k, v in {**train, **m}.items())
          + f" lr {lr_at(step - 1):.2e} ({time.time() - t:.0f}s)", flush=True)
    if m["objective"] < best:
        best = m["objective"]
        save(a.output_dir / "best.pt", epoch + 1)
    save(a.output_dir / "last.pt", epoch + 1)
    (a.output_dir / "history.json").write_text(json.dumps(history, indent=1))
    if a.max_steps and step >= a.max_steps:
        break
