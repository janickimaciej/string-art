"""Line-strip model: ViT over (target, canvas[, residual]) + chunk decoder over pins.

The thread is generated in chunks of M pins. Before each chunk every chord
drawn so far is rendered into the canvas (environment state), so the past
is summarised by the canvas and the current pin only (no growing token
context):

    image tokens = ViT([target, canvas, target - canvas])          [B, N, d]
    decoder input  x_0 = current pin (or START before p0)
                   x_t = pin emitted at step t (teacher forcing / sampling)
    decoder        causal self-attention within the chunk,
                   cross-attention to the image tokens
    output         logits over n pins + EOS at every step

Pins are embedded as learned vectors plus a projection of Fourier features
of the pin angle (sin/cos k*theta, k=1..K); the pin logits get the same
angular structure through a bilinear term with those features. Patch
positions use Fourier features of the patch centre in the same (x, y)
frame (cos theta, sin theta of a pin is its position on the unit circle).
A "progress" embedding (chords so far / max_chords) is added to every
decoder input so the model can decide when to stop.

Validity is enforced by masks from strip.state.MaskTracker: no repeat of
the current pin, no reused chord, EOS-only once max_chords is reached,
no EOS before min_chords.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from configs.strip_config import StripConfig
from strip.state import MaskTracker, PinChords, StripState


def fourier(x: torch.Tensor, k: int) -> torch.Tensor:
    """x [..., D] in radians-ish units -> [..., 2*D*k] sin/cos of (1..k) * x."""
    f = torch.arange(1, k + 1, device=x.device, dtype=x.dtype)
    a = x[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class MLP(nn.Module):
    def __init__(self, d, ratio, drop):
        super().__init__()
        self.fc1, self.fc2, self.drop = nn.Linear(d, int(d * ratio)), nn.Linear(int(d * ratio), d), nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class EncoderBlock(nn.Module):
    def __init__(self, d, heads, ratio, drop):
        super().__init__()
        self.h = heads
        self.ln1, self.qkv, self.proj = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln2, self.mlp = nn.LayerNorm(d), MLP(d, ratio, drop)
        self.drop = drop

    def forward(self, x):
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, d))
        return x + self.mlp(self.ln2(x))


class DecoderBlock(nn.Module):
    """Pre-LN: causal self-attention (optional KV cache), cross-attention (precomputed memory K/V), MLP."""

    def __init__(self, d, heads, ratio, drop):
        super().__init__()
        self.h = heads
        self.ln1, self.qkv, self.proj1 = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln2, self.q2, self.kv2, self.proj2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ln3, self.mlp = nn.LayerNorm(d), MLP(d, ratio, drop)
        self.drop = drop

    def memory_kv(self, mem):
        B, N, d = mem.shape
        k, v = self.kv2(mem).view(B, N, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x, mem_kv, cache=None):
        B, T, d = x.shape
        p = self.drop if self.training else 0.0
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None:  # incremental decoding, T new positions attend to all cached + themselves
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
            a = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1 and k.shape[2] == T), dropout_p=p)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        x = x + self.proj1(a.transpose(1, 2).reshape(B, T, d))
        q2 = self.q2(self.ln2(x)).view(B, T, self.h, d // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(q2, *mem_kv, dropout_p=p)
        x = x + self.proj2(a.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln3(x))


class StripModel(nn.Module):
    def __init__(self, cfg: StripConfig, num_pins: int = 256, image_size: int = 512):
        super().__init__()
        self.cfg = cfg
        self.n = num_pins
        self.EOS, self.START = num_pins, num_pins + 1
        self.image_size = image_size
        P, d, K = cfg.patch_size, cfg.enc_dim, cfg.pin_fourier
        g = image_size // P
        self.grid = g

        # ---- ViT encoder ----
        self.patch = nn.Conv2d(cfg.in_channels, d, P, P)
        ys, xs = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
        centre = torch.stack([(xs + 0.5) / g * 2 - 1, (ys + 0.5) / g * 2 - 1], -1).view(-1, 2).float()
        self.register_buffer("patch_xy", centre, persistent=False)          # [N, 2] in [-1, 1]
        self.pos_fourier = nn.Linear(2 * 2 * 8, d)
        self.pos_learned = nn.Parameter(torch.zeros(g * g, d))
        self.enc = nn.ModuleList(EncoderBlock(d, cfg.enc_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.enc_depth))
        self.enc_ln = nn.LayerNorm(d)
        self.to_mem = nn.Linear(d, cfg.dec_dim) if d != cfg.dec_dim else nn.Identity()

        # ---- pins ----
        D = cfg.dec_dim
        theta = 2 * math.pi * torch.arange(num_pins) / num_pins
        self.register_buffer("pin_feat", fourier(theta[:, None], K), persistent=False)  # [n, 2K]
        self.tok_emb = nn.Embedding(num_pins + 2, D)        # pins, EOS, START
        self.pin_proj = nn.Linear(2 * K, D)
        self.step_emb = nn.Parameter(torch.zeros(cfg.chunk_size, D))
        self.progress = nn.Linear(2 * 8, D)

        # ---- decoder ----
        self.dec = nn.ModuleList(DecoderBlock(D, cfg.dec_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.dec_depth))
        self.dec_ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, num_pins + 1)              # pins + EOS
        self.head_ang = nn.Linear(D, 2 * K, bias=False)     # bilinear angular term for pin logits

        nn.init.normal_(self.pos_learned, std=0.02)
        nn.init.normal_(self.step_emb, std=0.02)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        for lin in (self.head, self.head_ang):  # start from a uniform policy over valid tokens
            nn.init.zeros_(lin.weight)
        nn.init.zeros_(self.head.bias)

    # ---------------- encoder ----------------
    def encode(self, targets: torch.Tensor, canvas: torch.Tensor) -> torch.Tensor:
        """targets [B, 1, H, W], canvas [B, P] or [B, 1, H, W] -> memory [B, N, D]."""
        c = canvas.view_as(targets)
        chans = [targets, c, targets - c][: self.cfg.in_channels]
        x = self.patch(torch.cat(chans, 1)).flatten(2).transpose(1, 2)
        x = x + self.pos_fourier(fourier(self.patch_xy * math.pi, 8)) + self.pos_learned
        for blk in self.enc:
            x = blk(x)
        return self.to_mem(self.enc_ln(x))

    # ---------------- decoder ----------------
    def embed(self, tokens: torch.Tensor, start: int, progress: torch.Tensor) -> torch.Tensor:
        """tokens [B, T] (pins / EOS / START), positions start..start+T-1, progress [B] in [0, 1]."""
        e = self.tok_emb(tokens)
        is_pin = tokens < self.n
        e = e + self.pin_proj(self.pin_feat[tokens.clamp(max=self.n - 1)]) * is_pin[..., None]
        T = tokens.shape[1]
        e = e + self.step_emb[start : start + T]
        return e + self.progress(fourier(progress[:, None] * math.pi, 8))[:, None]

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        h = self.dec_ln(h)
        out = self.head(h)
        ang = self.head_ang(h) @ self.pin_feat.T                  # [B, T, n]
        return torch.cat([out[..., : self.n] + ang, out[..., self.n :]], -1)

    def memory_kv(self, mem):
        return [blk.memory_kv(mem) for blk in self.dec]

    def chunk_logits(self, mem, inputs: torch.Tensor, progress: torch.Tensor, mem_kv=None) -> torch.Tensor:
        """Teacher-forced chunk: inputs [B, T] (x_0 = current pin / START) -> logits [B, T, n+1]."""
        mem_kv = mem_kv or self.memory_kv(mem)
        x = self.embed(inputs, 0, progress)
        for blk, kv in zip(self.dec, mem_kv):
            x = blk(x, kv)
        return self.logits(x)

    def forward(self, targets, canvas, inputs, progress):
        return self.chunk_logits(self.encode(targets, canvas), inputs, progress)

    @torch.no_grad()
    def decode_chunk(self, mem, state: StripState, chords: PinChords, steps: int, max_chords: int,
                     min_chords: int = 0, sample: bool = False, temperature: float = 1.0,
                     generator: torch.Generator | None = None):
        """
        Decode up to `steps` tokens from `state` (not modified) with KV caching.
        Returns tokens [B, steps] (pins, EOS, then PAD = -1; all PAD for done threads).
        """
        B = state.cur.shape[0]
        tr = MaskTracker(chords, state, max_chords, min_chords)
        progress = state.n_chords.float() / max_chords
        mem_kv = self.memory_kv(mem)
        caches = [dict() for _ in self.dec]
        out = torch.full((B, steps), -1, dtype=torch.long, device=mem.device)
        was_done = state.done.clone()
        tok = tr.input_tokens()
        for t in range(steps):
            x = self.embed(tok[:, None], t, progress)
            for blk, kv, c in zip(self.dec, mem_kv, caches):
                x = blk(x, kv, c)
            lg = self.logits(x)[:, 0].float()
            allowed = tr.mask()
            lg = lg.masked_fill(~allowed, float("-inf"))
            if sample:
                probs = torch.softmax(lg / temperature, -1)
                y = torch.multinomial(probs, 1, generator=generator)[:, 0]
            else:
                y = lg.argmax(-1)
            finished = tr.done.clone()
            out[:, t] = torch.where(finished, torch.full_like(y, -1), y)
            tr.advance(torch.where(finished, torch.full_like(y, -1), y))
            if tr.done.all():
                break
            tok = tr.input_tokens()
        out[was_done] = -1
        return out


def chunk_inputs_and_masks(chords: PinChords, state: StripState, tokens: torch.Tensor,
                           max_chords: int, min_chords: int = 0):
    """
    Teacher-forcing inputs and validity masks for scoring `tokens` [B, M]
    (emitted from `state`): returns inputs [B, M], allowed [B, M, n+1],
    targets [B, M] with -100 where nothing is scored (PAD / already done).
    The target token is always allowed (a teacher may stop before min_chords).
    """
    tr = MaskTracker(chords, state, max_chords, min_chords)
    B, M = tokens.shape
    inputs, masks = [], []
    targets = tokens.clone()
    for t in range(M):
        inputs.append(tr.input_tokens())
        m = tr.mask()
        y = tokens[:, t]
        live = ~tr.done & (y >= 0)
        targets[:, t] = torch.where(live, y, torch.full_like(y, -100))
        m[live, y[live]] = True
        masks.append(m)
        tr.advance(torch.where(live, y, torch.full_like(y, -1)))
    return torch.stack(inputs, 1), torch.stack(masks, 1), targets


def masked_log_probs(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.float().masked_fill(~allowed, float("-inf")), -1)
