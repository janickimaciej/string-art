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
Optional line pooling (cfg.line_pool): a small CNN produces C feature maps at
low resolution; their sums along every chord's footprint (the pin chord
matrix block-summed to that resolution) give per-chord features computed
once per chunk. At each step the features of the chords leaving the
current pin go through an MLP into a score added to the pin logits:
the decoder gets exact chord geometry without having to learn it.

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


class _SparseMM(torch.autograd.Function):
    """Y = A @ X with a fixed sparse CSR A [C, Q] (and its transpose for the backward)."""

    @staticmethod
    def forward(ctx, X, A, At):
        ctx.At = At
        return torch.sparse.mm(A, X)

    @staticmethod
    def backward(ctx, G):
        return torch.sparse.mm(ctx.At, G.contiguous()), None, None


class LinePool(nn.Module):
    """CNN features at low resolution, summed along every chord -> per-chord features [B, C_chords, 2c+1]."""

    def __init__(self, cfg: StripConfig, in_channels: int):
        super().__init__()
        c, f = cfg.line_pool_channels, cfg.line_pool_factor
        assert f in (2, 4, 8), "line_pool_factor must be 2, 4 or 8"
        layers, ch_in = [], in_channels
        for _ in range(int(math.log2(f))):
            layers += [nn.Conv2d(ch_in, 32, 3, 2, 1), nn.GELU()]
            ch_in = 32
        layers += [nn.Conv2d(32, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, c, 1)]
        self.cnn = nn.Sequential(*layers)
        self.factor = f
        self.A = self.At = None

    def bind(self, chords: PinChords, image_size: int):
        """Block-sum the pin chord matrix to the pooling resolution."""
        f, A = self.factor, chords.A
        g = image_size // f
        rows = torch.repeat_interleave(torch.arange(chords.num_chords, device=A.device),
                                       chords.crow[1:] - chords.crow[:-1])
        col = chords.col.long()
        blk = (col // image_size // f) * g + (col % image_size) // f
        Ab = torch.sparse_coo_tensor(torch.stack([rows, blk]), chords.val.float(), (chords.num_chords, g * g)).coalesce()
        self.A = Ab.to_sparse_csr()
        self.At = Ab.t().coalesce().to_sparse_csr()
        length = torch.zeros(chords.num_chords, device=A.device).index_add_(0, rows, chords.val.float())
        self.register_buffer("length", length / length.mean(), persistent=False)   # relative chord length
        self.mean_len = length.mean()

    def forward(self, x):
        """x [B, in, H, W] -> chord features [B, num_chords, 2c+1] (fp32)."""
        assert self.A is not None, "call model.bind_chords(chords) first"
        feat = self.cnn(x).float()                                     # [B, c, g, g]
        B, c = feat.shape[:2]
        with torch.autocast("cuda", enabled=False):
            s = _SparseMM.apply(feat.flatten(2).reshape(B * c, -1).T.contiguous(), self.A, self.At)  # [C, B*c]
        s = s.T.reshape(B, c, -1).transpose(1, 2) / self.mean_len   # sum along chord / mean length
        L = self.length[None, :, None].expand(B, -1, 1)
        mean = s / L.clamp_min(1e-2)            # a few neighbour-pin chords render empty
        return torch.cat([mean, s, L], -1)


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

        # ---- optional line pooling ----
        self.line_pool = None
        if cfg.line_pool:
            c, E = cfg.line_pool_channels, cfg.line_pool_dim
            self.line_pool = LinePool(cfg, cfg.in_channels)
            self.lp_mlp = nn.Sequential(nn.Linear(2 * c + 1, cfg.line_pool_hidden), nn.GELU(),
                                        nn.Linear(cfg.line_pool_hidden, E))
            self.lp_query = nn.Linear(D, E)        # state-dependent weighting of the chord embedding
            self.lp_static = nn.Parameter(torch.zeros(E))
            nn.init.zeros_(self.lp_query.weight); nn.init.zeros_(self.lp_query.bias)

        nn.init.normal_(self.pos_learned, std=0.02)
        nn.init.normal_(self.step_emb, std=0.02)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        for lin in (self.head, self.head_ang):  # start from a uniform policy over valid tokens
            nn.init.zeros_(lin.weight)
        nn.init.zeros_(self.head.bias)

    def bind_chords(self, chords: PinChords):
        """Needed with line pooling: attach the chord geometry (and the pin -> chord row table)."""
        self.table_safe = chords.table_safe
        if self.line_pool is not None:
            self.line_pool.bind(chords, self.image_size)
        return self

    # ---------------- encoder ----------------
    def encode(self, targets: torch.Tensor, canvas: torch.Tensor):
        """targets [B, 1, H, W], canvas [B, P] or [B, 1, H, W] -> memory [B, N, D]
        (with line pooling: (memory, chord features [B, num_chords, F]))."""
        c = canvas.view_as(targets)
        img = torch.cat([targets, c, targets - c][: self.cfg.in_channels], 1)
        x = self.patch(img).flatten(2).transpose(1, 2)
        x = x + self.pos_fourier(fourier(self.patch_xy * math.pi, 8)) + self.pos_learned
        for blk in self.enc:
            x = blk(x)
        mem = self.to_mem(self.enc_ln(x))
        if self.line_pool is None:
            return mem
        return mem, self.line_pool(img)

    def _pool_logits(self, h, cf, tokens):
        """Line-pooling score [B, T, n] for decoder states h [B, T, D] whose current pin is tokens [B, T]."""
        B, T = tokens.shape
        is_pin = tokens < self.n
        rows = self.table_safe[tokens.clamp(max=self.n - 1)]            # [B, T, n] (diagonal: row 0, masked later)
        f = cf.gather(1, rows.view(B, -1, 1).expand(-1, -1, cf.shape[-1])).view(B, T, self.n, -1)
        e = self.lp_mlp(f.to(h.dtype))                                     # [B, T, n, E]
        w = self.lp_query(h) + self.lp_static                              # [B, T, E]
        return (e * w[:, :, None]).sum(-1) * is_pin[..., None]

    # ---------------- decoder ----------------
    def embed(self, tokens: torch.Tensor, start: int, progress: torch.Tensor) -> torch.Tensor:
        """tokens [B, T] (pins / EOS / START), positions start..start+T-1, progress [B] in [0, 1]."""
        e = self.tok_emb(tokens)
        is_pin = tokens < self.n
        e = e + self.pin_proj(self.pin_feat[tokens.clamp(max=self.n - 1)]) * is_pin[..., None]
        T = tokens.shape[1]
        e = e + self.step_emb[start : start + T]
        return e + self.progress(fourier(progress[:, None] * math.pi, 8))[:, None]

    def logits(self, h: torch.Tensor, cf=None, tokens=None) -> torch.Tensor:
        h = self.dec_ln(h)
        out = self.head(h)
        pins = out[..., : self.n] + self.head_ang(h) @ self.pin_feat.T       # [B, T, n]
        if cf is not None:
            pins = pins + self._pool_logits(h, cf, tokens)
        return torch.cat([pins, out[..., self.n :]], -1)

    @staticmethod
    def _split(mem):
        return mem if isinstance(mem, tuple) else (mem, None)

    def memory_kv(self, mem):
        mem, _ = self._split(mem)
        return [blk.memory_kv(mem) for blk in self.dec]

    def chunk_logits(self, mem, inputs: torch.Tensor, progress: torch.Tensor, mem_kv=None) -> torch.Tensor:
        """Teacher-forced chunk: inputs [B, T] (x_0 = current pin / START) -> logits [B, T, n+1]."""
        mem_kv = mem_kv or self.memory_kv(mem)
        _, cf = self._split(mem)
        x = self.embed(inputs, 0, progress)
        for blk, kv in zip(self.dec, mem_kv):
            x = blk(x, kv)
        return self.logits(x, cf, inputs)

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
        _, cf = self._split(mem)
        tr = MaskTracker(chords, state, max_chords, min_chords)
        progress = state.n_chords.float() / max_chords
        mem_kv = self.memory_kv(mem)
        caches = [dict() for _ in self.dec]
        out = torch.full((B, steps), -1, dtype=torch.long, device=state.cur.device)
        was_done = state.done.clone()
        tok = tr.input_tokens()
        for t in range(steps):
            x = self.embed(tok[:, None], t, progress)
            for blk, kv, c in zip(self.dec, mem_kv, caches):
                x = blk(x, kv, c)
            lg = self.logits(x, cf, tok[:, None])[:, 0].float()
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
