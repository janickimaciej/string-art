"""Matched-filter one-shot model: image -> per-pixel maps -> chord scores via the chord matrix."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from configs.model_config import ModelConfig
from configs.oneshot_config import OneShotConfig
from solver.chord_matrix import valid_pairs


class _ChordScores(torch.autograd.Function):
    """scores[n, c] = sum_p A[c, p] * maps[n, p]; backward uses A^T."""

    @staticmethod
    def forward(ctx, maps, A, At):
        ctx.At = At
        return torch.sparse.mm(A, maps.T.contiguous()).T.contiguous()

    @staticmethod
    def backward(ctx, grad):
        return torch.sparse.mm(ctx.At, grad.T.contiguous()).T.contiguous(), None, None


def _block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
        nn.GroupNorm(8, cout),
        nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.GroupNorm(8, cout),
        nn.GELU(),
    )


class MatchedFilterModel(nn.Module):
    """
    U-Net (512 -> 16 px) with a small transformer at the bottleneck for global
    context. It outputs K per-pixel maps g_k. A chord's score for map k is the
    sum of g_k over the pixels the chord covers (a sparse product with the
    chord matrix, the same operation as greedy's  a^T R ). A per-chord MLP
    combines the K scores with the chord's squared norm (greedy's  a^T a ) into
    one logit.

    Needs the chord matrix: call bind(renderer) before use. Chord order
    matches solver.chord_matrix.valid_pairs.
    """

    WIDTHS = (16, 32, 64, 96, 128, 128)

    def __init__(self, config: ModelConfig, head: OneShotConfig) -> None:
        super().__init__()
        self.config = config
        self.head_config = head
        w = self.WIDTHS
        K = head.mf_channels

        self.enc = nn.ModuleList([_block(1, w[0])] + [_block(w[i - 1], w[i], stride=2) for i in range(1, len(w))])
        d = w[-1]
        side = config.image_height // 2 ** (len(w) - 1)
        self.pos = nn.Parameter(torch.zeros(1, side * side, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=8, dim_feedforward=4 * d, dropout=config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.attn = nn.TransformerEncoder(layer, num_layers=head.mf_attn_layers, enable_nested_tensor=False)
        self.dec = nn.ModuleList([_block(w[i] + w[i + 1], w[i]) for i in range(len(w) - 1)])
        self.out = nn.Conv2d(w[0], K, 1)

        self.mlp = nn.Sequential(nn.Linear(K + 1, head.mf_hidden), nn.GELU(), nn.Linear(head.mf_hidden, 1))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.constant_(self.mlp[2].bias, float(head.initial_logit))

        pairs = valid_pairs(config)
        self.num_chords = len(pairs)
        self._A = self._At = self._sqnorm = None

    def bind(self, renderer) -> None:
        """Attach the chord matrix (a solver.render.ChordRenderer); not saved in checkpoints."""
        A = renderer.A
        self._A, self._At = A, renderer.At
        crow = A.crow_indices()
        rows = torch.repeat_interleave(torch.arange(A.shape[0], device=crow.device), crow[1:] - crow[:-1])
        sq = torch.zeros(A.shape[0], device=crow.device)
        sq.index_add_(0, rows, A.values() ** 2)
        self._sqnorm = sq

    def pixel_maps(self, images: torch.Tensor) -> torch.Tensor:
        skips = []
        x = images
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.enc) - 1:
                skips.append(x)
        B, d, h, w = x.shape
        t = x.flatten(2).transpose(1, 2) + self.pos
        x = self.attn(t).transpose(1, 2).reshape(B, d, h, w)
        for i in reversed(range(len(self.dec))):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, skips[i]], dim=1))
        return self.out(x)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images [B, 1, H, W] -> logits [B, C] (float32)."""
        assert self._A is not None, "call bind(renderer) first"
        maps = self.pixel_maps(images)
        B, K = maps.shape[:2]
        with torch.autocast("cuda", enabled=False):
            scores = _ChordScores.apply(maps.float().reshape(B * K, -1), self._A, self._At)
            scores = scores.view(B, K, -1).permute(0, 2, 1) * 0.05  # [B, C, K]
            sq = (self._sqnorm * 0.2)[None, :, None].expand(B, -1, 1)
            return self.mlp(torch.cat([scores, sq], dim=-1)).squeeze(-1)
