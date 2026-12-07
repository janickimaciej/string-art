"""Differentiable linear rendering of chord weights with the chord matrix."""
from __future__ import annotations

import torch


class _ChordRender(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weights, A, At):
        ctx.A = A
        return torch.sparse.mm(At, weights.T.contiguous()).T.contiguous()

    @staticmethod
    def backward(ctx, grad):
        return torch.sparse.mm(ctx.A, grad.T.contiguous()).T.contiguous(), None, None


class ChordRenderer:
    """
    Renders chord weights [B, C] into images [B, P] (P = H*W flattened).

    With 0/1 weights this equals the dataset rasterizer's output (sums
    clamped at 1); with soft weights it is the same linear map, so
    gradients flow to the weights as A @ d(image).
    """

    def __init__(self, A: torch.Tensor):
        self.A = A
        self.At = A.t().to_sparse_csr()

    def render(self, weights: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        image = _ChordRender.apply(weights.float(), self.A, self.At)
        return image.clamp(0.0, 1.0) if clamp else image

    @torch.no_grad()
    def render_indices(self, chosen: torch.Tensor, num_chords: int) -> torch.Tensor:
        """chosen: [B, K] chord indices (-1 = unused) -> images [B, P]."""
        weights = torch.zeros(chosen.shape[0], num_chords, device=chosen.device)
        valid = chosen >= 0
        rows = torch.arange(chosen.shape[0], device=chosen.device)[:, None].expand_as(chosen)
        weights[rows[valid], chosen[valid]] = 1.0
        return self.render(weights)
