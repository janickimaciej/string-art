"""Batched greedy (matching-pursuit) string selection on the GPU."""
from __future__ import annotations

import torch


@torch.no_grad()
def greedy_strings(
    A: torch.Tensor,
    targets: torch.Tensor,
    num_strings: int,
    trace_every: int = 0,
    min_gain: float = 0.0,
):
    """
    Greedily add the chord that most reduces the squared error.

    Args:
        A: CSR chord matrix [C, P] (see chord_matrix.py).
        targets: darkness images [B, P] in [0, 1] (flattened).
        num_strings: maximum strings per image.
        min_gain: a chord is only added if it reduces the squared error
            (summed over pixels) by more than this; it plays the role of
            a per-string cost, so dark images end up with more strings.

    Returns:
        chosen [B, K] int64 chord indices in selection order (-1 where
        the solver stopped early because no chord reduced the error),
        canvas [B, P] final rendering (sums clamped at 1),
        trace: list of (step, mean squared error) if trace_every > 0.
    """
    B, P = targets.shape
    C = A.shape[0]
    device = targets.device
    crow = A.crow_indices()
    col = A.col_indices()
    val = A.values()
    sqnorm = torch.zeros(C, device=device)
    sqnorm.index_add_(
        0,
        torch.repeat_interleave(torch.arange(C, device=device), crow[1:] - crow[:-1]),
        val * val,
    )

    canvas = torch.zeros_like(targets)
    used = torch.zeros(B, C, dtype=torch.bool, device=device)
    chosen = torch.full((B, num_strings), -1, dtype=torch.int64, device=device)
    active = torch.ones(B, dtype=torch.bool, device=device)
    trace = []
    batch_ids = torch.arange(B, device=device)

    for step in range(num_strings):
        residual = targets - canvas
        gain = 2.0 * torch.sparse.mm(A, residual.T).T - sqnorm[None]
        gain.masked_fill_(used, float("-inf"))
        best_gain, best = gain.max(dim=1)
        active &= best_gain > min_gain
        if not active.any():
            break

        chosen[:, step] = torch.where(active, best, -1)
        used[batch_ids[active], best[active]] = True

        sel = batch_ids[active]
        rows = best[active]
        starts, ends = crow[rows], crow[rows + 1]
        lens = ends - starts
        offs = torch.arange(int(lens.sum()), device=device) - torch.repeat_interleave(
            torch.cumsum(lens, 0) - lens, lens
        )
        idx = torch.repeat_interleave(starts, lens) + offs
        flat = torch.repeat_interleave(sel, lens) * P + col[idx]
        canvas.view(-1).index_add_(0, flat, val[idx])
        canvas.clamp_(max=1.0)

        if trace_every and (step + 1) % trace_every == 0:
            trace.append((step + 1, ((targets - canvas) ** 2).mean().item()))
    return chosen, canvas, trace
