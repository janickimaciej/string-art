"""Losses, metrics and checkpoint helpers shared by the one-shot scripts."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F


def gaussian_kernel(sigma: float, device) -> torch.Tensor:
    radius = max(1, int(3 * sigma))
    axis = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-(axis**2) / (2 * sigma**2))
    return k / k.sum()


def blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """Batched separable blur of [B, 1, H, W]."""
    k = gaussian_kernel(sigma, images.device)
    r = (k.numel() - 1) // 2
    x = F.conv2d(images, k.view(1, 1, 1, -1), padding=(0, r))
    return F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))


def blurred_sse(render, target, mask, sigmas) -> torch.Tensor:
    """Per-image squared error of blurred images, averaged over sigmas. [B]"""
    total = 0.0
    for s in sigmas:
        d = (blur(render, s) - blur(target, s)) * mask
        total = total + d.pow(2).flatten(1).sum(1)
    return total / len(sigmas)


def hard_select(logits, threshold=0.5, max_strings=None, top_k=None):
    """
    0/1 chord weights from logits [B, C].
    top_k [B] (per image) overrides the threshold ("oracle K" evaluation).
    """
    B, C = logits.shape
    if top_k is not None:
        order = logits.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(C, device=logits.device).expand(B, -1))
        return (rank < top_k[:, None]).float()
    w = (torch.sigmoid(logits) > threshold).float()
    if max_strings is not None:
        over = w.sum(1) > max_strings
        if over.any():
            kth = logits.topk(max_strings, dim=1).values[:, -1:]
            w = torch.where(over[:, None], (logits >= kth).float() * w, w)
    return w


def save_checkpoint(path: Path, model, optimizer, epoch, best, history, model_config, head_config, stage):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "best": best,
            "history": history,
            "model_config": model_config.__dict__,
            "head_config": head_config.__dict__,
            "stage": stage,
        },
        path,
    )
