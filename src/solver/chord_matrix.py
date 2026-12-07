"""Sparse chord matrix: one row per valid pin pair, one column per pixel.

Row c holds the image produced by the single string c, rendered with the
same rasterizer that created the training data, so linear combinations of
rows reproduce dataset images (up to the final saturation at 1).
"""
from __future__ import annotations

from pathlib import Path

import torch

from configs.model_config import ModelConfig
from rendering.geometry import Geometry
from rendering.rasterizer import WuRasterizer


def valid_pairs(config: ModelConfig) -> torch.Tensor:
    """All endpoint-token pairs (a < b) on different pins: [C, 2]."""
    n = 2 * config.num_pins
    a, b = torch.triu_indices(n, n, offset=1)
    keep = (a // 2) != (b // 2)
    return torch.stack((a[keep], b[keep]), dim=1)


@torch.no_grad()
def build_chord_matrix(config: ModelConfig, log_every: int = 20000) -> dict:
    pairs = valid_pairs(config)
    rasterizer = WuRasterizer(config, Geometry(config))
    device = rasterizer.device

    cols, vals, counts = [], [], []
    for i, (a, b) in enumerate(pairs.tolist()):
        image = rasterizer.render([(a, b)]).to(device).flatten()
        idx = image.nonzero(as_tuple=True)[0]
        cols.append(idx.to(torch.int32))
        vals.append(image[idx])
        counts.append(idx.numel())
        if log_every and (i + 1) % log_every == 0:
            print(f"  rendered {i + 1}/{len(pairs)} chords", flush=True)

    crow = torch.zeros(len(pairs) + 1, dtype=torch.int64, device=device)
    crow[1:] = torch.cumsum(torch.tensor(counts, device=device), 0)
    return {
        "crow": crow.cpu(),
        "col": torch.cat(cols).cpu(),
        "val": torch.cat(vals).cpu(),
        "pairs": pairs,
        "image_size": (config.image_height, config.image_width),
    }


def save_chord_matrix(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


def load_chord_matrix(path: Path, device: str = "cuda"):
    """Return (CSR tensor [C, H*W], pairs [C, 2])."""
    data = torch.load(path)
    h, w = data["image_size"]
    A = torch.sparse_csr_tensor(
        data["crow"].to(device),
        data["col"].to(device, torch.int64),
        data["val"].to(device),
        size=(len(data["pairs"]), h * w),
    )
    return A, data["pairs"]
