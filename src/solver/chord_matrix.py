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


def pin_pairs(num_pins: int) -> torch.Tensor:
    """All pin pairs (a < b), no sides: [num_pins*(num_pins-1)/2, 2]."""
    a, b = torch.triu_indices(num_pins, num_pins, offset=1)
    return torch.stack((a, b), dim=1)


def pair_index_table(pairs: torch.Tensor, num_pins: int) -> torch.Tensor:
    """[num_pins, num_pins] int64: chord row of pin pair (a, b) (symmetric), -1 on the diagonal."""
    table = torch.full((num_pins, num_pins), -1, dtype=torch.int64)
    rows = torch.arange(len(pairs))
    table[pairs[:, 0], pairs[:, 1]] = rows
    table[pairs[:, 1], pairs[:, 0]] = rows
    return table


class PinCentreGeometry(Geometry):
    """Geometry whose two attachment points both sit at the pin centre (pin = point)."""

    def _compute_geometry(self):
        centers, _ = super()._compute_geometry()
        return centers, torch.stack((centers, centers), dim=1)


@torch.no_grad()
def build_chord_matrix(config: ModelConfig, log_every: int = 20000, pin_level: bool = False) -> dict:
    """
    Endpoint level (default): rows = valid_pairs(config), endpoint tokens 2*pin+side.
    pin_level=True: rows = pin_pairs(num_pins), each chord drawn between the
    two pin centres (sides ignored); the result stores level="pin".
    """
    if pin_level:
        pairs = pin_pairs(config.num_pins)
        rasterizer = WuRasterizer(config, PinCentreGeometry(config))
        tokens = (2 * pairs).tolist()  # side 0 == centre in this geometry
    else:
        pairs = valid_pairs(config)
        rasterizer = WuRasterizer(config, Geometry(config))
        tokens = pairs.tolist()
    device = rasterizer.device

    cols, vals, counts = [], [], []
    for i, (a, b) in enumerate(tokens):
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
        "level": "pin" if pin_level else "endpoint",
        "num_pins": config.num_pins,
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


def load_pin_chord_matrix(path: Path, device: str = "cuda"):
    """Pin-level matrix -> (CSR [C, H*W], pairs [C, 2], pair_index_table [n, n] on device)."""
    A, pairs = load_chord_matrix(path, device)
    n = int(pairs.max()) + 1
    assert len(pairs) == n * (n - 1) // 2, "not a pin-level chord matrix (build with --pin-level)"
    return A, pairs, pair_index_table(pairs, n).to(device)
