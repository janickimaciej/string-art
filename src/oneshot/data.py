"""Image sources with GPU augmentation, and greedy-label shards."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def disc_mask(size: int = 512, device="cpu") -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij"
    )
    r = torch.hypot(xs - (size - 1) / 2, ys - (size - 1) / 2)
    return (r <= size / 2).float()


def load_image_dir(path: Path, size: int = 512) -> torch.Tensor:
    """Load every image as darkness (1 = black) stored as uint8 0..255, [N, size, size].

    Use as_float() to get [0, 1] floats for a batch (keeps big sets small).
    """
    files = sorted(f for f in Path(path).iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"no images in {path}")
    out = []
    for f in files:
        im = Image.open(f).convert("L")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        im = im.resize((size, size), Image.LANCZOS)
        out.append(255 - torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()))
    return torch.stack(out)


def as_float(u8: torch.Tensor) -> torch.Tensor:
    return u8.float() / 255.0


def augment(dark: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """
    Random rotation / zoom / flip / shift / gamma of a batch [B, H, W] on the
    GPU; the result is masked to the circular frame.
    """
    B, H, W = dark.shape
    dev = dark.device

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(B, device=dev, generator=generator)

    ang = u(0, 2 * math.pi)
    scale = u(1.0, 1.5)  # >1 zooms in
    flip = (torch.rand(B, device=dev, generator=generator) < 0.5).float() * 2 - 1
    tx, ty = u(-0.1, 0.1), u(-0.1, 0.1)
    c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack(
        [
            torch.stack([c * flip, -s, tx], 1),
            torch.stack([s * flip, c, ty], 1),
        ],
        1,
    )
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    out = F.grid_sample(dark[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    out = out.clamp(0, 1) ** u(0.7, 1.4)[:, None, None]
    return out * disc_mask(H, dev)[None]


class LabelShards:
    """In-memory greedy-label shards: images uint8 [N,H,W], chord lists."""

    def __init__(self, directory: Path):
        files = sorted(Path(directory).glob("labels_*.pt"))
        if not files:
            raise FileNotFoundError(f"no label shards in {directory}")
        images, chords, offsets = [], [], [0]
        meta = None
        for f in files:
            d = torch.load(f)
            images.append(d["images"])
            chords.append(d["chords"])
            offsets.extend((torch.as_tensor(d["offsets"][1:]) + offsets[-1]).tolist())
            meta = d["meta"]
        self.images = torch.cat(images)
        self.chords = torch.cat(chords).long()
        self.offsets = torch.tensor(offsets)
        self.meta = meta

    def __len__(self):
        return self.images.shape[0]

    def batch(self, indices, num_chords: int, device):
        """-> images [B,1,H,W] float, multi-hot [B,C] float, counts [B]."""
        img = self.images[indices].to(device).float().div(255.0)[:, None]
        target = torch.zeros(len(indices), num_chords, device=device)
        counts = []
        for row, i in enumerate(indices):
            c = self.chords[self.offsets[i] : self.offsets[i + 1]].to(device)
            target[row, c] = 1.0
            counts.append(len(c))
        return img, target, torch.tensor(counts, device=device)
