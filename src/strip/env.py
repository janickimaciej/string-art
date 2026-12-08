"""Line-strip environment: targets, state transitions and the image objective.

The environment is the "physics" shared by the greedy teacher, the model
rollouts and the RL rewards:

* apply_pins(state, pins) appends a chunk of emitted tokens to the threads
  (rendering every new chord into the canvas, marking it used, EOS -> done);
* error(canvas) is the stage-2 objective of the one-shot model: squared
  error of blurred images at several sigmas, masked to the circle,
  averaged over sigmas (oneshot.common.blurred_sse, with cached target blurs);
* chunk reward = error(before) - error(after) - string_cost * new chords.

The canvas is environment state, never differentiated.
"""
from __future__ import annotations

import torch

from oneshot.common import blur
from oneshot.data import disc_mask
from strip.state import PinChords, StripState


class StripEnv:
    def __init__(self, chords: PinChords, image_size: int, blur_sigmas, string_cost: float,
                 max_chords: int, min_chords: int = 0):
        self.ch = chords
        self.H = self.W = image_size
        self.sigmas = list(blur_sigmas)
        self.string_cost = string_cost
        self.max_chords, self.min_chords = max_chords, min_chords
        self.device = chords.A.device
        self.mask = disc_mask(image_size, self.device)[None, None]
        self.targets = None        # [B, 1, H, W]
        self.target_blurs = None   # list of [B, 1, H, W] per sigma

    # ---- targets ----
    def set_targets(self, targets: torch.Tensor, rows=None) -> None:
        """targets [B, 1, H, W] darkness (masked to the disc). rows: replace only these slots."""
        targets = targets * self.mask
        blurs = [blur(targets, s) * self.mask for s in self.sigmas]
        if rows is None or self.targets is None:
            self.targets, self.target_blurs = targets.contiguous(), blurs
        else:
            self.targets[rows] = targets
            for tb, b in zip(self.target_blurs, blurs):
                tb[rows] = b

    def new_state(self) -> StripState:
        return StripState.empty(self.targets.shape[0], self.ch.num_pixels, self.ch.num_chords, self.device)

    def residual(self, state: StripState) -> torch.Tensor:
        return self.targets.flatten(1) - state.canvas

    # ---- objective ----
    @torch.no_grad()
    def error(self, canvas: torch.Tensor, rows=None) -> torch.Tensor:
        """Blurred squared error [B] of canvases [B, P] against the (selected) targets."""
        img = canvas.view(-1, 1, self.H, self.W)
        total = 0.0
        for s, tb in zip(self.sigmas, self.target_blurs):
            t = tb if rows is None else tb[rows]
            total = total + ((blur(img, s) * self.mask - t) ** 2).flatten(1).sum(1)
        return total / len(self.sigmas)

    @torch.no_grad()
    def objective(self, state: StripState) -> torch.Tensor:
        return self.error(state.canvas) + self.string_cost * state.n_chords.float()

    @torch.no_grad()
    def ratio(self, canvas: torch.Tensor) -> torch.Tensor:
        """Blurred (sigma 4) error over the same for a blank canvas, as in the one-shot evaluation."""
        x = self.targets
        bx = blur(x, 4.0)
        blank = bx.pow(2).mul(self.mask).flatten(1).sum(1)
        err = (blur(canvas.view_as(x), 4.0) - bx).pow(2).mul(self.mask).flatten(1).sum(1)
        return err / blank.clamp_min(1e-6)

    # ---- transitions ----
    @torch.no_grad()
    def apply_pins(self, state: StripState, pins: torch.Tensor, check: bool = True) -> torch.Tensor:
        """
        Append tokens pins [B, T] (pin / EOS / PAD) to the threads in place.
        Returns the number of chords added per thread [B]. Invalid moves
        (repeat pin, reused chord, chord past max_chords) raise if check.
        """
        ch = self.ch
        B, T = pins.shape
        owners, rows = [], []
        added = torch.zeros(B, dtype=torch.long, device=pins.device)
        for t in range(T):
            y = pins[:, t]
            is_pin = (y >= 0) & (y < ch.num_pins) & ~state.done
            draw = is_pin & (state.cur >= 0)
            if draw.any():
                b = draw.nonzero(as_tuple=True)[0]
                r = ch.table[state.cur[b], y[b]]
                if check:
                    assert (r >= 0).all(), "repeated pin"
                    assert not state.used[b, r].any(), "reused chord"
                    assert (state.n_chords[b] < self.max_chords).all(), "too many chords"
                state.used[b, r] = True
                state.n_chords[b] += 1
                added[b] += 1
                owners.append(b); rows.append(r)
            state.cur = torch.where(is_pin, y, state.cur)
            state.done |= (y == ch.EOS) | (y < 0)
        if rows:
            ch.add_rows(state.canvas, torch.cat(owners), torch.cat(rows))
        return added
