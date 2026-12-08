"""Thread state and pin-level chord primitives for the line-strip setting.

Token conventions (shared by the model, the greedy teacher and the env):
    0 .. n-1   pins (n = num_pins, a pin is a point; sides are ignored)
    EOS = n    end of thread (output token)
    START = n+1  decoder input meaning "thread not started yet" (input only)
    PAD = -1   no token (after EOS, or for a thread that was already done)

A thread p0, p1, ..., pN draws chord t between p_{t-1} and p_t. The first
emitted pin p0 only positions the thread and draws nothing. Rules enforced
everywhere: p_t != p_{t-1}, no chord (unordered pin pair) twice, at most
max_chords chords, EOS not before min_chords chords.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch


@dataclass
class StripState:
    """Batched environment state; every field has the batch on dim 0."""

    canvas: torch.Tensor    # [B, P] float darkness of all chords so far (clamped at 1)
    cur: torch.Tensor       # [B] long, current pin, -1 before p0
    used: torch.Tensor      # [B, C] bool, chords already drawn
    done: torch.Tensor      # [B] bool, thread finished (EOS emitted)
    n_chords: torch.Tensor  # [B] long

    @classmethod
    def empty(cls, batch: int, num_pixels: int, num_chords: int, device) -> "StripState":
        return cls(
            canvas=torch.zeros(batch, num_pixels, device=device),
            cur=torch.full((batch,), -1, dtype=torch.long, device=device),
            used=torch.zeros(batch, num_chords, dtype=torch.bool, device=device),
            done=torch.zeros(batch, dtype=torch.bool, device=device),
            n_chords=torch.zeros(batch, dtype=torch.long, device=device),
        )

    def clone(self) -> "StripState":
        return StripState(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def reset_rows(self, rows: torch.Tensor) -> None:
        """Start new, empty threads in the given slots (bool mask or indices)."""
        self.canvas[rows] = 0.0
        self.cur[rows] = -1
        self.used[rows] = False
        self.done[rows] = False
        self.n_chords[rows] = 0


class PinChords:
    """
    Pin-level chord matrix A [C, P] (CSR) with the (a, b) -> row table.

    Provides the two sparse operations everything else needs:
    candidate dot products for the chords leaving the current pin, and
    additive rendering of chosen chord rows into canvases.
    """

    def __init__(self, A: torch.Tensor, table: torch.Tensor):
        self.A = A
        self.crow = A.crow_indices()
        self.col = A.col_indices()
        self.val = A.values()
        self.num_chords, self.num_pixels = A.shape
        self.num_pins = table.shape[0]
        self.table = table                       # [n, n], -1 on the diagonal
        self.table_safe = table.clamp_min(0)     # diagonal -> row 0 (always masked by the caller)
        lens = self.crow[1:] - self.crow[:-1]
        self.sqnorm = torch.zeros(self.num_chords, device=A.device)
        self.sqnorm.index_add_(
            0, torch.repeat_interleave(torch.arange(self.num_chords, device=A.device), lens), self.val * self.val
        )
        self.EOS = self.num_pins
        self.START = self.num_pins + 1

    def _gather(self, rows: torch.Tensor):
        """rows [N] -> (segment id [nnz], value index [nnz]) over the concatenated rows."""
        starts, ends = self.crow[rows], self.crow[rows + 1]
        lens = ends - starts
        seg = torch.repeat_interleave(torch.arange(len(rows), device=rows.device), lens)
        offs = torch.arange(seg.numel(), device=rows.device) - (torch.cumsum(lens, 0) - lens)[seg]
        return seg, starts[seg] + offs

    def row_dots(self, rows: torch.Tensor, owner: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """dots[i] = A[rows[i]] . images[owner[i]];  rows, owner [N], images [B, P] -> [N]."""
        seg, idx = self._gather(rows)
        prod = self.val[idx] * images.view(-1)[owner[seg] * self.num_pixels + self.col[idx]]
        out = torch.zeros(len(rows), device=images.device, dtype=prod.dtype)
        return out.index_add_(0, seg, prod)

    def candidate_dots(self, cur: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """A[(cur_b, q)] . images[b] for every pin q: cur [B] (valid pins), images [B, P] -> [B, n]."""
        B, n = cur.shape[0], self.num_pins
        rows = self.table_safe[cur].reshape(-1)
        owner = torch.arange(B, device=cur.device).repeat_interleave(n)
        return self.row_dots(rows, owner, images).view(B, n)

    def add_rows(self, canvas: torch.Tensor, owner: torch.Tensor, rows: torch.Tensor) -> None:
        """canvas[owner[i]] += A[rows[i]] for all i, then clamp at 1 (in place)."""
        if rows.numel() == 0:
            return
        seg, idx = self._gather(rows)
        canvas.view(-1).index_add_(0, owner[seg] * self.num_pixels + self.col[idx], self.val[idx])
        canvas.clamp_(max=1.0)


class MaskTracker:
    """
    Validity masks over the output vocabulary (n pins + EOS) while a chunk
    is decoded or scored. Works on a private copy of the used-chord mask so
    the env state is not touched.

        tracker = MaskTracker(chords, state, max_chords, min_chords)
        for t in range(M):
            allowed = tracker.mask()          # [B, n+1] bool
            y = ... choose / read token ...
            tracker.advance(y)
    """

    def __init__(self, chords: PinChords, state: StripState, max_chords: int, min_chords: int = 0):
        self.ch = chords
        self.cur = state.cur.clone()
        self.used = state.used.clone()
        self.done = state.done.clone()
        self.n = state.n_chords.clone()
        self.max_chords, self.min_chords = max_chords, min_chords
        self.ar = torch.arange(chords.num_pins, device=self.cur.device)

    def mask(self) -> torch.Tensor:
        ch, B, n = self.ch, self.cur.shape[0], self.ch.num_pins
        started = self.cur >= 0
        cur = self.cur.clamp_min(0)
        pins_ok = ~self.used.gather(1, ch.table_safe[cur]) & (self.ar[None] != cur[:, None])
        pins_ok = torch.where(started[:, None], pins_ok, torch.ones_like(pins_ok))
        pins_ok &= (self.n < self.max_chords)[:, None]
        pins_ok &= ~self.done[:, None]
        eos_ok = (self.n >= self.min_chords) | self.done | ~pins_ok.any(1)
        return torch.cat([pins_ok, eos_ok[:, None]], 1)

    def advance(self, y: torch.Tensor) -> None:
        """y [B]: emitted token (pin, EOS or PAD)."""
        is_pin = (y >= 0) & (y < self.ch.num_pins) & ~self.done
        draw = is_pin & (self.cur >= 0)
        if draw.any():
            b = draw.nonzero(as_tuple=True)[0]
            self.used[b, self.ch.table[self.cur[b], y[b]]] = True
            self.n += draw.long()
        self.cur = torch.where(is_pin, y, self.cur)
        self.done |= ~is_pin

    def input_tokens(self) -> torch.Tensor:
        """Decoder input token for the next step: current pin, START before p0, EOS once done."""
        tok = torch.where(self.cur >= 0, self.cur, torch.full_like(self.cur, self.ch.START))
        return torch.where(self.done, torch.full_like(tok, self.ch.EOS), tok)
