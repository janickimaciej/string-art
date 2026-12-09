"""Batched LINE-STRIP greedy: one continuous thread, chosen chord by chord on the GPU.

From the current pin, the next pin is the one whose (unused) chord most
reduces the squared error, i.e. maximises the matching-pursuit gain
    gain(c) = 2 a_c . R - a_c . a_c,     R = target - canvas
(same criterion as solver.greedy, restricted to the ~255 chords leaving the
current pin). The thread starts on the globally best chord. It stops (EOS)
when the best gain is <= min_gain for more than `patience` consecutive
steps, when no unused chord leaves the current pin, or at max_chords.

It can continue from any StripState (canvas + current pin + used chords),
which is what DAgger needs: the teacher is asked what it would do next
from states the model visited.
"""
from __future__ import annotations

import torch

from strip.state import PinChords, StripState


@torch.no_grad()
def strip_greedy_steps(
    chords: PinChords,
    targets: torch.Tensor,
    state: StripState,
    steps: int,
    min_gain: float = 0.0,
    patience: int = 0,
    max_chords: int = 4000,
    below: torch.Tensor | None = None,
    gains_out: torch.Tensor | None = None,
):
    """
    Advance `state` IN PLACE by up to `steps` emitted tokens.

    targets [B, P] darkness. Returns (tokens [B, steps] with pins, EOS
    where the thread stopped and PAD (-1) afterwards / for done threads,
    below [B] the current count of consecutive below-threshold chords,
    to be passed back in when continuing).

    gains_out, if given ([B, steps, num_pins] float, pre-filled with -inf),
    receives the gain of every candidate next pin at every step taken from
    an already-started thread (invalid moves stay -inf). Used to build
    soft imitation targets.
    """
    ch = chords
    B = targets.shape[0]
    dev = targets.device
    n = ch.num_pins
    tokens = torch.full((B, steps), -1, dtype=torch.long, device=dev)
    below = torch.zeros(B, dtype=torch.long, device=dev) if below is None else below.clone()
    ar = torch.arange(n, device=dev)

    for t in range(steps):
        active = ~state.done
        if not active.any():
            break
        # threads that have not started: p0 = first pin of the best chord overall
        fresh = active & (state.cur < 0)
        if fresh.any():
            b = fresh.nonzero(as_tuple=True)[0]
            R = targets[b] - state.canvas[b]
            gain = 2.0 * torch.sparse.mm(ch.A, R.T).T - ch.sqnorm[None]
            gain.masked_fill_(state.used[b], float("-inf"))
            best_gain, best = gain.max(1)
            ok = (best_gain > min_gain) & (state.n_chords[b] < max_chords)
            p0 = torch.where(best_gain[:, None] > -float("inf"), _pairs(ch)[best], 0)[:, 0]
            tok = torch.where(ok, p0, ch.EOS)
            tokens[b, t] = tok
            state.cur[b] = torch.where(ok, p0, state.cur[b])
            state.done[b] |= ~ok
        going = active & (state.cur >= 0) & ~fresh
        if going.any():
            b = going.nonzero(as_tuple=True)[0]
            cur = state.cur[b]
            R = targets[b] - state.canvas[b]
            rows = ch.table_safe[cur]                                   # [b, n]
            gain = 2.0 * ch.candidate_dots(cur, R) - ch.sqnorm[rows]
            invalid = state.used[b[:, None], rows] | (ar[None] == cur[:, None])
            gain.masked_fill_(invalid, float("-inf"))
            if gains_out is not None:
                gains_out[b, t] = gain
            best_gain, q = gain.max(1)
            low = best_gain <= min_gain
            below[b] = torch.where(low, below[b] + 1, torch.zeros_like(below[b]))
            ok = (best_gain > -float("inf")) & (below[b] <= patience) & (state.n_chords[b] < max_chords)
            tokens[b, t] = torch.where(ok, q, ch.EOS)
            go = b[ok]
            if go.numel():
                r = ch.table[state.cur[go], q[ok]]
                state.used[go, r] = True
                state.n_chords[go] += 1
                ch.add_rows(state.canvas, go, r)
                state.cur[go] = q[ok]
            state.done[b[~ok]] = True
    return tokens, below


def _pairs(ch: PinChords) -> torch.Tensor:
    if not hasattr(ch, "_pairs"):
        t = ch.table
        a, b = torch.triu_indices(t.shape[0], t.shape[0], offset=1, device=t.device)
        pairs = torch.empty(ch.num_chords, 2, dtype=torch.long, device=t.device)
        pairs[t[a, b]] = torch.stack((a, b), 1)
        ch._pairs = pairs
    return ch._pairs


@torch.no_grad()
def strip_greedy(
    chords: PinChords,
    targets: torch.Tensor,
    max_chords: int = 4000,
    min_gain: float = 0.0,
    patience: int = 0,
    block: int = 256,
):
    """
    Full threads from scratch. targets [B, P].
    Returns (list of B pin sequences (long tensors p0..pN), canvas [B, P], n_chords [B]).
    """
    B = targets.shape[0]
    state = StripState.empty(B, chords.num_pixels, chords.num_chords, targets.device)
    out, below = [], None
    while not state.done.all():
        tok, below = strip_greedy_steps(chords, targets, state, block, min_gain, patience, max_chords, below)
        out.append(tok)
    tok = torch.cat(out, 1) if out else torch.empty(B, 0, dtype=torch.long, device=targets.device)
    seqs = [row[(row >= 0) & (row < chords.num_pins)] for row in tok]
    return seqs, state.canvas, state.n_chords
