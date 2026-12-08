"""Chunked rollouts of the strip model: render canvas -> encode -> decode chunk -> apply.

A rollout only records the emitted tokens per chunk and the per-chunk
rewards; any intermediate state can be recreated exactly by replaying the
tokens from an empty state (StripEnv.apply_pins), which is how the RL
stage re-scores chunks with gradients without storing canvases.
"""
from __future__ import annotations

import torch

from strip.env import StripEnv
from strip.state import StripState


@torch.no_grad()
def rollout(model, env: StripEnv, state: StripState | None = None, sample: bool = False,
            temperature: float = 1.0, amp: bool = True, max_chunks: int | None = None):
    """
    Run the model until every thread is done (or max_chunks).

    Returns dict with
        state     final StripState
        chunks    list of token tensors [B, M] (pins / EOS / PAD)
        rewards   [B, K] per chunk: error reduction - string_cost * chords added
        active    [B, K] bool, thread still running at the start of the chunk
    """
    cfg = model.cfg
    state = env.new_state() if state is None else state
    M = cfg.chunk_size
    max_chunks = max_chunks or (env.max_chords + 1) // M + 2
    err = env.error(state.canvas)
    chunks, rewards, active = [], [], []
    for _ in range(max_chunks):
        if state.done.all():
            break
        act = ~state.done
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            mem = model.encode(env.targets, state.canvas)
            tok = model.decode_chunk(mem, state, env.ch, M, env.max_chords, env.min_chords,
                                     sample=sample, temperature=temperature)
        added = env.apply_pins(state, tok)
        new_err = env.error(state.canvas)
        rewards.append((err - new_err - env.string_cost * added.float()) * act)
        active.append(act)
        chunks.append(tok)
        err = new_err
    B = state.cur.shape[0]
    stack = lambda xs, dt: torch.stack(xs, 1) if xs else torch.zeros(B, 0, dtype=dt, device=state.cur.device)
    return {"state": state, "chunks": chunks, "rewards": stack(rewards, torch.float32),
            "active": stack(active, torch.bool)}


def sequences(chunks, num_pins: int):
    """Chunk token list -> list of pin sequences (p0..pN) per thread."""
    if not chunks:
        return []
    tok = torch.cat(chunks, 1)
    return [row[(row >= 0) & (row < num_pins)] for row in tok]


def returns_to_go(rewards: torch.Tensor, gamma: float) -> torch.Tensor:
    """rewards [B, K] -> discounted returns-to-go [B, K]."""
    out = torch.zeros_like(rewards)
    acc = torch.zeros_like(rewards[:, 0]) if rewards.shape[1] else None
    for k in range(rewards.shape[1] - 1, -1, -1):
        acc = rewards[:, k] + gamma * acc
        out[:, k] = acc
    return out
