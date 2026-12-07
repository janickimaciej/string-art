from __future__ import annotations

import torch

from oneshot.common import blur, blurred_sse, hard_select


@torch.no_grad()
def evaluate_images(model, renderer, images, cfg, mask, batch_size=16, oracle_k=None, amp=True, logit_shift=0.0):
    """
    logit_shift is subtracted from the logits first (stage 1 trains with a
    positive weight, which inflates logits by about log(pos_weight)).
    images [N,1,H,W]. Hard selection (threshold 0.5) is rendered with the
    chord matrix. Returns mean metrics:
      objective   blurred SSE + string_cost * strings (the stage-2 loss, hard)
      ratio       blurred MSE (sigma 4) over the same for a blank image
      strings     mean selected strings
      oracle_ratio  same ratio when exactly oracle_k[i] top-scored chords are used
    """
    model.eval()
    N = images.shape[0]
    sums = {"objective": 0.0, "ratio": 0.0, "strings": 0.0, "oracle_ratio": 0.0}
    npix = mask.sum()
    for i in range(0, N, batch_size):
        x = images[i : i + batch_size]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        logits = logits.float() - logit_shift
        for tag, w in (
            ("main", hard_select(logits)),
            ("oracle", hard_select(logits, top_k=oracle_k[i : i + batch_size]) if oracle_k is not None else None),
        ):
            if w is None:
                continue
            render = renderer.render(w).view_as(x)
            blank = blur(x, 4.0).pow(2).mul(mask).flatten(1).sum(1)
            err4 = (blur(render, 4.0) - blur(x, 4.0)).pow(2).mul(mask).flatten(1).sum(1)
            ratio = (err4 / blank.clamp_min(1e-6)).sum().item()
            if tag == "main":
                sse = blurred_sse(render, x, mask, cfg.blur_sigmas)
                sums["objective"] += (sse + cfg.string_cost * w.sum(1)).sum().item()
                sums["ratio"] += ratio
                sums["strings"] += w.sum().item()
            else:
                sums["oracle_ratio"] += ratio
    out = {k: v / N for k, v in sums.items()}
    if oracle_k is None:
        del out["oracle_ratio"]
    return out
