"""Pure functions for comparing string configurations and images."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def _circular_distance(x: int, y: int, num_pins: int) -> int:
    difference = abs(x - y)
    return min(difference, num_pins - difference)


def string_distance(
    predicted: tuple[int, int],
    target: tuple[int, int],
    num_pins: int,
) -> int:
    """
    Distance between two strings in pins.

    Attachment sides are ignored (a token's pin is token // 2). The
    distance is the larger of the two endpoint offsets, minimised over
    the two ways of pairing the endpoints.
    """
    p0, p1 = predicted[0] // 2, predicted[1] // 2
    t0, t1 = target[0] // 2, target[1] // 2

    straight = max(
        _circular_distance(p0, t0, num_pins),
        _circular_distance(p1, t1, num_pins),
    )
    crossed = max(
        _circular_distance(p0, t1, num_pins),
        _circular_distance(p1, t0, num_pins),
    )
    return min(straight, crossed)


def count_matched_strings(
    predicted: Sequence[tuple[int, int]],
    target: Sequence[tuple[int, int]],
    num_pins: int,
    tolerance: int,
) -> int:
    """
    Number of predicted strings that can be paired one-to-one with a
    target string at most `tolerance` pins away.

    Pairs are assigned greedily, closest first.
    """
    candidates = sorted(
        (string_distance(p, t, num_pins), i, j)
        for i, p in enumerate(predicted)
        for j, t in enumerate(target)
    )

    used_predicted: set[int] = set()
    used_target: set[int] = set()
    matched = 0

    for distance, i, j in candidates:
        if distance > tolerance:
            break
        if i in used_predicted or j in used_target:
            continue
        used_predicted.add(i)
        used_target.add(j)
        matched += 1

    return matched


def count_exact_strings(
    predicted: Sequence[tuple[int, int]],
    target: Sequence[tuple[int, int]],
) -> int:
    """Number of predicted strings identical to a target string,
    including attachment sides."""
    return len(
        {tuple(p) for p in predicted} & {tuple(t) for t in target}
    )


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of an [H, W] image."""
    radius = max(1, int(3 * sigma))
    axis = torch.arange(
        -radius, radius + 1, dtype=image.dtype, device=image.device
    )
    kernel = torch.exp(-(axis**2) / (2.0 * sigma**2))
    kernel = kernel / kernel.sum()

    x = image[None, None]
    x = F.conv2d(x, kernel.view(1, 1, 1, -1), padding=(0, radius))
    x = F.conv2d(x, kernel.view(1, 1, -1, 1), padding=(radius, 0))
    return x[0, 0]


def blurred_mse(
    image_a: torch.Tensor,
    image_b: torch.Tensor,
    sigma: float,
) -> float:
    """Mean squared error between two blurred [H, W] images.

    Blurring makes near-miss strings cost less than missing ones, which
    plain pixel MSE does not (it penalises a one-pixel offset twice).
    """
    difference = gaussian_blur(image_a, sigma) - gaussian_blur(
        image_b, sigma
    )
    return difference.pow(2).mean().item()
