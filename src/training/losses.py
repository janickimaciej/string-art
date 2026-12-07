import torch
import torch.nn.functional as F
from torch import nn

from configs.model_config import ModelConfig

# Position of the two attachment sides of a pin, in units of pin spacing:
# side 0 sits at -SIDE_OFFSET / 2 and side 1 at +SIDE_OFFSET / 2.
SIDE_OFFSET = 0.4


def build_soft_target_matrix(
    config: ModelConfig,
    weight: float,
    sigma_pins: float,
) -> torch.Tensor:
    """
    Build the [vocab, vocab] matrix whose row t is the target
    distribution used when the true next token is t.

    Endpoint tokens: (1 - weight) * one-hot(t) + weight * Gaussian over
    endpoint tokens, centred on t, where the distance is the circular
    distance between attachment points measured in pin spacings.
    Special tokens (BOS, EOS) always stay one-hot, so the stopping
    decision is never blurred.
    """
    num_endpoints = 2 * config.num_pins
    vocab = config.vocab_size

    tokens = torch.arange(num_endpoints)
    position = (tokens // 2).float() + (
        (tokens % 2).float() - 0.5
    ) * SIDE_OFFSET

    distance = (position[:, None] - position[None, :]).abs()
    distance = torch.minimum(distance, config.num_pins - distance)

    gaussian = torch.exp(-distance**2 / (2.0 * sigma_pins**2))
    gaussian = gaussian / gaussian.sum(dim=1, keepdim=True)

    matrix = torch.eye(vocab)
    matrix[:num_endpoints, :num_endpoints] = (
        (1.0 - weight) * torch.eye(num_endpoints) + weight * gaussian
    )
    return matrix


class SoftTargetCrossEntropy(nn.Module):
    """
    Token-level cross-entropy with pin-aware soft targets.

    forward() returns (training_loss, hard_loss):
        training_loss  cross-entropy against the soft targets (this is
                       what is optimised); equals hard_loss when the
                       soft-target weight is 0.
        hard_loss      ordinary cross-entropy against the true token,
                       used for validation and model selection.

    Positions whose label equals ignore_index (padding) are excluded.
    """

    def __init__(
        self,
        config: ModelConfig,
        weight: float = 0.0,
        sigma_pins: float = 1.0,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.ignore_index = ignore_index
        self.use_soft_targets = weight > 0.0

        if self.use_soft_targets:
            self.register_buffer(
                "soft_targets",
                build_soft_target_matrix(config, weight, sigma_pins),
                persistent=False,
            )

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat_logits = logits.reshape(-1, self.vocab_size)
        flat_labels = labels.reshape(-1)

        hard_loss = F.cross_entropy(
            flat_logits,
            flat_labels,
            ignore_index=self.ignore_index,
        )
        if not self.use_soft_targets:
            return hard_loss, hard_loss

        valid = flat_labels != self.ignore_index
        log_probs = F.log_softmax(flat_logits[valid].float(), dim=-1)
        targets = self.soft_targets[flat_labels[valid]]
        soft_loss = -(targets * log_probs).sum(dim=-1).mean()

        return soft_loss, hard_loss
