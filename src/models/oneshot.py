"""One-shot string selection model: image -> score for every pin pair."""
from __future__ import annotations

import math

import torch
from torch import nn

from configs.model_config import ModelConfig
from configs.oneshot_config import OneShotConfig
from custom_tokenizers.image_tokenizer import ImageTokenizer
from models.image_encoder import ImageEncoder
from solver.chord_matrix import valid_pairs


class OneShotModel(nn.Module):
    """
    Pipeline:
        image -> ImageTokenizer -> ImageEncoder  (same as the autoregressive model)
              -> one learned query per endpoint (2*pins), cross-attending to the image
              -> bilinear score  s(a, b) = q_a . k_b  (symmetrised, + endpoint biases)
              -> logits for all valid chords [B, C]

    Chord order matches solver.chord_matrix.valid_pairs, so logits index
    rows of the chord matrix directly.
    """

    def __init__(self, config: ModelConfig, head: OneShotConfig) -> None:
        super().__init__()
        self.config = config
        self.head_config = head
        d = config.hidden_dim
        g = config.token_grid_size

        self.image_tokenizer = ImageTokenizer(
            config, feature_channels=(32, 64, 128, 256), token_grid_size=(g, g)
        )
        self.image_encoder = ImageEncoder(config)

        num_endpoints = 2 * config.num_pins
        self.endpoint_embedding = nn.Embedding(num_endpoints, d)
        self.register_buffer("angle_features", self._angle_features(config), persistent=False)
        self.angle_proj = nn.Linear(self.angle_features.shape[1], d)

        layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.num_heads,
            dim_feedforward=4 * d,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head_decoder = nn.TransformerDecoder(layer, num_layers=head.head_layers)
        self.norm = nn.LayerNorm(d)

        self.to_q = nn.Linear(d, head.score_dim)
        self.to_k = nn.Linear(d, head.score_dim)
        self.endpoint_bias = nn.Linear(d, 1)
        self.global_bias = nn.Parameter(torch.tensor(float(head.initial_logit)))

        pairs = valid_pairs(config)
        self.register_buffer("pair_a", pairs[:, 0].contiguous(), persistent=False)
        self.register_buffer("pair_b", pairs[:, 1].contiguous(), persistent=False)

    @staticmethod
    def _angle_features(config: ModelConfig, harmonics: int = 8) -> torch.Tensor:
        n = 2 * config.num_pins
        pin = torch.arange(n) // 2
        side = (torch.arange(n) % 2).float()
        theta = 2 * math.pi * pin.float() / config.num_pins
        feats = []
        for h in range(1, harmonics + 1):
            feats += [torch.cos(h * theta), torch.sin(h * theta)]
        feats.append(side * 2 - 1)
        return torch.stack(feats, dim=1)

    @property
    def num_chords(self) -> int:
        return self.pair_a.numel()

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.image_encoder(self.image_tokenizer.encode(images))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images [B, 1, H, W] -> logits [B, C] (float32)."""
        memory = self.encode_image(images)
        B = memory.shape[0]
        ids = torch.arange(2 * self.config.num_pins, device=images.device)
        queries = self.endpoint_embedding(ids) + self.angle_proj(self.angle_features)
        queries = queries[None].expand(B, -1, -1)
        e = self.norm(self.head_decoder(queries, memory))

        q, k = self.to_q(e).float(), self.to_k(e).float()
        score = torch.einsum("bad,bcd->bac", q, k) / math.sqrt(q.shape[-1])
        score = 0.5 * (score + score.transpose(1, 2))
        bias = self.endpoint_bias(e).float().squeeze(-1)  # [B, E]

        logits = (
            score[:, self.pair_a, self.pair_b]
            + bias[:, self.pair_a]
            + bias[:, self.pair_b]
            + self.global_bias
        )
        return logits


def build_oneshot_model(config: ModelConfig, head: OneShotConfig, renderer=None) -> nn.Module:
    """Create the model selected by head.model_type (matched needs the chord renderer)."""
    if head.model_type == "bilinear":
        return OneShotModel(config, head)
    if head.model_type == "matched":
        from models.matched_filter import MatchedFilterModel

        model = MatchedFilterModel(config, head)
        model.bind(renderer)
        return model
    raise ValueError(f"unknown model_type {head.model_type!r}")
