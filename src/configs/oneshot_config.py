from dataclasses import asdict, dataclass, field
import json


@dataclass
class OneShotConfig:
    # Model family: "bilinear" (pin-pair attention) or "matched" (pixel maps scored through the chord matrix)
    model_type: str = "bilinear"

    # Matched-filter model
    mf_channels: int = 4          # per-pixel maps; chord score = sum of each map over the chord
    mf_hidden: int = 16           # width of the per-chord MLP that combines the scores
    mf_attn_layers: int = 2       # transformer layers at the 16x16 bottleneck

    # Bilinear head
    head_layers: int = 2          # cross-attention layers for endpoint queries
    score_dim: int = 128          # dimension of the bilinear pair score
    initial_logit: float = -4.0   # starting bias: most chords are off

    # Optimisation
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    epochs: int = 40
    steps_per_epoch: int = 200    # stage 2 / augmented sources: steps per epoch
    amp: bool = True
    seed: int = 0

    # Stage 1 (imitation of greedy labels)
    pos_weight: float = 10.0      # BCE weight of the rare "chord is used" class

    # Stage 2 (image-space loss)
    string_cost: float = 1.0      # lambda: cost of one string, in squared-error units
    blur_sigmas: list = field(default_factory=lambda: [2.0, 4.0, 8.0])
    temperature: float = 1.0      # sigmoid temperature of the straight-through gradient
    label_loss_weight: float = 0.0  # optional BCE kept next to the image loss
    label_loss_decay_epochs: int = 0  # linearly fade label loss to 0 over these epochs
    loss_scale: float = 1.0e4     # divides the loss so lr/clip behave

    # Targets
    target_scale: float = 1.0     # compress tone range (Birsak's c)

    def to_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
            f.write("\n")

    @classmethod
    def from_json(cls, path: str):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))
