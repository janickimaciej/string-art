"""Configuration of the line-strip (single continuous thread) model and its training.

See models/strip_model.py and strip/env.py for the design. One JSON file
holds the model size, the environment (chunk size, limits, objective) and
both training stages (imitation with DAgger, then REINFORCE).
"""
from dataclasses import asdict, dataclass, field
import json


@dataclass
class StripConfig:
    # ---- ViT encoder (reads target + canvas [+ residual]) ----
    patch_size: int = 16
    enc_dim: int = 256
    enc_depth: int = 6
    enc_heads: int = 8
    in_channels: int = 3            # 2 = (target, canvas); 3 = + residual (target - canvas)
    # ---- chunk decoder ----
    dec_dim: int = 256
    dec_depth: int = 4
    dec_heads: int = 8
    mlp_ratio: float = 4.0
    pin_fourier: int = 16           # harmonics k=1..K of the pin angle (sin/cos k*theta)
    dropout: float = 0.0            # keep 0: RL re-scores stored samples and needs a deterministic policy

    # ---- environment / thread ----
    chunk_size: int = 64            # M: pins decoded per chunk between canvas refreshes
    # line pooling: a small CNN maps (target, canvas, residual) to feature maps at 512/line_pool_factor px;
    # every chord's features are summed along its footprint (pin chord matrix block-summed to that
    # resolution) and added to the candidate pin logits through a per-candidate MLP (zero-initialised).
    line_pool: bool = False
    line_pool_factor: int = 4       # 512 / 4 = 128 px
    line_pool_channels: int = 16
    line_pool_hidden: int = 64
    line_pool_dim: int = 32
    max_chords: int = 4000
    min_chords: int = 0             # EOS is masked before this many chords
    string_cost: float = 1.0        # lambda: cost of one chord in blurred-SSE units
    blur_sigmas: list = field(default_factory=lambda: [2.0, 4.0, 8.0])
    target_scale: float = 1.0       # multiply targets (tone compression)

    # ---- optimisation (both stages) ----
    batch_size: int = 16            # parallel threads (environment slots)
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_steps: int = 500
    epochs: int = 40
    steps_per_epoch: int = 200      # optimiser updates per epoch
    amp: bool = True
    seed: int = 0
    val_images: int = 32            # validation threads per epoch (greedy decoding)

    # ---- stage 1: imitation of the strip greedy, DAgger on the fly ----
    teacher_min_gain: float = 1.0   # greedy stops (teacher EOS) when the best gain is below this
    teacher_patience: int = 0       # allow this many consecutive below-threshold chords before EOS
    beta_start: float = 1.0         # P(execute the teacher's chunk) at epoch 0 ...
    beta_end: float = 0.0           # ... linearly decayed to this ...
    beta_decay_epochs: int = 20     # ... over these epochs, constant after
    beta_per: str = "slot"          # mix per "slot" (each thread, each chunk) or per "batch"
    sample_model: bool = True       # model chunks executed during DAgger are sampled (else argmax)
    chunks_per_update: int = 1      # accumulate this many chunks per optimiser step
    label_smoothing: float = 0.0
    # soft imitation targets: softmax(teacher gain / T) over the candidate pins,
    # mixed with the teacher's one-hot choice: weight 1.0 = fully soft
    soft_target_weight: float = 0.0
    soft_target_temperature: float = 2.0
    # if true, the temperature is soft_target_temperature * (best gain - 10th best gain) per step,
    # so the target's sharpness does not drift as gains shrink along the thread
    soft_target_relative: bool = True

    # ---- stage 2: REINFORCE on the image objective ----
    rl_images: int = 4              # distinct images per update
    rl_rollouts: int = 4            # sampled threads per image (batch = rl_images * rl_rollouts)
    baseline: str = "rloo"          # "rloo" (leave-one-out over rollouts), "greedy" (self-critical), "ema"
    ema_decay: float = 0.95
    discount: float = 0.95          # per-chunk discount of the returns-to-go
    entropy_coef: float = 1e-3
    reward_scale: float = 1e-3      # rewards (SSE units) are multiplied by this
    normalize_advantages: bool = True
    temperature: float = 1.0        # sampling temperature during RL rollouts

    def to_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
            f.write("\n")

    @classmethod
    def from_json(cls, path: str):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))
