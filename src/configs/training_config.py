from dataclasses import asdict, dataclass
import json


@dataclass
class TrainingConfig:
    # Dataset
    dataset_dir: str = "artifacts/generated_data/dataset"

    # Training
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 0.0003
    weight_decay: float = 0.01

    # Soft endpoint targets. Each endpoint label is spread over nearby
    # pins with a Gaussian of width soft_target_sigma (in pins); the
    # target is soft_target_weight * Gaussian + (1 - weight) * one-hot.
    # A weight of 0 gives plain cross-entropy.
    soft_target_weight: float = 0.0
    soft_target_sigma: float = 1.0

    # Data loading
    num_workers: int = 4
    # Dataset shards kept in memory per loader. With shuffling, a value
    # below the number of shards re-reads shards constantly.
    shard_cache_size: int = 2

    # Checkpoints and logging
    model_dir: str = "artifacts/models/model"
    log_interval: int = 100
    seed: int = 42

    def __post_init__(self):
        assert self.batch_size > 0
        assert self.epochs > 0
        assert self.learning_rate > 0
        assert self.weight_decay >= 0
        assert self.num_workers >= 0
        assert 0.0 <= self.soft_target_weight <= 1.0
        assert self.soft_target_sigma > 0
        assert self.shard_cache_size >= 1

    def to_json(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
            f.write("\n")

    @classmethod
    def from_json(cls, path: str):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))
