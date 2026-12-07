from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from configs.model_config import ModelConfig
from custom_tokenizers.string_tokenizer import StringTokenizer
from data.collator import Collator
from data.dataset_loader import DatasetLoader
from evaluation.evaluator import Evaluator
from models.encoder_decoder import EncoderDecoder
from rendering.geometry import Geometry
from rendering.rasterizer import WuRasterizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained checkpoint on a saved dataset split: "
            "token statistics, tolerance-based string matching and "
            "blurred image error."
        )
    )
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=200,
        help="Evaluate only the first N examples (generation is slow).",
    )
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument(
        "--tolerances",
        type=int,
        nargs="+",
        default=[0, 1, 2, 4],
        help="Pin tolerances for string matching.",
    )
    parser.add_argument("--blur-sigma", type=float, default=4.0)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optionally write the metrics to this JSON file.",
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_model(
    model_config: ModelConfig,
    checkpoint_path: Path,
    device: torch.device,
) -> EncoderDecoder:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )

    saved = checkpoint.get("model_config")
    if saved is not None:
        for key, value in model_config.__dict__.items():
            # Older checkpoints predate the token_grid_size option (16).
            saved_value = saved.get(
                key, 16 if key == "token_grid_size" else None
            )
            if saved_value != value:
                raise ValueError(
                    f"Checkpoint configuration mismatch for {key}: "
                    f"saved={saved_value!r}, current={value!r}."
                )

    model = EncoderDecoder(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    args = parse_args()

    model_config = ModelConfig.from_json(str(args.model_config))
    device = select_device(args.device)
    if device.type != "cuda":
        raise RuntimeError("The Wu rasterizer requires a CUDA GPU.")

    model = load_model(model_config, args.checkpoint, device)

    dataset = DatasetLoader(
        dataset_dir=args.dataset_dir,
        split=args.split,
        model_config=model_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=Collator(model_config),
    )

    evaluator = Evaluator(
        model=model,
        tokenizer=StringTokenizer(model_config),
        rasterizer=WuRasterizer(model_config, Geometry(model_config)),
        device=device,
        tolerances=args.tolerances,
        blur_sigma=args.blur_sigma,
        max_examples=args.num_examples,
    )

    metrics = evaluator.evaluate(loader)

    print(f"Split: {args.split}  Examples: {int(metrics['num_examples'])}")
    for name, value in metrics.items():
        print(f"  {name:32s} {value:.5g}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
