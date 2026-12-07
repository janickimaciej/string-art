from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluation.metrics import (
    blurred_mse,
    count_exact_strings,
    count_matched_strings,
)

from custom_tokenizers.string_tokenizer import IStringTokenizer
from models.encoder_decoder import IEncoderDecoder
from rendering.rasterizer import IRasterizer


class IEvaluator(ABC):
    """Evaluates generated strings and rendered images."""

    def __init__(
        self,
        model: IEncoderDecoder,
        tokenizer: IStringTokenizer,
        rasterizer: IRasterizer,
        device: torch.device,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.rasterizer = rasterizer
        self.device = device

    @abstractmethod
    def evaluate(
        self,
        data_loader: DataLoader,
    ) -> dict[str, float]:
        """
        Evaluate a saved validation or test dataset.

        Return metrics such as:
            - token_loss
            - token_accuracy
            - exact_string_pair_accuracy
            - mean_image_mse

        Image metrics must be calculated by generating sequences,
        rendering the predicted strings, and comparing the rendered
        images with the corresponding target images.
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate_example(
        self,
        image: torch.Tensor,
        target_tokens: torch.Tensor,
    ) -> dict[str, Any]:
        """
        Evaluate one example.

        Return metrics and optionally the generated tokens,
        decoded strings, and rendered reconstruction.
        """
        raise NotImplementedError


class Evaluator(IEvaluator):
    """
    Evaluates a trained model on a saved split.

    For every example the model generates a token sequence from the
    image alone (greedy decoding); the sequence is decoded into strings
    and rendered with the same rasterizer used to create the dataset.

    Reported metrics (means over examples):
        token_loss, token_accuracy
            Teacher-forced next-token loss and accuracy.
        exact_string_pair_accuracy
            Fraction of target strings reproduced exactly (pins and sides).
        matched_within_{k}_pins
            Recall: fraction of target strings with a one-to-one match at
            most k pins away (sides ignored), for each tolerance k.
        precision_within_{k}_pins
            The same matches divided by the number of predicted strings.
        blurred_mse, blurred_mse_blank, blurred_mse_ratio
            MSE between Gaussian-blurred rendered and target images, the
            same error for an all-white prediction, and their ratio
            (below 1 means better than predicting nothing).
        mean_generated_strings, mean_target_strings
        eos_termination_rate
            Fraction of generations that ended with EOS.
        invalid_sequence_rate
            Fraction of generations that could not be decoded.
    """

    def __init__(
        self,
        model: IEncoderDecoder,
        tokenizer: IStringTokenizer,
        rasterizer: IRasterizer,
        device: torch.device,
        tolerances: Sequence[int] = (0, 1, 2, 4),
        blur_sigma: float = 4.0,
        max_examples: int | None = None,
    ) -> None:
        super().__init__(model, tokenizer, rasterizer, device)
        self.config = model.config
        self.tolerances = tuple(tolerances)
        self.blur_sigma = blur_sigma
        self.max_examples = max_examples

    def _decode(self, tokens: list[int]) -> list[tuple[int, int]] | None:
        try:
            return self.tokenizer.decode(tokens, skip_special_tokens=True)
        except (ValueError, TypeError):
            return None

    def _render(self, strings: list[tuple[int, int]]) -> torch.Tensor:
        if not strings:
            size = (self.config.image_height, self.config.image_width)
            return torch.zeros(size, device=self.device)
        return self.rasterizer.render(strings).to(self.device)

    def _score(
        self,
        image: torch.Tensor,
        target_strings: list[tuple[int, int]],
        generated: list[int],
    ) -> dict[str, float]:
        """Metrics for one example; `image` is [H, W] on self.device."""
        eos = self.config.eos_token_id
        predicted = self._decode(generated)
        valid = predicted is not None
        predicted = predicted if valid else []

        num_pins = self.config.num_pins
        num_target = max(len(target_strings), 1)
        scores: dict[str, float] = {
            "exact_string_pair_accuracy": count_exact_strings(
                predicted, target_strings
            )
            / num_target,
            "mean_generated_strings": float(len(predicted)),
            "mean_target_strings": float(len(target_strings)),
            "eos_termination_rate": float(eos in generated),
            "invalid_sequence_rate": float(not valid),
        }

        for k in self.tolerances:
            matched = count_matched_strings(
                predicted, target_strings, num_pins, k
            )
            scores[f"matched_within_{k}_pins"] = matched / num_target
            scores[f"precision_within_{k}_pins"] = (
                matched / len(predicted) if predicted else 0.0
            )

        rendered = self._render(predicted)
        model_error = blurred_mse(rendered, image, self.blur_sigma)
        blank_error = blurred_mse(
            torch.zeros_like(image), image, self.blur_sigma
        )
        scores["blurred_mse"] = model_error
        scores["blurred_mse_blank"] = blank_error
        scores["blurred_mse_ratio"] = model_error / max(
            blank_error, 1e-12
        )
        return scores

    @torch.no_grad()
    def evaluate_example(
        self,
        image: torch.Tensor,
        target_tokens: torch.Tensor,
    ) -> dict[str, Any]:
        self.model.eval()
        image = image.to(self.device, dtype=torch.float32)
        if image.ndim == 2:
            image = image[None]

        generated = self.model.generate(
            image[None],
            max_strings=self.config.max_strings,
        )[0].tolist()

        target_strings = self.tokenizer.decode(
            target_tokens.tolist(), skip_special_tokens=True
        )
        scores = self._score(image[0], target_strings, generated)

        predicted = self._decode(generated) or []
        return {
            "metrics": scores,
            "generated_tokens": generated,
            "strings": predicted,
            "rendered_image": self._render(predicted).cpu(),
        }

    @torch.no_grad()
    def evaluate(self, data_loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        eos = self.config.eos_token_id
        totals: dict[str, float] = {}
        examples = 0
        loss_sum = 0.0
        correct = 0
        valid_tokens = 0

        for batch in data_loader:
            images = batch["images"].to(self.device, dtype=torch.float32)
            inputs = batch["decoder_input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            mask = batch["attention_mask"].to(self.device)

            if self.max_examples is not None:
                remaining = self.max_examples - examples
                if remaining <= 0:
                    break
                images, inputs, labels, mask = (
                    t[:remaining] for t in (images, inputs, labels, mask)
                )

            # Teacher-forced token statistics.
            logits = self.model(
                images=images,
                decoder_input_ids=inputs,
                attention_mask=mask,
            )
            valid = labels != -100
            loss_sum += F.cross_entropy(
                logits[valid], labels[valid], reduction="sum"
            ).item()
            correct += (logits.argmax(-1)[valid] == labels[valid]).sum().item()
            valid_tokens += valid.sum().item()

            # Free-running generation, decoding and rendering.
            generated = self.model.generate(
                images,
                max_strings=self.config.max_strings,
            ).cpu()

            for i in range(images.shape[0]):
                target_tokens = [self.config.bos_token_id] + labels[i][
                    valid[i]
                ].tolist()
                target_strings = self.tokenizer.decode(
                    target_tokens, skip_special_tokens=True
                )
                scores = self._score(
                    images[i, 0], target_strings, generated[i].tolist()
                )
                for name, value in scores.items():
                    totals[name] = totals.get(name, 0.0) + value
                examples += 1

        if examples == 0:
            raise ValueError("The data loader produced no examples.")

        metrics = {name: value / examples for name, value in totals.items()}
        metrics["token_loss"] = loss_sum / valid_tokens
        metrics["token_accuracy"] = correct / valid_tokens
        metrics["num_examples"] = float(examples)
        return metrics
