from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToPILImage


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def zero_shot_prompts(class_names: Sequence[str]) -> list[str]:
    return [f"a photo of a {name}" for name in class_names]


def load_cifar10_subset(
    root: str,
    train: bool,
    num_samples: int,
    seed: int = 0,
) -> Subset:
    dataset = CIFAR10(root=root, train=train, download=True)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))[:num_samples].tolist()
    return Subset(dataset, indices)


def apply_calibration_mode(image: Image.Image, mode: str, rng: np.random.Generator) -> Image.Image:
    image = image.convert("RGB")
    if mode == "balanced":
        return image
    if mode == "dark":
        return ImageEnhance.Brightness(image).enhance(0.25)
    if mode == "gray":
        return ImageOps.grayscale(image).convert("RGB")
    if mode == "noise":
        arr = rng.integers(0, 256, size=(image.height, image.width, 3), dtype=np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise ValueError(f"Unknown calibration mode: {mode}")


@dataclass
class CLIPBatchBuilder:
    processor: object
    prompts: list[str]
    batch_size: int
    device: torch.device | None = None

    def build_batches(
        self,
        dataset: Subset,
        calibration_mode: str = "balanced",
        seed: int = 0,
    ) -> Iterator[dict[str, torch.Tensor]]:
        rng = np.random.default_rng(seed)
        images: list[Image.Image] = []
        for image, _label in dataset:
            images.append(apply_calibration_mode(image, calibration_mode, rng))
            if len(images) == self.batch_size:
                yield self.processor(
                    text=self.prompts,
                    images=images,
                    return_tensors="pt",
                    padding=True,
                )
                images = []
        if images:
            yield self.processor(
                text=self.prompts,
                images=images,
                return_tensors="pt",
                padding=True,
            )


def unpack_images_and_labels(dataset: Subset) -> tuple[list[Image.Image], list[int]]:
    images: list[Image.Image] = []
    labels: list[int] = []
    to_pil = ToPILImage()
    for image, label in dataset:
        if isinstance(image, Image.Image):
            images.append(image.convert("RGB"))
        else:
            images.append(to_pil(image).convert("RGB"))
        labels.append(int(label))
    return images, labels
