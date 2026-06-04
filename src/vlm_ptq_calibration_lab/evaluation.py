from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def _clip_text_features(model, text_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    output = model.get_text_features(**text_inputs)

    if torch.is_tensor(output):
        return output

    text_outputs = model.text_model(
        input_ids=text_inputs["input_ids"],
        attention_mask=text_inputs.get("attention_mask"),
        return_dict=True,
    )
    pooled = text_outputs.pooler_output
    return model.text_projection(pooled)


def _clip_image_features(model, image_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    output = model.get_image_features(**image_inputs)

    if torch.is_tensor(output):
        return output

    vision_outputs = model.vision_model(
        pixel_values=image_inputs["pixel_values"],
        return_dict=True,
    )
    pooled = vision_outputs.pooler_output
    return model.visual_projection(pooled)


@torch.no_grad()
def evaluate_clip_zero_shot(
    model,
    processor,
    images: Sequence[Image.Image],
    labels: Sequence[int],
    prompts: Sequence[str],
    device: torch.device,
    batch_size: int = 32,
) -> float:
    model.eval()

    text_inputs = processor(text=list(prompts), return_tensors="pt", padding=True)
    text_inputs = _to_device(text_inputs, device)

    text_features = _clip_text_features(model, text_inputs)
    text_features = F.normalize(text_features, dim=-1)

    correct = 0
    total = 0

    for start in tqdm(range(0, len(images), batch_size), desc="evaluating", leave=False):
        batch_images = list(images[start : start + batch_size])
        batch_labels = torch.tensor(labels[start : start + batch_size], device=device)

        image_inputs = processor(images=batch_images, return_tensors="pt")
        image_inputs = _to_device(image_inputs, device)

        image_features = _clip_image_features(model, image_inputs)
        image_features = F.normalize(image_features, dim=-1)

        logits = image_features @ text_features.T
        pred = logits.argmax(dim=-1)

        correct += (pred == batch_labels).sum().item()
        total += len(batch_labels)

    return correct / max(total, 1)
