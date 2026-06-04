from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor, nn
from tqdm import tqdm

from .quantization import QuantConfig, qmax


@dataclass
class AbsPercentileObserver:
    """Stores one activation percentile value per batch."""

    percentile: float = 99.9

    def __post_init__(self) -> None:
        if not (0.0 < self.percentile <= 100.0):
            raise ValueError("percentile must be in (0, 100]")
        self.values: list[Tensor] = []

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        x_abs = x.detach().float().abs().flatten()
        if x_abs.numel() == 0:
            return
        if self.percentile >= 100.0:
            value = x_abs.max()
        else:
            value = torch.quantile(x_abs, self.percentile / 100.0)
        self.values.append(value.cpu())

    def scale(self, bits: int, eps: float = 1e-8) -> Tensor:
        if len(self.values) == 0:
            return torch.tensor(1.0, dtype=torch.float32)
        absmax = torch.stack(self.values).max()
        return torch.clamp(absmax / qmax(bits), min=eps)


def collect_linear_activation_scales(
    model: nn.Module,
    batches: Iterable[dict[str, Tensor]],
    config: QuantConfig,
    device: torch.device,
    percentile: float = 99.9,
) -> dict[str, Tensor]:
    """Run calibration batches and estimate one input-activation scale per Linear layer."""
    model.eval()
    observers: dict[str, AbsPercentileObserver] = {}
    handles = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            observer = AbsPercentileObserver(percentile=percentile)
            observers[name] = observer

            def hook(_module, inputs, _output, obs=observer):
                if len(inputs) > 0 and torch.is_tensor(inputs[0]):
                    obs.update(inputs[0])

            handles.append(module.register_forward_hook(hook))

    try:
        with torch.no_grad():
            for batch in tqdm(batches, desc="calibrating", leave=False):
                batch = {k: v.to(device) for k, v in batch.items()}
                _ = model(**batch)
    finally:
        for handle in handles:
            handle.remove()

    return {
        name: observer.scale(config.activation_bits, config.eps)
        for name, observer in observers.items()
    }
