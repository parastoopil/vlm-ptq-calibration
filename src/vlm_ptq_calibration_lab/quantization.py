from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class QuantConfig:
    """Configuration for simple symmetric fake quantization."""

    weight_bits: int = 8
    activation_bits: int = 8
    quantize_activations: bool = False
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.weight_bits < 2 or self.weight_bits > 16:
            raise ValueError("weight_bits must be between 2 and 16")
        if self.activation_bits < 2 or self.activation_bits > 16:
            raise ValueError("activation_bits must be between 2 and 16")


def qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def qmin(bits: int) -> int:
    return -(2 ** (bits - 1))


def symmetric_scale_from_absmax(absmax: Tensor, bits: int, eps: float = 1e-8) -> Tensor:
    return torch.clamp(absmax / qmax(bits), min=eps)


def fake_quantize_symmetric(x: Tensor, scale: Tensor, bits: int) -> Tensor:
    """Quantize and dequantize with a symmetric integer grid."""
    x_int = torch.round(x / scale).clamp(qmin(bits), qmax(bits))
    return x_int * scale


class PTQLinear(nn.Module):
    """Fake-quantized replacement for nn.Linear.

    Weights are quantized per output channel. Activations are quantized using a
    fixed scale estimated from calibration data.
    """

    def __init__(
        self,
        linear: nn.Linear,
        activation_scale: Optional[Tensor],
        config: QuantConfig,
    ) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.config = config

        weight = linear.weight.detach().float()
        weight_absmax = weight.abs().amax(dim=1, keepdim=True)
        weight_scale = symmetric_scale_from_absmax(
            weight_absmax, config.weight_bits, config.eps
        )
        weight_int = torch.round(weight / weight_scale).clamp(
            qmin(config.weight_bits), qmax(config.weight_bits)
        )

        self.register_buffer("weight_int", weight_int.to(torch.int16))
        self.register_buffer("weight_scale", weight_scale)

        if linear.bias is None:
            self.bias = None
        else:
            self.bias = nn.Parameter(linear.bias.detach().clone().float())

        if activation_scale is None:
            activation_scale = torch.tensor(1.0, dtype=torch.float32)
            self.has_activation_scale = False
        else:
            activation_scale = activation_scale.detach().float().reshape(1)
            self.has_activation_scale = True
        self.register_buffer("activation_scale", activation_scale)

    @classmethod
    def from_float(
        cls,
        linear: nn.Linear,
        activation_scale: Optional[Tensor],
        config: QuantConfig,
    ) -> "PTQLinear":
        return cls(linear, activation_scale, config)

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight_int.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype)

        if self.config.quantize_activations and self.has_activation_scale:
            scale = self.activation_scale.to(device=x.device, dtype=x.dtype)
            x = fake_quantize_symmetric(x, scale, self.config.activation_bits)

        return F.linear(x, weight, self.bias)


def replace_linear_layers(
    module: nn.Module,
    activation_scales: dict[str, Tensor],
    config: QuantConfig,
    prefix: str = "",
) -> int:
    """Recursively replace nn.Linear layers with PTQLinear.

    Returns the number of replaced layers.
    """
    count = 0
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.Linear):
            scale = activation_scales.get(full_name)
            setattr(module, child_name, PTQLinear.from_float(child, scale, config))
            count += 1
        else:
            count += replace_linear_layers(child, activation_scales, config, full_name)
    return count


def estimate_fp32_model_size_mb(model: nn.Module) -> float:
    total_bytes = 0
    for param in model.parameters():
        total_bytes += param.numel() * 4
    for buffer in model.buffers():
        if buffer.dtype.is_floating_point:
            total_bytes += buffer.numel() * 4
        else:
            total_bytes += buffer.numel() * buffer.element_size()
    return total_bytes / (1024**2)


def estimate_ptq_model_size_mb(model: nn.Module, config: QuantConfig) -> float:
    """Approximate model size assuming quantized Linear weights are packed."""
    total_bytes = 0.0
    for module in model.modules():
        if isinstance(module, PTQLinear):
            total_bytes += module.weight_int.numel() * config.weight_bits / 8.0
            total_bytes += module.weight_scale.numel() * 4
            if module.bias is not None:
                total_bytes += module.bias.numel() * 4
        elif len(list(module.children())) == 0:
            for param in module.parameters(recurse=False):
                total_bytes += param.numel() * 4
            for buffer in module.buffers(recurse=False):
                if buffer.dtype.is_floating_point:
                    total_bytes += buffer.numel() * 4
                else:
                    total_bytes += buffer.numel() * buffer.element_size()
    return total_bytes / (1024**2)
