from __future__ import annotations

import torch
from torch import nn

from vlm_ptq_calibration_lab.quantization import (
    PTQLinear,
    QuantConfig,
    fake_quantize_symmetric,
    symmetric_scale_from_absmax,
)


def test_fake_quantize_symmetric_keeps_shape() -> None:
    x = torch.randn(4, 8)
    scale = symmetric_scale_from_absmax(x.abs().max(), bits=8)
    y = fake_quantize_symmetric(x, scale, bits=8)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_ptq_linear_forward_shape() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(8, 3)
    qlinear = PTQLinear.from_float(
        linear,
        activation_scale=torch.tensor(0.05),
        config=QuantConfig(weight_bits=8, activation_bits=8),
    )
    x = torch.randn(2, 8)
    y = qlinear(x)
    assert y.shape == (2, 3)
    assert torch.isfinite(y).all()


def test_ptq_linear_can_skip_activation_quantization() -> None:
    torch.manual_seed(0)
    linear = nn.Linear(8, 3)
    x = torch.randn(2, 8)

    qlinear = PTQLinear.from_float(
        linear,
        activation_scale=torch.tensor(0.05),
        config=QuantConfig(weight_bits=8, activation_bits=8, quantize_activations=False),
    )

    y = qlinear(x)
    expected_weight = qlinear.weight_int.to(dtype=x.dtype) * qlinear.weight_scale.to(dtype=x.dtype)
    expected = nn.functional.linear(x, expected_weight, qlinear.bias)

    assert torch.allclose(y, expected)
