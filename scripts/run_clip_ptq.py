from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from transformers import CLIPModel, CLIPProcessor

from vlm_ptq_calibration_lab.calibration import collect_linear_activation_scales
from vlm_ptq_calibration_lab.data import (
    CIFAR10_CLASSES,
    CLIPBatchBuilder,
    load_cifar10_subset,
    unpack_images_and_labels,
    zero_shot_prompts,
)
from vlm_ptq_calibration_lab.evaluation import evaluate_clip_zero_shot
from vlm_ptq_calibration_lab.quantization import (
    QuantConfig,
    estimate_fp32_model_size_mb,
    estimate_ptq_model_size_mb,
    replace_linear_layers,
)
from vlm_ptq_calibration_lab.utils import seed_everything, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run calibration-aware PTQ on CLIP.")
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--activation-bits", type=int, default=8)
    parser.add_argument(
        "--quantize-activations",
        action="store_true",
        help="Enable activation fake quantization in addition to weight quantization.",
    )
    parser.add_argument(
        "--calibration-mode",
        choices=["balanced", "dark", "gray", "noise"],
        default="balanced",
    )
    parser.add_argument("--percentile", type=float, default=99.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/clip_ptq_result.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = CLIPProcessor.from_pretrained(args.model_name)
    model = CLIPModel.from_pretrained(args.model_name).to(device)
    model.eval()

    prompts = zero_shot_prompts(CIFAR10_CLASSES)

    eval_dataset = load_cifar10_subset(
        root=args.data_root,
        train=False,
        num_samples=args.eval_samples,
        seed=args.seed,
    )
    calib_dataset = load_cifar10_subset(
        root=args.data_root,
        train=True,
        num_samples=args.calib_samples,
        seed=args.seed + 1,
    )
    eval_images, eval_labels = unpack_images_and_labels(eval_dataset)

    fp32_acc = evaluate_clip_zero_shot(
        model=model,
        processor=processor,
        images=eval_images,
        labels=eval_labels,
        prompts=prompts,
        device=device,
        batch_size=args.batch_size,
    )
    fp32_size = estimate_fp32_model_size_mb(model)

    qconfig = QuantConfig(
        weight_bits=args.weight_bits,
        activation_bits=args.activation_bits,
        quantize_activations=args.quantize_activations,
    )

    batch_builder = CLIPBatchBuilder(
        processor=processor,
        prompts=prompts,
        batch_size=args.batch_size,
    )
    calib_batches = batch_builder.build_batches(
        calib_dataset,
        calibration_mode=args.calibration_mode,
        seed=args.seed + 2,
    )
    activation_scales = collect_linear_activation_scales(
        model=model,
        batches=calib_batches,
        config=qconfig,
        device=device,
        percentile=args.percentile,
    )

    qmodel = copy.deepcopy(model).to(device)
    num_quantized = replace_linear_layers(qmodel, activation_scales, qconfig)
    qmodel = qmodel.to(device)
    ptq_size = estimate_ptq_model_size_mb(qmodel, qconfig)

    ptq_acc = evaluate_clip_zero_shot(
        model=qmodel,
        processor=processor,
        images=eval_images,
        labels=eval_labels,
        prompts=prompts,
        device=device,
        batch_size=args.batch_size,
    )

    result = {
        "model_name": args.model_name,
        "device": str(device),
        "calibration_mode": args.calibration_mode,
        "calib_samples": args.calib_samples,
        "eval_samples": args.eval_samples,
        "weight_bits": args.weight_bits,
        "activation_bits": args.activation_bits,
        "quantize_activations": args.quantize_activations,
        "activation_percentile": args.percentile,
        "fp32_accuracy": fp32_acc,
        "ptq_accuracy": ptq_acc,
        "accuracy_drop": fp32_acc - ptq_acc,
        "num_quantized_linear_layers": num_quantized,
        "estimated_model_size_mb_fp32": fp32_size,
        "estimated_model_size_mb_ptq": ptq_size,
    }

    write_json(args.output, result)
    print("\nResult")
    for key, value in result.items():
        print(f"{key}: {value}")
    print(f"\nSaved to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
