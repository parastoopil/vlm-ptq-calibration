from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep calibration modes for CLIP PTQ.")
    parser.add_argument("--model-name", default="openai/clip-vit-base-patch32")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--calib-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--activation-bits", type=int, default=8)
    parser.add_argument("--percentile", type=float, default=99.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="results/sweep")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for mode in ["balanced", "dark", "gray", "noise"]:
        output = output_dir / f"{mode}_w{args.weight_bits}a{args.activation_bits}.json"
        cmd = [
            "python",
            "scripts/run_clip_ptq.py",
            "--model-name",
            args.model_name,
            "--data-root",
            args.data_root,
            "--eval-samples",
            str(args.eval_samples),
            "--calib-samples",
            str(args.calib_samples),
            "--batch-size",
            str(args.batch_size),
            "--weight-bits",
            str(args.weight_bits),
            "--activation-bits",
            str(args.activation_bits),
            "--percentile",
            str(args.percentile),
            "--seed",
            str(args.seed),
            "--calibration-mode",
            mode,
            "--output",
            str(output),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
