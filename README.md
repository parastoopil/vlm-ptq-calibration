# VLM PTQ Calibration

The project uses CLIP zero-shot classification on CIFAR-10 as a compact testbed and compares how different calibration sets affect quantized model performance.


## What this project shows

PTQ is often presented as a simple conversion step, but calibration data matters. This repo runs a controlled experiment:

1. Load a pretrained CLIP model.
2. Evaluate the FP32 model on CIFAR-10 zero-shot classification.
3. Collect activation statistics from a calibration set.
4. Replace `Linear` layers with fake-quantized PTQ layers.
5. Evaluate the quantized model.
6. Compare calibration modes such as normal images, dark images, grayscale images, and random noise.

The implementation is intentionally simple. It uses fake quantization, so it measures the numerical effect of quantization rather than optimized inference latency from vendor kernels.

## Repository structure

```text
vlm-ptq-calibration-lab/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── src/vlm_ptq_calibration_lab/
│   ├── __init__.py
│   ├── calibration.py
│   ├── data.py
│   ├── evaluation.py
│   ├── quantization.py
│   └── utils.py
├── scripts/
│   ├── run_clip_ptq.py
│   └── sweep_calibration_modes.py
├── tests/
│   └── test_quantization.py
└── results/
    └── .gitkeep
```

## Installation on a GPU server

```bash
# Clone your repo after you upload it to GitHub
# git clone https://github.com/<your-user>/vlm-ptq-calibration.git
# cd vlm-ptq-calibration

conda create -n vlm-ptq python=3.10 -y
conda activate vlm-ptq
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Check GPU visibility:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Run one PTQ experiment

```bash
python scripts/run_clip_ptq.py \
  --model-name openai/clip-vit-base-patch32 \
  --data-root ./data \
  --eval-samples 512 \
  --calib-samples 128 \
  --batch-size 32 \
  --weight-bits 8 \
  --activation-bits 8 \
  --quantize-activations \
  --calibration-mode balanced \
  --output results/balanced_w8a8.json
```

By default, the script now runs weight-only PTQ. Add `--quantize-activations` if you want the more aggressive activation-fake-quantized variant.

Try a shifted calibration set:

```bash
python scripts/run_clip_ptq.py \
  --model-name openai/clip-vit-base-patch32 \
  --data-root ./data \
  --eval-samples 512 \
  --calib-samples 128 \
  --batch-size 32 \
  --weight-bits 8 \
  --activation-bits 8 \
  --quantize-activations \
  --calibration-mode dark \
  --output results/dark_w8a8.json
```

Run a small sweep:

```bash
python scripts/sweep_calibration_modes.py \
  --model-name openai/clip-vit-base-patch32 \
  --data-root ./data \
  --eval-samples 512 \
  --calib-samples 128 \
  --batch-size 32 \
  --weight-bits 8 \
  --activation-bits 8 \
  --output-dir results/sweep_w8a8
```

## Example output

Each run writes a JSON file like this:

```json
{
  "model_name": "openai/clip-vit-base-patch32",
  "calibration_mode": "balanced",
  "weight_bits": 8,
  "activation_bits": 8,
  "quantize_activations": false,
  "fp32_accuracy": 0.8613,
  "ptq_accuracy": 0.8438,
  "accuracy_drop": 0.0175,
  "num_quantized_linear_layers": 148,
  "estimated_model_size_mb_fp32": 605.1,
  "estimated_model_size_mb_ptq": 164.2
}
```

The exact numbers depend on sample count, GPU/CPU determinism, library versions, and calibration mode.



