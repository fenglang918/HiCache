# HiCache — Open Source Release

This repository contains the reference implementation of **HiCache (Hermite Polynomial-based Feature Cache)** and related acceleration baselines, with support for:

- **FLUX** sampling (text-to-image)
- **Qwen-Image** (text-to-image)
- **Qwen-Image-Edit** (image editing)
- **Chipmunk-Flux** backend experiments

Model weights / checkpoints are **not** included.

## Quick Start

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[all]"
```

## Running

### FLUX (single GPU)

```bash
bash scripts/sample.sh --mode HiCache --interval 7 --max_order 2 --hicache_scale 0.6
```

### Multi-GPU launcher (FLUX / Qwen-Image / Chipmunk)

```bash
# FLUX
bash RUN/multi_gpu_launcher.sh --backend flux --mode HiCache --gpus 0,1 \
  --prompt_file resources/prompts/prompt.txt --output_dir outputs/hicache

# Qwen-Image (recommended: pass a python interpreter from your Qwen env)
bash RUN/multi_gpu_launcher.sh --backend qwen-image --python /path/to/python -- \
  --model_path /path/to/Qwen-Image --output_dir outputs/qwen_image
```

## Weights & Paths

- Place FLUX weights under `resources/weights/` (not tracked by git).
  - Example: `huggingface-cli download black-forest-labs/FLUX.1-dev --local-dir resources/weights/FLUX.1-dev --local-dir-use-symlinks False`
- Qwen-Image / Qwen-Image-Edit weights should be provided via `--model_path` (or env vars like `QWEN_IMAGE_MODEL_PATH`).

## License

- Code in this repository is released under `GPL-3.0` (see `LICENSE`).
- Third-party model terms (e.g., FLUX weights) are under `resources/third_party/model_licenses/`.
- Third-party code licenses (e.g., Apache-2.0 texts for vendored components) are under `resources/third_party/code_licenses/`.
