<p align="center">
  <h1 align="center">HiCache</h1>
  <p align="center">
    <em>Hermite Polynomial-based Feature Cache for Accelerated Diffusion Sampling</em>
  </p>
  <p align="center">
    <a href="#quick-start">Quick Start</a> •
    <a href="#supported-backends">Backends</a> •
    <a href="#usage">Usage</a> •
    <a href="#results">Results</a> •
    <a href="#license">License</a>
  </p>
</p>

---

## ✨ Features

- **HiCache Acceleration** — Hermite polynomial-based feature caching for efficient diffusion sampling
- **Multi-Backend Support** — FLUX, Qwen-Image, Qwen-Image-Edit, Chipmunk-Flux
- **Flexible Deployment** — Single GPU & Multi-GPU launcher included
- **Easy Integration** — Simple `pip install -e ".[all]"` setup

> [!NOTE]
> Model weights / checkpoints are **not** included in this repository.

---

## 🚀 Quick Start

```bash
# Create and activate virtual environment
python3.10 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -e ".[all]"
```

---

## 🎯 Supported Backends

| Backend           | Description                     | Status |
| ----------------- | ------------------------------- | ------ |
| **FLUX**          | Text-to-image generation        | ✅      |
| **Qwen-Image**    | Text-to-image generation        | ✅      |
| **Qwen-Image-Edit** | Image editing                 | ✅      |
| **Chipmunk-Flux** | Backend experiments             | ✅      |

---

## 📖 Usage

### FLUX (Single GPU)

```bash
# Recommended: use the unified launcher even for single GPU
bash RUN/multi_gpu_launcher.sh --backend flux --mode HiCache --gpus 0 \
  --prompt_file resources/prompts/prompt.txt --output_dir outputs/hicache
```

### Unified Launcher (Single / Multi-GPU)

#### FLUX

```bash
bash RUN/multi_gpu_launcher.sh --backend flux --mode HiCache --gpus 0,1 \
  --prompt_file resources/prompts/prompt.txt --output_dir outputs/hicache
```

#### Qwen-Image

```bash
# Recommended: pass a python interpreter from your Qwen env
bash RUN/multi_gpu_launcher.sh --backend qwen-image --python /path/to/python -- \
  --model_path /path/to/Qwen-Image --output_dir outputs/qwen_image
```

---

## 📊 Results

### Text-to-Image Generation (FLUX.1-dev)

HiCache achieves **5.55× speedup** with superior image quality compared to baseline methods.

<p align="center">
  <img src="docs/figures/compare.png" alt="Text-to-Image Comparison" width="100%">
</p>

<p align="center"><em>Qualitative comparison across diverse prompts. HiCache produces results with higher fidelity compared to TaylorSeer and other baselines.</em></p>

### Detail Preservation & Style Consistency

<p align="center">
  <img src="docs/figures/detail_comparison.png" alt="Detail Comparison" width="100%">
</p>

<p align="center"><em>High-frequency detail preservation: HiCache retains fine details better than competing methods.</em></p>

<p align="center">
  <img src="docs/figures/time_shift_contra.png" alt="Style Consistency" width="100%">
</p>

<p align="center"><em>Consistent style and clean backgrounds under varying acceleration ratios.</em></p>

### Text-to-Video Generation (HunyuanVideo)

<p align="center">
  <img src="docs/figures/video.png" alt="Video Generation Comparison" width="80%">
</p>

<p align="center"><em>Superior temporal consistency and frame quality compared to other acceleration methods.</em></p>

### Image Super-Resolution (Inf-DiT)

<p align="center">
  <img src="docs/figures/ntire_results_comparison.png" alt="Super-Resolution Comparison" width="60%">
</p>

<p align="center"><em>HiCache achieves ~5.93× theoretical speedup while maintaining comparable PSNR and SSIM.</em></p>

---

## 📦 Weights & Paths

### FLUX Weights

Place FLUX weights under `resources/weights/` (not tracked by git):

```bash
huggingface-cli download black-forest-labs/FLUX.1-dev \
  --local-dir resources/weights/FLUX.1-dev \
  --local-dir-use-symlinks False
```

### Qwen Weights

Qwen-Image / Qwen-Image-Edit weights should be provided via:
- `--model_path` argument, or
- Environment variable: `QWEN_IMAGE_MODEL_PATH`

---

## 📁 Project Structure

```
HiCache/
├── models/                 # Model implementations
│   ├── flux/              # FLUX backend
│   ├── qwen_image/        # Qwen-Image backend
│   ├── qwen_image_edit/   # Qwen-Image-Edit backend
│   ├── chipmunk/          # Chipmunk-Flux experiments
│   └── hicache_fast_impl.py  # Core HiCache implementation
├── scripts/               # Utility scripts
├── RUN/                   # Launch scripts
└── resources/             # Prompts, weights, licenses
```

---

## 📄 License

| Component          | License                                                        |
| ------------------ | -------------------------------------------------------------- |
| **This Repository** | [GPL-3.0](./LICENSE)                                          |
| **Model Weights**  | See `resources/third_party/model_licenses/`                    |
| **Vendored Code**  | See `resources/third_party/code_licenses/` (e.g., Apache-2.0)  |

---

## 📚 Citation

If you find HiCache useful, please cite our paper:

```bibtex
@inproceedings{feng2026hicache,
  title={HiCache: A Plug-in Scaled-Hermite Upgrade for Taylor-Style Cache-then-Forecast Diffusion Acceleration},
  author={Feng, Liang and Zheng, Shikang and Liu, Jiacheng and Lin, Yuqi and Zhou, Qinming and Cai, Peiliang and Wang, Xinyu and Chen, Junjie and Zou, Chang and Ma, Yue and Zhang, Linfeng},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```
