# PixelRestore AI

**Intelligent Image Reconstruction Studio**

PixelRestore AI is an interactive Streamlit application for restoring MNIST digit images corrupted by additive Gaussian noise. It uses a convolutional denoising autoencoder (CDAE) built with TensorFlow/Keras. This repository contains the application, source code, trained checkpoints, MNIST data cache, recorded training histories, evaluation/experiment data, and generated visualizations.

## Features

- **Studio:** overview and benchmark summary.
- **Reconstruction:** select a global MNIST test-set index (`0`–`9999`), optionally filter by digit class, and compare the corresponding clean, noisy, and reconstructed images. A filtered-out index is moved to the nearest sample in that class, and Random Sample respects the active filter. Adjust noise, inspect the absolute residual map, and review MSE, PSNR, and SSIM.
- **Model Lab:** inspect the architecture and training history, or train a custom checkpoint.
- **Performance:** review the held-out test-set benchmark, per-digit metrics, metric distributions, and reconstruction examples.
- **Experiments:** examine noise-level sweeps and cross-noise training/evaluation comparisons.
- **About:** pipeline information, system checks, and command-line references.

The existing application layout and behavior are documented here; this preparation does not change them.

## B1 project objective

The project objective is to demonstrate an end-to-end image-restoration workflow: prepare noisy/clean MNIST pairs, train a convolutional denoising autoencoder, run genuine inference in an interactive app, and evaluate restoration quality on a held-out test set using MSE, PSNR, and SSIM. The README reports the saved, measured project results rather than assumed targets.

## Technology

- Python
- Streamlit
- TensorFlow / Keras
- NumPy, pandas, Matplotlib, scikit-image, Altair, and Pillow
- pytest for automated tests

Dependency minimums are listed in [requirements.txt](requirements.txt).

## Model architecture

The model accepts a `28 × 28 × 1` image, encodes it to a `7 × 7 × 64` latent representation, then upsamples and refines it back to `28 × 28 × 1`. Convolutional blocks use batch normalization and LeakyReLU; the output convolution uses sigmoid activation. It has **121,537 parameters**, is optimized with Adam, and is trained with MSE loss and MAE as a metric.

| Stage | Layers | Output shape | Parameters |
| --- | --- | --- | ---: |
| Input | Input | `(None, 28, 28, 1)` | 0 |
| Encoder 1 | Conv2D(32), batch normalization, LeakyReLU, max pool | `(None, 14, 14, 32)` | 416 |
| Encoder 2 | Conv2D(64), batch normalization, LeakyReLU, max pool | `(None, 7, 7, 64)` | 18,688 |
| Latent bottleneck | Conv2D(64), batch normalization, LeakyReLU | `(None, 7, 7, 64)` | 37,120 |
| Decoder 1 | Conv2DTranspose(64), batch normalization, LeakyReLU | `(None, 14, 14, 64)` | 37,120 |
| Decoder 2 | Conv2DTranspose(32), batch normalization, LeakyReLU | `(None, 28, 28, 32)` | 18,560 |
| Refinement | Conv2D(32), batch normalization, LeakyReLU | `(None, 28, 28, 32)` | 9,344 |
| Output | Conv2D(1), sigmoid | `(None, 28, 28, 1)` | 289 |
| **Total** | | | **121,537** |

## Dataset and training

The included `data/mnist.npz` caches the official MNIST dataset: 60,000 training images and 10,000 test images, each a grayscale `28 × 28` digit. If this local cache is absent, `src/dataset.py` asks `tf.keras.datasets.mnist` to download MNIST, then writes a local cache for subsequent runs. Images are normalized to `float32` in `[0, 1]`. The 60,000-image training portion is split reproducibly into 54,000 training and 6,000 validation examples (seed `42`); the 10,000 test images remain held out.

Training pairs are formed by adding zero-mean Gaussian noise to each input and retaining the clean image as its target:

`noisy = clip(clean + sigma * N(0, 1), 0, 1)`

The primary checkpoint was trained at `sigma = 0.4` for 12 epochs, with batch size 128, initial learning rate `0.001`, Adam, MSE loss, and MAE tracking. Training uses early stopping and reduces the learning rate when validation loss plateaus. The recorded training history reports a best validation MSE of `0.0068330`. The `sigma = 0.2` and `sigma = 0.6` comparison checkpoints were each trained for 6 epochs on 16,384 training examples.

## Evaluation results

The values below are from `results/test_evaluation_metrics.json`: the primary checkpoint evaluated on all 10,000 held-out images at `sigma = 0.4`. Values are mean ± standard deviation across images.

| Metric | Noisy input | Reconstructed | Change |
| --- | ---: | ---: | ---: |
| MSE (lower is better) | 0.079522 ± 0.005849 | 0.006698 ± 0.002505 | 91.58% reduction |
| PSNR (dB; higher is better) | 11.01 ± 0.32 | 22.08 ± 1.80 | +11.07 dB |
| SSIM (higher is better) | 0.4465 ± 0.0964 | 0.9111 ± 0.0331 | +0.4646 |

The evaluation script also saves per-digit metrics, metric distributions, and sample reconstructions under `results/`.

## Noise experiments

`experiments/run_experiments.py` evaluates the primary model across eight noise levels on all 10,000 held-out test images. The table is transcribed from the saved `results/experiments_summary.json`; rounded figures are shown.

| Noise σ | Noisy MSE → reconstructed MSE | MSE reduction | Noisy PSNR → reconstructed PSNR (dB) | Noisy SSIM → reconstructed SSIM |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.00543 → 0.00301 | 44.58% | 22.66 → 25.62 | 0.6967 → 0.9584 |
| 0.20 | 0.02121 → 0.00362 | 82.91% | 16.75 → 24.78 | 0.6126 → 0.9504 |
| 0.30 | 0.04662 → 0.00476 | 89.80% | 13.33 → 23.57 | 0.5281 → 0.9366 |
| 0.40 | 0.07973 → 0.00673 | 91.57% | 11.00 → 22.05 | 0.4457 → 0.9106 |
| 0.50 | 0.11558 → 0.01029 | 91.09% | 9.38 → 20.19 | 0.3750 → 0.8483 |
| 0.60 | 0.15027 → 0.01676 | 88.85% | 8.24 → 18.02 | 0.3176 → 0.7417 |
| 0.70 | 0.18144 → 0.02642 | 85.44% | 7.42 → 15.99 | 0.2725 → 0.6299 |
| 0.80 | 0.20863 → 0.03797 | 81.80% | 6.81 → 14.36 | 0.2373 → 0.5391 |

A second experiment compares models trained at `sigma = 0.2`, `0.4`, and `0.6` on four test noise levels (`0.2`, `0.4`, `0.6`, `0.8`), using 2,500 held-out images per combination. The tables show recorded reconstructed PSNR (dB) and SSIM, respectively.

**Reconstructed PSNR (dB)**

| Training σ \ Test σ | 0.2 | 0.4 | 0.6 | 0.8 |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 24.88 | 19.25 | 14.34 | 11.93 |
| 0.4 | 24.72 | 22.05 | 18.09 | 14.30 |
| 0.6 | 22.09 | 20.58 | 18.53 | 16.45 |

**Reconstructed SSIM**

| Training σ \ Test σ | 0.2 | 0.4 | 0.6 | 0.8 |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.9199 | 0.6558 | 0.4909 | 0.3785 |
| 0.4 | 0.9478 | 0.9052 | 0.7296 | 0.5160 |
| 0.6 | 0.8907 | 0.8529 | 0.7699 | 0.6367 |

The underlying evaluation and experiment values are retained in JSON/CSV files in `results/`; the figures in that directory are the corresponding generated visualizations.

## Installation and execution

Run these commands from the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The checked-in MNIST cache and trained checkpoints are used by the app. To run evaluation, regenerate the noise experiments, or run the tests:

```powershell
python -m src.evaluate
python -m experiments.run_experiments
python -m pytest -v
```

Evaluation and experiment commands regenerate files in `results/`; the experiment command may also train comparison checkpoints if they are missing.

## Render deployment

The root `render.yaml` configures a Python web service that installs `requirements.txt`, forces TensorFlow CPU execution before the app imports TensorFlow, starts Streamlit on `0.0.0.0` using Render's injected `$PORT`, and checks Streamlit's `/_stcore/health` endpoint. Create or update the Render service from this Blueprint, then deploy the repository. If configuring the existing service in the Render dashboard instead, use this start command and set `CUDA_VISIBLE_DEVICES=-1` in its environment:

```text
python -m streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
```

Keep the trained checkpoints and MNIST cache in the repository (or otherwise available at their expected project paths); the deployed application expects the artifacts under `models/` and `data/`.

## Project structure

```text
.
├── .gitignore
├── .streamlit/
│   └── config.toml
├── app.py
├── data/
│   └── mnist.npz
├── experiments/
│   ├── __init__.py
│   └── run_experiments.py
├── models/
│   ├── dae_sigma_02.keras
│   ├── dae_sigma_06.keras
│   ├── denoising_autoencoder.keras
│   ├── history_sigma_02.json
│   ├── history_sigma_06.json
│   └── training_history.json
├── results/
│   ├── experiments_summary.json
│   ├── loss_curve_sigma_02.png
│   ├── loss_curve_sigma_06.png
│   ├── metric_distributions.png
│   ├── noise_level_curves.png
│   ├── noise_level_metrics.csv
│   ├── noise_level_progression_grid.png
│   ├── per_digit_metrics.csv
│   ├── per_digit_metrics.png
│   ├── sample_reconstructions.png
│   ├── test_evaluation_metrics.json
│   ├── training_intensity_comparison.csv
│   ├── training_intensity_comparison.png
│   └── training_loss_curve.png
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
├── tests/
│   └── test_project.py
├── pyproject.toml
├── README.md
└── requirements.txt
```
