# PixelRestore AI

**Intelligent Image Reconstruction Studio**

PixelRestore AI restores MNIST digit images corrupted by additive Gaussian noise with the existing convolutional denoising autoencoder (CDAE). The production application uses a React/Vite frontend served by FastAPI, with TensorFlow CPU inference. The original Streamlit application remains in `app.py` for local reference and development. Both interfaces reuse the same model, preprocessing, dataset, and saved research results.

## Features

- **Studio:** overview and benchmark summary.
- **Reconstruction:** select a global MNIST test-set index (`0`–`9999`), optionally filter by digit class, and compare the corresponding clean, noisy, and reconstructed images. A filtered-out index is moved to the nearest sample in that class, and Random Sample respects the active filter. Adjust noise, inspect the absolute residual map, and review MSE, PSNR, and SSIM.
- **Model Lab:** inspect the architecture and training history, or train a custom checkpoint.
- **Performance:** review the held-out test-set benchmark, per-digit metrics, metric distributions, and reconstruction examples.
- **Experiments:** examine noise-level sweeps and cross-noise training/evaluation comparisons.
- **About:** pipeline information, system checks, and command-line references.

The React application retains the original six sections and horizontal navigation: Studio, Reconstruction, Model Lab, Performance, Experiments, and About. It keeps the original warm-white/navy/coral/sky styling and the existing interactions, comparisons, metric displays, charts, data tables, and custom training workflow. There is no upload control in the original application; restoration uses the held-out MNIST test set.

## B1 project objective

The project objective is to demonstrate an end-to-end image-restoration workflow: prepare noisy/clean MNIST pairs, train a convolutional denoising autoencoder, run genuine inference in an interactive app, and evaluate restoration quality on a held-out test set using MSE, PSNR, and SSIM. The README reports the saved, measured project results rather than assumed targets.

## Technology

- React and Vite frontend with Recharts
- FastAPI and Uvicorn backend
- TensorFlow/Keras on CPU in the production container
- Existing NumPy, pandas, Matplotlib, scikit-image, and Pillow research stack
- Streamlit retained for the original application
- pytest and Node's built-in test runner

Python dependencies are listed in [requirements.txt](requirements.txt); frontend dependencies and the reproducible lockfile are in `frontend/`.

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

## Local development

Run the API from the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:CUDA_VISIBLE_DEVICES = "-1"
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

The Vite development server proxies `/api` requests to that API. In a second terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Open the Vite URL it prints (normally `http://127.0.0.1:5173`). To run the original Streamlit interface instead, use `streamlit run app.py` from the project root.

## Production and Render

The single-service deployment uses the root [Dockerfile](Dockerfile). Its Node build stage runs `npm ci` and `npm run build`; its Python runtime installs `requirements.txt`, copies the built React assets, and starts Uvicorn. TensorFlow is CPU-only, `CUDA_VISIBLE_DEVICES=-1` is set before Python imports TensorFlow, and Uvicorn binds to `0.0.0.0` and Render's injected `PORT` (falling back to `10000` for local runs). The `/api/health` endpoint is configured as the Render health check in [render.yaml](render.yaml).

For a local production-mode check:

```powershell
docker build -t pixelrestore-ai .
docker run --rm -p 10000:10000 -e PORT=10000 -e CUDA_VISIBLE_DEVICES=-1 pixelrestore-ai
```

Open `http://localhost:10000`; check `http://localhost:10000/api/health` for service health. The same image's Dockerfile is the Render build configuration; the container start command is:

```text
sh -c "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"
```

To deploy, push the repository (including `frontend/package-lock.json`, the trained checkpoints, and `data/mnist.npz`) to the connected Git branch, create/update the Render service from the Blueprint in `render.yaml`, and trigger a deploy. Render builds the Dockerfile and supplies its public URL when the service is live. Check the build logs, `/api/health`, and the frontend/API logs after deployment. No live Render deployment is claimed by local tests.

## API endpoints

- `GET /api/health` — health and model-cache status.
- `GET /api/model/status` — loaded model shape, architecture, and recorded training information.
- `GET /api/bootstrap` — page data, saved evaluation/experiment records, and held-out labels.
- `GET /api/dataset/summary` — dataset partition summary.
- `POST /api/reconstruct` and `POST /api/reconstruct/batch` — single/batched MNIST restoration and metrics.
- `GET /api/experiments/progression?digit=3` — restored comparison images across saved noise levels.
- `GET /api/performance/distributions` — metric distributions calculated with the existing evaluation functions.
- `POST /api/training` and `GET /api/training/{job_id}` — start and inspect a custom training job.

The checked-in MNIST cache and trained checkpoints are used by the app. To run evaluation, regenerate the noise experiments, or run tests:

```powershell
python -m src.evaluate
python -m experiments.run_experiments
python -m pytest -v
```

Evaluation and experiment commands regenerate files in `results/`; the experiment command may also train comparison checkpoints if they are missing.

## Project structure

```text
.
├── .gitignore
├── backend/
│   └── main.py
├── .streamlit/
│   └── config.toml
├── app.py
├── Dockerfile
├── data/
│   └── mnist.npz
├── experiments/
│   ├── __init__.py
│   └── run_experiments.py
├── frontend/
│   ├── package.json
│   ├── package-lock.json
│   ├── index.html
│   └── src/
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
