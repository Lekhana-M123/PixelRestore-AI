"""Evaluation metrics (MSE, PSNR, SSIM) and visualization generation on unseen MNIST test images."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.dataset import add_gaussian_noise, load_test_split
from src.model import DEFAULT_MODEL_PATH, load_autoencoder
from src.utils import DEFAULT_NOISE_FACTOR, DEFAULT_SEED, RESULTS_DIR, ensure_directories, save_json


def _to_2d(image: np.ndarray) -> np.ndarray:
    """Convert (28, 28, 1) or (1, 28, 28, 1) image array to 2D (28, 28) float32."""
    arr = np.asarray(image, dtype=np.float32)
    image_2d = np.squeeze(arr)
    if image_2d.ndim != 2:
        raise ValueError(f"Expected a single 2D image after squeezing, got shape {arr.shape}")
    return image_2d


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compute_single_image_metrics(clean_image: np.ndarray, compared_image: np.ndarray) -> dict[str, float]:
    """Compute MSE, PSNR (dB), and SSIM between a clean reference image and a noisy/reconstructed image."""
    clean_2d = np.clip(_to_2d(clean_image), 0.0, 1.0)
    comp_2d = np.clip(_to_2d(compared_image), 0.0, 1.0)
    if clean_2d.shape != comp_2d.shape:
        raise ValueError(f"Image shapes must match, got {clean_2d.shape} and {comp_2d.shape}")

    mse = float(np.mean((clean_2d - comp_2d) ** 2))
    if mse == 0.0:
        psnr = float("inf")
    else:
        psnr = float(peak_signal_noise_ratio(clean_2d, comp_2d, data_range=1.0))
    ssim = float(structural_similarity(clean_2d, comp_2d, data_range=1.0))

    return {
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
    }


def compute_dataset_metrics(
    clean_images: np.ndarray,
    compared_images: np.ndarray,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Compute per-image and aggregate MSE, PSNR, and SSIM across a batch of images."""
    if clean_images.shape != compared_images.shape:
        raise ValueError(f"Image batches must have matching shapes, got {clean_images.shape} and {compared_images.shape}")
    if len(clean_images) == 0:
        raise ValueError("Image batches must contain at least one image")

    n_samples = len(clean_images)
    mse_vals = np.empty(n_samples, dtype=np.float64)
    psnr_vals = np.empty(n_samples, dtype=np.float64)
    ssim_vals = np.empty(n_samples, dtype=np.float64)

    for idx in range(n_samples):
        m = compute_single_image_metrics(clean_images[idx], compared_images[idx])
        mse_vals[idx] = m["mse"]
        psnr_vals[idx] = m["psnr"]
        ssim_vals[idx] = m["ssim"]

    summary = {
        "mse": float(np.mean(mse_vals)),
        "mse_std": float(np.std(mse_vals)),
        "psnr": float(np.mean(psnr_vals)),
        "psnr_std": float(np.std(psnr_vals)),
        "ssim": float(np.mean(ssim_vals)),
        "ssim_std": float(np.std(ssim_vals)),
        "num_samples": int(n_samples),
    }
    arrays = {
        "mse": mse_vals,
        "psnr": psnr_vals,
        "ssim": ssim_vals,
    }
    return summary, arrays


def save_sample_reconstructions_plot(
    clean_images: np.ndarray,
    noisy_images: np.ndarray,
    reconstructed_images: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    noise_factor: float,
) -> Path:
    """Save a 4-row comparison figure (Clean, Noisy, Reconstructed, Abs Error) for digits 0-9."""
    plt = _pyplot()
    selected_indices: list[int] = []
    for digit in range(10):
        matches = np.where(labels == digit)[0]
        if len(matches) > 0:
            selected_indices.append(int(matches[0]))

    n_cols = len(selected_indices)
    fig, axes = plt.subplots(4, n_cols, figsize=(1.8 * n_cols, 7.2))
    fig.suptitle(
        f"MNIST Denoising Autoencoder Reconstructions on Unseen Test Digits (Gaussian Noise σ = {noise_factor:.2f})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    row_titles = ["Original Clean", f"Noisy Input (σ={noise_factor:.2f})", "Reconstructed", "Abs Error |Clean-Rec|"]

    for col_idx, sample_idx in enumerate(selected_indices):
        clean_2d = _to_2d(clean_images[sample_idx])
        noisy_2d = _to_2d(noisy_images[sample_idx])
        rec_2d = _to_2d(reconstructed_images[sample_idx])
        err_2d = np.abs(clean_2d - rec_2d)
        metrics = compute_single_image_metrics(clean_2d, rec_2d)

        axes[0, col_idx].imshow(clean_2d, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, col_idx].set_title(f"Digit {labels[sample_idx]}", fontsize=10, fontweight="bold")

        axes[1, col_idx].imshow(noisy_2d, cmap="gray", vmin=0.0, vmax=1.0)

        axes[2, col_idx].imshow(rec_2d, cmap="gray", vmin=0.0, vmax=1.0)
        axes[2, col_idx].set_xlabel(
            f"PSNR: {metrics['psnr']:.1f}dB\nSSIM: {metrics['ssim']:.3f}",
            fontsize=8,
        )

        axes[3, col_idx].imshow(err_2d, cmap="magma", vmin=0.0, vmax=0.5)

        for row_idx in range(4):
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    for row_idx, title in enumerate(row_titles):
        axes[row_idx, 0].set_ylabel(title, fontsize=9, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_metric_distributions_plot(
    noisy_arrays: dict[str, np.ndarray],
    rec_arrays: dict[str, np.ndarray],
    output_path: Path,
    noise_factor: float,
) -> Path:
    """Plot distributions of MSE, PSNR, and SSIM before and after denoising across test images."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        f"Unseen Test Set Metric Distributions (N = {len(rec_arrays['mse']):,}, σ = {noise_factor:.2f})",
        fontsize=13,
        fontweight="bold",
    )

    configs = [
        ("mse", "Mean Squared Error (Lower is Better)", "MSE"),
        ("psnr", "Peak Signal-to-Noise Ratio (Higher is Better)", "PSNR (dB)"),
        ("ssim", "Structural Similarity Index (Higher is Better)", "SSIM"),
    ]

    for ax, (key, title, xlabel) in zip(axes, configs):
        ax.hist(noisy_arrays[key], bins=45, alpha=0.6, label=f"Noisy Input (mean={noisy_arrays[key].mean():.4f})", color="#d95f02")
        ax.hist(rec_arrays[key], bins=45, alpha=0.7, label=f"Reconstructed (mean={rec_arrays[key].mean():.4f})", color="#1b9e77")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of Test Images")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_per_digit_metrics_plot(per_digit_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot per-digit PSNR and SSIM comparison between noisy inputs and reconstructed images."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(per_digit_df))
    width = 0.36

    axes[0].bar(x - width / 2, per_digit_df["noisy_psnr"], width, label="Noisy Input", color="#e07a5f")
    axes[0].bar(x + width / 2, per_digit_df["reconstructed_psnr"], width, label="Reconstructed", color="#2a9d8f")
    axes[0].set_title("Mean PSNR by Digit Class on Unseen Test Set", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(d) for d in per_digit_df["digit"]])
    axes[0].set_xlabel("MNIST Digit Class")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")
    axes[0].legend()

    axes[1].bar(x - width / 2, per_digit_df["noisy_ssim"], width, label="Noisy Input", color="#e07a5f")
    axes[1].bar(x + width / 2, per_digit_df["reconstructed_ssim"], width, label="Reconstructed", color="#2a9d8f")
    axes[1].set_title("Mean SSIM by Digit Class on Unseen Test Set", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(d) for d in per_digit_df["digit"]])
    axes[1].set_xlabel("MNIST Digit Class")
    axes[1].set_ylabel("SSIM")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")
    axes[1].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_trained_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    seed: int = DEFAULT_SEED,
    output_dir: Path = RESULTS_DIR,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run full evaluation on all 10,000 unseen MNIST test images and save metrics + figures."""
    ensure_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_autoencoder(model_path)
    x_test_clean, y_test = load_test_split()
    x_test_noisy = add_gaussian_noise(x_test_clean, noise_factor=noise_factor, seed=seed + 303)

    reconstructed = model.predict(x_test_noisy, batch_size=batch_size, verbose=0)
    reconstructed = np.clip(reconstructed, 0.0, 1.0).astype(np.float32)

    noisy_summary, noisy_arrays = compute_dataset_metrics(x_test_clean, x_test_noisy)
    rec_summary, rec_arrays = compute_dataset_metrics(x_test_clean, reconstructed)

    # Per-digit breakdown
    per_digit_rows = []
    for digit in range(10):
        mask = y_test == digit
        per_digit_rows.append(
            {
                "digit": int(digit),
                "count": int(np.sum(mask)),
                "noisy_mse": float(np.mean(noisy_arrays["mse"][mask])),
                "reconstructed_mse": float(np.mean(rec_arrays["mse"][mask])),
                "noisy_psnr": float(np.mean(noisy_arrays["psnr"][mask])),
                "reconstructed_psnr": float(np.mean(rec_arrays["psnr"][mask])),
                "noisy_ssim": float(np.mean(noisy_arrays["ssim"][mask])),
                "reconstructed_ssim": float(np.mean(rec_arrays["ssim"][mask])),
            }
        )
    per_digit_df = pd.DataFrame(per_digit_rows)
    per_digit_csv = output_dir / "per_digit_metrics.csv"
    per_digit_df.to_csv(per_digit_csv, index=False)

    sample_plot = save_sample_reconstructions_plot(
        x_test_clean,
        x_test_noisy,
        reconstructed,
        y_test,
        output_dir / "sample_reconstructions.png",
        noise_factor=noise_factor,
    )
    dist_plot = save_metric_distributions_plot(
        noisy_arrays,
        rec_arrays,
        output_dir / "metric_distributions.png",
        noise_factor=noise_factor,
    )
    digit_plot = save_per_digit_metrics_plot(
        per_digit_df,
        output_dir / "per_digit_metrics.png",
    )

    results = {
        "model_path": str(model_path),
        "noise_factor": float(noise_factor),
        "seed": int(seed),
        "num_test_images": int(len(x_test_clean)),
        "noisy_baseline": noisy_summary,
        "reconstructed": rec_summary,
        "improvement": {
            "mse_reduction": float(noisy_summary["mse"] - rec_summary["mse"]),
            "mse_reduction_pct": float(100.0 * (noisy_summary["mse"] - rec_summary["mse"]) / max(noisy_summary["mse"], 1e-12)),
            "psnr_gain_db": float(rec_summary["psnr"] - noisy_summary["psnr"]),
            "ssim_gain": float(rec_summary["ssim"] - noisy_summary["ssim"]),
        },
        "artifacts": {
            "sample_reconstructions": str(sample_plot),
            "metric_distributions": str(dist_plot),
            "per_digit_metrics_plot": str(digit_plot),
            "per_digit_metrics_csv": str(per_digit_csv),
        },
    }

    save_json(results, output_dir / "test_evaluation_metrics.json")
    return results


if __name__ == "__main__":
    eval_res = evaluate_trained_model()
    rec = eval_res["reconstructed"]
    base = eval_res["noisy_baseline"]
    print(
        f"Test Evaluation Complete (N={eval_res['num_test_images']}):\n"
        f"  Noisy Input   -> MSE: {base['mse']:.6f} | PSNR: {base['psnr']:.2f} dB | SSIM: {base['ssim']:.4f}\n"
        f"  Reconstructed -> MSE: {rec['mse']:.6f} | PSNR: {rec['psnr']:.2f} dB | SSIM: {rec['ssim']:.4f}"
    )
