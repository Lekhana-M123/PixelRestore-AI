"""Run controlled experiments analyzing how noise intensity affects MNIST reconstruction quality.

Experiments performed:
1. Test Noise Intensity Sweep: Evaluate the primary trained model across sigma in
   [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] on all 10,000 unseen MNIST test images.
2. Training Noise Intensity Regime Comparison: Train controlled models at low (sigma=0.2),
   medium (sigma=0.4, primary model), and high (sigma=0.6) noise intensities and evaluate
   generalization across unseen test noise levels [0.2, 0.4, 0.6, 0.8].
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import add_gaussian_noise, load_clean_splits
from src.evaluate import compute_dataset_metrics
from src.model import DEFAULT_MODEL_PATH, load_autoencoder
from src.train import train_denoising_autoencoder
from src.utils import DEFAULT_SEED, MODELS_DIR, RESULTS_DIR, ensure_directories, load_json, save_json

NOISE_SWEEP_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def save_noise_sweep_curves(df: pd.DataFrame, output_path: Path) -> Path:
    """Plot MSE, PSNR, and SSIM vs Gaussian noise intensity sigma."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Effect of Increasing Gaussian Noise Intensity (σ) on MNIST Reconstruction Quality",
        fontsize=13,
        fontweight="bold",
    )

    sigmas = df["noise_factor"].to_numpy()

    # Panel 1: MSE
    axes[0].plot(sigmas, df["noisy_mse"], marker="o", linewidth=2.2, linestyle="--", label="Noisy Input", color="#d95f02")
    axes[0].plot(sigmas, df["reconstructed_mse"], marker="s", linewidth=2.4, label="Reconstructed Output", color="#1b9e77")
    axes[0].set_title("Mean Squared Error vs Noise σ", fontweight="bold")
    axes[0].set_xlabel("Gaussian Noise Intensity (σ)")
    axes[0].set_ylabel("MSE (Lower is Better)")
    axes[0].set_xticks(sigmas)
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend()

    # Panel 2: PSNR
    axes[1].plot(sigmas, df["noisy_psnr"], marker="o", linewidth=2.2, linestyle="--", label="Noisy Input", color="#d95f02")
    axes[1].plot(sigmas, df["reconstructed_psnr"], marker="s", linewidth=2.4, label="Reconstructed Output", color="#1b9e77")
    axes[1].set_title("Peak Signal-to-Noise Ratio vs Noise σ", fontweight="bold")
    axes[1].set_xlabel("Gaussian Noise Intensity (σ)")
    axes[1].set_ylabel("PSNR in dB (Higher is Better)")
    axes[1].set_xticks(sigmas)
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend()

    # Panel 3: SSIM
    axes[2].plot(sigmas, df["noisy_ssim"], marker="o", linewidth=2.2, linestyle="--", label="Noisy Input", color="#d95f02")
    axes[2].plot(sigmas, df["reconstructed_ssim"], marker="s", linewidth=2.4, label="Reconstructed Output", color="#1b9e77")
    axes[2].set_title("Structural Similarity (SSIM) vs Noise σ", fontweight="bold")
    axes[2].set_xlabel("Gaussian Noise Intensity (σ)")
    axes[2].set_ylabel("SSIM (Higher is Better)")
    axes[2].set_xticks(sigmas)
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(alpha=0.3, linestyle="--")
    axes[2].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_noise_progression_grid(
    model: Any,
    x_test_clean: np.ndarray,
    y_test: np.ndarray,
    noise_levels: list[float],
    output_path: Path,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Create a visual progression grid of Clean vs Noisy vs Reconstructed across noise levels."""
    target_digits = [3, 7, 8]
    sample_indices = [int(np.where(y_test == d)[0][0]) for d in target_digits]

    n_cols = 1 + len(noise_levels)
    n_rows = len(sample_indices) * 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.65 * n_cols, 1.65 * n_rows))
    fig.suptitle(
        "Visual Reconstruction Progression Across Noise Intensities (σ = 0.10 to 0.80)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    for d_idx, sample_idx in enumerate(sample_indices):
        row_noisy = d_idx * 2
        row_rec = d_idx * 2 + 1
        clean_img = x_test_clean[sample_idx : sample_idx + 1]
        clean_2d = np.squeeze(clean_img)

        axes[row_noisy, 0].imshow(clean_2d, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row_noisy, 0].set_ylabel(f"Digit {y_test[sample_idx]}\nNoisy", fontsize=9, fontweight="bold")
        if d_idx == 0:
            axes[row_noisy, 0].set_title("Clean\n(σ=0.00)", fontsize=9.5, fontweight="bold")

        axes[row_rec, 0].imshow(clean_2d, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row_rec, 0].set_ylabel(f"Digit {y_test[sample_idx]}\nDenoised", fontsize=9, fontweight="bold")

        for c_idx, sigma in enumerate(noise_levels, start=1):
            noisy_img = add_gaussian_noise(clean_img, noise_factor=sigma, seed=seed + int(sigma * 1000))
            rec_img = np.clip(model.predict(noisy_img, verbose=0), 0.0, 1.0)

            axes[row_noisy, c_idx].imshow(np.squeeze(noisy_img), cmap="gray", vmin=0.0, vmax=1.0)
            if d_idx == 0:
                axes[row_noisy, c_idx].set_title(f"σ = {sigma:.2f}", fontsize=9.5, fontweight="bold")

            axes[row_rec, c_idx].imshow(np.squeeze(rec_img), cmap="gray", vmin=0.0, vmax=1.0)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_training_regime_plot(regime_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot cross-noise generalization for models trained at different noise intensities."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle(
        "Cross-Noise Generalization: Models Trained at Different Noise Intensities (σ_train)",
        fontsize=12.5,
        fontweight="bold",
    )

    colors = {0.2: "#3b82f6", 0.4: "#10b981", 0.6: "#8b5cf6"}
    markers = {0.2: "o", 0.4: "s", 0.6: "^"}

    for train_sigma, group in regime_df.groupby("train_noise_factor"):
        group_sorted = group.sort_values("test_noise_factor")
        label = f"Model trained at σ_train = {train_sigma:.2f}"
        axes[0].plot(
            group_sorted["test_noise_factor"],
            group_sorted["reconstructed_psnr"],
            marker=markers.get(train_sigma, "o"),
            linewidth=2.2,
            label=label,
            color=colors.get(train_sigma, None),
        )
        axes[1].plot(
            group_sorted["test_noise_factor"],
            group_sorted["reconstructed_ssim"],
            marker=markers.get(train_sigma, "o"),
            linewidth=2.2,
            label=label,
            color=colors.get(train_sigma, None),
        )

    # Also plot noisy baseline from first group
    first_group = regime_df[regime_df["train_noise_factor"] == regime_df["train_noise_factor"].iloc[0]].sort_values(
        "test_noise_factor"
    )
    axes[0].plot(
        first_group["test_noise_factor"],
        first_group["noisy_psnr"],
        linestyle=":",
        marker="x",
        color="#ef4444",
        label="Noisy Input (No Denoising)",
    )
    axes[1].plot(
        first_group["test_noise_factor"],
        first_group["noisy_ssim"],
        linestyle=":",
        marker="x",
        color="#ef4444",
        label="Noisy Input (No Denoising)",
    )

    axes[0].set_title("Test PSNR Across Noise Regimes", fontweight="bold")
    axes[0].set_xlabel("Test Noise Intensity (σ_test)")
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_xticks(sorted(regime_df["test_noise_factor"].unique()))
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Test SSIM Across Noise Regimes", fontweight="bold")
    axes[1].set_xlabel("Test Noise Intensity (σ_test)")
    axes[1].set_ylabel("SSIM")
    axes[1].set_xticks(sorted(regime_df["test_noise_factor"].unique()))
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(alpha=0.3, linestyle="--")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_all_experiments(
    primary_model_path: Path = DEFAULT_MODEL_PATH,
    seed: int = DEFAULT_SEED,
    regime_epochs: int = 6,
    regime_train_samples: int = 16384,
) -> dict[str, Any]:
    """Run noise-level sweep and training-intensity comparison experiments."""
    ensure_directories()
    primary_model = load_autoencoder(primary_model_path)
    _, _, _, _, x_test_clean, y_test = load_clean_splits(seed=seed)

    # Experiment 1: Noise Intensity Sweep on all 10,000 unseen test images
    sweep_rows: list[dict[str, float]] = []
    for sigma in NOISE_SWEEP_LEVELS:
        x_test_noisy = add_gaussian_noise(x_test_clean, noise_factor=sigma, seed=seed + int(sigma * 1000))
        rec = np.clip(primary_model.predict(x_test_noisy, batch_size=256, verbose=0), 0.0, 1.0)
        noisy_metrics, _ = compute_dataset_metrics(x_test_clean, x_test_noisy)
        rec_metrics, _ = compute_dataset_metrics(x_test_clean, rec)

        sweep_rows.append(
            {
                "noise_factor": float(sigma),
                "noisy_mse": noisy_metrics["mse"],
                "reconstructed_mse": rec_metrics["mse"],
                "mse_reduction_pct": 100.0 * (noisy_metrics["mse"] - rec_metrics["mse"]) / max(noisy_metrics["mse"], 1e-12),
                "noisy_psnr": noisy_metrics["psnr"],
                "reconstructed_psnr": rec_metrics["psnr"],
                "psnr_gain_db": rec_metrics["psnr"] - noisy_metrics["psnr"],
                "noisy_ssim": noisy_metrics["ssim"],
                "reconstructed_ssim": rec_metrics["ssim"],
                "ssim_gain": rec_metrics["ssim"] - noisy_metrics["ssim"],
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_csv = RESULTS_DIR / "noise_level_metrics.csv"
    sweep_df.to_csv(sweep_csv, index=False)

    curves_plot = save_noise_sweep_curves(sweep_df, RESULTS_DIR / "noise_level_curves.png")
    grid_plot = save_noise_progression_grid(
        primary_model,
        x_test_clean,
        y_test,
        NOISE_SWEEP_LEVELS,
        RESULTS_DIR / "noise_level_progression_grid.png",
        seed=seed,
    )

    # Experiment 2: Compare models trained at Low (0.2), Medium (0.4), and High (0.6) noise
    regime_models: dict[float, Any] = {}
    for train_sigma in [0.2, 0.4, 0.6]:
        if abs(train_sigma - 0.4) < 1e-6 and primary_model_path.exists():
            history_path = MODELS_DIR / "training_history.json"
            if not history_path.exists():
                raise FileNotFoundError(f"Training history required to verify the primary model: {history_path}")
            history = load_json(history_path)
            if not np.isclose(float(history.get("noise_factor", np.nan)), train_sigma):
                raise ValueError(f"Primary checkpoint training noise does not match sigma={train_sigma}")
            regime_models[train_sigma] = primary_model
        else:
            exp_model_path = MODELS_DIR / f"dae_sigma_{int(train_sigma * 10):02d}.keras"
            exp_hist_path = MODELS_DIR / f"history_sigma_{int(train_sigma * 10):02d}.json"
            exp_plot_path = RESULTS_DIR / f"loss_curve_sigma_{int(train_sigma * 10):02d}.png"
            if not exp_model_path.exists():
                train_denoising_autoencoder(
                    epochs=regime_epochs,
                    batch_size=128,
                    learning_rate=1e-3,
                    noise_factor=train_sigma,
                    seed=seed,
                    max_train_samples=regime_train_samples,
                    model_save_path=exp_model_path,
                    history_save_path=exp_hist_path,
                    loss_plot_path=exp_plot_path,
                    verbose=1,
                )
            if not exp_hist_path.exists():
                raise FileNotFoundError(f"Training history required to verify {exp_model_path}: {exp_hist_path}")
            history = load_json(exp_hist_path)
            if not np.isclose(float(history.get("noise_factor", np.nan)), train_sigma):
                raise ValueError(f"Checkpoint training noise does not match sigma={train_sigma}: {exp_model_path}")
            regime_models[train_sigma] = load_autoencoder(exp_model_path)

    test_eval_subset = 2500  # 2,500 unseen test images per combination for fast, accurate regime matrix
    x_sub_clean = x_test_clean[:test_eval_subset]
    regime_rows: list[dict[str, float]] = []
    for test_sigma in [0.2, 0.4, 0.6, 0.8]:
        x_sub_noisy = add_gaussian_noise(x_sub_clean, noise_factor=test_sigma, seed=seed + int(test_sigma * 500))
        noisy_m, _ = compute_dataset_metrics(x_sub_clean, x_sub_noisy)
        for train_sigma, reg_model in regime_models.items():
            rec_sub = np.clip(reg_model.predict(x_sub_noisy, batch_size=256, verbose=0), 0.0, 1.0)
            rec_m, _ = compute_dataset_metrics(x_sub_clean, rec_sub)
            regime_rows.append(
                {
                    "train_noise_factor": float(train_sigma),
                    "test_noise_factor": float(test_sigma),
                    "noisy_mse": noisy_m["mse"],
                    "reconstructed_mse": rec_m["mse"],
                    "noisy_psnr": noisy_m["psnr"],
                    "reconstructed_psnr": rec_m["psnr"],
                    "noisy_ssim": noisy_m["ssim"],
                    "reconstructed_ssim": rec_m["ssim"],
                }
            )

    regime_df = pd.DataFrame(regime_rows)
    regime_csv = RESULTS_DIR / "training_intensity_comparison.csv"
    regime_df.to_csv(regime_csv, index=False)
    regime_plot = save_training_regime_plot(regime_df, RESULTS_DIR / "training_intensity_comparison.png")

    summary = {
        "noise_sweep_levels": NOISE_SWEEP_LEVELS,
        "num_test_images_sweep": int(len(x_test_clean)),
        "num_test_images_regime": int(test_eval_subset),
        "sweep_results": sweep_rows,
        "regime_results": regime_rows,
        "artifacts": {
            "noise_level_metrics_csv": str(sweep_csv),
            "noise_level_curves_png": str(curves_plot),
            "noise_level_progression_grid_png": str(grid_plot),
            "training_intensity_comparison_csv": str(regime_csv),
            "training_intensity_comparison_png": str(regime_plot),
        },
    }
    save_json(summary, RESULTS_DIR / "experiments_summary.json")
    return summary


if __name__ == "__main__":
    out = run_all_experiments()
    print("Experiments completed successfully! Saved results to:", out["artifacts"])
