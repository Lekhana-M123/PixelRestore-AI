"""Training pipeline for the MNIST Convolutional Denoising Autoencoder."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Callable

import tensorflow as tf
from tensorflow import keras

from src.dataset import iter_denoising_examples, load_raw_training_split
from src.model import DEFAULT_MODEL_PATH, build_denoising_autoencoder, save_autoencoder
from src.utils import (
    DEFAULT_NOISE_FACTOR,
    DEFAULT_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    ensure_directories,
    save_json,
    set_seed,
)

DEFAULT_HISTORY_PATH = MODELS_DIR / "training_history.json"
DEFAULT_LOSS_PLOT_PATH = RESULTS_DIR / "training_loss_curve.png"


class ProgressCallback(keras.callbacks.Callback):
    """Optional callback to report epoch-by-epoch progress to CLI or Streamlit UI."""

    def __init__(self, total_epochs: int, on_epoch_end_fn: Callable[[int, int, dict[str, float]], None] | None = None):
        super().__init__()
        self.total_epochs = total_epochs
        self.on_epoch_end_fn = on_epoch_end_fn

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        logs = logs or {}
        clean_logs = {k: float(v) for k, v in logs.items()}
        if self.on_epoch_end_fn is not None:
            self.on_epoch_end_fn(epoch + 1, self.total_epochs, clean_logs)


def save_training_curve(history_dict: dict[str, list[float]], output_path: Path = DEFAULT_LOSS_PLOT_PATH) -> Path:
    """Generate and save training and validation MSE/MAE loss curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = list(range(1, len(history_dict["loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Denoising Autoencoder Training & Validation Curves", fontsize=13, fontweight="bold")

    axes[0].plot(epochs, history_dict["loss"], marker="o", linewidth=2, label="Training Loss (MSE)", color="#1f77b4")
    axes[0].plot(epochs, history_dict["val_loss"], marker="s", linewidth=2, label="Validation Loss (MSE)", color="#ff7f0e")
    axes[0].set_title("Mean Squared Error (MSE) Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].grid(alpha=0.3, linestyle="--")
    axes[0].legend()

    if "mae" in history_dict and "val_mae" in history_dict:
        axes[1].plot(epochs, history_dict["mae"], marker="o", linewidth=2, label="Training MAE", color="#2ca02c")
        axes[1].plot(epochs, history_dict["val_mae"], marker="s", linewidth=2, label="Validation MAE", color="#d62728")
        axes[1].set_title("Mean Absolute Error (MAE)", fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MAE")
        axes[1].grid(alpha=0.3, linestyle="--")
        axes[1].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def train_denoising_autoencoder(
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    val_split: float = 0.1,
    seed: int = DEFAULT_SEED,
    max_train_samples: int | None = None,
    model_save_path: Path = DEFAULT_MODEL_PATH,
    history_save_path: Path = DEFAULT_HISTORY_PATH,
    loss_plot_path: Path = DEFAULT_LOSS_PLOT_PATH,
    progress_fn: Callable[[int, int, dict[str, float]], None] | None = None,
    verbose: int = 1,
) -> dict[str, Any]:
    """Train the convolutional denoising autoencoder, validate, save weights and loss curves."""
    ensure_directories()
    set_seed(seed)

    train_images, validation_images = load_raw_training_split(
        val_split=val_split,
        seed=seed,
        max_train_samples=max_train_samples,
    )

    model = build_denoising_autoencoder(learning_rate=learning_rate)
    image_signature = (
        tf.TensorSpec(shape=(28, 28, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(28, 28, 1), dtype=tf.float32),
    )

    train_dataset = tf.data.Dataset.from_generator(
        lambda: iter_denoising_examples(train_images, noise_factor, seed + 101),
        output_signature=image_signature,
    )
    train_dataset = (
        train_dataset
        .shuffle(
            buffer_size=min(len(train_images), 1024),
            seed=seed,
            reshuffle_each_iteration=True,
        )
        .batch(batch_size)
        .repeat()
        .prefetch(1)
    )
    validation_dataset = tf.data.Dataset.from_generator(
        lambda: iter_denoising_examples(validation_images, noise_factor, seed + 202),
        output_signature=image_signature,
    )
    validation_dataset = validation_dataset.batch(batch_size).repeat().prefetch(1)

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=0,
        ),
        ProgressCallback(total_epochs=epochs, on_epoch_end_fn=progress_fn),
    ]

    start_time = time.perf_counter()
    history = model.fit(
        train_dataset,
        epochs=epochs,
        steps_per_epoch=(len(train_images) + batch_size - 1) // batch_size,
        validation_data=validation_dataset,
        validation_steps=(len(validation_images) + batch_size - 1) // batch_size,
        callbacks=callbacks,
        shuffle=False,
        verbose=verbose,
    )
    elapsed_seconds = time.perf_counter() - start_time

    save_autoencoder(model, model_save_path)

    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    save_training_curve(history_dict, output_path=loss_plot_path)

    training_record = {
        "epochs_requested": int(epochs),
        "epochs_completed": len(history_dict["loss"]),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "noise_factor": float(noise_factor),
        "val_split": float(val_split),
        "seed": int(seed),
        "train_samples": int(len(train_images)),
        "val_samples": int(len(validation_images)),
        "total_parameters": int(model.count_params()),
        "training_time_seconds": round(float(elapsed_seconds), 2),
        "final_train_loss": float(history_dict["loss"][-1]),
        "final_val_loss": float(history_dict["val_loss"][-1]),
        "best_val_loss": float(min(history_dict["val_loss"])),
        "model_path": str(model_save_path),
        "loss_plot_path": str(loss_plot_path),
        "history": history_dict,
    }
    save_json(training_record, history_save_path)
    return training_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MNIST Convolutional Denoising Autoencoder")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate")
    parser.add_argument("--noise-factor", type=float, default=DEFAULT_NOISE_FACTOR, help="Gaussian noise factor sigma")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    record = train_denoising_autoencoder(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        noise_factor=args.noise_factor,
        seed=args.seed,
    )
    print(
        f"Training finished in {record['training_time_seconds']}s | "
        f"Best Val MSE: {record['best_val_loss']:.6f} | Saved to {record['model_path']}"
    )
