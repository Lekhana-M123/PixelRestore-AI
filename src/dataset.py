"""MNIST dataset loading, normalization, validation splitting, and reproducible Gaussian noise."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils import DATA_DIR, DEFAULT_NOISE_FACTOR, DEFAULT_SEED, ensure_directories

MNIST_CACHE_PATH = DATA_DIR / "mnist.npz"


@dataclass
class MNISTDenoisingData:
    """Container holding clean targets, noisy inputs, and digit labels for train/val/test."""

    x_train_clean: np.ndarray
    x_train_noisy: np.ndarray
    y_train: np.ndarray
    x_val_clean: np.ndarray
    x_val_noisy: np.ndarray
    y_val: np.ndarray
    x_test_clean: np.ndarray
    x_test_noisy: np.ndarray
    y_test: np.ndarray
    noise_factor: float
    seed: int


def load_raw_mnist(cache_path: Path = MNIST_CACHE_PATH) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Load the official MNIST dataset (60,000 train, 10,000 test), caching locally in data/mnist.npz."""
    ensure_directories()
    if cache_path.exists():
        with np.load(cache_path) as data:
            x_train = data["x_train"]
            y_train = data["y_train"]
            x_test = data["x_test"]
            y_test = data["y_test"]
        return (x_train, y_train), (x_test, y_test)

    import tensorflow as tf

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    return (x_train, y_train), (x_test, y_test)


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Normalize uint8 MNIST images to float32 in [0, 1] with shape (N, 28, 28, 1)."""
    normalized = images.astype(np.float32) / 255.0
    if normalized.ndim == 3:
        normalized = np.expand_dims(normalized, axis=-1)
    elif normalized.ndim == 2:
        normalized = normalized[np.newaxis, ..., np.newaxis]
    return np.clip(normalized, 0.0, 1.0)


def add_gaussian_noise(
    clean_images: np.ndarray,
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    seed: int | None = DEFAULT_SEED,
) -> np.ndarray:
    """Add reproducible zero-mean Gaussian noise and clip pixel values to [0, 1].

    Original clean_images array is never modified in-place.
    """
    if noise_factor < 0.0:
        raise ValueError(f"noise_factor must be non-negative, got {noise_factor}")

    clean_f32 = np.array(clean_images, dtype=np.float32, copy=True)
    if noise_factor == 0.0:
        return np.clip(clean_f32, 0.0, 1.0)

    rng = np.random.default_rng(seed)
    gaussian_noise = rng.normal(loc=0.0, scale=1.0, size=clean_f32.shape).astype(np.float32)
    noisy_images = clean_f32 + float(noise_factor) * gaussian_noise
    return np.clip(noisy_images, 0.0, 1.0).astype(np.float32)


def load_clean_splits(
    val_split: float = 0.1,
    seed: int = DEFAULT_SEED,
    cache_path: Path = MNIST_CACHE_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official MNIST, normalize to [0, 1], and split training data into train and validation."""
    if not (0.0 < val_split < 0.5):
        raise ValueError(f"val_split must be between 0 and 0.5, got {val_split}")

    (x_train_full, y_train_full), (x_test, y_test) = load_raw_mnist(cache_path=cache_path)

    x_train_full_norm = preprocess_images(x_train_full)
    x_test_clean = preprocess_images(x_test)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x_train_full_norm))
    val_size = int(len(x_train_full_norm) * val_split)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    x_train_clean = x_train_full_norm[train_idx]
    y_train = y_train_full[train_idx]
    x_val_clean = x_train_full_norm[val_idx]
    y_val = y_train_full[val_idx]

    return x_train_clean, y_train, x_val_clean, y_val, x_test_clean, y_test


def load_test_split(cache_path: Path = MNIST_CACHE_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Load and normalize only the held-out test images and labels."""
    ensure_directories()
    if cache_path.exists():
        with np.load(cache_path) as data:
            x_test = data["x_test"]
            y_test = data["y_test"]
    else:
        _, (x_test, y_test) = load_raw_mnist(cache_path=cache_path)

    return preprocess_images(x_test), y_test


def resolve_test_index(index: int, labels: np.ndarray, digit_filter: int | None = None) -> int:
    """Resolve a global test-set index, selecting the nearest matching index when filtered."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if not isinstance(index, (int, np.integer)):
        raise TypeError(f"index must be an integer, got {type(index).__name__}")
    if index < 0 or index >= len(labels):
        raise IndexError(f"test image index must be between 0 and {len(labels) - 1}, got {index}")

    if digit_filter is None or labels[index] == digit_filter:
        return int(index)

    matching_indices = np.flatnonzero(labels == digit_filter)
    if matching_indices.size == 0:
        raise ValueError(f"No test images found for digit class {digit_filter}")
    nearest_match = np.argmin(np.abs(matching_indices - index))
    return int(matching_indices[nearest_match])


def prepare_noisy_dataset(
    noise_factor: float = DEFAULT_NOISE_FACTOR,
    val_split: float = 0.1,
    seed: int = DEFAULT_SEED,
    cache_path: Path = MNIST_CACHE_PATH,
) -> MNISTDenoisingData:
    """Prepare complete train, validation, and unseen test datasets with reproducible Gaussian noise."""
    x_train_clean, y_train, x_val_clean, y_val, x_test_clean, y_test = load_clean_splits(
        val_split=val_split,
        seed=seed,
        cache_path=cache_path,
    )

    x_train_noisy = add_gaussian_noise(x_train_clean, noise_factor=noise_factor, seed=seed + 101)
    x_val_noisy = add_gaussian_noise(x_val_clean, noise_factor=noise_factor, seed=seed + 202)
    x_test_noisy = add_gaussian_noise(x_test_clean, noise_factor=noise_factor, seed=seed + 303)

    return MNISTDenoisingData(
        x_train_clean=x_train_clean,
        x_train_noisy=x_train_noisy,
        y_train=y_train,
        x_val_clean=x_val_clean,
        x_val_noisy=x_val_noisy,
        y_val=y_val,
        x_test_clean=x_test_clean,
        x_test_noisy=x_test_noisy,
        y_test=y_test,
        noise_factor=noise_factor,
        seed=seed,
    )


def get_dataset_summary(cache_path: Path = MNIST_CACHE_PATH, val_split: float = 0.1) -> dict[str, int | float | str]:
    """Return actual measured statistics of the MNIST dataset splits."""
    x_train_clean, y_train, x_val_clean, y_val, x_test_clean, y_test = load_clean_splits(
        val_split=val_split,
        cache_path=cache_path,
    )
    return {
        "dataset_name": "Official MNIST Handwritten Digits",
        "image_height": int(x_train_clean.shape[1]),
        "image_width": int(x_train_clean.shape[2]),
        "channels": int(x_train_clean.shape[3]),
        "train_samples": int(len(x_train_clean)),
        "val_samples": int(len(x_val_clean)),
        "test_samples": int(len(x_test_clean)),
        "total_samples": int(len(x_train_clean) + len(x_val_clean) + len(x_test_clean)),
        "num_classes": int(len(np.unique(y_test))),
        "min_pixel_value": float(x_train_clean.min()),
        "max_pixel_value": float(x_train_clean.max()),
        "mean_pixel_value": float(x_train_clean.mean()),
        "std_pixel_value": float(x_train_clean.std()),
    }
