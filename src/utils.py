"""Utility functions for reproducibility, paths, and JSON serialization."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

DEFAULT_SEED = 42
DEFAULT_NOISE_FACTOR = 0.4


def ensure_directories() -> None:
    """Ensure all required project directories exist."""
    for directory in (DATA_DIR, MODELS_DIR, RESULTS_DIR, EXPERIMENTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a dictionary to a formatted JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    """Load a dictionary from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
