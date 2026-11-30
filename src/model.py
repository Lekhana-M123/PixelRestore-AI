"""Convolutional Denoising Autoencoder architecture in TensorFlow / Keras."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.utils import MODELS_DIR, ensure_directories

DEFAULT_MODEL_PATH = MODELS_DIR / "denoising_autoencoder.keras"


def build_denoising_autoencoder(learning_rate: float = 1e-3) -> keras.Model:
    """Build and compile a Convolutional Denoising Autoencoder for 28x28x1 MNIST images.

    Architecture:
      Encoder:
        - Input: (28, 28, 1)
        - Conv2D(32, 3x3) + BatchNorm + LeakyReLU -> (28, 28, 32)
        - MaxPooling2D(2x2, same)                 -> (14, 14, 32)
        - Conv2D(64, 3x3) + BatchNorm + LeakyReLU -> (14, 14, 64)
        - MaxPooling2D(2x2, same)                 -> (7, 7, 64)
        - Conv2D(64, 3x3) + BatchNorm + LeakyReLU -> (7, 7, 64) [Latent Feature Representation]
      Decoder:
        - Conv2DTranspose(64, 3x3, stride=2) + BatchNorm + LeakyReLU -> (14, 14, 64)
        - Conv2DTranspose(32, 3x3, stride=2) + BatchNorm + LeakyReLU -> (28, 28, 32)
        - Conv2D(32, 3x3) + BatchNorm + LeakyReLU                    -> (28, 28, 32)
        - Conv2D(1, 3x3, Sigmoid, same)                              -> (28, 28, 1)
    """
    inputs = keras.Input(shape=(28, 28, 1), name="noisy_input")

    # Encoder
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="enc_conv1")(inputs)
    x = layers.BatchNormalization(name="enc_bn1")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="enc_act1")(x)
    x = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="enc_conv2")(x)
    x = layers.BatchNormalization(name="enc_bn2")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="enc_act2")(x)
    x = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="enc_conv3")(x)
    x = layers.BatchNormalization(name="enc_bn3")(x)
    latent = layers.LeakyReLU(negative_slope=0.1, name="latent_representation")(x)

    # Decoder
    x = layers.Conv2DTranspose(64, (3, 3), strides=2, padding="same", use_bias=False, name="dec_upsample1")(latent)
    x = layers.BatchNormalization(name="dec_bn1")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="dec_act1")(x)

    x = layers.Conv2DTranspose(32, (3, 3), strides=2, padding="same", use_bias=False, name="dec_upsample2")(x)
    x = layers.BatchNormalization(name="dec_bn2")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="dec_act2")(x)

    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="dec_conv1")(x)
    x = layers.BatchNormalization(name="dec_bn3")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name="dec_act3")(x)

    outputs = layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same", name="reconstructed_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="mnist_conv_denoising_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def extract_encoder(autoencoder: keras.Model) -> keras.Model:
    """Extract the encoder sub-model mapping noisy input (28, 28, 1) to latent representation (7, 7, 64)."""
    latent_layer = autoencoder.get_layer("latent_representation")
    return keras.Model(
        inputs=autoencoder.inputs,
        outputs=latent_layer.output,
        name="mnist_encoder",
    )


def save_autoencoder(model: keras.Model, path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Save the trained Keras denoising autoencoder to disk."""
    ensure_directories()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.stem}.{uuid4().hex}.tmp.keras")
    try:
        model.save(temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return path


def load_autoencoder(path: Path = DEFAULT_MODEL_PATH) -> keras.Model:
    """Load a saved Keras denoising autoencoder from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Trained model file not found at: {path}")
    return keras.models.load_model(path)


def get_architecture_table(model: keras.Model) -> list[dict[str, Any]]:
    """Return layer-by-layer architecture metadata for display and verification."""
    rows: list[dict[str, Any]] = []
    for layer in model.layers:
        output_shape = getattr(layer, "output", None)
        shape_tuple = tuple(output_shape.shape) if output_shape is not None else ()
        stage = "Input"
        if layer.name.startswith("enc_"):
            stage = "Encoder"
        elif layer.name == "latent_representation":
            stage = "Latent Bottleneck"
        elif layer.name.startswith("dec_") or layer.name == "reconstructed_output":
            stage = "Decoder"

        rows.append(
            {
                "Layer Name": layer.name,
                "Stage": stage,
                "Layer Type": layer.__class__.__name__,
                "Output Shape": str(shape_tuple),
                "Parameters": int(layer.count_params()),
            }
        )
    return rows
