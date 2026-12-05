"""Automated verification and UI test suite for PixelRestore AI."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.dataset import (
    MNIST_CACHE_PATH,
    add_gaussian_noise,
    get_dataset_summary,
    iter_denoising_examples,
    load_clean_splits,
    load_raw_mnist,
    load_raw_training_split,
    load_test_split,
    preprocess_images,
    prepare_noisy_dataset,
    resolve_test_index,
)
from src.evaluate import compute_dataset_metrics, compute_single_image_metrics
from src.model import (
    DEFAULT_MODEL_PATH,
    build_denoising_autoencoder,
    extract_encoder,
    load_autoencoder,
    save_autoencoder,
)
from src.train import DEFAULT_HISTORY_PATH, train_denoising_autoencoder
from src.utils import MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, load_json


def test_dataset_loading_normalization_and_strict_test_isolation() -> None:
    """Verify official MNIST dataset shapes, [0, 1] normalization, and strict unseen test isolation."""
    assert MNIST_CACHE_PATH.exists(), "Local official MNIST cache data/mnist.npz should exist."
    (raw_train, _), (raw_test, _) = load_raw_mnist()
    x_train, y_train, x_val, y_val, x_test, y_test = load_clean_splits(val_split=0.1, seed=42)

    assert raw_train.shape == (60000, 28, 28)
    assert raw_test.shape == (10000, 28, 28)
    assert x_train.shape == (54000, 28, 28, 1)
    assert x_val.shape == (6000, 28, 28, 1)
    assert x_test.shape == (10000, 28, 28, 1)
    assert len(x_train) + len(x_val) == len(raw_train)
    assert y_train.shape == (54000,)
    assert y_val.shape == (6000,)
    assert y_test.shape == (10000,)

    np.testing.assert_allclose(np.squeeze(x_test[:25]), raw_test[:25].astype(np.float32) / 255.0, atol=1e-6)

    assert x_train.dtype == np.float32
    assert float(x_train.min()) >= 0.0
    assert float(x_train.max()) <= 1.0
    assert set(np.unique(y_test)) == set(range(10))


def test_missing_mnist_cache_downloads_and_is_reused(monkeypatch, tmp_path: Path) -> None:
    """Verify a missing local MNIST cache is populated from Keras and reused thereafter."""
    import tensorflow as tf

    cache_path = tmp_path / "mnist.npz"
    train_images = np.zeros((2, 28, 28), dtype=np.uint8)
    train_labels = np.array([3, 7], dtype=np.uint8)
    test_images = np.ones((1, 28, 28), dtype=np.uint8)
    test_labels = np.array([1], dtype=np.uint8)
    downloaded = ((train_images, train_labels), (test_images, test_labels))

    monkeypatch.setattr(tf.keras.datasets.mnist, "load_data", lambda: downloaded)
    first_read = load_raw_mnist(cache_path=cache_path)
    assert cache_path.exists()
    np.testing.assert_array_equal(first_read[0][0], train_images)
    np.testing.assert_array_equal(first_read[1][1], test_labels)

    def fail_if_downloaded():
        pytest.fail("Keras MNIST download should not run when the local cache exists")

    monkeypatch.setattr(tf.keras.datasets.mnist, "load_data", fail_if_downloaded)
    cached_read = load_raw_mnist(cache_path=cache_path)
    np.testing.assert_array_equal(cached_read[0][1], train_labels)
    np.testing.assert_array_equal(cached_read[1][0], test_images)


def test_test_split_loads_cached_test_arrays_without_loading_training_data(monkeypatch, tmp_path: Path) -> None:
    """Verify app test-set reads avoid loading and preprocessing the training split."""
    cache_path = tmp_path / "mnist.npz"
    test_images = np.arange(2 * 28 * 28, dtype=np.uint8).reshape(2, 28, 28)
    test_labels = np.array([3, 7], dtype=np.uint8)
    np.savez_compressed(
        cache_path,
        x_train=np.zeros((60000, 28, 28), dtype=np.uint8),
        y_train=np.zeros(60000, dtype=np.uint8),
        x_test=test_images,
        y_test=test_labels,
    )

    def fail_if_full_dataset_loaded(*args, **kwargs):
        pytest.fail("A cached test split should not load the complete training dataset")

    monkeypatch.setattr("src.dataset.load_raw_mnist", fail_if_full_dataset_loaded)
    images, labels = load_test_split(cache_path=cache_path)

    assert images.shape == (2, 28, 28, 1)
    assert images.dtype == np.float32
    np.testing.assert_allclose(images[..., 0], test_images.astype(np.float32) / 255.0)
    np.testing.assert_array_equal(labels, test_labels)


def test_preprocessing_and_chunked_noise_preserve_values_without_mutating_inputs() -> None:
    raw = np.random.default_rng(12).integers(0, 256, size=(1280, 28, 28, 1), dtype=np.uint8)
    expected_clean = raw.astype(np.float32) / 255.0
    actual_clean = preprocess_images(raw)
    np.testing.assert_array_equal(actual_clean, expected_clean)

    clean = expected_clean.copy()
    original = clean.copy()
    rng = np.random.default_rng(123)
    expected_noise = rng.normal(loc=0.0, scale=1.0, size=clean.shape).astype(np.float32)
    expected_noisy = np.clip(clean + 0.4 * expected_noise, 0.0, 1.0)
    actual_noisy = add_gaussian_noise(clean, noise_factor=0.4, seed=123)

    np.testing.assert_array_equal(clean, original)
    np.testing.assert_array_equal(actual_noisy, expected_noisy)


def test_training_stream_matches_existing_split_and_noise_values(tmp_path: Path) -> None:
    rng = np.random.default_rng(17)
    cache_path = tmp_path / "mnist.npz"
    np.savez_compressed(
        cache_path,
        x_train=rng.integers(0, 256, size=(100, 28, 28), dtype=np.uint8),
        y_train=np.arange(100, dtype=np.uint8) % 10,
        x_test=rng.integers(0, 256, size=(10, 28, 28), dtype=np.uint8),
        y_test=np.arange(10, dtype=np.uint8),
    )
    full = prepare_noisy_dataset(
        noise_factor=0.4,
        val_split=0.2,
        seed=17,
        cache_path=cache_path,
    )
    raw_train, raw_val = load_raw_training_split(
        val_split=0.2,
        seed=17,
        max_train_samples=12,
        cache_path=cache_path,
    )

    streamed_train = list(iter_denoising_examples(raw_train, 0.4, 17 + 101))
    streamed_val = list(iter_denoising_examples(raw_val, 0.4, 17 + 202))
    np.testing.assert_array_equal(
        np.stack([clean for _, clean in streamed_train]),
        full.x_train_clean[:12],
    )
    np.testing.assert_array_equal(
        np.stack([noisy for noisy, _ in streamed_train]),
        full.x_train_noisy[:12],
    )
    np.testing.assert_array_equal(
        np.stack([clean for _, clean in streamed_val]),
        full.x_val_clean,
    )
    np.testing.assert_array_equal(
        np.stack([noisy for noisy, _ in streamed_val]),
        full.x_val_noisy,
    )


def test_dataset_summary_does_not_normalize_all_splits(monkeypatch) -> None:
    def fail_if_splits_are_loaded(*args, **kwargs):
        pytest.fail("Dataset metadata should not materialize normalized train and test splits")

    monkeypatch.setattr("src.dataset.load_clean_splits", fail_if_splits_are_loaded)
    summary = get_dataset_summary()

    assert summary["train_samples"] == 54000
    assert summary["val_samples"] == 6000
    assert summary["test_samples"] == 10000
    assert summary["image_height"] == summary["image_width"] == 28


def test_noise_generation_reproducibility_and_clipping() -> None:
    """Verify reproducible Gaussian noise, [0, 1] clipping, and clean target preservation."""
    _, _, _, _, x_test, _ = load_clean_splits(seed=42)
    clean_sample = x_test[:32].copy()
    clean_backup = clean_sample.copy()

    noisy_a = add_gaussian_noise(clean_sample, noise_factor=0.5, seed=123)
    noisy_b = add_gaussian_noise(clean_sample, noise_factor=0.5, seed=123)
    noisy_c = add_gaussian_noise(clean_sample, noise_factor=0.5, seed=999)
    noisy_lower_sigma = add_gaussian_noise(clean_sample, noise_factor=0.2, seed=123)

    np.testing.assert_array_equal(clean_sample, clean_backup)
    np.testing.assert_array_equal(noisy_a, noisy_b)
    assert not np.allclose(noisy_a, noisy_c)
    assert not np.allclose(noisy_a, noisy_lower_sigma)
    assert float(noisy_a.min()) >= 0.0
    assert float(noisy_a.max()) <= 1.0
    assert noisy_a.shape == clean_sample.shape

    with pytest.raises(ValueError):
        add_gaussian_noise(clean_sample, noise_factor=-0.1)


def test_test_index_resolution_uses_global_indices_and_dataset_labels() -> None:
    """Verify global test indices, actual MNIST labels, class filtering, and index boundaries."""
    (_, _), (raw_test, raw_test_labels) = load_raw_mnist()
    _, _, _, _, x_test, y_test = load_clean_splits(seed=42)

    assert len(x_test) == len(y_test) == 10000
    for index in (0, 5, 9999):
        assert resolve_test_index(index, y_test) == index
        assert int(y_test[index]) == int(raw_test_labels[index])
        np.testing.assert_allclose(
            x_test[index],
            raw_test[index].astype(np.float32)[..., np.newaxis] / 255.0,
            atol=1e-6,
        )

    assert resolve_test_index(5, y_test, int(y_test[5])) == 5
    other_digit = (int(y_test[5]) + 1) % 10
    filtered_index = resolve_test_index(5, y_test, other_digit)
    assert int(y_test[filtered_index]) == other_digit

    with pytest.raises(IndexError):
        resolve_test_index(-1, y_test)
    with pytest.raises(IndexError):
        resolve_test_index(len(y_test), y_test)
    with pytest.raises(ValueError):
        resolve_test_index(0, y_test, 10)


def test_metric_shapes_data_range_and_exact_image_values() -> None:
    """Verify exact-match metrics, normalized data range, and incompatible shape rejection."""
    clean = np.zeros((28, 28), dtype=np.float32)
    same_metrics = compute_single_image_metrics(clean, clean.copy())
    assert same_metrics["mse"] == 0.0
    assert np.isinf(same_metrics["psnr"])
    assert same_metrics["ssim"] == pytest.approx(1.0, abs=1e-6)

    compared = clean.copy()
    compared[0, 0] = 1.0
    metrics = compute_single_image_metrics(clean, compared)
    expected_mse = 1.0 / (28 * 28)
    assert metrics["mse"] == pytest.approx(expected_mse)
    assert metrics["psnr"] == pytest.approx(10.0 * np.log10(1.0 / expected_mse))

    with pytest.raises(ValueError, match="Image shapes must match"):
        compute_single_image_metrics(np.zeros((28, 28)), np.zeros((28, 27)))
    with pytest.raises(ValueError, match="Image batches must have matching shapes"):
        compute_dataset_metrics(np.zeros((2, 28, 28)), np.zeros((1, 28, 28)))


def test_model_architecture_dimensions_and_sigmoid() -> None:
    """Verify convolutional encoder, latent representation, decoder, and sigmoid [0, 1] output."""
    model = build_denoising_autoencoder()
    encoder = extract_encoder(model)

    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 28, 28, 1)
    assert encoder.output_shape == (None, 7, 7, 64)

    final_layer = model.layers[-1]
    assert final_layer.activation.__name__ == "sigmoid"

    dummy_noisy = np.random.default_rng(0).uniform(0.0, 1.0, size=(8, 28, 28, 1)).astype(np.float32)
    latent = encoder.predict(dummy_noisy, verbose=0)
    reconstructed = model.predict(dummy_noisy, verbose=0)

    assert latent.shape == (8, 7, 7, 64)
    assert reconstructed.shape == (8, 28, 28, 1)
    assert float(reconstructed.min()) >= 0.0
    assert float(reconstructed.max()) <= 1.0


def test_model_save_load_and_short_training(tmp_path: Path) -> None:
    """Verify training loop execution, loss reduction, and Keras save/load consistency."""
    tmp_model_path = tmp_path / "test_dae.keras"
    tmp_hist_path = tmp_path / "test_hist.json"
    tmp_plot_path = tmp_path / "test_loss.png"

    record = train_denoising_autoencoder(
        epochs=2,
        batch_size=128,
        noise_factor=0.4,
        seed=42,
        max_train_samples=1024,
        model_save_path=tmp_model_path,
        history_save_path=tmp_hist_path,
        loss_plot_path=tmp_plot_path,
        verbose=0,
    )

    assert tmp_model_path.exists()
    assert tmp_hist_path.exists()
    assert tmp_plot_path.exists()
    assert record["epochs_completed"] == 2
    assert record["final_train_loss"] < record["history"]["loss"][0]

    loaded = load_autoencoder(tmp_model_path)
    sample = np.ones((2, 28, 28, 1), dtype=np.float32) * 0.5
    pred1 = loaded.predict(sample, verbose=0)

    resaved_path = save_autoencoder(loaded, tmp_path / "resaved.keras")
    reloaded = load_autoencoder(resaved_path)
    pred2 = reloaded.predict(sample, verbose=0)
    np.testing.assert_allclose(pred1, pred2, atol=1e-6)


def test_failed_model_save_preserves_existing_checkpoint(tmp_path: Path) -> None:
    """Verify a failed Keras save cannot overwrite an existing checkpoint."""
    checkpoint = tmp_path / "existing.keras"
    original_bytes = b"existing checkpoint contents"
    checkpoint.write_bytes(original_bytes)

    class FailingModel:
        def save(self, path: Path) -> None:
            path.write_bytes(b"partial new checkpoint")
            raise RuntimeError("simulated save failure")

    with pytest.raises(RuntimeError, match="simulated save failure"):
        save_autoencoder(FailingModel(), checkpoint)

    assert checkpoint.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp.keras")) == []


def test_saved_history_evaluation_and_cross_noise_experiments_audit() -> None:
    """Verify training history, unseen test metrics, and cross-noise regime files match live models."""
    assert DEFAULT_MODEL_PATH.exists()
    assert (MODELS_DIR / "dae_sigma_02.keras").exists()
    assert (MODELS_DIR / "dae_sigma_06.keras").exists()
    assert DEFAULT_HISTORY_PATH.exists()
    assert (RESULTS_DIR / "test_evaluation_metrics.json").exists()
    assert (RESULTS_DIR / "noise_level_metrics.csv").exists()
    assert (RESULTS_DIR / "training_intensity_comparison.csv").exists()

    hist = load_json(DEFAULT_HISTORY_PATH)
    assert hist["train_samples"] == 54000
    assert hist["val_samples"] == 6000
    assert hist["epochs_completed"] == len(hist["history"]["loss"]) == len(hist["history"]["val_loss"])
    assert hist["best_val_loss"] == pytest.approx(min(hist["history"]["val_loss"]), abs=1e-8)

    model = load_autoencoder(DEFAULT_MODEL_PATH)
    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 28, 28, 1)
    data = prepare_noisy_dataset(noise_factor=0.4, seed=42)

    clean_sub = data.x_test_clean[:200]
    noisy_sub = data.x_test_noisy[:200]
    rec_sub = np.clip(model.predict(noisy_sub, batch_size=64, verbose=0), 0.0, 1.0)
    assert rec_sub.shape == clean_sub.shape
    assert not np.array_equal(rec_sub, noisy_sub)

    noisy_metrics, _ = compute_dataset_metrics(clean_sub, noisy_sub)
    rec_metrics, _ = compute_dataset_metrics(clean_sub, rec_sub)

    assert rec_metrics["mse"] < noisy_metrics["mse"] * 0.35
    assert rec_metrics["psnr"] > noisy_metrics["psnr"] + 5.0
    assert rec_metrics["ssim"] > noisy_metrics["ssim"] + 0.30

    exact = compute_single_image_metrics(clean_sub[0], clean_sub[0])
    assert exact["mse"] == 0.0
    assert exact["ssim"] == pytest.approx(1.0, abs=1e-5)

    eval_record = load_json(RESULTS_DIR / "test_evaluation_metrics.json")
    assert eval_record["num_test_images"] == 10000
    assert eval_record["reconstructed"]["psnr"] > 18.0
    assert eval_record["reconstructed"]["ssim"] > 0.80

    sweep_df = pd.read_csv(RESULTS_DIR / "noise_level_metrics.csv")
    assert np.allclose(sweep_df["noise_factor"].to_numpy(), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    assert (sweep_df["reconstructed_mse"] < sweep_df["noisy_mse"]).all()
    assert (sweep_df["reconstructed_psnr"] > sweep_df["noisy_psnr"]).all()

    regime_df = pd.read_csv(RESULTS_DIR / "training_intensity_comparison.csv")
    assert set(np.round(regime_df["train_noise_factor"], 1)) == {0.2, 0.4, 0.6}
    assert set(np.round(regime_df["test_noise_factor"], 1)) == {0.2, 0.4, 0.6, 0.8}
    for sigma, history_path in [
        (0.2, MODELS_DIR / "history_sigma_02.json"),
        (0.4, DEFAULT_HISTORY_PATH),
        (0.6, MODELS_DIR / "history_sigma_06.json"),
    ]:
        assert load_json(history_path)["noise_factor"] == pytest.approx(sigma)


def test_branding_palette_and_complete_sidebar_removal() -> None:
    """Verify PixelRestore AI branding, warm-white/navy/coral/sky palette, and zero sidebar usage."""
    app_source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    readme_source = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    config_source = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")

    assert "PixelRestore AI" in app_source
    assert "Intelligent Image Reconstruction Studio" in app_source

    # Zero st.sidebar calls in app.py
    assert "st.sidebar" not in app_source, "Left sidebar must be completely removed."

    # Verify required palette hex codes
    for required_hex in ["#F7F6F2", "#17243A", "#65738A", "#E56B5D", "#83B9D5", "#FFFFFF", "#E5E7EB"]:
        assert required_hex in app_source, f"Expected palette token {required_hex} missing from app.py"
    assert "#E56B5D" in config_source and "#F7F6F2" in config_source

    # Verify previous purple/violet/cyan accent hexes are absent
    for old_hex in ["#8B5CF6", "#7C3AED", "#A78BFA", "#22D3EE"]:
        assert old_hex not in app_source, f"Old accent colour {old_hex} should not appear in app.py"

    # Verify complete absence of university/assignment branding
    forbidden_pattern = re.compile(r"\b(kyushu|university|b1|assignment|selection\s+process|selection\s+task)\b", re.IGNORECASE)
    assert not forbidden_pattern.search(app_source)
    assert "B1 project objective" in readme_source
    assert not re.search(r"\b(kyushu|university)\b", readme_source, re.IGNORECASE)


def test_horizontal_top_navigation_and_all_6_sections() -> None:
    """Verify navigation, error-free section renders, and reconstruction index/filter behavior."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PROJECT_ROOT / "app.py", default_timeout=90)
    at.run()
    assert not at.exception, f"Studio landing page raised exception: {at.exception}"
    assert not at.error

    assert len(at.sidebar) == 0, "Sidebar must contain zero elements."
    expected_nav = [
        "Studio",
        "Reconstruction",
        "Model Lab",
        "Performance",
        "Experiments",
        "About",
    ]
    for section in expected_nav + ["Studio", "Performance", "Reconstruction", "Model Lab", "Experiments", "About"]:
        nav_button = next(button for button in at.button if button.label == section)
        nav_button.click().run()
        assert not at.exception, f"Section '{section}' raised an exception: {at.exception}"
        assert not at.error, f"Section '{section}' rendered errors: {[error.value for error in at.error]}"

    at.button[1].click().run()
    _, _, _, _, x_test, y_test = load_clean_splits(seed=42)
    at.number_input[0].set_value(5).run()
    assert at.number_input[0].value == 5
    assert resolve_test_index(5, y_test) == 5

    selected_digit = int(y_test[5])
    at.selectbox[0].set_value(selected_digit).run()
    assert at.number_input[0].value == 5
    assert int(y_test[int(at.number_input[0].value)]) == selected_digit

    other_digit = (selected_digit + 1) % 10
    at.selectbox[0].set_value(other_digit).run()
    filtered_index = int(at.number_input[0].value)
    assert 0 <= filtered_index < len(x_test)
    assert int(y_test[filtered_index]) == other_digit

    at.selectbox[0].set_value(7).run()
    random_button = next(button for button in at.button if button.key == "recon_random_btn")
    random_button.click().run()
    random_index = int(at.number_input[0].value)
    assert 0 <= random_index < len(x_test)
    assert int(y_test[random_index]) == 7

    at.selectbox[0].set_value("All").run()
    at.number_input[0].set_value(9999).run()
    assert at.number_input[0].value == 9999
    assert int(y_test[int(at.number_input[0].value)]) == int(y_test[9999])

    at.slider[0].set_value(0.55).run()
    at.toggle[0].set_value(True).run()
    assert at.slider[0].value == pytest.approx(0.55)
    assert at.toggle[0].value is True
    assert not at.exception
    assert not at.error
