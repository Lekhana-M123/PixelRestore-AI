"""Integration tests for the FastAPI production application."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from io import BytesIO

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src import train as train_module
from backend.main import INFERENCE_BATCH_SIZE, PROJECT_ROOT, _predict, app, get_model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def decode_png(data_uri: str) -> np.ndarray:
    encoded = data_uri.split(",", maxsplit=1)[1]
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        return np.asarray(image).copy()


def test_health_and_cpu_model_status(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_loaded": True,
        "execution_device": "CPU",
    }

    model = client.get("/api/model/status")
    assert model.status_code == 200
    assert model.json()["loaded"] is True
    assert model.json()["input_shape"] == [None, 28, 28, 1]
    assert model.json()["output_shape"] == [None, 28, 28, 1]
    assert model.json()["parameters"] == 121537


def test_batched_prediction_matches_keras_across_multiple_batches(client: TestClient) -> None:
    images = np.random.default_rng(42).random(
        (INFERENCE_BATCH_SIZE + 1, 28, 28, 1),
        dtype=np.float32,
    )
    expected = get_model().predict(images, batch_size=256, verbose=0)

    actual = _predict(images)

    assert actual.shape == images.shape
    assert actual.dtype == np.float32
    assert float(actual.min()) >= 0.0
    assert float(actual.max()) <= 1.0
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_production_frontend_and_assets_are_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    asset_paths = [
        path
        for path in response.text.split('"')
        if path.startswith("/assets/")
    ]
    assert asset_paths
    assert client.get(asset_paths[0]).status_code == 200
    assert client.get("/about").status_code == 200


def test_bootstrap_uses_saved_research_data_without_exposing_paths(client: TestClient) -> None:
    response = client.get("/api/bootstrap")
    assert response.status_code == 200
    data = response.json()

    assert len(data["test_labels"]) == 10000
    assert data["evaluation"]["num_test_images"] == 10000
    assert len(data["evaluation"]["per_digit"]) == 10
    assert len(data["experiments"]["sweep_results"]) == 8
    assert len(data["experiments"]["regime_results"]) == 12
    serialized = json.dumps(data)
    assert str(PROJECT_ROOT) not in serialized
    assert "model_path" not in serialized
    assert "loss_plot_path" not in serialized


def test_reconstruction_returns_valid_images_and_metrics(client: TestClient) -> None:
    response = client.post(
        "/api/reconstruct",
        json={"index": 0, "sigma": 0.4, "digit_filter": None},
    )
    assert response.status_code == 200
    result = response.json()

    assert result["index"] == 0
    assert result["sigma"] == pytest.approx(0.4)
    for key in ("original", "noisy", "reconstructed", "residual"):
        pixels = decode_png(result[key])
        assert pixels.shape[:2] == (28, 28)
        assert pixels.min() >= 0
        assert pixels.max() <= 255
    assert set(result["reconstructed_metrics"]) == {"mse", "psnr", "ssim"}
    assert result["reconstructed_metrics"]["mse"] < result["noisy_metrics"]["mse"]


def test_api_validates_requests_and_keeps_spa_fallback_separate(client: TestClient) -> None:
    invalid_reconstruction = client.post(
        "/api/reconstruct",
        json={"index": 0, "sigma": 1.5},
    )
    assert invalid_reconstruction.status_code == 422

    invalid_training = client.post("/api/training", json={"epochs": 0})
    assert invalid_training.status_code == 422

    missing_job = client.get("/api/training/not-a-job")
    assert missing_job.status_code == 404

    unknown_api_path = client.get("/api/not-a-route")
    assert unknown_api_path.status_code == 404


def test_training_job_endpoint_reports_progress_and_completion(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed = threading.Event()
    allow_training_to_finish = threading.Event()
    cached_model = get_model()

    def fake_training(**kwargs):
        if not allow_training_to_finish.wait(timeout=5):
            raise TimeoutError("Test did not release the training job.")
        kwargs["progress_fn"](1, kwargs["epochs"], {"loss": 0.08, "val_loss": 0.07})
        completed.set()
        return {
            "epochs_completed": 1,
            "training_time_seconds": 0.1,
            "best_val_loss": 0.07,
        }

    monkeypatch.setattr(train_module, "train_denoising_autoencoder", fake_training)
    response = client.post(
        "/api/training",
        json={"epochs": 1, "train_samples": 10000},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    inference_responses = []
    inference_started = threading.Event()

    def request_inference() -> None:
        inference_started.set()
        inference_responses.append(
            client.post(
                "/api/reconstruct",
                json={"index": 0, "sigma": 0.4, "digit_filter": None},
            )
        )

    inference_thread = threading.Thread(
        target=request_inference
    )
    inference_thread.start()
    try:
        assert inference_started.wait(timeout=5)
        time.sleep(0.05)
        assert inference_thread.is_alive()
        competing_training = client.post(
            "/api/training",
            json={"epochs": 1, "train_samples": 10000},
        )
        assert competing_training.status_code == 409
    finally:
        allow_training_to_finish.set()
    inference_thread.join(timeout=5)
    assert not inference_thread.is_alive()
    assert inference_responses[0].status_code == 200

    deadline = time.monotonic() + 5
    job = client.get(f"/api/training/{job_id}")
    while job.json()["status"] != "completed" and time.monotonic() < deadline:
        time.sleep(0.01)
        job = client.get(f"/api/training/{job_id}")
    assert completed.is_set()
    assert job.status_code == 200
    assert job.json()["status"] == "completed"
    assert job.json()["progress_history"] == [
        {"epoch": 1, "training": 0.08, "validation": 0.07}
    ]
    reloaded_model = get_model()
    assert reloaded_model is not cached_model
    assert get_model() is reloaded_model
    assert _predict(np.zeros((1, 28, 28, 1), dtype=np.float32)).shape == (1, 28, 28, 1)


def test_training_disabled_on_render_preserves_model_and_inference(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.delenv("ALLOW_TRAINING", raising=False)

    bootstrap_response = client.get("/api/bootstrap")
    assert bootstrap_response.status_code == 200
    bootstrap_data = bootstrap_response.json()
    assert bootstrap_data["training_enabled"] is False
    assert bootstrap_data["training_notice"]

    training_response = client.post(
        "/api/training",
        json={"epochs": 8, "train_samples": 27000},
    )
    assert training_response.status_code == 503
    assert "disabled" in training_response.json()["detail"].lower()

    health_response = client.get("/api/health")
    assert health_response.status_code == 200
    assert health_response.json()["model_loaded"] is True

    reconstruct_response = client.post(
        "/api/reconstruct",
        json={"index": 0, "sigma": 0.4, "digit_filter": None},
    )
    assert reconstruct_response.status_code == 200
    assert reconstruct_response.json()["index"] == 0

    monkeypatch.setenv("ALLOW_TRAINING", "false")
    explicit_disabled = client.post("/api/training", json={"epochs": 1, "train_samples": 10000})
    assert explicit_disabled.status_code == 503


def test_performance_distributions_returns_compact_histograms(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import backend.main as backend_main

    backend_main._performance_distributions.cache_clear()

    def fail_if_live_predict_called(_images: np.ndarray) -> np.ndarray:
        raise AssertionError("Default 2000-sample distributions should reuse saved results without live inference.")

    monkeypatch.setattr(backend_main, "_predict", fail_if_live_predict_called)
    saved_response = client.get("/api/performance/distributions")
    assert saved_response.status_code == 200
    saved_payload = saved_response.json()
    assert saved_payload["sample_count"] == 2000
    assert set(saved_payload["histograms"]) == {"mse", "psnr", "ssim"}
    for metric in ("mse", "psnr", "ssim"):
        bins = saved_payload["histograms"][metric]
        assert len(bins) == 36
        assert sum(row["Noisy input"] for row in bins) == 2000
        assert sum(row["AI reconstructed"] for row in bins) == 2000

    monkeypatch.undo()
    backend_main._performance_distributions.cache_clear()
    response = client.get("/api/performance/distributions?sample_limit=64")
    assert response.status_code == 200
    payload = response.json()
    assert payload["sample_count"] == 64
    assert set(payload["histograms"]) == {"mse", "psnr", "ssim"}
    for metric in ("mse", "psnr", "ssim"):
        bins = payload["histograms"][metric]
        assert len(bins) == 36
        assert sum(row["Noisy input"] for row in bins) == 64
        assert sum(row["AI reconstructed"] for row in bins) == 64
