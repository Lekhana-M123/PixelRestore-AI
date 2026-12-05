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

from backend import main as backend_main
from backend.main import PROJECT_ROOT, app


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

    def fake_training(**kwargs):
        kwargs["progress_fn"](1, kwargs["epochs"], {"loss": 0.08, "val_loss": 0.07})
        completed.set()
        return {
            "epochs_completed": 1,
            "training_time_seconds": 0.1,
            "best_val_loss": 0.07,
        }

    monkeypatch.setattr(backend_main, "train_denoising_autoencoder", fake_training)
    response = client.post(
        "/api/training",
        json={"epochs": 1, "train_samples": 10000},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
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
