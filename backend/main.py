"""CPU-only FastAPI application serving PixelRestore's React frontend and model API."""

from __future__ import annotations

import base64
import gc
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from functools import lru_cache, wraps
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Literal, ParamSpec, TypeVar
from uuid import uuid4

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from PIL import Image

from src.dataset import (
    MNIST_CACHE_PATH,
    add_gaussian_noise,
    get_dataset_summary,
    load_test_split,
    resolve_test_index,
)
from src.evaluate import compute_dataset_metrics, compute_single_image_metrics
from src.model import DEFAULT_MODEL_PATH, get_architecture_table, load_autoencoder
from src.utils import (
    DEFAULT_NOISE_FACTOR,
    DEFAULT_SEED,
    MODELS_DIR,
    RESULTS_DIR,
    load_json,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
DEFAULT_HISTORY_PATH = MODELS_DIR / "training_history.json"
DEFAULT_LOSS_PLOT_PATH = RESULTS_DIR / "training_loss_curve.png"
DEFAULT_DISTRIBUTIONS_PATH = RESULTS_DIR / "metric_distributions.json"
DEFAULT_DISTRIBUTIONS_SAMPLE_LIMIT = 2000
MODEL_EXECUTION_LOCK = threading.RLock()
TEST_SPLIT_LOAD_LOCK = threading.Lock()
DISTRIBUTIONS_LOCK = threading.Lock()
TRAINING_STATE_LOCK = threading.Lock()
TRAINING_JOBS: dict[str, dict[str, Any]] = {}
ACTIVE_TRAINING_JOB: str | None = None
MAX_TRAINING_JOB_RECORDS = 8
INFERENCE_BATCH_SIZE = 128
TRAINING_DISABLED_MESSAGE = (
    "Interactive model training is disabled on this deployment to prevent out-of-memory "
    "restarts and keep inference responsive. The pre-trained CDAE model and saved evaluation "
    "results remain active; run custom training locally with `python -m src.train`."
)
P = ParamSpec("P")
R = TypeVar("R")


def _is_training_enabled() -> bool:
    explicit = os.getenv("ALLOW_TRAINING")
    if explicit is not None:
        return explicit.strip().lower() in {"1", "true", "yes", "on"}
    render_flag = os.getenv("RENDER", "").strip().lower()
    if render_flag in {"1", "true", "yes"}:
        return False
    return True


class ReconstructionRequest(BaseModel):
    index: int = Field(ge=0, le=9999)
    sigma: float = Field(ge=0.0, le=1.0)
    digit_filter: int | None = Field(default=None, ge=0, le=9)


class BatchReconstructionRequest(BaseModel):
    indices: list[int] = Field(min_length=1, max_length=10)
    sigma: float = Field(ge=0.1, le=0.9)


class TrainingRequest(BaseModel):
    epochs: int = Field(default=8, ge=1, le=50)
    batch_size: Literal[64, 128, 256] = 128
    learning_rate: Literal[0.0001, 0.0005, 0.001, 0.002] = 0.001
    noise_factor: float = Field(default=0.4, ge=0.1, le=0.8)
    train_samples: Literal[54000, 27000, 10000] = 27000
    overwrite_default: bool = False


@lru_cache(maxsize=1)
def _load_model_for_checkpoint(modified_ns: int) -> Any:
    _ = modified_ns
    return load_autoencoder(DEFAULT_MODEL_PATH)


def get_model() -> Any:
    if not DEFAULT_MODEL_PATH.is_file():
        raise FileNotFoundError("The trained model checkpoint is unavailable.")
    return _load_model_for_checkpoint(DEFAULT_MODEL_PATH.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _load_test_split() -> tuple[np.ndarray, np.ndarray]:
    return load_test_split()


def get_test_split() -> tuple[np.ndarray, np.ndarray]:
    with TEST_SPLIT_LOAD_LOCK:
        return _load_test_split()


def _serialize_model_operation(function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        with MODEL_EXECUTION_LOCK:
            return function(*args, **kwargs)

    return wrapped


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        logger.error("Required JSON artifact is missing: %s", path)
        raise HTTPException(status_code=503, detail="A required project data artifact is unavailable.")
    return load_json(path)


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        logger.error("Required CSV artifact is missing: %s", path)
        raise HTTPException(status_code=503, detail="A required project data artifact is unavailable.")
    frame = pd.read_csv(path)
    return json.loads(frame.to_json(orient="records"))


def _metric_values(values: dict[str, float]) -> dict[str, float | None]:
    return {
        name: float(value) if np.isfinite(value) else None
        for name, value in values.items()
    }


def _png_data_uri(image: np.ndarray, residual: bool = False) -> str:
    clipped = np.clip(np.squeeze(image), 0.0, 1.0)
    if residual:
        normalized = np.clip(clipped / 0.5, 0.0, 1.0)
        red = np.interp(normalized, [0.0, 0.35, 0.75, 1.0], [15.0, 131.0, 229.0, 255.0]).astype(np.uint8)
        green = np.interp(normalized, [0.0, 0.35, 0.75, 1.0], [23.0, 185.0, 107.0, 225.0]).astype(np.uint8)
        blue = np.interp(normalized, [0.0, 0.35, 0.75, 1.0], [42.0, 213.0, 93.0, 210.0]).astype(np.uint8)
        output = Image.fromarray(np.stack([red, green, blue], axis=-1))
    else:
        output = Image.fromarray(np.rint(clipped * 255.0).astype(np.uint8))

    buffer = BytesIO()
    output.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _predict(images: np.ndarray) -> np.ndarray:
    with MODEL_EXECUTION_LOCK:
        predictions = get_model().predict(
            images,
            batch_size=INFERENCE_BATCH_SIZE,
            verbose=0,
        )
        np.clip(predictions, 0.0, 1.0, out=predictions)
        return predictions.astype(np.float32, copy=False)


def _serialize_reconstruction(
    clean: np.ndarray,
    noisy: np.ndarray,
    restored: np.ndarray,
    index: int,
    digit: int,
    sigma: float,
) -> dict[str, Any]:
    clean_2d = np.squeeze(clean)
    noisy_2d = np.squeeze(noisy)
    restored_2d = np.squeeze(restored)
    residual = np.abs(clean_2d - restored_2d)
    return {
        "index": int(index),
        "digit": int(digit),
        "sigma": float(sigma),
        "original": _png_data_uri(clean_2d),
        "noisy": _png_data_uri(noisy_2d),
        "reconstructed": _png_data_uri(restored_2d),
        "residual": _png_data_uri(residual, residual=True),
        "noisy_metrics": _metric_values(compute_single_image_metrics(clean_2d, noisy_2d)),
        "reconstructed_metrics": _metric_values(compute_single_image_metrics(clean_2d, restored_2d)),
    }


def _evaluation_data() -> dict[str, Any]:
    result = _read_json(RESULTS_DIR / "test_evaluation_metrics.json")
    return {
        "noise_factor": result["noise_factor"],
        "seed": result["seed"],
        "num_test_images": result["num_test_images"],
        "noisy_baseline": result["noisy_baseline"],
        "reconstructed": result["reconstructed"],
        "improvement": result["improvement"],
        "per_digit": _read_csv_records(RESULTS_DIR / "per_digit_metrics.csv"),
    }


def _experiment_data() -> dict[str, Any]:
    summary = _read_json(RESULTS_DIR / "experiments_summary.json")
    return {
        "noise_sweep_levels": summary["noise_sweep_levels"],
        "num_test_images_sweep": summary["num_test_images_sweep"],
        "num_test_images_regime": summary["num_test_images_regime"],
        "sweep_results": _read_csv_records(RESULTS_DIR / "noise_level_metrics.csv"),
        "regime_results": _read_csv_records(RESULTS_DIR / "training_intensity_comparison.csv"),
    }


def _model_status() -> dict[str, Any]:
    model = get_model()
    history = _read_json(DEFAULT_HISTORY_PATH)
    history.pop("model_path", None)
    history.pop("loss_plot_path", None)
    return {
        "loaded": True,
        "parameters": int(model.count_params()),
        "layer_count": len(model.layers),
        "checkpoint_size_mb": DEFAULT_MODEL_PATH.stat().st_size / (1024 * 1024),
        "input_shape": [None, 28, 28, 1],
        "output_shape": [None, 28, 28, 1],
        "architecture": get_architecture_table(model),
        "training": history,
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        gpu_devices = tf.config.list_physical_devices("GPU")
        if gpu_devices:
            raise RuntimeError("CPU-only execution was requested, but TensorFlow exposed GPU devices.")
        get_model()
        logger.info("PixelRestore API started with TensorFlow CPU execution.")
    except Exception:
        logger.exception("PixelRestore API startup failed.")
        raise
    yield


app = FastAPI(
    title="PixelRestore AI API",
    description="CPU inference and research-data API for PixelRestore AI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled API error for %s %s",
        request.method,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(status_code=500, content={"detail": "The request failed unexpectedly."})


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _load_model_for_checkpoint.cache_info().currsize > 0,
        "execution_device": "CPU",
    }


@app.get("/api/model/status")
@_serialize_model_operation
def model_status() -> dict[str, Any]:
    try:
        return _model_status()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unable to report model status.")
        raise HTTPException(status_code=503, detail="The trained model is unavailable.") from exc


@app.get("/api/bootstrap")
@_serialize_model_operation
def bootstrap() -> dict[str, Any]:
    _, labels = get_test_split()
    training_enabled = _is_training_enabled()
    return {
        "model": _model_status(),
        "evaluation": _evaluation_data(),
        "experiments": _experiment_data(),
        "test_labels": labels.tolist(),
        "training_enabled": training_enabled,
        "training_notice": None if training_enabled else TRAINING_DISABLED_MESSAGE,
        "assets": {
            "dataset_cached": MNIST_CACHE_PATH.is_file(),
            "comparison_models": all(
                (MODELS_DIR / filename).is_file()
                for filename in ("dae_sigma_02.keras", "dae_sigma_06.keras")
            ),
            "evaluation": (RESULTS_DIR / "test_evaluation_metrics.json").is_file(),
        },
    }


@app.get("/api/dataset/summary")
@_serialize_model_operation
def dataset_summary() -> dict[str, int | float | str]:
    try:
        return get_dataset_summary()
    except Exception as exc:
        logger.exception("Unable to calculate dataset summary.")
        raise HTTPException(status_code=503, detail="The dataset summary is unavailable.") from exc


@app.post("/api/reconstruct")
@_serialize_model_operation
def reconstruct(request: ReconstructionRequest) -> dict[str, Any]:
    clean_images, labels = get_test_split()
    try:
        index = resolve_test_index(request.index, labels, request.digit_filter)
    except (IndexError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    clean = clean_images[index : index + 1]
    noisy = add_gaussian_noise(
        clean,
        noise_factor=request.sigma,
        seed=DEFAULT_SEED + index,
    )
    restored = _predict(noisy)
    return _serialize_reconstruction(
        clean,
        noisy,
        restored,
        index=index,
        digit=int(labels[index]),
        sigma=request.sigma,
    )


@app.post("/api/reconstruct/batch")
@_serialize_model_operation
def reconstruct_batch(request: BatchReconstructionRequest) -> dict[str, Any]:
    if any(index < 0 or index >= 10000 for index in request.indices):
        raise HTTPException(status_code=422, detail="Every index must be between 0 and 9999.")

    clean_images, labels = get_test_split()
    clean_batch = clean_images[request.indices]
    noisy_batch = add_gaussian_noise(
        clean_batch,
        noise_factor=request.sigma,
        seed=DEFAULT_SEED + 50,
    )
    restored_batch = _predict(noisy_batch)
    results = [
        _serialize_reconstruction(
            clean_batch[position],
            noisy_batch[position],
            restored_batch[position],
            index=index,
            digit=int(labels[index]),
            sigma=request.sigma,
        )
        for position, index in enumerate(request.indices)
    ]
    return {"results": results}


@app.get("/api/experiments/progression")
@_serialize_model_operation
def experiment_progression(digit: int = Query(ge=0, le=9)) -> dict[str, Any]:
    clean_images, labels = get_test_split()
    matching = np.flatnonzero(labels == digit)
    if matching.size == 0:
        raise HTTPException(status_code=404, detail="No test examples exist for that digit.")

    index = int(matching[0])
    clean = clean_images[index : index + 1]
    sigmas = [float(value) for value in _experiment_data()["noise_sweep_levels"]]
    noisy_batch = np.concatenate(
        [
            add_gaussian_noise(
                clean,
                noise_factor=sigma,
                seed=DEFAULT_SEED + int(sigma * 1000),
            )
            for sigma in sigmas
        ],
        axis=0,
    )
    restored_batch = _predict(noisy_batch)
    return {
        "index": index,
        "digit": digit,
        "clean": _png_data_uri(clean[0]),
        "samples": [
            _serialize_reconstruction(
                clean[0],
                noisy_batch[position],
                restored_batch[position],
                index=index,
                digit=digit,
                sigma=sigma,
            )
            for position, sigma in enumerate(sigmas)
        ],
    }


def _build_histogram_bins(
    noisy_vals: np.ndarray,
    restored_vals: np.ndarray,
    bins: int = 36,
) -> list[dict[str, float | int]]:
    noisy_finite = noisy_vals[np.isfinite(noisy_vals)]
    restored_finite = restored_vals[np.isfinite(restored_vals)]
    if noisy_finite.size == 0 and restored_finite.size == 0:
        return []

    minimum = float(
        min(
            noisy_finite.min() if noisy_finite.size else np.inf,
            restored_finite.min() if restored_finite.size else np.inf,
        )
    )
    maximum = float(
        max(
            noisy_finite.max() if noisy_finite.size else -np.inf,
            restored_finite.max() if restored_finite.size else -np.inf,
        )
    )
    if minimum == maximum:
        minimum -= 0.5
        maximum += 0.5

    width = (maximum - minimum) / bins
    noisy_counts = [0] * bins
    restored_counts = [0] * bins
    for value in noisy_finite:
        bucket = min(bins - 1, int((float(value) - minimum) / width))
        noisy_counts[bucket] += 1
    for value in restored_finite:
        bucket = min(bins - 1, int((float(value) - minimum) / width))
        restored_counts[bucket] += 1

    return [
        {
            "range": minimum + (index + 0.5) * width,
            "Noisy input": noisy_counts[index],
            "AI reconstructed": restored_counts[index],
        }
        for index in range(bins)
    ]


@lru_cache(maxsize=1)
def _performance_distributions(sample_limit: int) -> dict[str, Any]:
    if (
        sample_limit == DEFAULT_DISTRIBUTIONS_SAMPLE_LIMIT
        and DEFAULT_DISTRIBUTIONS_PATH.is_file()
    ):
        try:
            saved = load_json(DEFAULT_DISTRIBUTIONS_PATH)
            histograms = saved.get("histograms")
            if (
                saved.get("sample_count") == sample_limit
                and isinstance(histograms, dict)
                and set(histograms) == {"mse", "psnr", "ssim"}
            ):
                return {
                    "sample_count": int(saved["sample_count"]),
                    "histograms": histograms,
                }
        except Exception:
            logger.warning(
                "Saved metric distributions artifact could not be read; falling back to live calculation.",
                exc_info=True,
            )

    clean_images, _ = get_test_split()
    clean = clean_images[:sample_limit]
    noisy = add_gaussian_noise(
        clean,
        noise_factor=DEFAULT_NOISE_FACTOR,
        seed=DEFAULT_SEED + 303,
    )

    noisy_metrics: dict[str, list[np.ndarray]] = {"mse": [], "psnr": [], "ssim": []}
    restored_metrics: dict[str, list[np.ndarray]] = {"mse": [], "psnr": [], "ssim": []}
    for start in range(0, len(clean), INFERENCE_BATCH_SIZE):
        end = min(start + INFERENCE_BATCH_SIZE, len(clean))
        clean_chunk = clean[start:end]
        noisy_chunk = noisy[start:end]
        restored_chunk = _predict(noisy_chunk)
        _, noisy_chunk_vals = compute_dataset_metrics(clean_chunk, noisy_chunk)
        _, restored_chunk_vals = compute_dataset_metrics(clean_chunk, restored_chunk)
        for metric in ("mse", "psnr", "ssim"):
            noisy_metrics[metric].append(noisy_chunk_vals[metric])
            restored_metrics[metric].append(restored_chunk_vals[metric])
        del restored_chunk

    histograms = {
        metric: _build_histogram_bins(
            np.concatenate(noisy_metrics[metric]),
            np.concatenate(restored_metrics[metric]),
            bins=36,
        )
        for metric in ("mse", "psnr", "ssim")
    }
    del noisy, noisy_metrics, restored_metrics
    gc.collect()
    return {
        "sample_count": len(clean),
        "histograms": histograms,
    }


@app.get("/api/performance/distributions")
def performance_distributions(
    sample_limit: int = Query(default=2000, ge=1, le=2000),
) -> dict[str, Any]:
    with DISTRIBUTIONS_LOCK:
        return _performance_distributions(sample_limit)


def _update_training_job(job_id: str, **updates: Any) -> None:
    with TRAINING_STATE_LOCK:
        job = TRAINING_JOBS.get(job_id)
        if job is not None:
            job.update(updates)


def _run_training_job(job_id: str, request: TrainingRequest) -> None:
    global ACTIVE_TRAINING_JOB
    from src.train import train_denoising_autoencoder

    def report_progress(epoch: int, total_epochs: int, logs: dict[str, float]) -> None:
        with TRAINING_STATE_LOCK:
            job = TRAINING_JOBS.get(job_id)
            if job is not None:
                job.setdefault("progress_history", []).append(
                    {
                        "epoch": epoch,
                        "training": logs.get("loss"),
                        "validation": logs.get("val_loss"),
                    }
                )
                job.update(
                    epoch=epoch,
                    total_epochs=total_epochs,
                    progress=epoch / max(total_epochs, 1),
                    logs=logs,
                )

    save_path = (
        DEFAULT_MODEL_PATH
        if request.overwrite_default
        else MODELS_DIR / "custom_trained_autoencoder.keras"
    )
    history_path = (
        DEFAULT_HISTORY_PATH
        if request.overwrite_default
        else MODELS_DIR / "custom_training_history.json"
    )
    loss_plot_path = (
        DEFAULT_LOSS_PLOT_PATH
        if request.overwrite_default
        else RESULTS_DIR / "custom_training_loss_curve.png"
    )

    try:
        _update_training_job(job_id, status="running")
        with MODEL_EXECUTION_LOCK:
            _load_model_for_checkpoint.cache_clear()
            try:
                record = train_denoising_autoencoder(
                    epochs=request.epochs,
                    batch_size=request.batch_size,
                    learning_rate=request.learning_rate,
                    noise_factor=request.noise_factor,
                    seed=DEFAULT_SEED,
                    max_train_samples=request.train_samples,
                    model_save_path=save_path,
                    history_save_path=history_path,
                    loss_plot_path=loss_plot_path,
                    progress_fn=report_progress,
                    verbose=0,
                )
                if request.overwrite_default:
                    _performance_distributions.cache_clear()
                    if DEFAULT_DISTRIBUTIONS_PATH.is_file():
                        DEFAULT_DISTRIBUTIONS_PATH.unlink()
            finally:
                tf.keras.backend.clear_session()
                gc.collect()
                get_model()
        _update_training_job(
            job_id,
            status="completed",
            progress=1.0,
            result={
                "epochs_completed": record["epochs_completed"],
                "training_time_seconds": record["training_time_seconds"],
                "best_val_loss": record["best_val_loss"],
            },
        )
    except Exception:
        logger.exception("Training job %s failed.", job_id)
        _update_training_job(
            job_id,
            status="failed",
            error="Training failed; the server log contains the error details.",
        )
    finally:
        with TRAINING_STATE_LOCK:
            if ACTIVE_TRAINING_JOB == job_id:
                ACTIVE_TRAINING_JOB = None


@app.post("/api/training", status_code=202)
def start_training(request: TrainingRequest) -> dict[str, str]:
    global ACTIVE_TRAINING_JOB
    if not _is_training_enabled():
        raise HTTPException(status_code=503, detail=TRAINING_DISABLED_MESSAGE)
    job_id = uuid4().hex
    with TRAINING_STATE_LOCK:
        if ACTIVE_TRAINING_JOB is not None:
            raise HTTPException(status_code=409, detail="A training job is already running.")
        while len(TRAINING_JOBS) >= MAX_TRAINING_JOB_RECORDS:
            oldest_job_id = next(iter(TRAINING_JOBS))
            if TRAINING_JOBS[oldest_job_id]["status"] in {"queued", "running"}:
                raise HTTPException(status_code=503, detail="Training job capacity is temporarily unavailable.")
            del TRAINING_JOBS[oldest_job_id]
        ACTIVE_TRAINING_JOB = job_id
        TRAINING_JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "progress": 0.0,
            "epoch": 0,
            "total_epochs": request.epochs,
            "progress_history": [],
        }

    thread = threading.Thread(
        target=_run_training_job,
        args=(job_id, request),
        name=f"pixelrestore-training-{job_id[:8]}",
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/training/{job_id}")
def training_status(job_id: str) -> dict[str, Any]:
    with TRAINING_STATE_LOCK:
        job = TRAINING_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Training job was not found.")
        return dict(job)


@app.get("/", include_in_schema=False)
def frontend_index() -> FileResponse:
    index_path = FRONTEND_DIST / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=503, detail="The production frontend has not been built.")
    return FileResponse(index_path)


@app.get("/{full_path:path}", include_in_schema=False)
def frontend_assets(full_path: str) -> FileResponse:
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    root = FRONTEND_DIST.resolve()
    candidate = (root / full_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise HTTPException(status_code=404, detail="File not found.")
    if candidate.is_file():
        return FileResponse(candidate)
    index_path = root / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    raise HTTPException(status_code=503, detail="The production frontend has not been built.")
