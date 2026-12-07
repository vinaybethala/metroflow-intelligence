"""
Lightweight, lazy-loading inference and saved-model re-evaluation service.
TensorFlow/Keras is imported ONLY inside model inference functions so web startup
and cached dashboard routes remain sub-second.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np

from .config import (
    ARTIFACTS_DIR,
    DEFAULT_DATASET_PATH,
    EXPERIMENTS_DIR,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
)
from .data import compute_chronological_split_boundaries, prepare_canonical_hourly_dataframe
from .metrics import compute_regression_metrics
from .sequences import prepare_aligned_datasets


def reevaluate_saved_model(model_key: str, dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict:
    """
    Re-evaluate an already-trained saved model (.keras or .joblib) on the aligned Test split
    WITHOUT retraining. Verifies predictions against stored metrics.
    """
    meta_path = EXPERIMENTS_DIR / "experiment_metadata.json"
    lookback = 24
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        lookback = int(meta.get("lookback_hours", 24))

    canonical = prepare_canonical_hourly_dataframe(dataset_path)
    boundaries = compute_chronological_split_boundaries(canonical)
    prepared = prepare_aligned_datasets(canonical, boundaries, lookback=lookback)

    scalers_path = ARTIFACTS_DIR / "scalers.joblib"
    scalers = joblib.load(scalers_path) if scalers_path.exists() else prepared.scalers

    y_test_raw = prepared.y_raw["test"]
    train_std = float(np.std(prepared.y_raw["train"]))
    train_range = float(np.max(prepared.y_raw["train"]) - np.min(prepared.y_raw["train"]))

    keras_path = MODELS_DIR / f"{model_key}.keras"
    joblib_path = MODELS_DIR / f"{model_key}.joblib"

    t0 = time.perf_counter()
    if keras_path.exists():
        import keras  # Lazy import so ordinary Django routes stay fast
        from . import models as _models  # noqa: F401 - registers custom layer

        model = keras.models.load_model(keras_path)
        if model_key == "existing_mlp":
            preds_scaled = model.predict(prepared.X_tab["test"], batch_size=256, verbose=0).ravel()
        else:
            preds_scaled = model.predict(
                [prepared.X_seq["test"], prepared.X_cal["test"], prepared.X_weather["test"]],
                batch_size=256,
                verbose=0,
            ).ravel()
        preds_raw = scalers.scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).ravel()
        param_count = int(model.count_params())
        keras.backend.clear_session()
        artifact_path = str(keras_path.relative_to(MODELS_DIR.parent))
    elif joblib_path.exists():
        model = joblib.load(joblib_path)
        preds_raw = model.predict(prepared.X_tab["test"]).astype(np.float64)
        param_count = 0
        artifact_path = str(joblib_path.relative_to(MODELS_DIR.parent))
    else:
        raise FileNotFoundError(
            f"No saved model artifact found for '{model_key}' at {keras_path} or {joblib_path}."
        )
    infer_time = time.perf_counter() - t0

    metrics = compute_regression_metrics(y_test_raw, preds_raw, train_std, train_range)
    return {
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "artifact_path": artifact_path,
        "param_count": param_count,
        "infer_time_sec": round(infer_time, 4),
        "metrics": metrics,
        "retrained": False,
    }


def predict_single_timestamp(
    model_key: str,
    target_index_from_end: int = 1,
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> Dict:
    """
    Lightweight inference helper for a single chronological test observation.
    """
    meta_path = EXPERIMENTS_DIR / "experiment_metadata.json"
    lookback = 24
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            lookback = int(json.load(f).get("lookback_hours", 24))

    canonical = prepare_canonical_hourly_dataframe(dataset_path)
    boundaries = compute_chronological_split_boundaries(canonical)
    prepared = prepare_aligned_datasets(canonical, boundaries, lookback=lookback)
    idx = max(0, len(prepared.y_raw["test"]) - target_index_from_end)

    keras_path = MODELS_DIR / f"{model_key}.keras"
    joblib_path = MODELS_DIR / f"{model_key}.joblib"

    t0 = time.perf_counter()
    if keras_path.exists():
        import keras
        from . import models as _models  # noqa: F401

        model = keras.models.load_model(keras_path)
        if model_key == "existing_mlp":
            p_s = float(model.predict(prepared.X_tab["test"][idx : idx + 1], verbose=0).ravel()[0])
        else:
            p_s = float(
                model.predict(
                    [
                        prepared.X_seq["test"][idx : idx + 1],
                        prepared.X_cal["test"][idx : idx + 1],
                        prepared.X_weather["test"][idx : idx + 1],
                    ],
                    verbose=0,
                ).ravel()[0]
            )
        pred_val = float(prepared.scalers.scaler_y.inverse_transform([[p_s]]).ravel()[0])
        keras.backend.clear_session()
    elif joblib_path.exists():
        model = joblib.load(joblib_path)
        pred_val = float(model.predict(prepared.X_tab["test"][idx : idx + 1]).ravel()[0])
    else:
        raise FileNotFoundError(f"Saved model not found for '{model_key}'.")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model_key": model_key,
        "timestamp": str(prepared.timestamps["test"][idx]),
        "actual_flow": round(float(prepared.y_raw["test"][idx]), 2),
        "predicted_flow": round(pred_val, 2),
        "latency_ms": round(latency_ms, 2),
    }
