"""
Central configuration, paths, constants, and fingerprinting utilities for MetroFlow Intelligence.
"""
import hashlib
import json
import os
from pathlib import Path

# Project root is OriginDestination/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_DATASET_PATH = DATA_DIR / "passenger_flow.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Experiment Protocol Constants
EXPERIMENT_VERSION = "2.0.0-clean"
RANDOM_SEEDS = [42, 123, 2026, 7, 100]
PRIMARY_METRIC = "rmse"  # Mean test RMSE in original passenger-count units

SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

CANDIDATE_LOOKBACKS = [6, 12, 24, 48]
DEFAULT_LOOKBACK = 24
FORECAST_HORIZON = 1  # 1-hour-ahead forecasting
MAX_FFILL_GAP_HOURS = 3  # Causal input gap fill limit; targets are NEVER imputed

# Primary models displayed in main navigation + Extended Benchmarks
PRIMARY_MODEL_KEYS = [
    "existing_mlp",
    "affn_gru",
    "affn_lstm",
]

MODEL_DISPLAY_NAMES = {
    "historical_avg": "Historical Average (Hour-of-Week)",
    "persistence": "Persistence (t-1h)",
    "seasonal_naive_24": "Seasonal Naive (24h)",
    "seasonal_naive_168": "Seasonal Naive (168h)",
    "random_forest": "Random Forest Regressor",
    "xgboost": "XGBoost Regressor",
    "existing_mlp": "Existing MLP (Tuned Baseline)",
    "std_gru": "Standard GRU (Concatenation)",
    "std_lstm": "Standard LSTM (Concatenation)",
    "affn_gru": "Proposed AFFN-GRU (Attention Fusion)",
    "affn_lstm": "Extended AFFN-LSTM (Attention Fusion)",
    "affn_lstm_matched": "Extended AFFN-LSTM (Param-Matched)",
}


def ensure_directories() -> None:
    """Create standard output directories if missing."""
    for d in (ARTIFACTS_DIR, MODELS_DIR, EXPERIMENTS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA-256 fingerprint of a dataset or artifact file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_config_fingerprint(extra: dict = None) -> str:
    """Compute deterministic SHA-256 fingerprint of the experiment configuration."""
    payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "split_ratios": SPLIT_RATIOS,
        "random_seeds": RANDOM_SEEDS,
        "forecast_horizon": FORECAST_HORIZON,
        "max_ffill_gap_hours": MAX_FFILL_GAP_HOURS,
        "extra": extra or {},
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]
