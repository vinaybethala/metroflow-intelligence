"""
Fast artifact loader, cache invalidation validator, and research export bundle helper.
Designed to be imported by Django WITHOUT importing TensorFlow.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import (
    DEFAULT_DATASET_PATH,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    compute_file_sha256,
)


def is_cache_valid(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict:
    """
    Verify that saved experiment results exist and match the active dataset SHA-256.
    """
    meta_path = EXPERIMENTS_DIR / "experiment_metadata.json"
    res_path = EXPERIMENTS_DIR / "research_results.json"
    if not meta_path.exists() or not res_path.exists():
        return {"valid": False, "reason": "No evaluated experiment artifacts found."}

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        current_sha = compute_file_sha256(Path(dataset_path))
        saved_sha = meta.get("dataset_sha256", "")
        if current_sha != saved_sha:
            return {
                "valid": False,
                "reason": "Dataset fingerprint changed since last evaluation.",
                "current_sha256": current_sha,
                "saved_sha256": saved_sha,
            }
        return {
            "valid": True,
            "experiment_id": meta.get("experiment_id"),
            "created_utc": meta.get("created_utc"),
            "dataset_sha256": saved_sha,
        }
    except Exception as exc:
        return {"valid": False, "reason": f"Metadata validation failed: {exc}"}


@lru_cache(maxsize=4)
def _load_json_cached(path_str: str, mtime_ns: int) -> Dict:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_artifact(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    stat = path.stat()
    return _load_json_cached(str(path), stat.st_mtime_ns)


def load_experiment_bundle(dataset_path: Path = DEFAULT_DATASET_PATH) -> Dict:
    """
    Loads cached dataset summary, research results, tuning results, ablation results,
    and sample test predictions in milliseconds without loading TensorFlow.
    """
    cache_status = is_cache_valid(dataset_path)
    dataset_summary = load_json_artifact(REPORTS_DIR / "dataset_summary.json")
    dataset_validation = load_json_artifact(REPORTS_DIR / "dataset_validation.json")
    research_results = load_json_artifact(EXPERIMENTS_DIR / "research_results.json")
    ablation_results = load_json_artifact(EXPERIMENTS_DIR / "ablation_results.json")
    tuning_results = load_json_artifact(EXPERIMENTS_DIR / "tuning_results.json")

    available_figures: Dict[str, str] = {}
    if FIGURES_DIR.exists():
        for p in FIGURES_DIR.glob("*.png"):
            available_figures[p.stem] = p.name

    return {
        "cache_status": cache_status,
        "dataset_summary": dataset_summary,
        "dataset_validation": dataset_validation,
        "research_results": research_results,
        "ablation_results": ablation_results,
        "tuning_results": tuning_results,
        "available_figures": available_figures,
    }


def load_predictions_slice(limit: int = 25, offset: int = 0) -> List[Dict]:
    pred_path = EXPERIMENTS_DIR / "predictions.csv"
    if not pred_path.exists():
        return []
    df = pd.read_csv(pred_path)
    sub = df.iloc[offset : offset + limit]
    return sub.to_dict(orient="records")


def get_exportable_files() -> Dict[str, Path]:
    """Map download keys to genuine verified export artifact paths."""
    candidates = {
        "research_results.csv": EXPERIMENTS_DIR / "research_results.csv",
        "research_results.json": EXPERIMENTS_DIR / "research_results.json",
        "experiment_metadata.json": EXPERIMENTS_DIR / "experiment_metadata.json",
        "predictions.csv": EXPERIMENTS_DIR / "predictions.csv",
        "ablation_results.csv": EXPERIMENTS_DIR / "ablation_results.csv",
        "model_comparison.csv": EXPERIMENTS_DIR / "model_comparison.csv",
        "per_seed_results.csv": EXPERIMENTS_DIR / "per_seed_results.csv",
        "tuning_results.csv": EXPERIMENTS_DIR / "tuning_results.csv",
        "dataset_summary.json": REPORTS_DIR / "dataset_summary.json",
        "dataset_validation.json": REPORTS_DIR / "dataset_validation.json",
    }
    return {k: v for k, v in candidates.items() if v.exists()}
