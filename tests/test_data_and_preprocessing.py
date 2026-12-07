"""
Unit tests for dataset loading, validation, deduplication, and leak-free preprocessing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.config import DEFAULT_DATASET_PATH
from metroflow.data import (
    compute_chronological_split_boundaries,
    prepare_canonical_hourly_dataframe,
    validate_dataset,
)
from metroflow.preprocessing import MetroPreprocessor


def test_dataset_validation_report_integrity():
    report = validate_dataset(DEFAULT_DATASET_PATH)
    assert report["raw_row_count"] == 33750
    assert report["raw_column_count"] == 15
    assert report["unique_timestamp_count"] == 28589
    assert report["duplicate_timestamp_target_conflicts"] == 0
    assert ["visibility_in_miles", "dew_point"] in report["identical_column_pairs"]
    assert report["od_station_verification"]["supports_station_level_od_forecasting"] is False


def test_canonical_deduplication_and_holiday_propagation():
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    assert len(canonical) == 28589
    assert canonical["date_time"].is_monotonic_increasing
    assert canonical["date_time"].is_unique
    assert "dew_point" not in canonical.columns

    # Thanksgiving 2012-11-22 should have is_holiday_flag=1 across all hours on that date
    thanksgiving = canonical[canonical["date_time"].dt.date == pd.Timestamp("2012-11-22").date()]
    assert len(thanksgiving) > 1
    assert (thanksgiving["is_holiday_flag"] == 1).all()


def test_preprocessor_fits_only_on_train_and_handles_anomalies():
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    bounds = compute_chronological_split_boundaries(canonical)
    train_df = canonical[canonical["date_time"] <= bounds["train_end_ts"]].copy()
    val_df = canonical[
        (canonical["date_time"] >= bounds["val_start_ts"])
        & (canonical["date_time"] < bounds["test_start_ts"])
    ].copy()

    prep = MetroPreprocessor().fit(train_df)
    # Train rain max (excluding outliers) is 55.63; Val contains 9831.3 sensor spike
    assert prep.train_rain_cap_ < 100.0
    assert prep.train_temp_median_ > 250.0

    val_transformed = prep.transform(val_df)
    assert val_transformed["rain_p_h"].max() <= prep.train_rain_cap_
    assert val_transformed["temperature"].min() >= 150.0
    assert not val_transformed.isna().any().any()
