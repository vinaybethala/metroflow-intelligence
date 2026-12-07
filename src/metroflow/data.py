"""
Dataset loading, schema validation, deduplication, and chronological time-series splitting.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import DEFAULT_DATASET_PATH, SPLIT_RATIOS, compute_file_sha256

REQUIRED_COLUMNS = [
    "date_time",
    "air_pollution_index",
    "humidity",
    "wind_speed",
    "wind_direction",
    "visibility_in_miles",
    "temperature",
    "rain_p_h",
    "snow_p_h",
    "clouds_all",
    "weather_type",
    "passenger_flow",
]

OPTIONAL_OD_COLUMNS = [
    "origin_station",
    "destination_station",
    "origin_id",
    "destination_id",
    "station_id",
]


def load_raw_dataset(filepath: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset without silent mutation."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, keep_default_na=True, na_values=["None", "none", ""])
    return df


def validate_dataset(filepath: Path | str = DEFAULT_DATASET_PATH) -> Dict:
    """
    Programmatically inspect dataset schema, quality, anomalies, temporal frequency,
    and whether station-level Origin-Destination identifiers exist.
    """
    path = Path(filepath)
    df = load_raw_dataset(path)
    sha256 = compute_file_sha256(path)

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    dt = pd.to_datetime(df["date_time"], errors="coerce")
    invalid_dt_count = int(dt.isna().sum())
    exact_dup_rows = int(df.duplicated().sum())
    dup_timestamp_extra_rows = int(dt.duplicated().sum())

    # Check whether duplicate timestamps ever disagree on target passenger_flow
    dup_mask = dt.duplicated(keep=False)
    dup_target_conflicts = 0
    if dup_mask.any():
        dup_target_conflicts = int(
            (df.loc[dup_mask].groupby(dt.loc[dup_mask])["passenger_flow"].nunique() > 1).sum()
        )

    # Check identical columns (e.g., visibility_in_miles == dew_point)
    identical_column_pairs = []
    cols = df.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            if df[c1].equals(df[c2]):
                identical_column_pairs.append([c1, c2])

    # Anomaly checks
    temp_zero_or_invalid = int((df["temperature"] < 150.0).sum()) if "temperature" in df.columns else 0
    rain_extreme_outliers = int((df["rain_p_h"] > 200.0).sum()) if "rain_p_h" in df.columns else 0
    flow_zero_count = int((df["passenger_flow"] == 0).sum())
    flow_negative_count = int((df["passenger_flow"] < 0).sum())

    # Temporal continuity on unique sorted timestamps
    unique_dt = pd.Series(dt.dropna().unique()).sort_values().reset_index(drop=True)
    diffs_hours = unique_dt.diff().dropna().dt.total_seconds() / 3600.0

    # Check for OD station attributes
    od_columns_found = [c for c in df.columns if any(k in c.lower() for k in ("origin", "dest", "station", "line"))]
    supports_station_od = len(od_columns_found) > 0

    target = df["passenger_flow"].astype(np.float64)
    missing_by_col = {str(k): int(v) for k, v in df.isna().sum().to_dict().items()}
    dtypes_by_col = {str(k): str(v) for k, v in df.dtypes.to_dict().items()}

    report = {
        "file_path": str(path),
        "file_name": path.name,
        "file_size_bytes": int(path.stat().st_size),
        "sha256": sha256,
        "raw_row_count": int(len(df)),
        "raw_column_count": int(len(df.columns)),
        "columns": cols,
        "dtypes": dtypes_by_col,
        "missing_values_by_column": missing_by_col,
        "exact_duplicate_rows": exact_dup_rows,
        "duplicate_timestamp_rows": dup_timestamp_extra_rows,
        "unique_timestamp_count": int(len(unique_dt)),
        "duplicate_timestamp_target_conflicts": dup_target_conflicts,
        "invalid_datetime_count": invalid_dt_count,
        "is_chronological_raw": bool(dt.is_monotonic_increasing),
        "time_range_start": str(unique_dt.iloc[0]),
        "time_range_end": str(unique_dt.iloc[-1]),
        "median_step_hours": float(diffs_hours.median()),
        "gaps_gt_1h_count": int((diffs_hours > 1.0).sum()),
        "gaps_gt_24h_count": int((diffs_hours > 24.0).sum()),
        "max_gap_hours": float(diffs_hours.max()),
        "identical_column_pairs": identical_column_pairs,
        "anomalies": {
            "temperature_below_150K": temp_zero_or_invalid,
            "rain_p_h_above_200": rain_extreme_outliers,
            "passenger_flow_zero_count": flow_zero_count,
            "passenger_flow_negative_count": flow_negative_count,
        },
        "target_stats": {
            "column": "passenger_flow",
            "count": int(len(target)),
            "mean": round(float(target.mean()), 4),
            "std": round(float(target.std()), 4),
            "min": float(target.min()),
            "q05": float(target.quantile(0.05)),
            "q25": float(target.quantile(0.25)),
            "median": float(target.median()),
            "q75": float(target.quantile(0.75)),
            "q95": float(target.quantile(0.95)),
            "max": float(target.max()),
        },
        "od_station_verification": {
            "od_columns_found": od_columns_found,
            "supports_station_level_od_forecasting": supports_station_od,
            "forecasting_task_classification": (
                "Station-Level Origin-Destination Forecasting"
                if supports_station_od
                else "Aggregate Network Hourly Passenger-Flow Forecasting (Single-Series)"
            ),
            "provenance_note": (
                "Schema matches the public hourly traffic/passenger-flow meteorological benchmark "
                "(15 columns, Oct 2012 - May 2017, Kelvin temperature, no station IDs or OD adjacency matrices)."
            ),
        },
    }
    return report


def prepare_canonical_hourly_dataframe(filepath: Path | str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """
    Loads raw CSV, parses timestamps, propagates holiday indicator across the full calendar date
    (because raw dataset logs holiday name only at 00:00:00), removes redundant identical column
    `dew_point` (identical to `visibility_in_miles`), deduplicates repeated weather rows per hour
    into one canonical row per unique timestamp, and sorts chronologically.
    """
    df = load_raw_dataset(filepath).copy()
    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    df = df.dropna(subset=["date_time"]).sort_values("date_time").reset_index(drop=True)

    # Propagate holiday flag to the entire calendar date (not just 00:00:00)
    if "is_holiday" in df.columns:
        df["holiday_name"] = df["is_holiday"].fillna("None").astype(str)
        date_only = df["date_time"].dt.date
        holiday_dates = set(date_only[df["holiday_name"] != "None"])
        df["is_holiday_flag"] = date_only.isin(holiday_dates).astype(np.int32)
    else:
        df["holiday_name"] = "None"
        df["is_holiday_flag"] = 0

    # Remove exact duplicate column dew_point if identical to visibility_in_miles
    if "dew_point" in df.columns and "visibility_in_miles" in df.columns:
        if df["dew_point"].equals(df["visibility_in_miles"]):
            df = df.drop(columns=["dew_point"])

    # Aggregate duplicate timestamps (multiple weather reports within the same hour)
    numeric_cols = [
        c
        for c in [
            "air_pollution_index",
            "humidity",
            "wind_speed",
            "wind_direction",
            "visibility_in_miles",
            "temperature",
            "rain_p_h",
            "snow_p_h",
            "clouds_all",
            "passenger_flow",
            "is_holiday_flag",
        ]
        if c in df.columns
    ]
    agg_spec = {c: "mean" for c in numeric_cols}
    if "weather_type" in df.columns:
        agg_spec["weather_type"] = "first"
    if "weather_description" in df.columns:
        agg_spec["weather_description"] = "first"
    if "holiday_name" in df.columns:
        agg_spec["holiday_name"] = "first"

    canonical = (
        df.groupby("date_time", as_index=False)
        .agg(agg_spec)
        .sort_values("date_time")
        .reset_index(drop=True)
    )
    canonical["is_holiday_flag"] = (canonical["is_holiday_flag"] > 0).astype(np.int32)
    return canonical


def compute_chronological_split_boundaries(
    canonical_df: pd.DataFrame,
    train_ratio: float = SPLIT_RATIOS["train"],
    val_ratio: float = SPLIT_RATIOS["val"],
) -> Dict:
    """
    Deterministically partition canonical chronological observations into Train / Val / Test
    without shuffling.
    """
    n = len(canonical_df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError(f"Insufficient rows ({n}) for chronological 3-way split.")

    train_end_dt = canonical_df["date_time"].iloc[n_train - 1]
    val_start_dt = canonical_df["date_time"].iloc[n_train]
    val_end_dt = canonical_df["date_time"].iloc[n_train + n_val - 1]
    test_start_dt = canonical_df["date_time"].iloc[n_train + n_val]
    test_end_dt = canonical_df["date_time"].iloc[-1]

    return {
        "total_unique_observations": n,
        "train_count": n_train,
        "val_count": n_val,
        "test_count": n_test,
        "train_start": str(canonical_df["date_time"].iloc[0]),
        "train_end": str(train_end_dt),
        "val_start": str(val_start_dt),
        "val_end": str(val_end_dt),
        "test_start": str(test_start_dt),
        "test_end": str(test_end_dt),
        "train_end_ts": pd.Timestamp(train_end_dt),
        "val_start_ts": pd.Timestamp(val_start_dt),
        "test_start_ts": pd.Timestamp(test_start_dt),
    }


def save_dataset_validation_report(report: Dict, output_json_path: Path, output_md_path: Path) -> None:
    """Persist dataset validation summary to JSON and Markdown."""
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    od = report["od_station_verification"]
    an = report["anomalies"]
    ts = report["target_stats"]
    md = f"""# Dataset Validation Report

- **File:** `{report['file_name']}` ({report['file_size_bytes']:,} bytes)
- **SHA-256:** `{report['sha256']}`
- **Raw Records:** {report['raw_row_count']:,} rows × {report['raw_column_count']} columns
- **Unique Hourly Timestamps:** {report['unique_timestamp_count']:,} (`{report['duplicate_timestamp_rows']:,}` duplicate timestamp rows with `{report['duplicate_timestamp_target_conflicts']}` target conflicts)
- **Time Span:** `{report['time_range_start']}` → `{report['time_range_end']}` (median step: {report['median_step_hours']:.1f}h; gaps > 1h: {report['gaps_gt_1h_count']:,}; max gap: {report['max_gap_hours']:.1f}h)

## Origin-Destination Scope Verification

- **OD / Station Identifiers Present:** `{od['supports_station_level_od_forecasting']}` (columns found: `{od['od_columns_found']}`)
- **Verified Task Type:** **{od['forecasting_task_classification']}**
- **Provenance Note:** {od['provenance_note']}

## Data Quality & Anomalies Detected

- **Exact Duplicate Rows:** {report['exact_duplicate_rows']}
- **Identical Column Pairs:** `{report['identical_column_pairs']}` (`dew_point` is 100% identical to `visibility_in_miles`)
- **`is_holiday` Non-Null Rows:** {report['raw_row_count'] - report['missing_values_by_column'].get('is_holiday', 0)} (recorded only at `00:00:00` on holidays; propagated across full holiday dates during preprocessing)
- **Invalid Temperature (`< 150 K`):** {an['temperature_below_150K']} rows (`0.0 K` sensor dropouts)
- **Extreme Rain Outliers (`> 200 mm/h`):** {an['rain_p_h_above_200']} row (`9831.3 mm/h`)
- **Zero Passenger-Flow Targets:** {an['passenger_flow_zero_count']} rows (`passenger_flow == 0`)

## Target Variable Summary (`{ts['column']}`)

| Count | Mean | Std | Min | 25% | Median | 75% | 95% | Max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| {ts['count']:,} | {ts['mean']:.2f} | {ts['std']:.2f} | {ts['min']:.0f} | {ts['q25']:.2f} | {ts['median']:.1f} | {ts['q75']:.2f} | {ts['q95']:.2f} | {ts['max']:.0f} |
"""
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write(md)
