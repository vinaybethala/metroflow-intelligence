"""
Unit tests verifying strict chronological splitting, sequence alignment, and zero data leakage.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.config import DEFAULT_DATASET_PATH
from metroflow.data import compute_chronological_split_boundaries, prepare_canonical_hourly_dataframe
from metroflow.sequences import prepare_aligned_datasets


def test_chronological_splits_have_zero_overlap_and_proper_ordering():
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    bounds = compute_chronological_split_boundaries(canonical)
    prep = prepare_aligned_datasets(canonical, bounds, lookback=24)

    ts_tr = pd.DatetimeIndex(prep.timestamps["train"])
    ts_va = pd.DatetimeIndex(prep.timestamps["val"])
    ts_te = pd.DatetimeIndex(prep.timestamps["test"])

    assert ts_tr.is_monotonic_increasing
    assert ts_va.is_monotonic_increasing
    assert ts_te.is_monotonic_increasing
    assert ts_tr.max() < ts_va.min()
    assert ts_va.max() < ts_te.min()
    assert len(set(ts_tr) & set(ts_va)) == 0
    assert len(set(ts_va) & set(ts_te)) == 0


def test_identical_test_targets_across_lookbacks():
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    bounds = compute_chronological_split_boundaries(canonical)
    p6 = prepare_aligned_datasets(canonical, bounds, lookback=6)
    p24 = prepare_aligned_datasets(canonical, bounds, lookback=24)
    p48 = prepare_aligned_datasets(canonical, bounds, lookback=48)

    assert np.array_equal(p6.timestamps["val"], p24.timestamps["val"])
    assert np.array_equal(p24.timestamps["val"], p48.timestamps["val"])
    assert np.array_equal(p6.timestamps["test"], p24.timestamps["test"])
    assert np.array_equal(p24.timestamps["test"], p48.timestamps["test"])
    assert np.allclose(p6.y_raw["test"], p48.y_raw["test"])


def test_no_future_leakage_in_sequence_or_scaler():
    canonical = prepare_canonical_hourly_dataframe(DEFAULT_DATASET_PATH)
    bounds = compute_chronological_split_boundaries(canonical)
    prep = prepare_aligned_datasets(canonical, bounds, lookback=24)

    # Verify target scaler matches Train-only mean and std
    expected_mean = float(np.mean(prep.y_raw["train"]))
    expected_std = float(np.std(prep.y_raw["train"]))
    assert np.isclose(float(prep.scalers.scaler_y.mean_[0]), expected_mean, rtol=1e-5)
    assert np.isclose(float(prep.scalers.scaler_y.scale_[0]), expected_std, rtol=1e-5)

    # Verify inverse transform recovers exact raw targets
    recovered_test = prep.scalers.scaler_y.inverse_transform(prep.y_scaled["test"].reshape(-1, 1)).ravel()
    assert np.allclose(recovered_test, prep.y_raw["test"], atol=1e-2)

    # Verify lag_1h in tabular features equals last step flow_input in X_seq
    col_tab_lag1 = prep.tab_feature_names.index("flow_lag_1h")
    col_seq_flow = prep.seq_feature_names.index("flow_input")
    tab_lag1_raw = prep.X_tab["test"][:, col_tab_lag1] * prep.scalers.scaler_tab.scale_[col_tab_lag1] + prep.scalers.scaler_tab.mean_[col_tab_lag1]
    seq_last_raw = prep.X_seq["test"][:, -1, col_seq_flow] * prep.scalers.scaler_seq.scale_[col_seq_flow] + prep.scalers.scaler_seq.mean_[col_seq_flow]
    assert np.allclose(tab_lag1_raw, seq_last_raw, atol=1e-2)
