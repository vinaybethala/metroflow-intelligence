"""
Unit tests validating evaluation metrics, zero-target MAPE policy, relative gain, and sklearn parity.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.metrics import compute_regression_metrics, relative_rmse_reduction


def test_metrics_exact_numerical_and_sklearn_parity():
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 330.0, 370.0])
    # Errors: +10, -10, +30, -30 -> MAE = 20, MSE = (100+100+900+900)/4 = 500, RMSE = sqrt(500)
    m = compute_regression_metrics(y_true, y_pred)

    assert np.isclose(m["mae"], mean_absolute_error(y_true, y_pred), atol=1e-4)
    assert np.isclose(m["mse"], mean_squared_error(y_true, y_pred), atol=1e-4)
    assert np.isclose(m["rmse"], np.sqrt(mean_squared_error(y_true, y_pred)), atol=1e-4)
    assert np.isclose(m["r2"], r2_score(y_true, y_pred), atol=1e-6)
    # MAPE = 100 * (10/100 + 10/200 + 30/300 + 30/400)/4 = 100 * (0.1+0.05+0.1+0.075)/4 = 8.125%
    assert np.isclose(m["mape"], 8.125, atol=1e-4)
    # WAPE = 100 * 80 / 1000 = 8.0%
    assert np.isclose(m["wape"], 8.0, atol=1e-4)
    assert m["mape_excluded_zero_count"] == 0
    assert m["mape_evaluated_count"] == 4


def test_mape_zero_target_exclusion_policy():
    y_true = np.array([0.0, 100.0, 200.0])
    y_pred = np.array([50.0, 110.0, 180.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert m["mape_excluded_zero_count"] == 1
    assert m["mape_evaluated_count"] == 2
    # Only 100 and 200 used for MAPE: 100 * (10/100 + 20/200)/2 = 10.0%
    assert np.isclose(m["mape"], 10.0, atol=1e-4)
    assert np.isfinite(m["smape"])
    assert np.isfinite(m["wape"])


def test_relative_rmse_reduction():
    # Baseline RMSE 500 -> Model RMSE 400 = +20% reduction
    assert np.isclose(relative_rmse_reduction(500.0, 400.0), 20.0, atol=1e-6)
    # Worse model: Baseline 400 -> Model 500 = -25%
    assert np.isclose(relative_rmse_reduction(400.0, 500.0), -25.0, atol=1e-6)
