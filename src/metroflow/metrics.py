"""
Centralized, vectorized regression evaluation metrics and block-bootstrap forecast tests.

Zero-Target MAPE Policy:
- Because passenger_flow == 0 causes division by zero in MAPE = 100 * |y - yhat| / |y|,
  observations with |y_true| == 0 are excluded from MAPE, and both `mape_excluded_zero_count`
  and `mape_evaluated_count` are explicitly recorded.
- WAPE and sMAPE are always reported alongside MAPE because they remain well-defined at zero.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    norm_scale_std: float | None = None,
    norm_scale_range: float | None = None,
) -> Dict:
    """
    Compute comprehensive forecasting metrics in original passenger-count units.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Non-finite values encountered in y_true or y_pred.")

    abs_err = np.abs(yt - yp)
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(yt, yp))

    # Zero-target MAPE policy: strictly exclude y_true == 0 and report counts
    nonzero_mask = np.abs(yt) > 0.0
    excluded_count = int((~nonzero_mask).sum())
    evaluated_count = int(nonzero_mask.sum())
    if evaluated_count > 0:
        mape = float(np.mean(abs_err[nonzero_mask] / np.abs(yt[nonzero_mask])) * 100.0)
    else:
        mape = float("nan")

    # sMAPE (%) = 100 * mean(2 * |y - yhat| / (|y| + |yhat|)), 0 when both are 0
    smape_denom = np.abs(yt) + np.abs(yp)
    smape_terms = np.where(smape_denom > 0.0, (2.0 * abs_err) / np.where(smape_denom > 0.0, smape_denom, 1.0), 0.0)
    smape = float(np.mean(smape_terms) * 100.0)

    # WAPE (%) = 100 * sum(|y - yhat|) / sum(|y|)
    total_abs_y = float(np.sum(np.abs(yt)))
    wape = float((np.sum(abs_err) / total_abs_y) * 100.0) if total_abs_y > 0.0 else float("nan")

    # Normalized RMSE variants (clearly defined)
    std_ref = float(norm_scale_std) if norm_scale_std is not None and norm_scale_std > 0 else float(np.std(yt))
    range_ref = (
        float(norm_scale_range)
        if norm_scale_range is not None and norm_scale_range > 0
        else float(np.max(yt) - np.min(yt))
    )
    nrmse_std = float(rmse / std_ref) if std_ref > 0 else float("nan")
    nrmse_range = float(rmse / range_ref) if range_ref > 0 else float("nan")

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "mape": round(mape, 4) if np.isfinite(mape) else None,
        "smape": round(smape, 4),
        "wape": round(wape, 4) if np.isfinite(wape) else None,
        "r2": round(r2, 6),
        "nrmse_std": round(nrmse_std, 6),
        "nrmse_range": round(nrmse_range, 6),
        "sample_count": int(len(yt)),
        "mape_evaluated_count": evaluated_count,
        "mape_excluded_zero_count": excluded_count,
        "mape_zero_policy": "exclude_exact_zero_targets",
    }


def relative_rmse_reduction(baseline_rmse: float, model_rmse: float) -> float:
    """Relative RMSE reduction (%) = ((Baseline RMSE - Model RMSE) / Baseline RMSE) * 100."""
    if baseline_rmse <= 0:
        return 0.0
    return float(((baseline_rmse - model_rmse) / baseline_rmse) * 100.0)


def paired_block_bootstrap_rmse_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_size: int = 24,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    """
    Moving-block bootstrap test comparing RMSE(model_a) - RMSE(model_b).
    Negative delta_rmse means model_a has lower RMSE than model_b.
    Respects hourly temporal autocorrelation via contiguous 24-hour blocks.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pa = np.asarray(pred_a, dtype=np.float64).ravel()
    pb = np.asarray(pred_b, dtype=np.float64).ravel()

    sq_a = (yt - pa) ** 2
    sq_b = (yt - pb) ** 2
    n = len(yt)
    observed_delta = float(np.sqrt(np.mean(sq_a)) - np.sqrt(np.mean(sq_b)))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    max_start = max(1, n - block_size + 1)

    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        rmse_a_b = np.sqrt(np.mean(sq_a[idx]))
        rmse_b_b = np.sqrt(np.mean(sq_b[idx]))
        deltas[b] = rmse_a_b - rmse_b_b

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value around zero difference
    p_pos = float(np.mean(deltas >= 0.0))
    p_neg = float(np.mean(deltas <= 0.0))
    p_value = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "observed_delta_rmse": round(observed_delta, 4),
        "ci_95_low": round(float(ci_low), 4),
        "ci_95_high": round(float(ci_high), 4),
        "two_sided_p_value": round(p_value, 4),
        "statistically_distinct_95": bool(ci_low > 0.0 or ci_high < 0.0),
        "block_size": int(block_size),
        "n_bootstrap": int(n_bootstrap),
    }
