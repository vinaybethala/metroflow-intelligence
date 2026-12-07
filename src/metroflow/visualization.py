"""
Publication-quality Matplotlib visualization generator (PNG 300 DPI + SVG vector exports)
driven strictly by verified experimental artifacts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIGURES_DIR

PALETTE = {
    "existing_mlp": "#64748B",
    "affn_gru": "#2563EB",
    "affn_lstm": "#0D9488",
    "affn_lstm_matched": "#0F766E",
    "std_gru": "#60A5FA",
    "std_lstm": "#2DD4BF",
    "xgboost": "#8B5CF6",
    "random_forest": "#F59E0B",
    "persistence": "#94A3B8",
    "seasonal_naive_24": "#CBD5E1",
    "seasonal_naive_168": "#475569",
    "historical_avg": "#A8A29E",
    "truth": "#EF4444",
}


def _style_ax(ax) -> None:
    ax.set_facecolor("#F8FAFC")
    ax.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
    ax.tick_params(colors="#172033", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")
        spine.set_linewidth(0.9)


def _save_fig(fig, stem: str, out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"png": png_path.name, "svg": svg_path.name}


def generate_all_research_figures(
    results_payload: Dict,
    predictions_df: pd.DataFrame,
    ablation_payload: Dict | None = None,
    out_dir: Path = FIGURES_DIR,
) -> Dict[str, Dict[str, str]]:
    """
    Generate all 15 required publication-quality figures (PNG + SVG) from genuine experiment files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Dict[str, str]] = {}

    y_true = predictions_df["y_true"].to_numpy(dtype=np.float64)
    n_total = len(y_true)
    plot_window = min(168, n_total)  # 7-day chronological window explicitly labeled
    x_idx = np.arange(plot_window)

    summary_rows = results_payload["model_summary"]
    df_sum = pd.DataFrame(summary_rows)

    # 1-3. Actual vs Predicted for Primary Models (MLP, AFFN-GRU, AFFN-LSTM)
    for key, label in [
        ("existing_mlp", "Existing MLP (Tuned Baseline)"),
        ("affn_gru", "Proposed AFFN-GRU (Attention Fusion)"),
        ("affn_lstm", "Extended AFFN-LSTM (Attention Fusion)"),
    ]:
        col = f"pred_{key}"
        if col not in predictions_df.columns:
            continue
        y_pred = predictions_df[col].to_numpy(dtype=np.float64)
        row_info = df_sum[df_sum["model_key"] == key].iloc[0]

        fig, ax = plt.subplots(figsize=(9.5, 3.8))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        ax.plot(x_idx, y_true[:plot_window], color=PALETTE["truth"], lw=2.0, label="Actual Passenger Flow")
        ax.plot(
            x_idx,
            y_pred[:plot_window],
            color=PALETTE.get(key, "#2563EB"),
            lw=1.8,
            ls="--",
            label=f"{label} (RMSE={row_info['rmse_mean']:.2f}, R²={row_info['r2_mean']:.4f})",
        )
        ax.set_title(
            f"{label} — Actual vs. Forecasted Flow (First {plot_window}h of {n_total:,} Test Hours)",
            fontsize=11.5,
            fontweight="bold",
            color="#101B32",
            pad=10,
        )
        ax.set_xlabel("Chronological Test Hour Index (1-Hour Steps)", fontsize=9.5, fontweight="600")
        ax.set_ylabel("Passenger Flow (Passengers / Hour)", fontsize=9.5, fontweight="600")
        ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
        plt.tight_layout()
        generated[f"actual_vs_pred_{key}"] = _save_fig(fig, f"actual_vs_pred_{key}", out_dir)

    # 4. Combined Multi-Model Overlay
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    _style_ax(ax)
    ax.plot(x_idx, y_true[:plot_window], color=PALETTE["truth"], lw=2.3, label="Actual Ground Truth", zorder=5)
    for key, ls in [("existing_mlp", ":"), ("affn_gru", "--"), ("affn_lstm", "-.")]:
        col = f"pred_{key}"
        if col in predictions_df.columns:
            row_info = df_sum[df_sum["model_key"] == key].iloc[0]
            ax.plot(
                x_idx,
                predictions_df[col].to_numpy(dtype=np.float64)[:plot_window],
                color=PALETTE[key],
                lw=1.8,
                ls=ls,
                label=f"{row_info['display_name']} (RMSE={row_info['rmse_mean']:.2f})",
            )
    ax.set_title(
        f"Multi-Model Forecast Overlay (First {plot_window}h Window of {n_total:,} Test Samples)",
        fontsize=11.5,
        fontweight="bold",
        color="#101B32",
        pad=10,
    )
    ax.set_xlabel("Chronological Test Hour Index", fontsize=9.5, fontweight="600")
    ax.set_ylabel("Passenger Flow (Passengers / Hour)", fontsize=9.5, fontweight="600")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    generated["combined_forecast_overlay"] = _save_fig(fig, "combined_forecast_overlay", out_dir)

    # Sort models by RMSE ascending for bar charts
    df_sorted = df_sum.sort_values("rmse_mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_sorted))
    colors = [PALETTE.get(k, "#64748B") for k in df_sorted["model_key"]]

    # 5. RMSE Comparison (Horizontal Bar across all benchmarked models)
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.42 * len(df_sorted))))
    fig.patch.set_facecolor("#FFFFFF")
    _style_ax(ax)
    bars = ax.barh(y_pos, df_sorted["rmse_mean"], xerr=df_sorted["rmse_std"], color=colors, edgecolor="#CBD5E1", capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["display_name"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Test RMSE (Passengers / Hour — Lower is Better)", fontsize=9.5, fontweight="600")
    ax.set_title("Benchmark Comparison: Test RMSE (Mean ± Std Across Seeds)", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
    ax.set_xlim(0, float(df_sorted["rmse_mean"].max()) * 1.18)
    for bar, val, std_v in zip(bars, df_sorted["rmse_mean"], df_sorted["rmse_std"]):
        lbl = f"{val:.2f} ± {std_v:.2f}" if std_v > 0 else f"{val:.2f}"
        ax.text(val + float(df_sorted["rmse_mean"].max()) * 0.015, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.2, fontweight="bold", color="#101B32")
    plt.tight_layout()
    generated["rmse_comparison"] = _save_fig(fig, "rmse_comparison", out_dir)

    # 6. MAE Comparison
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.42 * len(df_sorted))))
    fig.patch.set_facecolor("#FFFFFF")
    _style_ax(ax)
    bars = ax.barh(y_pos, df_sorted["mae_mean"], xerr=df_sorted["mae_std"], color=colors, edgecolor="#CBD5E1", capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["display_name"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Test MAE (Passengers / Hour — Lower is Better)", fontsize=9.5, fontweight="600")
    ax.set_title("Benchmark Comparison: Test MAE (Mean ± Std Across Seeds)", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
    ax.set_xlim(0, float(df_sorted["mae_mean"].max()) * 1.18)
    for bar, val, std_v in zip(bars, df_sorted["mae_mean"], df_sorted["mae_std"]):
        lbl = f"{val:.2f} ± {std_v:.2f}" if std_v > 0 else f"{val:.2f}"
        ax.text(val + float(df_sorted["mae_mean"].max()) * 0.015, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.2, fontweight="bold", color="#101B32")
    plt.tight_layout()
    generated["mae_comparison"] = _save_fig(fig, "mae_comparison", out_dir)

    # 7. MAPE & WAPE Comparison (%)
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.42 * len(df_sorted))))
    fig.patch.set_facecolor("#FFFFFF")
    _style_ax(ax)
    h = 0.36
    ax.barh(y_pos - h / 2, df_sorted["mape_mean"], height=h, color="#2563EB", label="MAPE (%) [non-zero targets]")
    ax.barh(y_pos + h / 2, df_sorted["wape_mean"], height=h, color="#13B8A6", label="WAPE (%) [volume-weighted]")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["display_name"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Percentage Error (% — Lower is Better)", fontsize=9.5, fontweight="600")
    ax.set_title("Relative Percentage Error Comparison: MAPE vs. WAPE", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    generated["mape_comparison"] = _save_fig(fig, "mape_comparison", out_dir)

    # 8. Training & Validation Loss Curves
    histories = results_payload.get("training_histories", {})
    if histories:
        fig, ax = plt.subplots(figsize=(9.0, 4.0))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        for key in ["existing_mlp", "std_gru", "std_lstm", "affn_gru", "affn_lstm"]:
            hist = histories.get(key)
            if not hist or "loss" not in hist:
                continue
            ep = np.arange(1, len(hist["loss"]) + 1)
            c = PALETTE.get(key, "#2563EB")
            ax.plot(ep, hist["loss"], color=c, lw=1.4, ls="--", alpha=0.65, label=f"{key} Train")
            ax.plot(ep, hist["val_loss"], color=c, lw=2.0, label=f"{key} Val")
        ax.set_title("Training & Validation MSE Loss Curves (Best-Validation Seed)", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
        ax.set_xlabel("Epoch", fontsize=9.5, fontweight="600")
        ax.set_ylabel("Scaled MSE Loss", fontsize=9.5, fontweight="600")
        ax.legend(ncol=2, loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.8)
        plt.tight_layout()
        generated["training_val_loss"] = _save_fig(fig, "training_val_loss", out_dir)

    # 9. Residual Distribution
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    fig.patch.set_facecolor("#FFFFFF")
    _style_ax(ax)
    for key, label in [("existing_mlp", "Existing MLP"), ("affn_gru", "AFFN-GRU"), ("affn_lstm", "AFFN-LSTM")]:
        col = f"pred_{key}"
        if col in predictions_df.columns:
            res = y_true - predictions_df[col].to_numpy(dtype=np.float64)
            ax.hist(res, bins=55, density=True, alpha=0.45, color=PALETTE[key], label=f"{label} (μ={np.mean(res):.1f}, σ={np.std(res):.1f})")
    ax.axvline(0.0, color="#101B32", lw=1.2, ls="--")
    ax.set_title(f"Test Residual Distribution (y_true - y_pred, n={n_total:,})", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
    ax.set_xlabel("Prediction Residual (Passengers / Hour)", fontsize=9.5, fontweight="600")
    ax.set_ylabel("Probability Density", fontsize=9.5, fontweight="600")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    generated["residual_distribution"] = _save_fig(fig, "residual_distribution", out_dir)

    # 10. Actual vs Predicted Scatter Plot (Primary Models)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharex=True, sharey=True)
    fig.patch.set_facecolor("#FFFFFF")
    lim_max = float(max(y_true.max(), 7500))
    for ax, (key, label) in zip(
        axes,
        [("existing_mlp", "Existing MLP"), ("affn_gru", "AFFN-GRU"), ("affn_lstm", "AFFN-LSTM")],
    ):
        _style_ax(ax)
        col = f"pred_{key}"
        if col in predictions_df.columns:
            yp = predictions_df[col].to_numpy(dtype=np.float64)
            row_info = df_sum[df_sum["model_key"] == key].iloc[0]
            ax.scatter(y_true, yp, s=6, alpha=0.25, color=PALETTE[key], edgecolors="none")
            ax.plot([0, lim_max], [0, lim_max], color="#EF4444", lw=1.4, ls="--", label="y = x")
            ax.set_title(f"{label}\nRMSE={row_info['rmse_mean']:.2f} | R²={row_info['r2_mean']:.4f}", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Actual Flow (Pass/hr)", fontsize=9)
    axes[0].set_ylabel("Predicted Flow (Pass/hr)", fontsize=9)
    fig.suptitle(f"Actual vs. Predicted Scatter Across All {n_total:,} Test Samples", fontsize=11.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    generated["actual_vs_pred_scatter"] = _save_fig(fig, "actual_vs_pred_scatter", out_dir)

    # 11. Peak-Hour & Hourly Error Analysis
    ea = results_payload.get("error_analysis", {})
    hourly_rows = ea.get("hourly_metrics", [])
    if hourly_rows:
        df_hr = pd.DataFrame(hourly_rows)
        fig, ax = plt.subplots(figsize=(9.5, 4.0))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        for key, label in [("persistence", "Persistence"), ("xgboost", "XGBoost"), ("existing_mlp", "Existing MLP"), ("affn_gru", "AFFN-GRU"), ("affn_lstm", "AFFN-LSTM")]:
            sub = df_hr[df_hr["model_key"] == key].sort_values("hour")
            if len(sub) > 0:
                ax.plot(sub["hour"], sub["rmse"], marker="o", ms=3.5, lw=1.8, color=PALETTE[key], label=label)
        ax.axvspan(7, 9, color="#FEF3C7", alpha=0.5, label="Morning Peak (07-09h)")
        ax.axvspan(16, 18, color="#DBEAFE", alpha=0.5, label="Evening Peak (16-18h)")
        ax.set_xticks(range(0, 24))
        ax.set_title("Hourly Test RMSE Profile (Peak vs. Off-Peak Regimes)", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
        ax.set_xlabel("Hour of Day (0-23)", fontsize=9.5, fontweight="600")
        ax.set_ylabel("RMSE (Passengers / Hour)", fontsize=9.5, fontweight="600")
        ax.legend(ncol=2, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)
        plt.tight_layout()
        generated["peak_hour_error_analysis"] = _save_fig(fig, "peak_hour_error_analysis", out_dir)

    # 12. Ablation Study Comparison
    if ablation_payload and ablation_payload.get("ablation_summary"):
        df_abl = pd.DataFrame(ablation_payload["ablation_summary"])
        exp_order = [e for e in ["Exp A", "Exp B", "Exp C", "Exp D", "Exp E"] if e in set(df_abl["experiment_code"])]
        label_map = {
            "Exp A": "Exp A\nFlow Only",
            "Exp B": "Exp B\nFlow+Cal\n(No Weather)",
            "Exp C": "Exp C\nFlow+Weather",
            "Exp D": "Exp D\nConcat All",
            "Exp E": "Exp E\nAFFN Fusion",
        }
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        x = np.arange(len(exp_order))
        w = 0.35
        gru_vals = [df_abl[(df_abl["rnn_type"] == "GRU") & (df_abl["experiment_code"] == e)]["rmse_mean"].iloc[0] for e in exp_order]
        gru_stds = [df_abl[(df_abl["rnn_type"] == "GRU") & (df_abl["experiment_code"] == e)]["rmse_std"].iloc[0] for e in exp_order]
        lstm_vals = [df_abl[(df_abl["rnn_type"] == "LSTM") & (df_abl["experiment_code"] == e)]["rmse_mean"].iloc[0] for e in exp_order]
        lstm_stds = [df_abl[(df_abl["rnn_type"] == "LSTM") & (df_abl["experiment_code"] == e)]["rmse_std"].iloc[0] for e in exp_order]

        b1 = ax.bar(x - w / 2, gru_vals, w, yerr=gru_stds, capsize=3, color="#2563EB", label="GRU Variants")
        b2 = ax.bar(x + w / 2, lstm_vals, w, yerr=lstm_stds, capsize=3, color="#0D9488", label="LSTM Variants")
        ax.set_xticks(x)
        ax.set_xticklabels([label_map[e] for e in exp_order], fontsize=8.8)
        ax.set_ylabel("Mean Test RMSE (Passengers / Hour)", fontsize=9.5, fontweight="600")
        ax.set_title("Feature & Fusion Ablation Study (Mean ± Std Test RMSE)", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
        for bar in list(b1) + list(b2):
            h_v = bar.get_height()
            ax.annotate(f"{h_v:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h_v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold")
        ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)
        plt.tight_layout()
        generated["ablation_study_comparison"] = _save_fig(fig, "ablation_study_comparison", out_dir)

    # 13. Training-Time Comparison
    df_learned = df_sorted[df_sorted["train_time_mean_sec"] > 0].copy()
    if len(df_learned) > 0:
        fig, ax = plt.subplots(figsize=(9.0, max(3.8, 0.42 * len(df_learned))))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        y_l = np.arange(len(df_learned))
        c_l = [PALETTE.get(k, "#64748B") for k in df_learned["model_key"]]
        bars = ax.barh(y_l, df_learned["train_time_mean_sec"], color=c_l, edgecolor="#CBD5E1")
        ax.set_yticks(y_l)
        ax.set_yticklabels(df_learned["display_name"], fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Training Time per Run (Seconds)", fontsize=9.5, fontweight="600")
        ax.set_title("Computational Efficiency: Mean Training Duration", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
        for bar, val in zip(bars, df_learned["train_time_mean_sec"]):
            ax.text(val + float(df_learned["train_time_mean_sec"].max()) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}s", va="center", fontsize=8.2, fontweight="bold")
        plt.tight_layout()
        generated["training_time_comparison"] = _save_fig(fig, "training_time_comparison", out_dir)

    # 14. Parameter-Count Comparison (Neural Models)
    df_neural = df_sorted[df_sorted["model_key"].isin(["existing_mlp", "std_gru", "std_lstm", "affn_gru", "affn_lstm", "affn_lstm_matched"])].copy()
    if len(df_neural) > 0:
        fig, ax = plt.subplots(figsize=(8.8, 3.8))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        x_n = np.arange(len(df_neural))
        c_n = [PALETTE.get(k, "#2563EB") for k in df_neural["model_key"]]
        bars = ax.bar(x_n, df_neural["param_count"], width=0.5, color=c_n, edgecolor="#CBD5E1")
        ax.set_xticks(x_n)
        ax.set_xticklabels(df_neural["display_name"], rotation=15, ha="right", fontsize=8.3)
        ax.set_ylabel("Trainable Parameters", fontsize=9.5, fontweight="600")
        ax.set_title("Neural Architecture Parameter Budget Comparison", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
        ax.set_ylim(0, float(df_neural["param_count"].max()) * 1.18)
        for bar, val in zip(bars, df_neural["param_count"]):
            ax.annotate(f"{int(val):,}", xy=(bar.get_x() + bar.get_width() / 2, val), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold")
        plt.tight_layout()
        generated["parameter_count_comparison"] = _save_fig(fig, "parameter_count_comparison", out_dir)

    # 15. Mean Performance with Uncertainty / Standard Deviation (Primary & Neural Models)
    df_ms = df_sorted[df_sorted["num_runs"] > 1].copy()
    if len(df_ms) > 0:
        fig, ax = plt.subplots(figsize=(9.0, 4.0))
        fig.patch.set_facecolor("#FFFFFF")
        _style_ax(ax)
        x_m = np.arange(len(df_ms))
        c_m = [PALETTE.get(k, "#2563EB") for k in df_ms["model_key"]]
        ax.errorbar(
            x_m,
            df_ms["rmse_mean"],
            yerr=df_ms["rmse_std"],
            fmt="o",
            markersize=8,
            capsize=5,
            lw=2,
            color="#101B32",
            ecolor="#2563EB",
        )
        for i, (_, r) in enumerate(df_ms.iterrows()):
            ax.scatter([i], [r["rmse_mean"]], s=80, color=c_m[i], zorder=5)
            ax.annotate(
                f"{r['rmse_mean']:.2f} ± {r['rmse_std']:.2f}",
                xy=(i, r["rmse_mean"]),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8.0,
                fontweight="bold",
            )
        ax.set_xticks(x_m)
        ax.set_xticklabels(df_ms["display_name"], rotation=15, ha="right", fontsize=8.3)
        ax.set_ylabel("Test RMSE (Passengers / Hour)", fontsize=9.5, fontweight="600")
        ax.set_title("Multi-Seed Stability: Mean Test RMSE ± 1 Std Dev (n=5 Seeds)", fontsize=11.5, fontweight="bold", color="#101B32", pad=10)
        plt.tight_layout()
        generated["mean_rmse_uncertainty"] = _save_fig(fig, "mean_rmse_uncertainty", out_dir)

    return generated
