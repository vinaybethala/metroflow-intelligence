"""
MetroFlow Intelligence Django Views (Train-Once, Evaluate-Once, Load-Many Architecture).

Performance & Research Integrity Principles:
- TensorFlow/Keras is NEVER imported at module import time or during ordinary dashboard navigation.
- All displayed metrics, rankings, and figures are loaded directly from verified experiment artifacts
  in `experiments/` and `reports/`, with SHA-256 cache validation.
- No experimental metrics or best-model labels are hardcoded.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache, wraps
from pathlib import Path

import pandas as pd
from django.conf import settings
from django.contrib import messages
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import redirect, render

from metroflow.artifacts import (
    get_exportable_files,
    is_cache_valid,
    load_experiment_bundle,
    load_predictions_slice,
)
from metroflow.config import DEFAULT_DATASET_PATH, FIGURES_DIR
from metroflow.jobs import cancel_active_job, get_job_status, start_background_job


ACTIVE_DATASET_STATE = {
    "dataset_path": str(DEFAULT_DATASET_PATH),
}


def login_required_custom(view_func):
    """Enforces authentication check for protected platform views."""
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        if not request.session.get("is_authenticated"):
            return redirect("AdminLogin")
        return view_func(request, *args, **kwargs)
    return wrapper


def _get_active_dataset_path() -> Path:
    p = Path(ACTIVE_DATASET_STATE.get("dataset_path") or DEFAULT_DATASET_PATH)
    return p if p.exists() else DEFAULT_DATASET_PATH


@lru_cache(maxsize=2)
def _cached_dataset_meta(path_str: str, mtime_ns: int) -> dict:
    p = Path(path_str)
    fsize = p.stat().st_size
    size_str = f"{fsize / (1024 * 1024):.2f} MB" if fsize > 1024 * 1024 else f"{fsize / 1024:.1f} KB"
    # Fast header + line count without forcing ML preprocessing
    df_head = pd.read_csv(p, nrows=5)
    with open(p, "rb") as f:
        row_count = max(0, sum(1 for _ in f) - 1)
    return {
        "filename": p.name,
        "file_size_str": size_str,
        "total_rows": row_count,
        "total_cols": len(df_head.columns),
        "columns": df_head.columns.tolist(),
    }


def _get_dataset_meta() -> dict:
    p = _get_active_dataset_path()
    return _cached_dataset_meta(str(p), p.stat().st_mtime_ns)


def _get_pipeline_status_badge(bundle: dict, job_status: dict) -> dict:
    if job_status.get("status") == "running":
        return {"label": "Training", "css": "primary"}
    cache = bundle.get("cache_status", {})
    if cache.get("valid") and bundle.get("research_results"):
        return {"label": "Validation Checks Passed", "css": "success"}
    if bundle.get("research_results"):
        return {"label": "Stale Cache (Dataset Changed)", "css": "warning"}
    return {"label": "Evaluation Pending", "css": "warning"}


def _index_summary_map(bundle: dict) -> dict:
    res = bundle.get("research_results") or {}
    return {row["model_key"]: row for row in res.get("model_summary", [])}


def _shared_shell_context(request, active_page: str) -> dict:
    bundle = load_experiment_bundle(_get_active_dataset_path())
    job_status = get_job_status()
    badge = _get_pipeline_status_badge(bundle, job_status)
    res = bundle.get("research_results") or {}
    meta = res.get("metadata") or {}
    return {
        "active_page": active_page,
        "pipeline_badge": badge,
        "job_status": job_status,
        "experiment_id": meta.get("experiment_id", "Not Evaluated"),
        "evaluated_utc": (meta.get("created_utc") or "")[:19].replace("T", " "),
        "cache_valid": bundle.get("cache_status", {}).get("valid", False),
    }


# --------------------------------------------------------------------------
# Public & Authentication Views
# --------------------------------------------------------------------------
def index(request):
    """Public Research & Platform Homepage driven strictly by cached verified artifacts."""
    ds_meta = _get_dataset_meta()
    bundle = load_experiment_bundle(_get_active_dataset_path())
    summary_map = _index_summary_map(bundle)
    res = bundle.get("research_results") or {}
    dyn = res.get("dynamic_selection") or {}
    ds_val = bundle.get("dataset_validation") or {}
    meta = res.get("metadata") or {}

    context = {
        "total_records": ds_meta["total_rows"],
        "unique_records": ds_val.get("unique_timestamp_count", ds_meta["total_rows"]),
        "total_features": (meta.get("feature_dimensions") or {}).get("tab_dim", ds_meta["total_cols"]),
        "dataset_name": ds_meta["filename"],
        "mlp_row": summary_map.get("existing_mlp"),
        "gru_row": summary_map.get("affn_gru"),
        "lstm_row": summary_map.get("affn_lstm"),
        "best_primary": dyn.get("best_primary_model"),
        "best_overall": dyn.get("best_overall_model"),
        "aligned_counts": meta.get("aligned_sample_counts") or {},
        "lookback_hours": meta.get("lookback_hours", 24),
        "experiment_id": meta.get("experiment_id"),
        "is_authenticated": request.session.get("is_authenticated", False),
    }
    return render(request, "index.html", context)


def AdminLogin(request):
    if request.session.get("is_authenticated"):
        return redirect("dashboard")
    return render(request, "AdminLogin.html", {})


def AdminLoginAction(request):
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "").strip()
        if username == "admin" and password == "admin":
            request.session["uname"] = username
            request.session["is_authenticated"] = True
            return redirect("dashboard")
        return render(
            request,
            "AdminLogin.html",
            {"data": "Invalid username or password. Please verify credentials.", "error": True},
        )
    return redirect("AdminLogin")


def Logout(request):
    request.session.flush()
    return redirect("AdminLogin")


# --------------------------------------------------------------------------
# 1. Executive Dashboard
# --------------------------------------------------------------------------
@login_required_custom
def AdminScreen(request):
    ds_meta = _get_dataset_meta()
    bundle = load_experiment_bundle(_get_active_dataset_path())
    summary_map = _index_summary_map(bundle)
    res = bundle.get("research_results") or {}
    dyn = res.get("dynamic_selection") or {}
    meta = res.get("metadata") or {}
    ds_val = bundle.get("dataset_validation") or {}

    context = {
        **_shared_shell_context(request, "dashboard"),
        "dataset_filename": ds_meta["filename"],
        "file_size_str": ds_meta["file_size_str"],
        "total_records": ds_meta["total_rows"],
        "unique_records": ds_val.get("unique_timestamp_count", ds_meta["total_rows"]),
        "aligned_counts": meta.get("aligned_sample_counts") or {},
        "lookback_hours": meta.get("lookback_hours", 24),
        "feature_dims": meta.get("feature_dimensions") or {},
        "mlp_row": summary_map.get("existing_mlp"),
        "gru_row": summary_map.get("affn_gru"),
        "lstm_row": summary_map.get("affn_lstm"),
        "best_primary": dyn.get("best_primary_model"),
        "best_overall": dyn.get("best_overall_model"),
        "od_note": (ds_val.get("od_station_verification") or {}).get("forecasting_task_classification"),
    }
    return render(request, "AdminScreen.html", context)


# --------------------------------------------------------------------------
# 2. Dataset Management & Validation
# --------------------------------------------------------------------------
@login_required_custom
def LoadDataset(request):
    p = _get_active_dataset_path()
    ds_meta = _get_dataset_meta()
    bundle = load_experiment_bundle(p)
    ds_val = bundle.get("dataset_validation") or {}
    ds_sum = bundle.get("dataset_summary") or {}

    # Server-side pagination over CSV preview (supports arbitrary large CSV cleanly)
    try:
        page = max(1, int(request.GET.get("page", 1)))
    except ValueError:
        page = 1
    try:
        page_size = min(100, max(10, int(request.GET.get("page_size", 25))))
    except ValueError:
        page_size = 25

    query = request.GET.get("q", "").strip()
    df_preview = pd.read_csv(p, nrows=2000)
    if query:
        mask = df_preview.astype(str).apply(lambda col: col.str.contains(query, case=False, na=False)).any(axis=1)
        df_filtered = df_preview[mask]
    else:
        df_filtered = df_preview

    total_filtered = len(df_filtered)
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    page_df = df_filtered.iloc[start : start + page_size].fillna("None")

    context = {
        **_shared_shell_context(request, "dataset"),
        "dataset_path": str(p),
        "dataset_filename": ds_meta["filename"],
        "file_size_str": ds_meta["file_size_str"],
        "total_rows": ds_meta["total_rows"],
        "total_cols": ds_meta["total_cols"],
        "columns": ds_meta["columns"],
        "preview_rows": page_df.values.tolist(),
        "preview_count": total_filtered,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "start_row": start + 1 if total_filtered > 0 else 0,
        "end_row": min(start + page_size, total_filtered),
        "search_query": query,
        "validation": ds_val,
        "split_boundaries": ds_sum.get("chronological_split_boundaries") or {},
        "aligned_counts": ds_sum.get("aligned_window_counts") or {},
    }
    return render(request, "LoadDataset.html", context)


@login_required_custom
def LoadDatasetAction(request):
    if request.method == "POST":
        upload_file = request.FILES.get("t1")
        if not upload_file:
            messages.error(request, "Please select a valid CSV dataset to upload.")
            return redirect("LoadDataset")

        fname = os.path.basename(upload_file.name)
        if not fname.lower().endswith(".csv"):
            messages.error(request, "Invalid file format. Please upload a .csv file.")
            return redirect("LoadDataset")

        save_dir = Path(settings.BASE_DIR) / "Dataset" / "uploads"
        save_dir.mkdir(parents=True, exist_ok=True)
        dest_path = save_dir / fname
        with open(dest_path, "wb") as f:
            for chunk in upload_file.chunks():
                f.write(chunk)

        try:
            from metroflow.data import save_dataset_validation_report, validate_dataset
            from metroflow.config import REPORTS_DIR

            report = validate_dataset(dest_path)
            save_dataset_validation_report(
                report,
                REPORTS_DIR / "dataset_validation.json",
                REPORTS_DIR / "dataset_validation.md",
            )
            ACTIVE_DATASET_STATE["dataset_path"] = str(dest_path)
            messages.success(
                request,
                f"Dataset '{fname}' validated ({report['raw_row_count']:,} rows). "
                "Previous experiment cache is now marked stale—run benchmark in Experiment History to re-evaluate.",
            )
        except Exception as exc:
            messages.error(request, f"Dataset validation failed: {exc}")

    return redirect("LoadDataset")


# --------------------------------------------------------------------------
# 3, 4, 5. Primary Model Detail Pages (MLP, AFFN-GRU, AFFN-LSTM)
# --------------------------------------------------------------------------
def _render_model_detail(
    request,
    model_key: str,
    model_tag: str,
    badge_class: str,
    description: str,
    architecture_layers: list,
    architecture_notes: str,
    active_page: str,
    figure_name: str,
):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    summary_map = _index_summary_map(bundle)
    row = summary_map.get(model_key)
    res = bundle.get("research_results") or {}
    meta = res.get("metadata") or {}
    attns = (res.get("attention_weights") or {}).get(model_key)

    live_eval = None
    eval_error = None
    if request.GET.get("re_evaluate") == "1":
        try:
            from metroflow.inference import reevaluate_saved_model

            live_eval = reevaluate_saved_model(model_key, _get_active_dataset_path())
        except Exception as exc:
            eval_error = str(exc)

    preds = load_predictions_slice(limit=25, offset=0)
    pred_col = f"pred_{model_key}"
    sample_rows = []
    for idx, p_row in enumerate(preds, start=1):
        actual = float(p_row.get("y_true", 0.0))
        predicted = float(p_row.get(pred_col, 0.0)) if pred_col in p_row else None
        if predicted is not None:
            diff = abs(actual - predicted)
            err_pct = (diff / actual * 100.0) if actual > 0 else None
            sample_rows.append(
                {
                    "index": idx,
                    "timestamp": p_row.get("date_time", ""),
                    "actual": round(actual, 1),
                    "predicted": round(predicted, 1),
                    "error": round(diff, 1),
                    "error_pct": round(err_pct, 2) if err_pct is not None else "N/A",
                }
            )

    avail_figs = bundle.get("available_figures", {})
    fig_filename = avail_figs.get(figure_name)
    loss_fig = avail_figs.get("training_val_loss")
    scatter_fig = avail_figs.get("actual_vs_pred_scatter")

    model_status = "Evaluated" if row else "Not Trained"
    if live_eval:
        model_status = "Saved Model Re-evaluated (No Retraining)"

    context = {
        **_shared_shell_context(request, active_page),
        "model_key": model_key,
        "model_name": (row or {}).get("display_name", model_key),
        "model_tag": model_tag,
        "model_status": model_status,
        "badge_class": badge_class,
        "description": description,
        "architecture_layers": architecture_layers,
        "architecture_notes": architecture_notes,
        "metrics": row,
        "live_eval": live_eval,
        "eval_error": eval_error,
        "attention_weights": attns,
        "figure_filename": fig_filename,
        "loss_figure": loss_fig,
        "scatter_figure": scatter_fig,
        "sample_rows": sample_rows,
        "hyperparams": (meta.get("selected_hyperparameters") or {}).get(model_key),
        "checkpoint_info": (meta.get("checkpoints") or {}).get(model_key),
        "lookback_hours": meta.get("lookback_hours", 24),
        "matched_row": summary_map.get("affn_lstm_matched") if model_key == "affn_lstm" else None,
    }
    return render(request, "ModelDetail.html", context)


@login_required_custom
def TrainMLP(request):
    return _render_model_detail(
        request=request,
        model_key="existing_mlp",
        model_tag="Fair Tuned Feedforward Baseline",
        badge_class="badge-secondary",
        description="Validation-tuned Multi-Layer Perceptron with LayerNormalization, GELU activations, L2 regularization, and Dropout trained on flattened causal passenger-flow lags, rolling statistics, target calendar features, and past weather.",
        architecture_layers=[
            {"name": "Input Normalization", "spec": "LayerNormalization on causal tabular + lag vector", "notes": "Uses identical historical lags, rolling stats, calendar, and t-1 weather"},
            {"name": "Dense Hidden Stack", "spec": "Validation-tuned Dense + LayerNorm + GELU + Dropout", "notes": "Fairly tuned on Validation split with EarlyStopping"},
            {"name": "Regression Output", "spec": "Dense(1, activation=Linear)", "notes": "1-hour-ahead aggregate passenger flow forecast"},
        ],
        architecture_notes="Unlike the original leaky 100-iteration baseline that dropped date_time, this MLP receives full causal lag features and validation tuning so comparisons with recurrent networks are scientifically fair.",
        active_page="mlp",
        figure_name="actual_vs_pred_existing_mlp",
    )


@login_required_custom
def TrainAFFN(request):
    return _render_model_detail(
        request=request,
        model_key="affn_gru",
        model_tag="Proposed Attention-Fusion GRU",
        badge_class="badge-primary",
        description="Adaptive Feature Fusion Network combining a causal 1D convolutional + GRU temporal sequence encoder with dedicated Calendar and Weather encoders fused via learnable Modality Attention and feature-wise gating.",
        architecture_layers=[
            {"name": "Causal Temporal Conv1D", "spec": "Conv1D(kernel=3, padding='causal', GELU) + LayerNorm", "notes": "Extracts local hourly flow transitions without future leakage"},
            {"name": "GRU Recurrent Encoder", "spec": "GRU sequence encoder -> Dense + LayerNorm", "notes": "Models multi-hour temporal dynamics across lookback window"},
            {"name": "Calendar & Weather Encoders", "spec": "Parallel Dense + LayerNorm branches", "notes": "Encodes cyclical time/holidays and past t-1 meteorological state"},
            {"name": "AdaptiveModalityFusion", "spec": "Softmax modality attention + Sigmoid channel gating + Residual", "notes": "Adaptively weights Flow, Calendar, and Weather representations"},
            {"name": "Regression Head", "spec": "Dense(GELU) + Dropout + Dense(1, Linear)", "notes": "1-hour-ahead aggregate passenger flow forecast"},
        ],
        architecture_notes="Note on scope: Because passenger_flow.csv lacks station IDs and OD graphs, this architecture implements genuine learnable modality-attention fusion (AFFN) rather than fabricated multi-graph convolutions (EMGC).",
        active_page="affn_gru",
        figure_name="actual_vs_pred_affn_gru",
    )


@login_required_custom
def TrainLSTM(request):
    return _render_model_detail(
        request=request,
        model_key="affn_lstm",
        model_tag="Extended Attention-Fusion LSTM",
        badge_class="badge-teal",
        description="Architectural extension replacing the GRU recurrent encoder inside AFFN with Long Short-Term Memory (LSTM) cells, evaluated alongside a parameter-matched LSTM variant under identical data splits and tuning budgets.",
        architecture_layers=[
            {"name": "Causal Temporal Conv1D", "spec": "Conv1D(kernel=3, padding='causal', GELU) + LayerNorm", "notes": "Identical input front-end to AFFN-GRU"},
            {"name": "LSTM Recurrent Encoder", "spec": "LSTM sequence encoder (input/forget/output gates + cell state)", "notes": "Evaluated in both unit-matched and parameter-matched budgets"},
            {"name": "Calendar & Weather Encoders", "spec": "Parallel Dense + LayerNorm branches", "notes": "Identical external feature representations"},
            {"name": "AdaptiveModalityFusion", "spec": "Softmax modality attention + Sigmoid channel gating + Residual", "notes": "Learns dynamic weights across Flow, Calendar, and Weather"},
            {"name": "Regression Head", "spec": "Dense(GELU) + Dropout + Dense(1, Linear)", "notes": "1-hour-ahead aggregate passenger flow forecast"},
        ],
        architecture_notes="Evaluated objectively across 5 random seeds against AFFN-GRU and strong tree/statistical baselines; winner is determined strictly by mean Test RMSE.",
        active_page="affn_lstm",
        figure_name="actual_vs_pred_affn_lstm",
    )


# --------------------------------------------------------------------------
# 6. Model Comparison Dashboard
# --------------------------------------------------------------------------
@login_required_custom
def Graphs(request):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    res = bundle.get("research_results") or {}
    dyn = res.get("dynamic_selection") or {}
    summary_rows = res.get("model_summary") or []
    primary_rows = [r for r in summary_rows if r.get("is_primary")]
    primary_rows.sort(key=lambda r: r.get("rmse_mean", 1e9))

    best_primary = dyn.get("best_primary_model") or {}
    best_overall = dyn.get("best_overall_model") or {}
    best_primary_key = best_primary.get("model_key", "")

    for r in primary_rows:
        r["is_best_primary"] = r["model_key"] == best_primary_key

    # Sample prediction rows across primary models
    preds = load_predictions_slice(limit=25, offset=0)
    multi_sample_rows = []
    for idx, p_row in enumerate(preds, start=1):
        gt = float(p_row.get("y_true", 0.0))
        mlp_p = float(p_row.get("pred_existing_mlp", 0.0))
        gru_p = float(p_row.get("pred_affn_gru", 0.0))
        lstm_p = float(p_row.get("pred_affn_lstm", 0.0))
        errs = {"MLP": abs(gt - mlp_p), "AFFN-GRU": abs(gt - gru_p), "AFFN-LSTM": abs(gt - lstm_p)}
        closest = min(errs, key=errs.get)
        multi_sample_rows.append(
            {
                "index": idx,
                "timestamp": p_row.get("date_time", ""),
                "ground_truth": round(gt, 1),
                "mlp_pred": round(mlp_p, 1),
                "gru_pred": round(gru_p, 1),
                "lstm_pred": round(lstm_p, 1),
                "closest_model": closest,
            }
        )

    bootstrap = res.get("bootstrap_comparisons") or {}
    avail_figs = bundle.get("available_figures", {})

    context = {
        **_shared_shell_context(request, "comparison"),
        "primary_rows": primary_rows,
        "all_rows": summary_rows,
        "best_primary": best_primary,
        "best_overall": best_overall,
        "best_val_selected": dyn.get("best_validation_selected_model"),
        "fastest_learned": dyn.get("most_efficient_learned_model"),
        "bootstrap": bootstrap,
        "gru_vs_lstm_boot": bootstrap.get("affn_gru_vs_affn_lstm"),
        "multi_sample_rows": multi_sample_rows,
        "figures": avail_figs,
        "metadata": res.get("metadata") or {},
    }
    return render(request, "ComparisonDashboard.html", context)


# --------------------------------------------------------------------------
# 7. Advanced Research Benchmarks
# --------------------------------------------------------------------------
@login_required_custom
def AdvancedBenchmarks(request):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    res = bundle.get("research_results") or {}
    tuning = bundle.get("tuning_results") or {}
    ea = res.get("error_analysis") or {}
    summary_rows = res.get("model_summary") or []
    dyn = res.get("dynamic_selection") or {}
    best_key = (dyn.get("best_overall_model") or {}).get("model_key")
    for r in summary_rows:
        r["is_best_overall"] = r["model_key"] == best_key

    # Pivot regime error analysis cleanly for primary & top models
    regime_rows = ea.get("regime_metrics") or []
    selected_regime = request.GET.get("regime", "")

    context = {
        **_shared_shell_context(request, "benchmarks"),
        "all_rows": summary_rows,
        "best_overall": dyn.get("best_overall_model"),
        "bootstrap": res.get("bootstrap_comparisons") or {},
        "lookback_selection": tuning.get("lookback_selection") or {},
        "tuning_trials": (tuning.get("hyperparameter_search") or {}).get("trials") or [],
        "regime_rows": regime_rows,
        "selected_regime": selected_regime,
        "figures": bundle.get("available_figures", {}),
    }
    return render(request, "AdvancedBenchmarks.html", context)


# --------------------------------------------------------------------------
# 8. Ablation Study
# --------------------------------------------------------------------------
@login_required_custom
def AblationStudy(request):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    abl = bundle.get("ablation_results") or {}
    res = bundle.get("research_results") or {}
    rows = abl.get("ablation_summary") or []
    gru_rows = [r for r in rows if r.get("rnn_type") == "GRU"]
    lstm_rows = [r for r in rows if r.get("rnn_type") == "LSTM"]

    context = {
        **_shared_shell_context(request, "ablation"),
        "ablation": abl,
        "gru_rows": gru_rows,
        "lstm_rows": lstm_rows,
        "attention_weights": res.get("attention_weights") or {},
        "figures": bundle.get("available_figures", {}),
    }
    return render(request, "AblationStudy.html", context)


# --------------------------------------------------------------------------
# 9. Experiment History & Background Training Jobs
# --------------------------------------------------------------------------
@login_required_custom
def ExperimentHistory(request):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    res = bundle.get("research_results") or {}
    meta = res.get("metadata") or {}
    per_seed_rows = []
    from metroflow.config import EXPERIMENTS_DIR

    per_seed_path = EXPERIMENTS_DIR / "per_seed_results.csv"
    if per_seed_path.exists():
        per_seed_rows = pd.read_csv(per_seed_path).to_dict(orient="records")

    context = {
        **_shared_shell_context(request, "experiments"),
        "metadata": meta,
        "per_seed_rows": per_seed_rows,
        "cache_status": bundle.get("cache_status") or {},
    }
    return render(request, "ExperimentHistory.html", context)


# --------------------------------------------------------------------------
# 10. Research Export
# --------------------------------------------------------------------------
@login_required_custom
def ResearchExport(request):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    export_files = get_exportable_files()
    file_entries = [
        {
            "name": name,
            "size_kb": round(path.stat().st_size / 1024.0, 2),
        }
        for name, path in export_files.items()
    ]
    figure_files = sorted([p.name for p in FIGURES_DIR.glob("*")]) if FIGURES_DIR.exists() else []

    context = {
        **_shared_shell_context(request, "export"),
        "export_files": file_entries,
        "figure_files": figure_files,
        "metadata": (bundle.get("research_results") or {}).get("metadata") or {},
        "dataset_summary": bundle.get("dataset_summary") or {},
    }
    return render(request, "ResearchExport.html", context)


@login_required_custom
def download_export(request, filename: str):
    export_files = get_exportable_files()
    if filename in export_files:
        p = export_files[filename]
        return FileResponse(open(p, "rb"), as_attachment=True, filename=p.name)
    fig_path = FIGURES_DIR / os.path.basename(filename)
    if fig_path.exists() and fig_path.is_file():
        return FileResponse(open(fig_path, "rb"), as_attachment=True, filename=fig_path.name)
    raise Http404("Export artifact not found.")


def serve_figure(request, filename: str):
    """Serve precomputed PNG/SVG research figures cleanly with cache headers."""
    safe_name = os.path.basename(filename)
    fig_path = FIGURES_DIR / safe_name
    if not fig_path.exists():
        raise Http404("Figure not generated yet.")
    ctype = "image/svg+xml" if safe_name.lower().endswith(".svg") else "image/png"
    resp = FileResponse(open(fig_path, "rb"), content_type=ctype)
    resp["Cache-Control"] = "public, max-age=300"
    return resp


# --------------------------------------------------------------------------
# JSON APIs (Health, Results, Inference, Background Jobs)
# --------------------------------------------------------------------------
def api_health(request):
    cache = is_cache_valid(_get_active_dataset_path())
    return JsonResponse(
        {
            "status": "ok",
            "cache_valid": cache.get("valid", False),
            "experiment_id": cache.get("experiment_id"),
            "job_status": get_job_status().get("status", "idle"),
        }
    )


@login_required_custom
def api_results(request):
    bundle = load_experiment_bundle(_get_active_dataset_path())
    res = bundle.get("research_results") or {}
    return JsonResponse(
        {
            "cache_status": bundle.get("cache_status"),
            "metadata": res.get("metadata"),
            "dynamic_selection": res.get("dynamic_selection"),
            "model_summary": res.get("model_summary"),
            "ablation_summary": (bundle.get("ablation_results") or {}).get("ablation_summary"),
        }
    )


@login_required_custom
def api_predict(request):
    model_key = request.GET.get("model", "affn_gru")
    try:
        offset_from_end = max(1, int(request.GET.get("offset", 1)))
    except ValueError:
        offset_from_end = 1
    try:
        from metroflow.inference import predict_single_timestamp

        out = predict_single_timestamp(model_key, offset_from_end, _get_active_dataset_path())
        return JsonResponse(out)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=400)


@login_required_custom
def api_job_status(request):
    return JsonResponse(get_job_status())


@login_required_custom
def api_job_start(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    job_type = request.POST.get("job_type", "benchmark")
    return JsonResponse(start_background_job(job_type))


@login_required_custom
def api_job_cancel(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    return JsonResponse(cancel_active_job())


def Aboutus(request):
    return redirect("index")


def serve_css(request):
    css_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            return HttpResponse(f.read(), content_type="text/css")
    return HttpResponse("", content_type="text/css")
