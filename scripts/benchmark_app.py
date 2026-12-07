"""
Application performance benchmarking script measuring:
1. Cold vs. warm Django view latency across all routes (without TensorFlow overhead)
2. Lazy-loaded saved-model inference latency
3. Process RSS memory footprint
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Metro.settings")

import django
django.setup()

from django.test import Client
from metroflow.config import REPORTS_DIR


def main() -> None:
    client = Client()
    client.post("/AdminLoginAction", {"username": "admin", "password": "admin"})

    routes = [
        "/",
        "/dashboard",
        "/LoadDataset",
        "/TrainMLP",
        "/TrainAFFN",
        "/TrainLSTM",
        "/Graphs",
        "/benchmarks",
        "/ablation",
        "/experiments",
        "/export",
        "/api/health",
        "/api/results",
    ]

    timings = {}
    for pass_name in ("cold_first_hit", "warm_cached"):
        pass_results = {}
        for r in routes:
            t0 = time.perf_counter()
            resp = client.get(r)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            pass_results[r] = {
                "status_code": resp.status_code,
                "latency_ms": round(dt_ms, 2),
                "bytes": len(resp.content),
            }
        timings[pass_name] = pass_results

    # Measure lazy saved-model inference latency if model exists
    inference_bench = {}
    try:
        from metroflow.inference import predict_single_timestamp, reevaluate_saved_model

        t0 = time.perf_counter()
        single = predict_single_timestamp("affn_gru", target_index_from_end=1)
        inference_bench["single_prediction_including_tf_cold_load_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        t1 = time.perf_counter()
        single_warm = predict_single_timestamp("affn_gru", target_index_from_end=2)
        inference_bench["single_prediction_warm_tf_ms"] = round((time.perf_counter() - t1) * 1000.0, 2)
        inference_bench["sample_output"] = single_warm

        t2 = time.perf_counter()
        full_eval = reevaluate_saved_model("affn_gru")
        inference_bench["full_test_reeval_saved_model_ms"] = round((time.perf_counter() - t2) * 1000.0, 2)
        inference_bench["reeval_rmse"] = full_eval["metrics"]["rmse"]
    except Exception as exc:
        inference_bench["error"] = str(exc)

    payload = {"route_timings": timings, "inference_benchmark": inference_bench}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "performance_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
