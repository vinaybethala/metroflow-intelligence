"""
Integration tests for Django routes, authentication, API responses, lazy TF loading,
and frontend/export consistency.
"""
import json
import os
import sys
from pathlib import Path

import django
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "Metro.settings")
django.setup()

from django.test import Client
from metroflow.config import EXPERIMENTS_DIR


def test_views_module_does_not_eagerly_import_tensorflow():
    # Verify MetroApp.views does not bind tensorflow at module scope
    import MetroApp.views as views
    assert "tensorflow" not in vars(views)


def test_public_pages_and_health_api():
    client = Client()
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"MetroFlow Intelligence" in r_home.content
    # Ensure no old fabricated numbers leak onto homepage
    for forbidden in (b"0.2752", b"0.2526", b"0.2498", b"0.2858"):
        assert forbidden not in r_home.content

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    payload = json.loads(r_health.content)
    assert payload["status"] == "ok"


def test_authenticated_pages_and_dashboard_export_consistency():
    client = Client()
    # Unauthenticated redirect check
    assert client.get("/dashboard").status_code == 302

    # Login
    r_login = client.post("/AdminLoginAction", {"username": "admin", "password": "admin"})
    assert r_login.status_code == 302

    for route in (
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
        "/api/results",
        "/api/jobs/status",
    ):
        resp = client.get(route)
        assert resp.status_code == 200, f"Route {route} returned {resp.status_code}"

    # Verify /Graphs displays the exact dynamically computed winner RMSE from research_results.json
    res_path = EXPERIMENTS_DIR / "research_results.json"
    if res_path.exists():
        with open(res_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        best_primary = res["dynamic_selection"]["best_primary_model"]
        graphs_html = client.get("/Graphs").content.decode("utf-8")
        assert best_primary["display_name"] in graphs_html
        assert str(best_primary["rmse_mean"]) in graphs_html
