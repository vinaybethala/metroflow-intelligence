"""
Controlled background job manager for offline/async retraining and benchmark execution.
Prevents duplicate concurrent training jobs and tracks stage/progress/errors.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from .config import EXPERIMENTS_DIR, PROJECT_ROOT

JOB_STATUS_PATH = EXPERIMENTS_DIR / "job_status.json"
_JOB_LOCK = threading.Lock()
_ACTIVE_PROC: Optional[subprocess.Popen] = None


def _write_status(payload: Dict) -> None:
    JOB_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(JOB_STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_job_status() -> Dict:
    if not JOB_STATUS_PATH.exists():
        return {
            "status": "idle",
            "job_type": None,
            "stage": "Ready",
            "progress_pct": 0,
            "message": "No background training job has been run in this session.",
        }
    try:
        with open(JOB_STATUS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"status": "idle", "stage": "Ready", "progress_pct": 0}


def start_background_job(job_type: str = "benchmark") -> Dict:
    """
    Launch an isolated subprocess for retraining / full benchmark / ablation
    with duplicate-job prevention.
    """
    global _ACTIVE_PROC
    with _JOB_LOCK:
        if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
            return {
                "started": False,
                "reason": "A training/benchmark job is already running.",
                "current_status": get_job_status(),
            }

        script_map = {
            "validate": PROJECT_ROOT / "scripts" / "validate_dataset.py",
            "tuning": PROJECT_ROOT / "scripts" / "run_tuning.py",
            "benchmark": PROJECT_ROOT / "scripts" / "run_experiments.py",
            "ablation": PROJECT_ROOT / "scripts" / "run_ablation.py",
            "reports": PROJECT_ROOT / "scripts" / "generate_reports.py",
        }
        script_path = script_map.get(job_type)
        if not script_path or not script_path.exists():
            return {"started": False, "reason": f"Unknown job type: {job_type}"}

        status_payload = {
            "status": "running",
            "job_type": job_type,
            "stage": f"Executing {script_path.name}",
            "progress_pct": 15,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "finished_utc": None,
            "error": None,
        }
        _write_status(status_payload)

        proc = subprocess.Popen(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _ACTIVE_PROC = proc

        def _monitor():
            global _ACTIVE_PROC
            stdout, stderr = proc.communicate()
            with _JOB_LOCK:
                if proc.returncode == 0:
                    _write_status(
                        {
                            "status": "completed",
                            "job_type": job_type,
                            "stage": f"Completed {script_path.name}",
                            "progress_pct": 100,
                            "started_utc": status_payload["started_utc"],
                            "finished_utc": datetime.now(timezone.utc).isoformat(),
                            "error": None,
                            "log_tail": (stdout or "")[-1000:],
                        }
                    )
                else:
                    _write_status(
                        {
                            "status": "failed",
                            "job_type": job_type,
                            "stage": f"Failed {script_path.name}",
                            "progress_pct": 0,
                            "started_utc": status_payload["started_utc"],
                            "finished_utc": datetime.now(timezone.utc).isoformat(),
                            "error": (stderr or stdout or "Unknown error")[-1000:],
                        }
                    )
                _ACTIVE_PROC = None

        threading.Thread(target=_monitor, daemon=True).start()
        return {"started": True, "status": status_payload}


def cancel_active_job() -> Dict:
    global _ACTIVE_PROC
    with _JOB_LOCK:
        if _ACTIVE_PROC is not None and _ACTIVE_PROC.poll() is None:
            _ACTIVE_PROC.terminate()
            _write_status(
                {
                    "status": "cancelled",
                    "job_type": get_job_status().get("job_type"),
                    "stage": "Cancelled by user",
                    "progress_pct": 0,
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            _ACTIVE_PROC = None
            return {"cancelled": True}
        return {"cancelled": False, "reason": "No active background job."}
