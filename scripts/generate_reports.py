"""
Generate all 15 publication-quality research figures (PNG & SVG) from saved experiment artifacts.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metroflow.config import EXPERIMENTS_DIR, FIGURES_DIR
from metroflow.visualization import generate_all_research_figures


def main() -> None:
    with open(EXPERIMENTS_DIR / "research_results.json", "r", encoding="utf-8") as f:
        results_payload = json.load(f)
    predictions_df = pd.read_csv(EXPERIMENTS_DIR / "predictions.csv")

    ablation_payload = None
    abl_path = EXPERIMENTS_DIR / "ablation_results.json"
    if abl_path.exists():
        with open(abl_path, "r", encoding="utf-8") as f:
            ablation_payload = json.load(f)

    generated = generate_all_research_figures(
        results_payload=results_payload,
        predictions_df=predictions_df,
        ablation_payload=ablation_payload,
        out_dir=FIGURES_DIR,
    )
    print(f"Generated {len(generated)} figure pairs (PNG + SVG) in {FIGURES_DIR}:")
    for k, files in generated.items():
        print(f"  - {k}: {files}")


if __name__ == "__main__":
    main()
