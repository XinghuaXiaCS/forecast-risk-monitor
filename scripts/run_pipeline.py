"""
Master Pipeline Script - Forecast Risk Monitor

Runs the complete analysis pipeline end-to-end:
  1. Data ingestion & gap filling (data_ingestion.py)
  2. Performance labeling (performance_labeling.py)
  3. Risk feature engineering (risk_feature_builder.py)
  4. Predictive modeling - single model (predictive_modeling.py)
  5. Ensemble modeling (ensemble_modeling.py)
  6. Prediction analysis & error deep dive (prediction_analysis.py, error_analysis.py)
  7. Visualizations (visualization.py)
  8. Improvement recommendations (recommendations.py)

Usage:
    python scripts/run_pipeline.py

Note:
    Steps 1-3 require the raw data files (load_actual_fcst_data.json,
    weather data CSV, .swt file) which are proprietary to Yes Energy and
    not included in this repository. Steps 4+ can be run using the sample
    outputs provided in data/sample/.
"""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

print("=" * 80)
print("FORECAST RISK MONITOR - COMPLETE ANALYSIS PIPELINE")
print("=" * 80)

# Check if required intermediate files exist
required_files = [
    "daily_risk_scores.csv",
    "daily_risk_features.csv",
    "daily_labels.csv",
    "feature_importance.csv",
]

missing_files = [f for f in required_files if not Path(f).exists()]

if missing_files:
    print("\n[WARNING] Missing intermediate files:")
    for f in missing_files:
        print(f"   - {f}")
    print("\nRun steps 1-3 first, or copy sample data from data/sample/.")
    print("See README.md for details.")
    sys.exit(1)

print("\n[OK] All required intermediate files found.")

# --- Step 4: Prediction analysis ---
print("\n" + "=" * 80)
print("STEP 4: Running Prediction Analysis ...")
print("=" * 80)

try:
    result = subprocess.run(
        [sys.executable, str(SRC_DIR / "prediction_analysis.py")],
        capture_output=True, text=True, check=True,
    )
    print(result.stdout)
except subprocess.CalledProcessError as e:
    print(f"[ERROR] Prediction analysis failed: {e}")
    print(e.stdout)
    print(e.stderr)
    sys.exit(1)

# --- Step 5: Visualizations ---
print("\n" + "=" * 80)
print("STEP 5: Generating Visualizations ...")
print("=" * 80)

try:
    result = subprocess.run(
        [sys.executable, str(SRC_DIR / "visualization.py")],
        capture_output=True, text=True, check=True,
    )
    print(result.stdout)
except subprocess.CalledProcessError as e:
    print(f"[WARNING] Visualization failed (continuing): {e.stderr[:200]}")

# --- Step 6: Recommendations ---
print("\n" + "=" * 80)
print("STEP 6: Generating Improvement Recommendations ...")
print("=" * 80)

try:
    result = subprocess.run(
        [sys.executable, str(SRC_DIR / "recommendations.py")],
        capture_output=True, text=True, check=True,
    )
    print(result.stdout)
except subprocess.CalledProcessError as e:
    print(f"[WARNING] Recommendations failed (continuing): {e.stderr[:200]}")

# --- Summary ---
print("\n" + "=" * 80)
print("PIPELINE COMPLETE")
print("=" * 80)

output_dir = Path("analysis_results")
if output_dir.exists():
    csv_files = sorted(output_dir.glob("*.csv"))
    png_files = sorted(output_dir.glob("*.png"))
    print(f"\n[OK] Generated {len(csv_files) + len(png_files)} output files in analysis_results/")
    if csv_files:
        print("\nCSV reports:")
        for f in csv_files:
            print(f"  - {f.name}")
    if png_files:
        print("\nVisualizations:")
        for f in png_files:
            print(f"  - {f.name}")

print("\n" + "=" * 80)
