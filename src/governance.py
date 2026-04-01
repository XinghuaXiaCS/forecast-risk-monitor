"""
governance.py - Model Governance, Drift Detection & Model Card Generation

Provides production governance capabilities for the forecast risk model:
  - Data drift detection (PSI, Kolmogorov-Smirnov) to alert when retraining is needed
  - Prediction drift monitoring (score distribution shifts over time)
  - Automated model card generation (purpose, performance, limitations, ethics)
  - Model version registry for tracking lineage and reproducibility

These practices are essential for any ML system operating in a regulated or
high-stakes environment where model decisions impact operational outcomes.

Usage:
  python src/governance.py
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# CONFIGURATION
# ============================================================================

SCORES_CSV = "daily_risk_scores_ensemble.csv"
FEATURES_CSV = "daily_risk_features.csv"
LABELS_CSV = "daily_labels.csv"
IMPORTANCE_CSV = "feature_importance_ensemble.csv"
OUTPUT_DIR = "analysis_results/governance"

PSI_THRESHOLD = 0.20    # Population Stability Index alert threshold
KS_ALPHA = 0.05         # Significance level for KS test
PSI_N_BINS = 20


# ============================================================================
# DRIFT DETECTION
# ============================================================================

@dataclass
class DriftReport:
    """Results of a drift detection check."""
    timestamp: str = ""
    n_reference: int = 0
    n_current: int = 0
    feature_psi: Dict[str, float] = field(default_factory=dict)
    feature_ks: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    prediction_drift_psi: Optional[float] = None
    alerts: List[str] = field(default_factory=list)
    overall_status: str = "OK"


class DriftMonitor:
    """Monitor feature and prediction distribution drift.

    Compares a reference (training) distribution against a current (production
    or test) distribution using two complementary methods:

    - PSI (Population Stability Index): Binned divergence measure.
      < 0.10 = stable, 0.10-0.20 = moderate shift, > 0.20 = significant drift.

    - Kolmogorov-Smirnov test: Non-parametric test for distribution equality.
      p-value < alpha indicates statistically significant drift.

    Parameters
    ----------
    psi_threshold : float
        PSI value above which an alert is triggered.
    ks_alpha : float
        Significance level for KS tests.
    n_bins : int
        Number of bins for PSI computation.
    """

    def __init__(
        self,
        psi_threshold: float = PSI_THRESHOLD,
        ks_alpha: float = KS_ALPHA,
        n_bins: int = PSI_N_BINS,
    ):
        self.psi_threshold = psi_threshold
        self.ks_alpha = ks_alpha
        self.n_bins = n_bins

    def check(
        self,
        reference: pd.DataFrame,
        current: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
        prediction_col: Optional[str] = None,
    ) -> DriftReport:
        """Run drift detection between reference and current datasets.

        Parameters
        ----------
        reference : pd.DataFrame
            Training / reference distribution.
        current : pd.DataFrame
            Production / current distribution.
        feature_columns : list of str, optional
            Columns to check. If None, checks all shared numeric columns.
        prediction_col : str, optional
            Column containing model predictions for prediction drift check.

        Returns
        -------
        DriftReport
        """
        report = DriftReport(
            timestamp=datetime.now().isoformat(),
            n_reference=len(reference),
            n_current=len(current),
        )

        if feature_columns is None:
            shared = set(reference.columns) & set(current.columns)
            feature_columns = [
                c for c in shared
                if pd.api.types.is_numeric_dtype(reference[c])
                and c not in ("date",)
            ]

        for col in feature_columns:
            ref_vals = reference[col].dropna().values
            cur_vals = current[col].dropna().values

            if len(ref_vals) < 10 or len(cur_vals) < 10:
                continue

            # PSI
            psi = self._compute_psi(ref_vals, cur_vals)
            report.feature_psi[col] = round(psi, 4)

            if psi > self.psi_threshold:
                report.alerts.append(
                    f"FEATURE DRIFT: '{col}' PSI={psi:.4f} > threshold {self.psi_threshold}"
                )

            # KS test
            ks_stat, ks_pval = scipy_stats.ks_2samp(ref_vals, cur_vals)
            report.feature_ks[col] = (round(ks_stat, 4), round(ks_pval, 6))

        # Prediction drift
        if prediction_col and prediction_col in reference.columns and prediction_col in current.columns:
            pred_psi = self._compute_psi(
                reference[prediction_col].dropna().values,
                current[prediction_col].dropna().values,
            )
            report.prediction_drift_psi = round(pred_psi, 4)
            if pred_psi > self.psi_threshold:
                report.alerts.append(
                    f"PREDICTION DRIFT: PSI={pred_psi:.4f} > threshold {self.psi_threshold}"
                )

        report.overall_status = "ALERT" if report.alerts else "OK"
        return report

    def _compute_psi(self, reference: np.ndarray, current: np.ndarray) -> float:
        """Compute Population Stability Index between two distributions."""
        bins = np.percentile(reference, np.linspace(0, 100, self.n_bins + 1))
        bins[0], bins[-1] = -np.inf, np.inf
        bins = np.unique(bins)

        ref_counts = np.histogram(reference, bins=bins)[0]
        cur_counts = np.histogram(current, bins=bins)[0]

        # Laplace smoothing to avoid log(0)
        ref_pct = (ref_counts + 1) / (len(reference) + len(bins) - 1)
        cur_pct = (cur_counts + 1) / (len(current) + len(bins) - 1)

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return psi


# ============================================================================
# MODEL CARD GENERATION
# ============================================================================

class ModelCardGenerator:
    """Generate a structured model card documenting the model's purpose,
    performance, limitations, and ethical considerations.

    Follows the framework from Mitchell et al. (2019) "Model Cards for
    Model Reporting".
    """

    def __init__(self, model_name: str = "Forecast Risk Ensemble", version: str = "1.0.0"):
        self.model_name = model_name
        self.version = version

    def generate(
        self,
        metrics: Dict[str, Any],
        feature_count: int,
        training_size: int,
        drift_status: Optional[str] = None,
        top_features: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Build a model card dictionary.

        Parameters
        ----------
        metrics : dict
            Evaluation metrics (AUC, F1, precision, recall, etc.).
        feature_count : int
            Number of features used.
        training_size : int
            Number of training samples.
        drift_status : str, optional
            Latest drift monitoring status.
        top_features : list of str, optional
            Top N most important features.

        Returns
        -------
        dict
            Structured model card.
        """
        card = {
            "model_details": {
                "name": self.model_name,
                "version": self.version,
                "type": "Weighted ensemble: XGBoost (50%) + LightGBM (30%) + Random Forest (20%)",
                "date_created": datetime.now().strftime("%Y-%m-%d"),
                "task": "Binary classification (good vs bad forecast day)",
                "framework": "scikit-learn, XGBoost, LightGBM",
            },
            "intended_use": {
                "primary_use": "Identify days at high risk of poor electricity load forecast "
                               "performance before the forecast day, enabling preemptive "
                               "operational adjustments.",
                "primary_users": "Forecast operations team, grid dispatch planners.",
                "out_of_scope": [
                    "Automated decision-making without human review",
                    "Application to regions outside the training zone without retraining",
                    "Use as sole basis for dispatch scheduling",
                ],
            },
            "training_data": {
                "source": "Yes Energy - Christchurch NZ load zone (half-hourly, 2022-2024)",
                "size": f"{training_size} days",
                "features": f"{feature_count} features (weather, load, model, calendar)",
                "label": "bad_binary (1 = severity score above 80th percentile)",
                "class_balance": "Approximately 20% positive (bad days)",
                "top_features": top_features or [],
            },
            "evaluation": {
                "split_strategy": "Temporal: train 2022-01 to 2024-06, val Jul-Sep 2024, test Oct-Dec 2024",
                "metrics": metrics,
            },
            "ethical_considerations": {
                "privacy": "No personally identifiable information used. All features "
                           "are derived from weather observations and aggregated load data.",
                "fairness": "Not applicable for this use case (no protected attributes involved).",
                "environmental": "Model predictions help reduce energy waste from poor "
                                 "dispatch decisions based on inaccurate forecasts.",
            },
            "limitations": [
                "Trained on a single NZ load zone; generalisation to other zones requires retraining.",
                "Novel weather patterns not represented in training data may be missed.",
                "Feature distributions may shift over time; drift monitoring is required.",
                "Threshold must be recalibrated when operational cost assumptions change.",
            ],
            "monitoring": {
                "drift_status": drift_status or "Not yet checked",
                "retraining_cadence": "Quarterly, or when drift alerts trigger",
                "escalation": "Alert operations lead if PSI > 0.20 on any top-10 feature",
            },
        }
        return card

    def save(self, card: Dict[str, Any], output_dir: str | Path) -> None:
        """Save model card as JSON and Markdown."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # JSON
        with open(output_dir / "model_card.json", "w") as f:
            json.dump(card, f, indent=2, default=str)

        # Markdown
        md_lines = [f"# Model Card: {card['model_details']['name']}\n"]
        for section, content in card.items():
            title = section.replace("_", " ").title()
            md_lines.append(f"\n## {title}\n")
            if isinstance(content, dict):
                for k, v in content.items():
                    label = k.replace("_", " ").title()
                    if isinstance(v, list):
                        md_lines.append(f"**{label}:**\n")
                        for item in v:
                            md_lines.append(f"- {item}")
                        md_lines.append("")
                    elif isinstance(v, dict):
                        md_lines.append(f"**{label}:**\n")
                        for kk, vv in v.items():
                            md_lines.append(f"- {kk}: {vv}")
                        md_lines.append("")
                    else:
                        md_lines.append(f"**{label}:** {v}\n")
            elif isinstance(content, list):
                for item in content:
                    md_lines.append(f"- {item}")
                md_lines.append("")

        with open(output_dir / "model_card.md", "w") as f:
            f.write("\n".join(md_lines))

        print(f"[OK] Model card saved to {output_dir}/model_card.json and model_card.md")


# ============================================================================
# MODEL VERSION REGISTRY
# ============================================================================

class ModelRegistry:
    """Simple file-based model version registry for tracking lineage.

    Each entry records: version, timestamp, config hash, metrics,
    feature set, and file paths.
    """

    def __init__(self, registry_path: str | Path = "model_registry.json"):
        self.registry_path = Path(registry_path)
        self.entries: List[Dict[str, Any]] = []
        if self.registry_path.exists():
            with open(self.registry_path) as f:
                self.entries = json.load(f)

    def register(
        self,
        version: str,
        metrics: Dict[str, float],
        feature_count: int,
        model_files: List[str],
        notes: str = "",
    ) -> None:
        """Register a new model version."""
        entry = {
            "version": version,
            "timestamp": datetime.now().isoformat(),
            "metrics": metrics,
            "feature_count": feature_count,
            "model_files": model_files,
            "notes": notes,
        }
        self.entries.append(entry)
        with open(self.registry_path, "w") as f:
            json.dump(self.entries, f, indent=2)
        print(f"[OK] Registered model version {version}")

    def latest(self) -> Optional[Dict[str, Any]]:
        """Return the latest registered version."""
        return self.entries[-1] if self.entries else None

    def history(self) -> pd.DataFrame:
        """Return version history as a DataFrame."""
        if not self.entries:
            return pd.DataFrame()
        return pd.DataFrame(self.entries)


# ============================================================================
# MAIN
# ============================================================================

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FORECAST RISK MONITOR - GOVERNANCE CHECKS")
    print("=" * 70)

    # --- Load data ---
    scores = pd.read_csv(SCORES_CSV) if Path(SCORES_CSV).exists() else None
    features = pd.read_csv(FEATURES_CSV) if Path(FEATURES_CSV).exists() else None
    labels = pd.read_csv(LABELS_CSV) if Path(LABELS_CSV).exists() else None
    importance = pd.read_csv(IMPORTANCE_CSV) if Path(IMPORTANCE_CSV).exists() else None

    # --- 1. Drift Detection ---
    print("\n--- Drift Detection ---")
    if features is not None and "date" in features.columns:
        dates = features["date"].astype(int)
        midpoint = dates.quantile(0.7)
        ref_data = features[dates <= midpoint]
        cur_data = features[dates > midpoint]

        numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != "date"]

        monitor = DriftMonitor()
        drift_report = monitor.check(ref_data, cur_data, feature_columns=numeric_cols)

        print(f"  Reference period: {len(ref_data)} days")
        print(f"  Current period:   {len(cur_data)} days")
        print(f"  Status: {drift_report.overall_status}")
        print(f"  Alerts: {len(drift_report.alerts)}")

        if drift_report.alerts:
            for alert in drift_report.alerts[:10]:
                print(f"    {alert}")

        # Save PSI report
        psi_df = pd.DataFrame([
            {"feature": k, "psi": v} for k, v in drift_report.feature_psi.items()
        ]).sort_values("psi", ascending=False)
        psi_df.to_csv(output_dir / "drift_psi_report.csv", index=False)
        print(f"\n  Top drifted features:")
        print(psi_df.head(10).to_string(index=False))

        drift_status = drift_report.overall_status
    else:
        print("  [WARNING] Features file not available for drift detection.")
        drift_status = "Not checked"

    # --- 2. Model Card ---
    print("\n--- Model Card Generation ---")
    metrics = {}
    if scores is not None and "actual" in scores.columns and "ensemble_prob" in scores.columns:
        from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
        y_true = scores["actual"].values
        y_prob = scores["ensemble_prob"].values
        y_pred = scores["ensemble_pred"].values if "ensemble_pred" in scores.columns else (y_prob >= 0.5).astype(int)
        metrics = {
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "f1": round(float(f1_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        }

    top_features = []
    if importance is not None and "feature" in importance.columns:
        top_features = importance.head(10)["feature"].tolist()

    card_gen = ModelCardGenerator()
    card = card_gen.generate(
        metrics=metrics,
        feature_count=len(features.columns) if features is not None else 0,
        training_size=len(features) if features is not None else 0,
        drift_status=drift_status,
        top_features=top_features,
    )
    card_gen.save(card, output_dir)

    # --- 3. Model Registry ---
    print("\n--- Model Version Registry ---")
    registry = ModelRegistry(output_dir / "model_registry.json")
    registry.register(
        version="1.0.0",
        metrics=metrics,
        feature_count=len(features.columns) if features is not None else 0,
        model_files=["model_xgb_ensemble.pkl", "model_lgbm_ensemble.pkl", "model_rf_ensemble.pkl"],
        notes="Initial ensemble model with 90+ features, leakage-fixed.",
    )

    print(f"\n[OK] Governance artifacts saved to {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
