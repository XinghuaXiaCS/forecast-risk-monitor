"""
anomaly_detection.py - Unsupervised Anomaly Detection for Emerging Risk Patterns

Complements the supervised ensemble classifier with unsupervised anomaly
detection (Isolation Forest) to identify novel risk patterns that the
labelled training data may not cover. This is critical for detecting
emerging or evolving risks that differ from historical patterns.

Key capabilities:
  - Isolation Forest anomaly scoring on the feature space
  - Comparison: supervised risk score vs unsupervised anomaly score
  - Identification of "blind spots" (anomalous days the supervised model missed)
  - Seasonal anomaly profiling

Usage:
  python src/anomaly_detection.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ============================================================================
# CONFIGURATION
# ============================================================================

FEATURES_CSV = "daily_risk_features.csv"
SCORES_CSV = "daily_risk_scores_ensemble.csv"
LABELS_CSV = "daily_labels.csv"
OUTPUT_DIR = "analysis_results/anomaly_detection"

CONTAMINATION = 0.15   # Expected proportion of anomalies
RANDOM_STATE = 42


# ============================================================================
# ISOLATION FOREST ANOMALY DETECTOR
# ============================================================================

class ForecastAnomalyDetector:
    """Unsupervised anomaly detection using Isolation Forest.

    Isolation Forest works by randomly partitioning feature space; anomalies
    (unusual observations) require fewer splits to isolate, resulting in
    shorter path lengths and lower anomaly scores.

    This provides a complementary signal to the supervised ensemble:
    - Supervised model: "Does this day look like historical bad days?"
    - Anomaly detector: "Does this day look unusual compared to ALL days?"

    Days that are anomalous but NOT flagged by the supervised model represent
    potential blind spots -- novel risk patterns worth investigating.

    Parameters
    ----------
    contamination : float
        Expected fraction of anomalies (0.0 to 0.5).
    n_estimators : int
        Number of isolation trees.
    random_state : int
        Seed for reproducibility.
    """

    def __init__(
        self,
        contamination: float = CONTAMINATION,
        n_estimators: int = 200,
        random_state: int = RANDOM_STATE,
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.feature_names: List[str] = []

    def fit_predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit the anomaly detector and return scores.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (numeric columns only).

        Returns
        -------
        pd.DataFrame
            Original index with columns: anomaly_score, is_anomaly.
            anomaly_score: lower = more anomalous (range roughly -0.5 to 0.5).
        """
        self.feature_names = X.columns.tolist()

        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.fillna(X.median()))

        # Fit Isolation Forest
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        predictions = self.model.fit_predict(X_scaled)
        scores = self.model.decision_function(X_scaled)

        result = pd.DataFrame({
            "anomaly_score": scores,
            "is_anomaly": (predictions == -1).astype(int),
        }, index=X.index)

        n_anomalies = result["is_anomaly"].sum()
        print(f"[OK] Isolation Forest: {n_anomalies} anomalies detected "
              f"({n_anomalies / len(X) * 100:.1f}%) out of {len(X)} days")

        return result

    def find_blind_spots(
        self,
        anomaly_results: pd.DataFrame,
        supervised_predictions: pd.Series,
        actual_labels: pd.Series,
    ) -> pd.DataFrame:
        """Identify blind spots: anomalous days missed by the supervised model.

        These are days that are:
        - Flagged as anomalous by Isolation Forest
        - NOT flagged as high-risk by the supervised ensemble
        - Actually bad days (if labels are available)

        Parameters
        ----------
        anomaly_results : pd.DataFrame
            Output from fit_predict().
        supervised_predictions : pd.Series
            Binary predictions from the supervised ensemble.
        actual_labels : pd.Series
            Ground truth labels (0/1).

        Returns
        -------
        pd.DataFrame
            Blind spot days with their scores and features.
        """
        combined = pd.DataFrame({
            "anomaly_score": anomaly_results["anomaly_score"].values,
            "is_anomaly": anomaly_results["is_anomaly"].values,
            "supervised_pred": supervised_predictions.values,
            "actual": actual_labels.values,
        })

        # Blind spots: anomalous AND missed by supervised model AND actually bad
        blind_spots = combined[
            (combined["is_anomaly"] == 1) &
            (combined["supervised_pred"] == 0) &
            (combined["actual"] == 1)
        ]

        # Also track: anomalous but not flagged (regardless of actual label)
        unseen_anomalies = combined[
            (combined["is_anomaly"] == 1) &
            (combined["supervised_pred"] == 0)
        ]

        print(f"[OK] Blind spot analysis:")
        print(f"  Total anomalies: {combined['is_anomaly'].sum()}")
        print(f"  Anomalies missed by supervised model: {len(unseen_anomalies)}")
        print(f"  Of those, actually bad days: {len(blind_spots)}")

        return blind_spots

    def feature_contribution_to_anomalies(
        self,
        X: pd.DataFrame,
        anomaly_mask: pd.Series,
    ) -> pd.DataFrame:
        """Identify which features differ most between anomalies and normal days.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        anomaly_mask : pd.Series
            Boolean mask indicating anomalous days.

        Returns
        -------
        pd.DataFrame
            Features ranked by their contribution to anomaly detection.
        """
        normal = X[~anomaly_mask]
        anomalous = X[anomaly_mask]

        if len(anomalous) == 0 or len(normal) == 0:
            return pd.DataFrame(columns=["feature", "normal_mean", "anomaly_mean", "diff_std"])

        results = []
        for col in X.columns:
            n_mean = normal[col].mean()
            a_mean = anomalous[col].mean()
            pooled_std = X[col].std()
            if pooled_std > 0:
                diff_std = abs(a_mean - n_mean) / pooled_std
            else:
                diff_std = 0.0

            results.append({
                "feature": col,
                "normal_mean": round(n_mean, 4),
                "anomaly_mean": round(a_mean, 4),
                "diff_std": round(diff_std, 4),
            })

        df = pd.DataFrame(results).sort_values("diff_std", ascending=False)
        return df.reset_index(drop=True)


# ============================================================================
# PLOTTING
# ============================================================================

def plot_anomaly_vs_supervised(
    anomaly_scores: np.ndarray,
    supervised_scores: np.ndarray,
    actual_labels: np.ndarray,
    output_path: str,
) -> None:
    """Scatter plot of anomaly score vs supervised risk score."""
    fig, ax = plt.subplots(figsize=(10, 8))

    good = actual_labels == 0
    bad = actual_labels == 1

    ax.scatter(
        supervised_scores[good], anomaly_scores[good],
        c="green", alpha=0.4, s=20, label="Good days",
    )
    ax.scatter(
        supervised_scores[bad], anomaly_scores[bad],
        c="red", alpha=0.6, s=40, label="Bad days", marker="x",
    )

    ax.set_xlabel("Supervised Ensemble Risk Score")
    ax.set_ylabel("Isolation Forest Anomaly Score (lower = more anomalous)")
    ax.set_title("Supervised Risk vs Unsupervised Anomaly Detection")
    ax.legend()
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, label="Anomaly boundary")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved anomaly comparison plot: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FORECAST RISK MONITOR - UNSUPERVISED ANOMALY DETECTION")
    print("=" * 70)

    # Load data
    features = pd.read_csv(FEATURES_CSV)
    scores = pd.read_csv(SCORES_CSV)
    labels = pd.read_csv(LABELS_CSV)

    # Prepare numeric features
    exclude_cols = {"date", "date_dt", "season"}
    numeric_cols = [
        c for c in features.select_dtypes(include=[np.number]).columns
        if c not in exclude_cols
        and not c.endswith("_label")
        and not c.startswith("label_")
    ]

    X = features[numeric_cols].fillna(features[numeric_cols].median())
    print(f"Feature matrix: {X.shape[0]} days x {X.shape[1]} features")

    # Fit anomaly detector
    detector = ForecastAnomalyDetector(contamination=0.15)
    anomaly_results = detector.fit_predict(X)

    # Merge with supervised scores
    merged = features[["date"]].copy()
    merged["anomaly_score"] = anomaly_results["anomaly_score"].values
    merged["is_anomaly"] = anomaly_results["is_anomaly"].values
    merged = merged.merge(scores, on="date", how="inner")
    merged = merged.merge(labels[["date", "bad_binary"]], on="date", how="inner")

    # Find blind spots
    if "ensemble_pred" in merged.columns and "bad_binary" in merged.columns:
        blind_spots = detector.find_blind_spots(
            anomaly_results.loc[merged.index],
            merged["ensemble_pred"],
            merged["bad_binary"],
        )

    # Feature contribution analysis
    anomaly_mask = anomaly_results["is_anomaly"].astype(bool)
    contribution = detector.feature_contribution_to_anomalies(X, anomaly_mask)
    contribution.to_csv(output_dir / "anomaly_feature_contributions.csv", index=False)
    print(f"\nTop features differentiating anomalies from normal days:")
    print(contribution.head(10).to_string(index=False))

    # Plot
    if "ensemble_prob" in merged.columns:
        plot_anomaly_vs_supervised(
            merged["anomaly_score"].values,
            merged["ensemble_prob"].values,
            merged["bad_binary"].values if "bad_binary" in merged.columns else np.zeros(len(merged)),
            str(output_dir / "anomaly_vs_supervised.png"),
        )

    # Save results
    anomaly_results.to_csv(output_dir / "anomaly_scores.csv", index=False)

    print(f"\n[OK] Anomaly detection artifacts saved to {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
