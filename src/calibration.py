"""
calibration.py - Probability Calibration for Risk Scores

Ensures that predicted risk probabilities are well-calibrated: when the
model says 70% risk, approximately 70% of such days should truly be bad.
This is essential for operational decision-making where the probability
value itself (not just the ranking) drives action.

Methods:
  - Platt scaling (logistic regression on raw probabilities)
  - Isotonic regression (non-parametric monotonic calibration)
  - Reliability diagram generation
  - Expected Calibration Error (ECE) computation

Usage:
  python src/calibration.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

# ============================================================================
# CONFIGURATION
# ============================================================================

SCORES_CSV = "daily_risk_scores_ensemble.csv"
OUTPUT_DIR = "analysis_results/calibration"
N_BINS = 10


# ============================================================================
# CALIBRATION
# ============================================================================

class ProbabilityCalibrator:
    """Calibrate model probabilities using Platt scaling or isotonic regression.

    Parameters
    ----------
    method : str
        'platt' for logistic regression or 'isotonic' for isotonic regression.
    """

    def __init__(self, method: str = "platt"):
        self.method = method
        self.calibrator = None

    def fit(self, raw_probas: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        """Fit the calibrator on validation data.

        Parameters
        ----------
        raw_probas : np.ndarray
            Uncalibrated predicted probabilities.
        y_true : np.ndarray
            True binary labels.

        Returns
        -------
        self
        """
        if self.method == "platt":
            self.calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            self.calibrator.fit(raw_probas.reshape(-1, 1), y_true)
        elif self.method == "isotonic":
            self.calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
            self.calibrator.fit(raw_probas, y_true)
        else:
            raise ValueError(f"Unknown calibration method: {self.method}")

        print(f"[OK] Calibrator fitted (method={self.method})")
        return self

    def transform(self, raw_probas: np.ndarray) -> np.ndarray:
        """Calibrate raw probabilities.

        Parameters
        ----------
        raw_probas : np.ndarray
            Uncalibrated probabilities.

        Returns
        -------
        np.ndarray
            Calibrated probabilities.
        """
        if self.calibrator is None:
            raise RuntimeError("Calibrator not fitted. Call fit() first.")

        if self.method == "platt":
            return self.calibrator.predict_proba(raw_probas.reshape(-1, 1))[:, 1]
        else:
            return self.calibrator.predict(raw_probas)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS,
) -> float:
    """Compute Expected Calibration Error (ECE).

    ECE measures the average gap between predicted probability and actual
    frequency across bins. Lower is better (0 = perfectly calibrated).

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities.
    n_bins : int
        Number of equal-width bins.

    Returns
    -------
    float
        ECE value.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true)

    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if i == n_bins - 1:
            mask = mask | (y_prob == bin_edges[i + 1])

        n_bin = mask.sum()
        if n_bin == 0:
            continue

        avg_predicted = y_prob[mask].mean()
        avg_actual = y_true[mask].mean()
        ece += (n_bin / total) * abs(avg_actual - avg_predicted)

    return ece


def plot_reliability_diagram(
    y_true: np.ndarray,
    probas_dict: Dict[str, np.ndarray],
    output_path: str,
    n_bins: int = N_BINS,
) -> None:
    """Plot reliability diagram comparing calibrated vs uncalibrated probabilities.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    probas_dict : dict
        Mapping of label -> probability array (e.g. {"Raw": raw_p, "Platt": cal_p}).
    output_path : str
        Path to save the plot.
    n_bins : int
        Number of calibration bins.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = ["#d73027", "#4575b4", "#1a9850", "#ff7f00"]

    # Reliability diagram
    ax1.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated", alpha=0.7)

    for i, (label, probas) in enumerate(probas_dict.items()):
        fraction_pos, mean_pred = calibration_curve(y_true, probas, n_bins=n_bins, strategy="uniform")
        brier = brier_score_loss(y_true, probas)
        ece = expected_calibration_error(y_true, probas, n_bins)
        ax1.plot(
            mean_pred, fraction_pos, "s-",
            color=colors[i % len(colors)],
            label=f"{label} (Brier={brier:.4f}, ECE={ece:.4f})",
        )

    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Fraction of Positives")
    ax1.set_title("Reliability Diagram")
    ax1.legend(loc="lower right")
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])

    # Histogram of predicted probabilities
    for i, (label, probas) in enumerate(probas_dict.items()):
        ax2.hist(probas, bins=30, alpha=0.5, label=label, color=colors[i % len(colors)])

    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Count")
    ax2.set_title("Distribution of Predicted Probabilities")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved reliability diagram: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FORECAST RISK MONITOR - PROBABILITY CALIBRATION")
    print("=" * 70)

    if not Path(SCORES_CSV).exists():
        print(f"[WARNING] {SCORES_CSV} not found. Run ensemble_modeling.py first.")
        return

    scores = pd.read_csv(SCORES_CSV)

    if "actual" not in scores.columns or "ensemble_prob" not in scores.columns:
        print("[WARNING] Required columns (actual, ensemble_prob) not found.")
        return

    y_true = scores["actual"].values
    raw_proba = scores["ensemble_prob"].values

    print(f"Loaded {len(scores)} predictions")

    # Split: use first 70% for calibration fitting, last 30% for evaluation
    split_idx = int(len(scores) * 0.7)
    y_cal, y_eval = y_true[:split_idx], y_true[split_idx:]
    p_cal, p_eval = raw_proba[:split_idx], raw_proba[split_idx:]

    # Raw calibration metrics
    raw_brier = brier_score_loss(y_eval, p_eval)
    raw_ece = expected_calibration_error(y_eval, p_eval)
    print(f"\nRaw ensemble:  Brier={raw_brier:.4f}, ECE={raw_ece:.4f}")

    probas_to_plot = {"Raw Ensemble": p_eval}

    # Platt scaling
    platt = ProbabilityCalibrator(method="platt")
    platt.fit(p_cal, y_cal)
    p_platt = platt.transform(p_eval)
    platt_brier = brier_score_loss(y_eval, p_platt)
    platt_ece = expected_calibration_error(y_eval, p_platt)
    print(f"Platt scaling: Brier={platt_brier:.4f}, ECE={platt_ece:.4f}")
    probas_to_plot["Platt Scaling"] = p_platt

    # Isotonic regression
    isotonic = ProbabilityCalibrator(method="isotonic")
    isotonic.fit(p_cal, y_cal)
    p_isotonic = isotonic.transform(p_eval)
    isotonic_brier = brier_score_loss(y_eval, p_isotonic)
    isotonic_ece = expected_calibration_error(y_eval, p_isotonic)
    print(f"Isotonic:      Brier={isotonic_brier:.4f}, ECE={isotonic_ece:.4f}")
    probas_to_plot["Isotonic Regression"] = p_isotonic

    # Plot reliability diagram
    plot_reliability_diagram(
        y_eval, probas_to_plot,
        str(output_dir / "reliability_diagram.png"),
    )

    # Save calibration comparison
    comparison = pd.DataFrame({
        "method": ["Raw Ensemble", "Platt Scaling", "Isotonic Regression"],
        "brier_score": [raw_brier, platt_brier, isotonic_brier],
        "ece": [raw_ece, platt_ece, isotonic_ece],
    })
    comparison.to_csv(output_dir / "calibration_comparison.csv", index=False)
    print(f"\nCalibration comparison:")
    print(comparison.to_string(index=False))

    print(f"\n[OK] Calibration artifacts saved to {output_dir}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
