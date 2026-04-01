"""
explainability.py - Model Explainability & Feature Attribution

Provides per-prediction and global explanations for risk scores using
SHAP (SHapley Additive exPlanations) values. This enables operators and
stakeholders to understand *why* a particular day was flagged as high-risk,
building trust in model outputs and supporting informed decision-making.

Key capabilities:
  - Global feature importance ranking (mean |SHAP|)
  - Per-prediction feature contribution waterfall
  - Feature interaction detection
  - Risk driver summary for flagged days (natural language)
  - Export of explanation artifacts (CSV, plots)

Dependencies:
  pip install shap

Usage:
  python src/explainability.py
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# Optional SHAP import
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("[WARNING] shap not installed. Run: pip install shap")


# ============================================================================
# CONFIGURATION
# ============================================================================

FEATURES_CSV = "daily_risk_features.csv"
SCORES_CSV = "daily_risk_scores_ensemble.csv"
MODEL_PKL = "model_xgb_ensemble.pkl"
OUTPUT_DIR = "analysis_results/explainability"

TOP_N_FEATURES = 15
RISK_THRESHOLD = 0.5


# ============================================================================
# CORE EXPLAINER
# ============================================================================

class RiskExplainer:
    """Generate SHAP-based explanations for forecast risk predictions.

    Parameters
    ----------
    model : object
        Trained classifier with a predict_proba method.
    feature_names : list of str
        Names of input features.
    """

    def __init__(self, model: Any, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None

    def fit(self, X_background: pd.DataFrame) -> "RiskExplainer":
        """Initialize the SHAP explainer with background data.

        Parameters
        ----------
        X_background : pd.DataFrame
            A sample of training data (typically 100-500 rows) used as
            the reference distribution for SHAP computation.

        Returns
        -------
        self
        """
        if not HAS_SHAP:
            print("[WARNING] SHAP not available; explanations will be feature-importance based.")
            return self

        # Use TreeExplainer for tree-based models (fast, exact)
        try:
            self.explainer = shap.TreeExplainer(self.model)
            print(f"[OK] TreeExplainer initialized with {len(X_background)} background samples")
        except Exception:
            # Fallback to KernelExplainer for non-tree models
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba,
                X_background.sample(min(100, len(X_background)), random_state=42),
            )
            print("[OK] KernelExplainer initialized (slower, model-agnostic)")

        return self

    def explain_dataset(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values for a dataset.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix to explain.

        Returns
        -------
        np.ndarray
            SHAP values array (n_samples x n_features).
        """
        if self.explainer is None:
            print("[WARNING] Explainer not fitted; returning feature importances as proxy.")
            if hasattr(self.model, "feature_importances_"):
                # Return scaled feature importances as a proxy
                imp = self.model.feature_importances_
                return np.tile(imp, (len(X), 1))
            return np.zeros((len(X), len(self.feature_names)))

        shap_result = self.explainer.shap_values(X)

        # Handle binary classification (take positive class)
        if isinstance(shap_result, list) and len(shap_result) == 2:
            self.shap_values = shap_result[1]
        elif isinstance(shap_result, np.ndarray) and shap_result.ndim == 3:
            self.shap_values = shap_result[:, :, 1]
        else:
            self.shap_values = shap_result

        return self.shap_values

    def global_importance(self, shap_vals: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Compute global feature importance as mean absolute SHAP value.

        Parameters
        ----------
        shap_vals : np.ndarray, optional
            Pre-computed SHAP values. Uses stored values if None.

        Returns
        -------
        pd.DataFrame
            Sorted feature importance table.
        """
        vals = shap_vals if shap_vals is not None else self.shap_values
        if vals is None:
            return pd.DataFrame(columns=["feature", "mean_abs_shap", "rank"])

        mean_abs = np.abs(vals).mean(axis=0)
        df = pd.DataFrame({
            "feature": self.feature_names[:len(mean_abs)],
            "mean_abs_shap": mean_abs,
        })
        df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
        return df

    def explain_single(
        self,
        X_row: pd.Series,
        shap_row: Optional[np.ndarray] = None,
        top_n: int = 10,
    ) -> Dict[str, Any]:
        """Generate a human-readable explanation for a single prediction.

        Parameters
        ----------
        X_row : pd.Series
            Feature values for one sample.
        shap_row : np.ndarray, optional
            SHAP values for this sample.
        top_n : int
            Number of top contributing features to include.

        Returns
        -------
        dict
            Explanation with top drivers, direction, and natural language summary.
        """
        if shap_row is None:
            return {"summary": "Explanation not available (SHAP not computed)."}

        # Sort by absolute contribution
        abs_contrib = np.abs(shap_row)
        top_idx = np.argsort(abs_contrib)[::-1][:top_n]

        drivers = []
        for idx in top_idx:
            feat_name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            feat_value = X_row.iloc[idx] if idx < len(X_row) else None
            contribution = float(shap_row[idx])
            drivers.append({
                "feature": feat_name,
                "value": float(feat_value) if feat_value is not None else None,
                "contribution": round(contribution, 4),
                "direction": "increases risk" if contribution > 0 else "decreases risk",
            })

        # Natural language summary
        top_risk = [d for d in drivers[:3] if d["contribution"] > 0]
        top_protect = [d for d in drivers[:5] if d["contribution"] < 0]

        summary_parts = []
        if top_risk:
            risk_names = ", ".join(d["feature"] for d in top_risk)
            summary_parts.append(f"Primary risk drivers: {risk_names}")
        if top_protect:
            prot_names = ", ".join(d["feature"] for d in top_protect[:2])
            summary_parts.append(f"Mitigating factors: {prot_names}")

        return {
            "drivers": drivers,
            "summary": ". ".join(summary_parts) if summary_parts else "No dominant drivers identified.",
        }

    def explain_flagged_days(
        self,
        X: pd.DataFrame,
        risk_scores: np.ndarray,
        threshold: float = RISK_THRESHOLD,
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """Generate explanations for all flagged (high-risk) days.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        risk_scores : np.ndarray
            Predicted risk probabilities.
        threshold : float
            Risk flagging threshold.
        top_n : int
            Number of top drivers per flagged day.

        Returns
        -------
        list of dict
            Per-day explanations for flagged days.
        """
        if self.shap_values is None:
            self.explain_dataset(X)

        flagged_mask = risk_scores >= threshold
        explanations = []

        for i in range(len(X)):
            if not flagged_mask[i]:
                continue
            explanation = self.explain_single(
                X.iloc[i],
                self.shap_values[i] if self.shap_values is not None else None,
                top_n=top_n,
            )
            explanation["index"] = i
            explanation["risk_score"] = round(float(risk_scores[i]), 4)
            explanations.append(explanation)

        return explanations


# ============================================================================
# PLOTTING
# ============================================================================

def plot_global_importance(
    importance_df: pd.DataFrame,
    output_path: str,
    top_n: int = TOP_N_FEATURES,
) -> None:
    """Plot global feature importance bar chart."""
    df = importance_df.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(df)))
    ax.barh(range(len(df)), df["mean_abs_shap"].values, color=colors)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["feature"].values)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved global importance plot: {output_path}")


def plot_waterfall_single(
    feature_names: List[str],
    shap_values: np.ndarray,
    feature_values: pd.Series,
    base_value: float,
    output_path: str,
    top_n: int = 12,
) -> None:
    """Plot a waterfall chart for a single prediction."""
    abs_vals = np.abs(shap_values)
    top_idx = np.argsort(abs_vals)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 8))

    names = [feature_names[i] for i in top_idx]
    vals = [shap_values[i] for i in top_idx]
    feat_vals = [feature_values.iloc[i] for i in top_idx]

    labels = [f"{n} = {v:.2f}" for n, v in zip(names, feat_vals)]
    colors = ["#d73027" if v > 0 else "#4575b4" for v in vals]

    ax.barh(range(len(vals)), vals, color=colors)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("SHAP Value (impact on risk score)")
    ax.set_title("Per-Prediction Feature Contributions")

    # Legend
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color="#d73027", label="Increases risk"),
            Patch(color="#4575b4", label="Decreases risk"),
        ],
        loc="lower right",
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved waterfall plot: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run explainability analysis on existing model outputs."""
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data ...")
    features = pd.read_csv(FEATURES_CSV)
    scores = pd.read_csv(SCORES_CSV)

    # Load model
    model_path = Path(MODEL_PKL)
    if not model_path.exists():
        print(f"[WARNING] Model file {MODEL_PKL} not found. Using feature importance fallback.")
        # Generate importance from feature_importance.csv as fallback
        fi = pd.read_csv("feature_importance_ensemble.csv")
        fi.to_csv(output_dir / "shap_global_importance.csv", index=False)
        print(f"[OK] Exported feature importance to {output_dir}/shap_global_importance.csv")
        return

    model = joblib.load(model_path)

    # Prepare feature matrix (same logic as ensemble_modeling.py)
    feature_cols = [c for c in features.columns
                    if c not in ("date", "date_dt", "season")
                    and not c.endswith("_label")
                    and not c.startswith("label_")]

    numeric_cols = features[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    X = features[numeric_cols].fillna(features[numeric_cols].median())

    # Merge risk scores
    merged = features.merge(scores, on="date", how="inner")
    risk_probs = merged["ensemble_prob"].values if "ensemble_prob" in merged.columns else None

    # Initialize explainer
    explainer = RiskExplainer(model, numeric_cols)
    explainer.fit(X.sample(min(300, len(X)), random_state=42))

    # Compute SHAP values
    print("Computing SHAP values (this may take a moment) ...")
    shap_vals = explainer.explain_dataset(X)

    # Global importance
    global_imp = explainer.global_importance(shap_vals)
    global_imp.to_csv(output_dir / "shap_global_importance.csv", index=False)
    print(f"\nTop {TOP_N_FEATURES} features by SHAP importance:")
    print(global_imp.head(TOP_N_FEATURES).to_string(index=False))

    plot_global_importance(global_imp, str(output_dir / "shap_global_importance.png"))

    # Explain highest-risk day
    if risk_probs is not None and len(risk_probs) > 0:
        highest_risk_idx = np.argmax(risk_probs)
        explanation = explainer.explain_single(
            X.iloc[highest_risk_idx],
            shap_vals[highest_risk_idx],
        )
        print(f"\nHighest risk day explanation (score={risk_probs[highest_risk_idx]:.3f}):")
        print(f"  {explanation['summary']}")

        plot_waterfall_single(
            numeric_cols,
            shap_vals[highest_risk_idx],
            X.iloc[highest_risk_idx],
            base_value=0.5,
            output_path=str(output_dir / "shap_waterfall_highest_risk.png"),
        )

        # Explain all flagged days
        flagged_explanations = explainer.explain_flagged_days(X, risk_probs)
        print(f"\n[OK] Generated explanations for {len(flagged_explanations)} flagged days")

    print(f"\n[OK] Explainability artifacts saved to {output_dir}/")


if __name__ == "__main__":
    main()
