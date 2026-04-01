"""
model_diagnostics.py

Diagnostics for predictive_modeling.py outputs.

Analyzes:
- Threshold vs precision/recall/F1
- Why recall is limited at the chosen threshold
- False negatives and false positives at operational threshold
- Error breakdown by key feature groups (season, weather_regime_id, etc.)

Inputs (must exist in working directory):
    - daily_risk_scores.csv  (from predictive_modeling.py)
    - daily_risk_features.csv
    - daily_labels.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    confusion_matrix,
    classification_report,
)

# -------------------------------------------------------------------
# CONFIG
# -------------------------------------------------------------------

SCORES_PATH = "daily_risk_scores.csv"
FEATURES_PATH = "daily_risk_features.csv"
LABELS_PATH = "daily_labels.csv"

OPERATIONAL_THRESHOLD = 0.789
TARGET_COL = "bad_binary"

DATE_COL_SCORES = "date"     # YYYY-MM-DD string
DATE_COL_FEATURES = "date"   # int YYYYMMDD
DATE_COL_LABELS = "date"     # int YYYYMMDD


# -------------------------------------------------------------------
# LOADING & MERGE
# -------------------------------------------------------------------

def load_scores():
    scores = pd.read_csv(SCORES_PATH)
    scores["date_dt"] = pd.to_datetime(scores[DATE_COL_SCORES])
    return scores


def load_features():
    feats = pd.read_csv(FEATURES_PATH)
    feats["date_dt"] = pd.to_datetime(feats[DATE_COL_FEATURES].astype(str))
    return feats


def load_labels():
    labs = pd.read_csv(LABELS_PATH)
    labs["date_dt"] = pd.to_datetime(labs[DATE_COL_LABELS].astype(str))
    return labs


def build_merged_df():
    scores = load_scores()
    feats = load_features()
    labs = load_labels()

    # Keep only target + multi-class from labels to avoid leakage
    labs_target = labs[["date_dt", TARGET_COL, "label_3class"]].copy()

    # Merge
    df = scores.merge(feats, on="date_dt", how="left", suffixes=("", "_feat"))
    df = df.merge(labs_target, on="date_dt", how="left", suffixes=("", "_lab"))

    # Check for unlabeled rows
    unlabeled = df[df[TARGET_COL].isna()]
    if not unlabeled.empty:
        print("WARNING: Some rows in risk_scores do not have matching labels!")
        print(unlabeled[[DATE_COL_SCORES, "split"]].head())

    return df


# -------------------------------------------------------------------
# METRIC UTILITIES
# -------------------------------------------------------------------

def compute_metrics_at_threshold(y_true, y_score, threshold: float):
    y_pred = (y_score >= threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=3)

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cm": cm,
        "report": report,
    }


def threshold_sweep(y_true, y_score, thresholds=None):
    if thresholds is None:
        thresholds = np.linspace(0.1, 0.9, 17)

    rows = []
    for t in thresholds:
        m = compute_metrics_at_threshold(y_true, y_score, t)
        rows.append({
            "threshold": t,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
        })
    return pd.DataFrame(rows)


def plot_threshold_sweep(df_thr: pd.DataFrame):
    plt.figure(figsize=(8, 5))
    plt.plot(df_thr["threshold"], df_thr["precision"], marker="o", label="Precision")
    plt.plot(df_thr["threshold"], df_thr["recall"], marker="o", label="Recall")
    plt.plot(df_thr["threshold"], df_thr["f1"], marker="o", label="F1")
    plt.axvline(OPERATIONAL_THRESHOLD, linestyle="--",
                label=f"chosen thr={OPERATIONAL_THRESHOLD:.3f}")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Precision / Recall / F1 vs Threshold")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_roc_pr(y_true, y_score, title_suffix=""):
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"ROC Curve{title_suffix} (AUC={roc_auc:.3f})")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.grid(True)

    # Precision-Recall
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision)
    plt.title(f"Precision-Recall Curve{title_suffix}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------------
# ERROR ANALYSIS
# -------------------------------------------------------------------

def analyze_errors(df_split: pd.DataFrame, threshold: float):
    """
    Focus on false negatives (FN) and false positives (FP) at given threshold.
    """
    df = df_split.copy()
    y_true = df[TARGET_COL].astype(int).values
    y_score = df["risk_score"].values
    y_pred = (y_score >= threshold).astype(int)

    df["y_pred"] = y_pred

    fn = df[(df[TARGET_COL] == 1) & (df["y_pred"] == 0)]
    fp = df[(df[TARGET_COL] == 0) & (df["y_pred"] == 1)]
    tp = df[(df[TARGET_COL] == 1) & (df["y_pred"] == 1)]
    tn = df[(df[TARGET_COL] == 0) & (df["y_pred"] == 0)]

    print(f"\n=== Error Analysis at threshold={threshold:.3f} ===")
    print(f"TP: {len(tp)}, FP: {len(fp)}, FN: {len(fn)}, TN: {len(tn)}")

    # 1) Risk score distributions
    print("\n--- Risk score stats for bad days ---")
    print("TP (correctly flagged bad days):")
    print(tp["risk_score"].describe())
    print("\nFN (missed bad days):")
    print(fn["risk_score"].describe())

    # 2) Top missed bad days
    print("\n--- Top 10 missed bad days (sorted by risk_score) ---")
    cols_to_show = [
        "date", "risk_score", TARGET_COL,
        "mae_load_s1", "spread_mean_daily", "spread_max_daily",
        "ramp_mean", "temp_mean", "temp_mean_ramp", "weather_regime_id",
        "load_dev_from_norm", "is_business_day_y", "season_x", "doy",
    ]
    cols_to_show = [c for c in cols_to_show if c in df.columns]

    top_fn = fn.sort_values("risk_score", ascending=False).head(10)
    if not top_fn.empty:
        print(top_fn[cols_to_show])
    else:
        print("(No false negatives at this threshold.)")

    # 3) FN rate by group
    for group_col in ["season_x", "weather_regime_id", "dow_x", "is_business_day_y"]:
        if group_col not in df.columns:
            continue
        print(f"\n--- FN rate by {group_col} ---")
        grp = df.groupby(group_col)[[TARGET_COL, "y_pred"]].sum()
        grp = grp.rename(columns={TARGET_COL: "n_bad_true", "y_pred": "n_pred_bad"})
        grp["fn"] = grp["n_bad_true"] - grp["n_pred_bad"]
        grp["recall_group"] = np.where(
            grp["n_bad_true"] > 0,
            grp["n_pred_bad"] / grp["n_bad_true"],
            np.nan,
        )
        print(grp.sort_index())

    return fn, fp, tp, tn


def performance_by_group(df_split: pd.DataFrame, threshold: float, group_col: str):
    if group_col not in df_split.columns:
        print(f"\nColumn '{group_col}' not in df; skipping group performance.")
        return

    print(f"\n=== Performance by {group_col} at threshold={threshold:.3f} ===")
    rows = []
    for val, sub in df_split.groupby(group_col):
        y_true = sub[TARGET_COL].astype(int).values
        y_score = sub["risk_score"].values
        y_pred = (y_score >= threshold).astype(int)

        # skip groups with no bad days (cannot compute recall)
        if y_true.sum() == 0:
            continue

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0
        )
        rows.append({
            group_col: val,
            "n_samples": len(sub),
            "n_bad": int(y_true.sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    if not rows:
        print("No groups with bad days.")
        return

    df_res = pd.DataFrame(rows).sort_values("recall")
    print(df_res)
    return df_res


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

def main():
    df = build_merged_df()

    # Keep only rows where we actually have labels
    df_labeled = df[df[TARGET_COL].notna()].copy()
    if df_labeled.empty:
        print("No rows with valid labels; cannot run diagnostics.")
        return

    # Which splits have labeled data?
    print("\n=== Labeled rows per split ===")
    split_counts = df_labeled["split"].value_counts()
    print(split_counts)

    # Prefer test, else val, else train
    preferred_order = ["test", "val", "train"]
    chosen_split = None
    for sp in preferred_order:
        if sp in split_counts.index:
            chosen_split = sp
            break

    print(f"\nChosen split for detailed diagnostics: {chosen_split}")
    df_split = df_labeled[df_labeled["split"] == chosen_split].copy()

    # Prepare y_true and y_score for this split
    y_true = df_split[TARGET_COL].astype(int).values
    y_score = df_split["risk_score"].values

    print(f"{chosen_split.capitalize()} split size (with labels):", len(df_split))
    print(f"{chosen_split.capitalize()} bad-day count:", int(y_true.sum()))

    # 1) ROC & PR curves
    plot_roc_pr(y_true, y_score, title_suffix=f" ({chosen_split})")

    # 2) Threshold sweep
    thr_grid = np.linspace(0.2, 0.9, 15)
    df_thr = threshold_sweep(y_true, y_score, thresholds=thr_grid)
    print(f"\n=== Threshold Sweep ({chosen_split}) ===")
    print(df_thr)
    plot_threshold_sweep(df_thr)

    # 3) Metrics at operational threshold
    metrics = compute_metrics_at_threshold(y_true, y_score, OPERATIONAL_THRESHOLD)
    print(f"\n=== {chosen_split.capitalize()} Metrics at Operational Threshold ===")
    print(f"Threshold: {OPERATIONAL_THRESHOLD:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall:    {metrics['recall']:.3f}")
    print(f"F1:        {metrics['f1']:.3f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print(metrics["cm"])
    print("\nClassification report:")
    print(metrics["report"])

    # 4) Error analysis
    fn, fp, tp, tn = analyze_errors(df_split, OPERATIONAL_THRESHOLD)

    # 5) Group performance
    for group_col in ["season_x", "weather_regime_id", "dow_x", "is_business_day_y"]:
        performance_by_group(df_split, OPERATIONAL_THRESHOLD, group_col)


if __name__ == "__main__":
    main()
