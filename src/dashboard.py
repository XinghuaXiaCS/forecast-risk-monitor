"""
dashboard.py - Interactive Risk Monitoring Dashboard Generator

Generates a standalone HTML dashboard summarising model performance,
risk score distributions, feature importance, and governance status.
The dashboard is self-contained (no external dependencies) and can be
opened directly in a browser or served via any static file server.

Usage:
  python src/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

SCORES_CSV = "daily_risk_scores_ensemble.csv"
LABELS_CSV = "daily_labels.csv"
IMPORTANCE_CSV = "feature_importance_ensemble.csv"
PERFORMANCE_CSV = "ensemble_performance_comparison.csv"
OUTPUT_PATH = "analysis_results/dashboard.html"


# ============================================================================
# DASHBOARD GENERATOR
# ============================================================================

class DashboardGenerator:
    """Generate a self-contained HTML dashboard from model outputs."""

    def generate(
        self,
        scores_df: Optional[pd.DataFrame] = None,
        labels_df: Optional[pd.DataFrame] = None,
        importance_df: Optional[pd.DataFrame] = None,
        performance_df: Optional[pd.DataFrame] = None,
        model_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build the HTML dashboard string.

        Returns
        -------
        str
            Complete HTML document.
        """
        # Prepare data for charts
        summary = self._compute_summary(scores_df, labels_df)
        risk_dist = self._risk_distribution(scores_df) if scores_df is not None else []
        top_features = self._top_features(importance_df) if importance_df is not None else []
        daily_scores = self._daily_timeline(scores_df) if scores_df is not None else []

        return self._render_html(summary, risk_dist, top_features, daily_scores, model_info or {})

    def _compute_summary(self, scores_df, labels_df) -> Dict[str, Any]:
        summary = {"total_days": 0, "flagged_days": 0, "actual_bad": 0, "auc": "N/A"}
        if scores_df is not None:
            summary["total_days"] = len(scores_df)
            if "ensemble_pred" in scores_df.columns:
                summary["flagged_days"] = int(scores_df["ensemble_pred"].sum())
            if "actual" in scores_df.columns:
                summary["actual_bad"] = int(scores_df["actual"].sum())
                if "ensemble_prob" in scores_df.columns:
                    from sklearn.metrics import roc_auc_score
                    try:
                        summary["auc"] = f"{roc_auc_score(scores_df['actual'], scores_df['ensemble_prob']):.4f}"
                    except Exception:
                        pass
        return summary

    def _risk_distribution(self, scores_df) -> List[Dict]:
        if "ensemble_prob" not in scores_df.columns:
            return []
        bins = np.arange(0, 1.05, 0.05)
        counts, _ = np.histogram(scores_df["ensemble_prob"], bins=bins)
        return [{"bin": f"{bins[i]:.2f}-{bins[i+1]:.2f}", "count": int(counts[i])} for i in range(len(counts))]

    def _top_features(self, importance_df, top_n=15) -> List[Dict]:
        if importance_df is None or "feature" not in importance_df.columns:
            return []
        imp_col = [c for c in importance_df.columns if "importance" in c.lower()]
        if not imp_col:
            return []
        df = importance_df.head(top_n)
        return [{"feature": row["feature"], "importance": round(float(row[imp_col[0]]), 4)} for _, row in df.iterrows()]

    def _daily_timeline(self, scores_df) -> List[Dict]:
        if scores_df is None or "date" not in scores_df.columns or "ensemble_prob" not in scores_df.columns:
            return []
        df = scores_df.sort_values("date").tail(90)  # Last 90 days
        return [{"date": str(row["date"]), "score": round(float(row["ensemble_prob"]), 3)} for _, row in df.iterrows()]

    def _render_html(self, summary, risk_dist, top_features, daily_scores, model_info) -> str:
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Forecast Risk Monitor - Dashboard</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f0f2f5; color: #333; }}
.header {{ background: linear-gradient(135deg, #1a365d, #2d5f8a); color: white; padding: 24px 32px; }}
.header h1 {{ font-size: 24px; font-weight: 600; }}
.header p {{ font-size: 14px; opacity: 0.85; margin-top: 4px; }}
.container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 24px; }}
.card {{ background: white; border-radius: 8px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.card .label {{ font-size: 13px; color: #666; text-transform: uppercase; letter-spacing: 0.5px; }}
.card .value {{ font-size: 32px; font-weight: 700; margin-top: 4px; }}
.card .value.green {{ color: #16a34a; }}
.card .value.red {{ color: #dc2626; }}
.card .value.blue {{ color: #2563eb; }}
.panels {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
.panel {{ background: white; border-radius: 8px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.panel h3 {{ font-size: 16px; margin-bottom: 12px; color: #1a365d; }}
.bar {{ display: flex; align-items: center; margin-bottom: 6px; }}
.bar .name {{ width: 200px; font-size: 12px; text-align: right; padding-right: 8px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.bar .fill {{ height: 18px; border-radius: 3px; background: #3b82f6; min-width: 2px; }}
.bar .val {{ font-size: 11px; color: #666; margin-left: 6px; }}
.timeline {{ width: 100%; background: white; border-radius: 8px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 24px; }}
.timeline h3 {{ font-size: 16px; margin-bottom: 12px; color: #1a365d; }}
.timeline-chart {{ display: flex; align-items: flex-end; gap: 1px; height: 120px; }}
.timeline-bar {{ flex: 1; background: #93c5fd; border-radius: 2px 2px 0 0; min-width: 2px; position: relative; }}
.timeline-bar.high {{ background: #ef4444; }}
.timeline-bar.medium {{ background: #f59e0b; }}
.footer {{ text-align: center; padding: 16px; font-size: 12px; color: #999; }}
@media (max-width: 768px) {{ .panels {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="header">
  <h1>Forecast Risk Monitor</h1>
  <p>Operational dashboard - Electricity load forecast risk assessment</p>
</div>
<div class="container">
  <div class="cards">
    <div class="card"><div class="label">Total Days Evaluated</div><div class="value blue">{summary['total_days']}</div></div>
    <div class="card"><div class="label">Days Flagged High-Risk</div><div class="value red">{summary['flagged_days']}</div></div>
    <div class="card"><div class="label">Actual Bad Forecast Days</div><div class="value red">{summary['actual_bad']}</div></div>
    <div class="card"><div class="label">Ensemble ROC-AUC</div><div class="value green">{summary['auc']}</div></div>
  </div>

  <div class="timeline">
    <h3>Risk Score Timeline (Last 90 Days)</h3>
    <div class="timeline-chart">
      {''.join(f'<div class="timeline-bar {"high" if d["score"]>=0.5 else "medium" if d["score"]>=0.3 else ""}" style="height:{max(int(d["score"]*100),2)}%" title="Date: {d["date"]}, Score: {d["score"]}"></div>' for d in daily_scores)}
    </div>
  </div>

  <div class="panels">
    <div class="panel">
      <h3>Top Features by Importance</h3>
      {''.join(f'<div class="bar"><div class="name">{f["feature"]}</div><div class="fill" style="width:{int(f["importance"]/max(top_features[0]["importance"],0.001)*200)}px"></div><div class="val">{f["importance"]:.4f}</div></div>' for f in top_features) if top_features else '<p style="color:#999">No feature importance data available</p>'}
    </div>
    <div class="panel">
      <h3>Risk Score Distribution</h3>
      {''.join(f'<div class="bar"><div class="name" style="width:90px">{d["bin"]}</div><div class="fill" style="width:{min(int(d["count"]/max(max(r["count"] for r in risk_dist),1)*200),200)}px;background:{"#ef4444" if float(d["bin"].split("-")[0])>=0.5 else "#f59e0b" if float(d["bin"].split("-")[0])>=0.3 else "#93c5fd"}"></div><div class="val">{d["count"]}</div></div>' for d in risk_dist) if risk_dist else '<p style="color:#999">No score distribution data available</p>'}
    </div>
  </div>
</div>
<div class="footer">
  Forecast Risk Monitor v1.0 - Built at Yes Energy (Auckland, 2024) - Jayden Xia
</div>
</body>
</html>"""


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("FORECAST RISK MONITOR - GENERATING DASHBOARD")
    print("=" * 70)

    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(SCORES_CSV) if Path(SCORES_CSV).exists() else None
    labels = pd.read_csv(LABELS_CSV) if Path(LABELS_CSV).exists() else None
    importance = pd.read_csv(IMPORTANCE_CSV) if Path(IMPORTANCE_CSV).exists() else None

    gen = DashboardGenerator()
    html = gen.generate(
        scores_df=scores,
        labels_df=labels,
        importance_df=importance,
    )

    with open(output_path, "w") as f:
        f.write(html)

    print(f"[OK] Dashboard saved to {output_path}")
    print(f"     Open in browser: file://{output_path.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
