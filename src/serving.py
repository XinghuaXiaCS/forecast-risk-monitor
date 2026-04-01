"""
serving.py - REST API for Real-Time Forecast Risk Scoring

Provides a FastAPI-based service for scoring forecast days in real time,
querying model metadata, and checking system health.

Endpoints:
  POST /score           - Score a single day given its features
  POST /score/batch     - Score multiple days
  GET  /health          - Service health check
  GET  /model/info      - Model metadata and performance summary
  GET  /model/features  - List of expected input features

Usage:
  uvicorn src.serving:app --host 0.0.0.0 --port 8000

Or programmatically:
  from src.serving import create_app
  app = create_app(model_dir="outputs/models")
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False
    print("[WARNING] FastAPI not installed. Run: pip install fastapi uvicorn")


# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_MODEL_DIR = "outputs/models"
DEFAULT_THRESHOLD = 0.5


# ============================================================================
# REQUEST / RESPONSE SCHEMAS
# ============================================================================

if HAS_FASTAPI:

    class DayFeatures(BaseModel):
        """Input features for a single forecast day."""
        temp_mean: float = Field(..., description="Daily mean temperature (C)")
        temp_range: float = Field(0.0, description="Daily temperature range (C)")
        wind_mean: float = Field(0.0, description="Daily mean wind speed (m/s)")
        humid_mean: float = Field(50.0, description="Daily mean humidity (%)")
        cloud_mean: float = Field(4.0, description="Daily mean cloud cover (oktas)")
        rain_total: float = Field(0.0, description="Daily total rainfall (mm)")
        CDD: float = Field(0.0, description="Cooling degree days")
        HDD: float = Field(0.0, description="Heating degree days")
        load_mean: float = Field(0.0, description="Daily mean load (MW)")
        load_std: float = Field(0.0, description="Daily load std dev")
        spread_mean_daily: float = Field(0.0, description="Mean model spread")
        is_weekend: int = Field(0, description="1 if weekend, 0 otherwise")
        is_holiday: int = Field(0, description="1 if holiday, 0 otherwise")
        # Additional features can be passed as extras
        extra_features: Optional[Dict[str, float]] = Field(
            None, description="Additional features as key-value pairs"
        )

    class RiskResponse(BaseModel):
        """Risk scoring response for a single day."""
        risk_score: float
        risk_level: str
        is_flagged: bool
        threshold: float
        top_drivers: List[Dict[str, Any]]
        timestamp: str

    class BatchRequest(BaseModel):
        """Batch scoring request."""
        days: List[DayFeatures]

    class HealthResponse(BaseModel):
        """Service health check."""
        status: str
        model_loaded: bool
        uptime_seconds: float
        timestamp: str

    class ModelInfoResponse(BaseModel):
        """Model metadata."""
        model_name: str
        version: str
        n_features: int
        ensemble_weights: Dict[str, float]
        threshold: float
        test_metrics: Dict[str, Any]


# ============================================================================
# APPLICATION FACTORY
# ============================================================================

def create_app(model_dir: str | Path = DEFAULT_MODEL_DIR) -> "FastAPI":
    """Create and configure the FastAPI application.

    Parameters
    ----------
    model_dir : str or Path
        Directory containing model artifacts (pkl files, metadata).

    Returns
    -------
    FastAPI application instance.
    """
    if not HAS_FASTAPI:
        raise ImportError("FastAPI required. pip install fastapi uvicorn")

    app = FastAPI(
        title="Forecast Risk Monitor API",
        description="Real-time risk scoring for electricity load forecast days. "
                    "Predicts whether a given day will exhibit high forecast error "
                    "based on weather, load, and model features.",
        version="1.0.0",
    )

    state: Dict[str, Any] = {
        "models": {},
        "scaler": None,
        "metadata": {},
        "feature_names": [],
        "start_time": time.time(),
        "loaded": False,
    }

    @app.on_event("startup")
    async def load_models():
        model_path = Path(model_dir)
        try:
            # Load metadata
            meta_path = model_path / "model_metadata.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    state["metadata"] = json.load(f)
                state["feature_names"] = state["metadata"].get("feature_columns", [])

            # Load scaler
            scaler_path = model_path / "scaler.pkl"
            if scaler_path.exists():
                state["scaler"] = joblib.load(scaler_path)

            # Load model files
            for pkl in model_path.glob("model_*.pkl"):
                name = pkl.stem.replace("model_", "")
                state["models"][name] = joblib.load(pkl)

            state["loaded"] = bool(state["models"])
            print(f"[OK] Loaded {len(state['models'])} models from {model_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load models: {e}")

    @app.get("/health", response_model=HealthResponse)
    async def health():
        return HealthResponse(
            status="healthy" if state["loaded"] else "degraded",
            model_loaded=state["loaded"],
            uptime_seconds=round(time.time() - state["start_time"], 1),
            timestamp=datetime.now().isoformat(),
        )

    @app.get("/model/info", response_model=ModelInfoResponse)
    async def model_info():
        meta = state["metadata"]
        return ModelInfoResponse(
            model_name="Forecast Risk Ensemble",
            version="1.0.0",
            n_features=len(state["feature_names"]),
            ensemble_weights=meta.get("ensemble_weights", {"xgb": 0.5, "lgbm": 0.3, "rf": 0.2}),
            threshold=meta.get("optimal_threshold", DEFAULT_THRESHOLD),
            test_metrics=meta.get("metrics", {}),
        )

    @app.get("/model/features")
    async def model_features():
        return {"features": state["feature_names"], "count": len(state["feature_names"])}

    @app.post("/score", response_model=RiskResponse)
    async def score(day: DayFeatures):
        if not state["loaded"]:
            raise HTTPException(503, "Model not loaded")

        features = _build_feature_vector(day, state)
        risk_score = _ensemble_score(features, state)
        threshold = state["metadata"].get("optimal_threshold", DEFAULT_THRESHOLD)

        return RiskResponse(
            risk_score=round(float(risk_score), 4),
            risk_level=_risk_level(risk_score),
            is_flagged=bool(risk_score >= threshold),
            threshold=threshold,
            top_drivers=_top_drivers(features, state),
            timestamp=datetime.now().isoformat(),
        )

    @app.post("/score/batch")
    async def score_batch(batch: BatchRequest):
        if not state["loaded"]:
            raise HTTPException(503, "Model not loaded")

        threshold = state["metadata"].get("optimal_threshold", DEFAULT_THRESHOLD)
        results = []
        for day in batch.days:
            features = _build_feature_vector(day, state)
            risk_score = _ensemble_score(features, state)
            results.append({
                "risk_score": round(float(risk_score), 4),
                "risk_level": _risk_level(risk_score),
                "is_flagged": bool(risk_score >= threshold),
            })

        return {"results": results, "count": len(results), "threshold": threshold}

    return app


# ============================================================================
# HELPERS
# ============================================================================

def _build_feature_vector(day: Any, state: Dict) -> np.ndarray:
    """Convert a DayFeatures request into a feature vector."""
    feature_names = state["feature_names"]

    # Build raw feature dict from the request
    raw = {
        "temp_mean": day.temp_mean,
        "temp_range": day.temp_range,
        "wind_mean": day.wind_mean,
        "humid_mean": day.humid_mean,
        "cloud_mean": day.cloud_mean,
        "rain_total": day.rain_total,
        "CDD": day.CDD,
        "HDD": day.HDD,
        "load_mean": day.load_mean,
        "load_std": day.load_std,
        "spread_mean_daily": day.spread_mean_daily,
        "is_weekend": day.is_weekend,
        "is_holiday": day.is_holiday,
    }

    if day.extra_features:
        raw.update(day.extra_features)

    # Build vector in the expected feature order
    vector = np.array([raw.get(f, 0.0) for f in feature_names]).reshape(1, -1)

    # Apply scaler if available
    scaler = state.get("scaler")
    if scaler is not None and vector.shape[1] == len(feature_names):
        vector = scaler.transform(vector)

    return vector


def _ensemble_score(features: np.ndarray, state: Dict) -> float:
    """Compute weighted ensemble probability."""
    weights = state["metadata"].get("ensemble_weights", {})
    models = state["models"]

    if not models:
        return 0.5

    score = 0.0
    total_w = 0.0
    for name, model in models.items():
        w = weights.get(name, 1.0 / len(models))
        try:
            proba = model.predict_proba(features)[:, 1][0]
            score += proba * w
            total_w += w
        except Exception:
            continue

    return score / max(total_w, 1e-8)


def _risk_level(score: float) -> str:
    if score >= 0.8:
        return "critical"
    elif score >= 0.5:
        return "high"
    elif score >= 0.3:
        return "medium"
    return "low"


def _top_drivers(features: np.ndarray, state: Dict) -> List[Dict[str, Any]]:
    """Return features with highest absolute values as risk driver proxy."""
    feature_names = state["feature_names"]
    vals = features.flatten()
    if len(vals) != len(feature_names):
        return []

    indices = np.argsort(np.abs(vals))[::-1][:5]
    return [
        {"feature": feature_names[i], "value": round(float(vals[i]), 4)}
        for i in indices if i < len(feature_names)
    ]


# ============================================================================
# DEFAULT APP INSTANCE
# ============================================================================

app = create_app() if HAS_FASTAPI else None
