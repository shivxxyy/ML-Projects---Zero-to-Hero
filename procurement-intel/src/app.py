"""FastAPI app exposing procurement intelligence endpoints.

Requires models to be trained first (see README).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union, Dict, Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from .features import load_transactions, make_supplier_features, make_time_series
    from .forecast import forecast_moving_average
except ImportError:  # pragma: no cover
    from features import load_transactions, make_supplier_features, make_time_series
    from forecast import forecast_moving_average


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

CATEGORY_MODEL_PATH = MODELS_DIR / "category_model.joblib"
RISK_BUNDLE_PATH = MODELS_DIR / "risk_model.joblib"
KMEANS_PATH = MODELS_DIR / "kmeans.joblib"
SCALER_PATH = MODELS_DIR / "cluster_scaler.joblib"


app = FastAPI(
    title="Procurement Intelligence API",
    version="1.0.0",
    description="Capstone API: category classification, supplier risk, supplier segmentation, spend forecast."
)


class PredictCategoryRequest(BaseModel):
    text: Union[str, List[str]] = Field(..., description="Line-item description(s)")


class CategoryPrediction(BaseModel):
    label: str
    confidence: float


class PredictCategoryResponse(BaseModel):
    predictions: List[CategoryPrediction]


class PredictRiskRequest(BaseModel):
    supplier_id: Optional[int] = Field(None, description="Supplier ID (preferred).")
    features: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional direct feature payload (overrides supplier_id). "
                    "Keys should match model feature columns if used."
    )


class RiskResponse(BaseModel):
    supplier_id: Optional[int]
    risk_label: int
    risk_probability: float


class SegmentRequest(BaseModel):
    supplier_id: Optional[int] = None
    features: Optional[Dict[str, Any]] = None


class SegmentResponse(BaseModel):
    supplier_id: Optional[int]
    cluster: int


class ForecastResponse(BaseModel):
    freq: str
    horizon: int
    points: List[Dict[str, Any]]


# Lazy-loaded globals (so app can boot even if models missing)
_category_model = None
_risk_bundle = None
_kmeans = None
_cluster_scaler = None


def _load_or_raise(path: Path, name: str):
    if path.exists():
        return joblib.load(path)

    # Common gotcha: training scripts run from inside `src/` may have saved to `src/models/`.
    if path.parent == MODELS_DIR:
        alt = ROOT / "src" / "models" / path.name
        if alt.exists():
            return joblib.load(alt)

    raise HTTPException(
        status_code=500,
        detail=f"Missing {name} artifact at {path}. Train models first (see README)."
    )


def _ensure_models_loaded():
    global _category_model, _risk_bundle, _kmeans, _cluster_scaler
    if _category_model is None:
        _category_model = _load_or_raise(CATEGORY_MODEL_PATH, "category_model")
    if _risk_bundle is None:
        _risk_bundle = _load_or_raise(RISK_BUNDLE_PATH, "risk_model")
    if _kmeans is None:
        _kmeans = _load_or_raise(KMEANS_PATH, "kmeans")
    if _cluster_scaler is None:
        _cluster_scaler = _load_or_raise(SCALER_PATH, "cluster_scaler")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict_category", response_model=PredictCategoryResponse)
def predict_category(req: PredictCategoryRequest):
    _ensure_models_loaded()

    texts = [req.text] if isinstance(req.text, str) else req.text
    labels = _category_model.predict(texts)

    # confidence: max class probability if available
    confs = []
    if hasattr(_category_model, "predict_proba"):
        probs = _category_model.predict_proba(texts)
        confs = probs.max(axis=1).tolist()
    else:
        confs = [0.5] * len(texts)

    preds = [CategoryPrediction(label=str(l), confidence=float(c)) for l, c in zip(labels, confs)]
    return PredictCategoryResponse(predictions=preds)


def _load_transactions_for_app() -> pd.DataFrame:
    # expects user to have generated data under data/transactions.csv by default,
    # but can be replaced by setting an env var or editing this function.
    data_path = ROOT / "data" / "transactions.csv"
    if not data_path.exists():
        raise HTTPException(status_code=500, detail=f"Missing data file at {data_path}. Generate data first.")
    return load_transactions(str(data_path))


def _supplier_row_from_id(df: pd.DataFrame, supplier_id: int) -> pd.DataFrame:
    sup = make_supplier_features(df)
    row = sup[sup["supplier_id"] == supplier_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"supplier_id={supplier_id} not found.")
    return row


@app.post("/predict_risk", response_model=RiskResponse)
def predict_risk(req: PredictRiskRequest):
    _ensure_models_loaded()
    bundle = _risk_bundle
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]

    if req.features is not None:
        X = pd.DataFrame([req.features])
    else:
        if req.supplier_id is None:
            raise HTTPException(status_code=400, detail="Provide supplier_id or features.")
        df = _load_transactions_for_app()
        row = _supplier_row_from_id(df, req.supplier_id)
        # drop label-like cols if present
        X = row.copy()

    # Align to expected columns
    # If the risk model was trained without supplier_name, it won't be in feature_cols
    X = X.copy()
    # drop any unexpected columns not in training features
    keep = [c for c in X.columns if c in feature_cols]
    X = X[keep]

    # add missing expected columns with NaN (pipeline can handle via OHE ignore; numeric NaN might break)
    for c in feature_cols:
        if c not in X.columns:
            X[c] = np.nan

    X = X[feature_cols]

    # Fill numeric NaNs with 0 for safety
    for c in X.select_dtypes(include=["float64","int64"]).columns:
        X[c] = X[c].fillna(0)

    proba = float(model.predict_proba(X)[:, 1][0])
    label = int(proba >= 0.5)

    return RiskResponse(supplier_id=req.supplier_id, risk_label=label, risk_probability=proba)


@app.post("/segment_supplier", response_model=SegmentResponse)
def segment_supplier(req: SegmentRequest):
    _ensure_models_loaded()
    kmeans = _kmeans["kmeans"]
    features = _kmeans["features"]
    scaler = _cluster_scaler["scaler"]

    if req.features is not None:
        X = pd.DataFrame([req.features])
    else:
        if req.supplier_id is None:
            raise HTTPException(status_code=400, detail="Provide supplier_id or features.")
        df = _load_transactions_for_app()
        row = _supplier_row_from_id(df, req.supplier_id)
        X = row

    # ensure features exist
    missing = [f for f in features if f not in X.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features for clustering: {missing}")

    Xf = X[features].copy()
    Xs = scaler.transform(Xf)
    cluster = int(kmeans.predict(Xs)[0])
    return SegmentResponse(supplier_id=req.supplier_id, cluster=cluster)


@app.get("/forecast_spend", response_model=ForecastResponse)
def forecast_spend(horizon: int = 12, freq: str = "W"):
    if horizon <= 0 or horizon > 104:
        raise HTTPException(status_code=400, detail="horizon must be between 1 and 104.")
    if freq not in {"D","W","M"}:
        raise HTTPException(status_code=400, detail="freq must be one of D, W, M.")

    df = _load_transactions_for_app()
    ts = make_time_series(df, freq=freq)  # columns ds, value

    fc = forecast_moving_average(ts, horizon=horizon, k=4)
    points = [{"ds": d.isoformat(), "forecast": float(v)} for d, v in zip(fc["ds"], fc["forecast"])]

    return ForecastResponse(freq=freq, horizon=horizon, points=points)
