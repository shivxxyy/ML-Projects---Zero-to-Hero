"""Feature engineering utilities for procurement-intel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd


def load_transactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "date","supplier_id","supplier_name","amount","currency",
        "country","contract_type","payment_terms","description","category"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    df["supplier_id"] = df["supplier_id"].astype(int)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=["date","amount","supplier_id"])
    return df


def make_supplier_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per supplier with RFM-ish metrics + attributes."""
    snapshot_date = df["date"].max() + pd.Timedelta(days=1)

    agg = df.groupby("supplier_id").agg(
        last_date=("date", "max"),
        num_orders=("date", "count"),
        total_spend=("amount", "sum"),
        avg_order_value=("amount", "mean"),
        std_order_value=("amount", "std"),
    ).reset_index()

    agg["recency_days"] = (snapshot_date - agg["last_date"]).dt.days
    agg["std_order_value"] = agg["std_order_value"].fillna(0.0)

    # Attach static-ish attributes (take mode per supplier)
    attrs = (df.groupby("supplier_id")
               .agg(
                   supplier_name=("supplier_name", "first"),
                   country=("country", lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0]),
                   contract_type=("contract_type", lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0]),
                   payment_terms=("payment_terms", lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0]),
                   currency=("currency", lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0]),
               )
               .reset_index())

    sup = agg.merge(attrs, on="supplier_id", how="left")

    # sanity
    sup["total_spend"] = sup["total_spend"].astype(float)
    sup["avg_order_value"] = sup["avg_order_value"].astype(float)
    sup["num_orders"] = sup["num_orders"].astype(int)
    sup["recency_days"] = sup["recency_days"].astype(int)
    return sup


def make_risk_label_dropoff(sup: pd.DataFrame) -> pd.Series:
    """Proxy risk label: 'drop-off' = long recency + historically meaningful spend.

    This is a common pattern in capstones when real labels are unavailable.
    You can replace this function with real risk labels later.
    """
    # Thresholds chosen to create a workable minority class
    # Spend threshold is the median of total_spend to avoid extreme sensitivity
    spend_thr = float(sup["total_spend"].median())
    recency_thr = int(np.percentile(sup["recency_days"], 70))  # top 30% most stale
    risk = ((sup["recency_days"] >= recency_thr) & (sup["total_spend"] >= spend_thr)).astype(int)
    return risk


def make_time_series(df: pd.DataFrame, freq: Literal["D","W","M"]="W") -> pd.DataFrame:
    """Aggregate spend to daily/weekly/monthly series."""
    ts = (df.set_index("date")
            .resample(freq)["amount"]
            .sum()
            .to_frame(name="value")
            .reset_index()
            .rename(columns={"date": "ds"}))
    return ts


def moving_average_forecast(values: np.ndarray, horizon: int, k: int = 7) -> np.ndarray:
    """Forecast future values using trailing moving average of window k."""
    values = np.asarray(values, dtype=float).copy()
    preds = []
    for _ in range(horizon):
        window = values[-k:] if len(values) >= k else values
        pred = float(np.mean(window)) if len(window) else 0.0
        preds.append(pred)
        values = np.append(values, pred)
    return np.array(preds, dtype=float)