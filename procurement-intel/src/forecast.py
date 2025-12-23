"""Time series forecasting utilities and CLI."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

try:
    from .features import load_transactions, make_time_series, moving_average_forecast
except ImportError:  # pragma: no cover
    from features import load_transactions, make_time_series, moving_average_forecast


def _make_lag_features(ts: pd.DataFrame) -> pd.DataFrame:
    # ts columns: ds, value
    df = ts.copy().sort_values("ds").reset_index(drop=True)
    df["value"] = df["value"].astype(float)

    for lag in [1, 2, 4, 8, 12]:
        df[f"lag_{lag}"] = df["value"].shift(lag)

    df["rolling_mean_4"] = df["value"].rolling(4).mean()
    df["rolling_mean_8"] = df["value"].rolling(8).mean()

    df["weekofyear"] = df["ds"].dt.isocalendar().week.astype(int)
    df["month"] = df["ds"].dt.month.astype(int)

    return df.dropna().reset_index(drop=True)


def evaluate_forecasts(ts: pd.DataFrame, horizon: int = 12) -> None:
    # Evaluate by holding out last horizon points
    ts = ts.sort_values("ds").reset_index(drop=True)
    if len(ts) < (horizon + 20):
        raise ValueError("Not enough points for evaluation. Generate more data or reduce horizon.")

    train = ts.iloc[:-horizon].copy()
    test = ts.iloc[-horizon:].copy()

    y_train = train["value"].values
    y_test = test["value"].values

    # Moving average baseline
    ma_preds = moving_average_forecast(y_train, horizon=horizon, k=4)  # 4 weeks window

    mae_ma = mean_absolute_error(y_test, ma_preds)
    rmse_ma = mean_squared_error(y_test, ma_preds, squared=False)

    # RandomForest on lag features (one-step-ahead, non-iterative holdout)
    df_feat = _make_lag_features(ts)
    split_idx = len(df_feat) - horizon
    train_feat = df_feat.iloc[:split_idx]
    test_feat = df_feat.iloc[split_idx:]

    feature_cols = [c for c in train_feat.columns if c not in ("ds", "value")]
    X_train = train_feat[feature_cols]
    y_train2 = train_feat["value"]
    X_test = test_feat[feature_cols]
    y_test2 = test_feat["value"]

    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train2)
    rf_preds = rf.predict(X_test)

    mae_rf = mean_absolute_error(y_test2, rf_preds)
    rmse_rf = mean_squared_error(y_test2, rf_preds, squared=False)

    print("=== Forecast Evaluation (holdout) ===")
    print(f"MovingAvg(k=4) -> MAE: {mae_ma:.2f}, RMSE: {rmse_ma:.2f}")
    print(f"RandomForest   -> MAE: {mae_rf:.2f}, RMSE: {rmse_rf:.2f}")


def forecast_moving_average(ts: pd.DataFrame, horizon: int = 12, k: int = 4) -> pd.DataFrame:
    ts = ts.sort_values("ds").reset_index(drop=True)
    last_date = ts["ds"].iloc[-1]
    freq = (ts["ds"].iloc[-1] - ts["ds"].iloc[-2]) if len(ts) > 1 else pd.Timedelta(days=7)

    preds = moving_average_forecast(ts["value"].values, horizon=horizon, k=k)
    future_dates = [last_date + (i+1)*freq for i in range(horizon)]
    out = pd.DataFrame({"ds": future_dates, "forecast": preds})
    return out


def main():
    ap = argparse.ArgumentParser()
    default_data = (Path(__file__).resolve().parents[1] / "data" / "transactions.csv")
    ap.add_argument(
        "--data",
        type=str,
        default=str(default_data),
        help="Path to transactions.csv (default: %(default)s)",
    )
    ap.add_argument("--freq", type=str, default="W", choices=["D","W","M"])
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"transactions file not found: {args.data}. "
            "Pass --data /path/to/transactions.csv"
        )

    df = load_transactions(args.data)
    ts = make_time_series(df, freq=args.freq)

    if args.eval:
        evaluate_forecasts(ts, horizon=args.horizon)
    else:
        fc = forecast_moving_average(ts, horizon=args.horizon, k=4)
        print(fc.head())
        print("...")
        print(fc.tail())


if __name__ == "__main__":
    main()
