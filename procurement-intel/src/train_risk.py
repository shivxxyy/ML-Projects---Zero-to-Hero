"""Train supplier drop-off risk classifier (tabular ML)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

try:
    from .features import load_transactions, make_supplier_features, make_risk_label_dropoff
except ImportError:  # pragma: no cover
    from features import load_transactions, make_supplier_features, make_risk_label_dropoff


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    default_data = root / "data" / "transactions.csv"
    default_out = root / "models" / "risk_model.joblib"
    ap.add_argument(
        "--data",
        type=str,
        default=str(default_data),
        help="Path to transactions.csv (default: %(default)s)",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=str(default_out),
        help="Output model path (default: %(default)s)",
    )
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"transactions file not found: {args.data}. "
            "Pass --data /path/to/transactions.csv"
        )

    df = load_transactions(args.data)
    sup = make_supplier_features(df)
    sup["risk"] = make_risk_label_dropoff(sup)

    target = "risk"
    X = sup.drop(columns=[target])
    y = sup[target].astype(int)

    numeric_features = X.select_dtypes(include=["int64","float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object","bool"]).columns.tolist()

    # supplier_name is mostly an ID-like feature; we can drop it to generalize better.
    if "supplier_name" in categorical_features:
        categorical_features.remove("supplier_name")
        X = X.drop(columns=["supplier_name"])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=== Risk Model Evaluation (drop-off proxy) ===")
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
    print("F1       :", round(f1_score(y_test, y_pred, zero_division=0), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 4))
    print("\nReport:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": X.columns.tolist(),
        },
        out_path
    )
    print(f"Saved risk model bundle to {out_path}")


if __name__ == "__main__":
    main()
