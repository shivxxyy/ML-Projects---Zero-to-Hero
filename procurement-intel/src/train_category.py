"""Train spend category classifier from line-item descriptions."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

try:
    from .features import load_transactions
except ImportError:  # pragma: no cover
    from features import load_transactions

def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    default_data = root / "data" / "transactions.csv"
    default_out = root / "models" / "category_model.joblib"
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
    ap.add_argument("--max_features", type=int, default=30000)
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"transactions file not found: {args.data}. "
            "Pass --data /path/to/transactions.csv"
        )

    df = load_transactions(args.data)

    X = df["description"].astype(str).values
    y = df["category"].astype(str).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1,2),
            max_features=args.max_features
        )),
        ("clf", MultinomialNB())
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)

    print("=== Category Model Evaluation ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro Precision: {prec:.4f}")
    print(f"Macro Recall: {rec:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print("\nPer-class report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
