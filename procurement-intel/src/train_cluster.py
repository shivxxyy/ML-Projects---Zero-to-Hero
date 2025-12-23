"""Train supplier segmentation model (KMeans + scaling)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

try:
    from .features import load_transactions, make_supplier_features
except ImportError:  # pragma: no cover
    from features import load_transactions, make_supplier_features


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    default_data = root / "data" / "transactions.csv"
    default_out_dir = root / "models"
    ap.add_argument(
        "--data",
        type=str,
        default=str(default_data),
        help="Path to transactions.csv (default: %(default)s)",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=str(default_out_dir),
        help="Output directory (default: %(default)s)",
    )
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"transactions file not found: {args.data}. "
            "Pass --data /path/to/transactions.csv"
        )

    df = load_transactions(args.data)
    sup = make_supplier_features(df)

    features = ["recency_days", "num_orders", "total_spend", "avg_order_value", "std_order_value"]
    X = sup[features].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=args.k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, labels) if args.k > 1 else float("nan")
    sup["cluster"] = labels

    print("=== Clustering Summary ===")
    print(f"k = {args.k}")
    print(f"Silhouette score: {sil:.4f}")
    print("\nCluster means:")
    print(sup.groupby("cluster")[features].mean().round(2))
    print("\nCluster counts:")
    print(sup["cluster"].value_counts().sort_index())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump({"kmeans": kmeans, "features": features}, out_dir / "kmeans.joblib")
    joblib.dump({"scaler": scaler, "features": features}, out_dir / "cluster_scaler.joblib")
    print(f"Saved kmeans to {out_dir / 'kmeans.joblib'}")
    print(f"Saved scaler to {out_dir / 'cluster_scaler.joblib'}")


if __name__ == "__main__":
    main()
