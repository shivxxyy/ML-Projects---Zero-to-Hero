"""Synthetic procurement transactions generator.

Generates a realistic-ish transactional dataset with:
- suppliers
- descriptions with category-specific keywords (for text classification)
- weekly seasonality + slow trend (for forecasting)
- supplier attributes (country, contract_type, payment_terms)

Output columns:
date, supplier_id, supplier_name, amount, currency, country, contract_type, payment_terms, description, category
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


CATEGORIES = {
    "IT Hardware": {
        "keywords": ["laptop", "workstation", "server", "monitor", "ram", "ssd", "router", "switch", "dell", "lenovo"],
        "templates": [
            "Purchase of {kw} for new hires",
            "Replacement {kw} units - batch {n}",
            "Annual hardware refresh: {kw}",
            "Procurement of {kw} accessories and peripherals",
        ],
        "base_amount": 900.0,
        "amount_sigma": 0.45,
    },
    "Software/SaaS": {
        "keywords": ["subscription", "license", "renewal", "cloud", "crm", "erp", "slack", "jira", "microsoft", "google"],
        "templates": [
            "Renewal for {kw} subscription - {n} seats",
            "{kw} enterprise license renewal",
            "Cloud services ({kw}) usage - monthly invoice",
            "Support and maintenance for {kw} platform",
        ],
        "base_amount": 2500.0,
        "amount_sigma": 0.55,
    },
    "Marketing": {
        "keywords": ["campaign", "ads", "google ads", "meta", "seo", "branding", "creative", "content", "agency"],
        "templates": [
            "{kw} spend for Q{q} digital push",
            "Invoice for {kw} services - retainer",
            "Production cost for {kw} assets",
            "{kw} performance marketing fees",
        ],
        "base_amount": 1800.0,
        "amount_sigma": 0.60,
    },
    "Travel": {
        "keywords": ["flight", "hotel", "taxi", "train", "per diem", "airline", "booking", "trip", "conference"],
        "templates": [
            "{kw} tickets for client workshop in {city}",
            "Hotel booking ({kw}) for {n} nights",
            "{kw} reimbursement - project travel",
            "Travel expenses: {kw} + local transport",
        ],
        "base_amount": 650.0,
        "amount_sigma": 0.70,
    },
    "Logistics": {
        "keywords": ["freight", "shipping", "courier", "warehouse", "customs", "delivery", "3pl", "container"],
        "templates": [
            "{kw} charges for inbound shipment",
            "{kw} services - last mile delivery",
            "Invoice for {kw} and handling",
            "{kw} for cross-border delivery",
        ],
        "base_amount": 1200.0,
        "amount_sigma": 0.60,
    },
    "Professional Services": {
        "keywords": ["consulting", "advisory", "audit", "legal", "tax", "implementation", "training", "retainer"],
        "templates": [
            "{kw} services for transformation program",
            "Monthly {kw} retainer for support",
            "{kw} workshop facilitation - {n} days",
            "Statement of work: {kw} engagement phase {q}",
        ],
        "base_amount": 5200.0,
        "amount_sigma": 0.55,
    },
    "Facilities": {
        "keywords": ["rent", "maintenance", "cleaning", "utilities", "electricity", "hvac", "repair", "security"],
        "templates": [
            "{kw} invoice for office premises",
            "Facility {kw} services - monthly",
            "{kw} repair and maintenance charges",
            "Building {kw} and support services",
        ],
        "base_amount": 1400.0,
        "amount_sigma": 0.50,
    },
    "Raw Materials": {
        "keywords": ["steel", "aluminum", "plastic", "resin", "chemicals", "cotton", "fabric", "components", "bulk"],
        "templates": [
            "Bulk purchase of {kw} - lot {n}",
            "{kw} supply as per PO #{n}",
            "Inbound materials: {kw} (bulk)",
            "{kw} procurement for production line",
        ],
        "base_amount": 8000.0,
        "amount_sigma": 0.65,
    },
    "Telecom": {
        "keywords": ["sim", "broadband", "internet", "mobile", "telecom", "data plan", "fiber", "vpn"],
        "templates": [
            "{kw} service charges - monthly",
            "Corporate {kw} plan for {n} employees",
            "{kw} connectivity upgrade",
            "Invoice for {kw} + support",
        ],
        "base_amount": 1100.0,
        "amount_sigma": 0.45,
    },
    "HR/Training": {
        "keywords": ["recruitment", "onboarding", "learning", "lms", "training", "certification", "assessment", "hiring"],
        "templates": [
            "{kw} services for new hires",
            "{kw} program enrollment - batch {n}",
            "Invoice for {kw} platform usage",
            "{kw} assessment and screening fees",
        ],
        "base_amount": 900.0,
        "amount_sigma": 0.55,
    },
}

COUNTRIES = ["India", "USA", "UK", "Germany", "Singapore", "UAE"]
CONTRACT_TYPES = ["PO-based", "MSA", "SOW", "Subscription"]
PAYMENT_TERMS = ["Net 30", "Net 45", "Net 60", "Due on receipt"]
CURRENCIES = ["INR", "USD", "EUR", "GBP"]

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Pune", "Hyderabad", "Chennai", "London", "New York", "Berlin", "Dubai"]


def _make_supplier_master(n_suppliers: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    suppliers = []
    for sid in range(1, n_suppliers + 1):
        country = rng.choice(COUNTRIES)
        contract = rng.choice(CONTRACT_TYPES)
        terms = rng.choices(PAYMENT_TERMS, weights=[0.45, 0.25, 0.15, 0.15], k=1)[0]
        currency = rng.choices(CURRENCIES, weights=[0.55, 0.25, 0.10, 0.10], k=1)[0]
        suppliers.append({
            "supplier_id": sid,
            "supplier_name": f"Supplier_{sid:04d}",
            "country": country,
            "contract_type": contract,
            "payment_terms": terms,
            "currency": currency,
        })
    return pd.DataFrame(suppliers)


def _seasonality_multiplier(day_index: int) -> float:
    # Weekly seasonality: spend higher mid-week, lower weekends
    # day_index 0..N-1
    dow = day_index % 7
    # peak around Wed/Thu
    if dow in (2, 3):
        return 1.15
    if dow in (5, 6):
        return 0.85
    return 1.0


def _trend_multiplier(day_index: int, total_days: int) -> float:
    # Slow linear trend up to +10% over the period
    return 1.0 + 0.10 * (day_index / max(total_days - 1, 1))


def _sample_amount(cat: str, rng: np.random.Generator, base_mult: float = 1.0) -> float:
    cfg = CATEGORIES[cat]
    # Lognormal to emulate skewed spend
    mu = math.log(cfg["base_amount"] * base_mult)
    sigma = cfg["amount_sigma"]
    amt = float(rng.lognormal(mean=mu, sigma=sigma))
    return max(50.0, amt)


def _sample_description(cat: str, rng: random.Random) -> str:
    cfg = CATEGORIES[cat]
    kw = rng.choice(cfg["keywords"])
    template = rng.choice(cfg["templates"])
    return template.format(kw=kw, n=rng.randint(1, 2500), q=rng.randint(1, 4), city=rng.choice(CITIES))


def generate_transactions(
    n_suppliers: int,
    n_txn: int,
    start_date: date,
    days: int,
    seed: int = 42,
) -> pd.DataFrame:
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)

    suppliers = _make_supplier_master(n_suppliers, seed=seed)
    supplier_ids = suppliers["supplier_id"].tolist()

    categories = list(CATEGORIES.keys())
    # Category mix (can tweak)
    weights = np.array([0.11, 0.14, 0.09, 0.10, 0.08, 0.12, 0.10, 0.10, 0.08, 0.08])
    weights = weights / weights.sum()

    rows = []
    for i in range(n_txn):
        # sample day
        day_idx = rng_py.randint(0, days - 1)
        d = start_date + timedelta(days=day_idx)

        cat = rng_np.choice(categories, p=weights)
        sid = rng_py.choice(supplier_ids)

        # spend multipliers
        base_mult = _seasonality_multiplier(day_idx) * _trend_multiplier(day_idx, days)

        desc = _sample_description(cat, rng_py)
        amt = _sample_amount(cat, rng_np, base_mult=base_mult)

        # introduce occasional big invoices
        if rng_py.random() < 0.02:
            amt *= rng_py.uniform(3.0, 10.0)

        rows.append({
            "date": d.isoformat(),
            "supplier_id": sid,
            "amount": round(amt, 2),
            "description": desc,
            "category": cat,
        })

    txn = pd.DataFrame(rows).merge(suppliers, on="supplier_id", how="left")

    # Reorder columns
    cols = [
        "date", "supplier_id", "supplier_name",
        "amount", "currency",
        "country", "contract_type", "payment_terms",
        "description", "category"
    ]
    txn = txn[cols].sort_values(["date", "supplier_id"]).reset_index(drop=True)

    return txn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/transactions.csv")
    ap.add_argument("--n_suppliers", type=int, default=200)
    ap.add_argument("--n_txn", type=int, default=25000)
    ap.add_argument("--start", type=str, default="2023-01-01")
    ap.add_argument("--days", type=int, default=730)  # ~2 years
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start = date.fromisoformat(args.start)
    df = generate_transactions(
        n_suppliers=args.n_suppliers,
        n_txn=args.n_txn,
        start_date=start,
        days=args.days,
        seed=args.seed,
    )
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path}")


if __name__ == "__main__":
    main()