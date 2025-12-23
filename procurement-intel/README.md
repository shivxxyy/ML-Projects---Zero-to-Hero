# procurement-intel (ML Capstone)

An end-to-end procurement intelligence mini-platform that demonstrates:
- Text classification (spend category from line-item description)
- Tabular classification (supplier risk/drop-off)
- Clustering (supplier segmentation)
- Time-series forecasting (weekly spend)
- Deployment (FastAPI API + saved artifacts)

This repo ships with a **synthetic data generator** so you can run everything locally without external datasets.

## Quickstart

### 1) Install dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Generate synthetic data
```bash
python data/generate_data.py --out data/transactions.csv --n_suppliers 200 --n_txn 25000
```

### 3) Train models (saves artifacts into `models/`)
```bash
python src/train_category.py --data data/transactions.csv
python src/train_risk.py --data data/transactions.csv
python src/train_cluster.py --data data/transactions.csv
```

### 4) Run the API
```bash
# Run from the project root (recommended)
uvicorn src.app:app --reload

# If you're already inside src/
# uvicorn app:app --reload
```
Open:
- Swagger UI: http://127.0.0.1:8000/docs

## Example requests

### Predict category
```bash
curl -X POST "http://127.0.0.1:8000/predict_category" \
  -H "Content-Type: application/json" \
  -d '{"text":["Renewal for cloud CRM subscription - 100 seats", "Flight tickets for client workshop in Delhi"]}'
```

### Predict supplier risk by supplier_id
```bash
curl -X POST "http://127.0.0.1:8000/predict_risk" \
  -H "Content-Type: application/json" \
  -d '{"supplier_id": 42}'
```

### Segment supplier by supplier_id
```bash
curl -X POST "http://127.0.0.1:8000/segment_supplier" \
  -H "Content-Type: application/json" \
  -d '{"supplier_id": 42}'
```

### Forecast weekly spend (moving average)
```bash
curl "http://127.0.0.1:8000/forecast_spend?horizon=12&freq=W"
```

## Notes
- Risk label is a proxy ("drop-off risk") computed from behavior. You can replace it with real labels later.
- All preprocessing is done using `sklearn` pipelines so training/inference match perfectly.

---
Built for hands-on ML learning (projects 1–9 concepts rolled into 1 capstone).
