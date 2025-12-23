# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Union
import joblib
import numpy as np

# Load model at startup
model = joblib.load("spam_model.joblib")

app = FastAPI(
    title="Spam Classifier API",
    description="Classify SMS/email messages as spam or ham using a trained ML model.",
    version="1.0.0"
)

class PredictRequest(BaseModel):
    text: Union[str, List[str]]  # single string or list of strings

class Prediction(BaseModel):
    label: str
    spam_probability: float

class PredictResponse(BaseModel):
    predictions: List[Prediction]

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    # Normalize input to list
    if isinstance(req.text, str):
        texts = [req.text]
    else:
        texts = req.text

    # Predict labels
    labels = model.predict(texts)

    # Predict probabilities (for spam class)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(texts)
        # Identify index of 'spam' class
        classes = model.classes_
        spam_index = list(classes).index('spam')
        spam_probs = probs[:, spam_index]
    else:
        # If model has no predict_proba, fallback to 0.5
        spam_probs = np.array([0.5] * len(texts))

    preds = [
        Prediction(label=label, spam_probability=float(prob))
        for label, prob in zip(labels, spam_probs)
    ]

    return PredictResponse(predictions=preds)

@app.get("/")
def root():
    return {"message": "Spam Classifier API is running. POST to /predict with text."}
