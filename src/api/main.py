"""FastAPI service that serves the trained sentiment model.

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Endpoints:
    GET  /health              -> liveness + model metadata
    POST /predict             -> single or batch sentiment prediction
"""
import json
import os
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.preprocess import clean_tweet

MODEL_PATH = os.getenv("MODEL_PATH", "models/sentiment_model.joblib")
METRICS_PATH = os.getenv("METRICS_PATH", "models/metrics.json")

app = FastAPI(
    title="COVID-19 Tweet Sentiment API",
    description="TF-IDF + Logistic Regression classifier serving 3-class "
    "sentiment (Negative / Neutral / Positive).",
    version="1.0.0",
)

_model = None
_metrics = {}


def get_model():
    """Lazy-load the model once, on first use."""
    global _model, _metrics
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        p = Path(METRICS_PATH)
        _metrics = json.loads(p.read_text()) if p.exists() else {}
    return _model


class PredictRequest(BaseModel):
    text: str | list[str] = Field(
        ..., description="A single tweet or a list of tweets."
    )


class Prediction(BaseModel):
    text: str
    sentiment: str
    confidence: float


class PredictResponse(BaseModel):
    predictions: list[Prediction]


@app.get("/health")
def health():
    model = get_model()
    return {
        "status": "ok",
        "model": "tfidf_logreg",
        "classes": list(model.classes_),
        "test_accuracy": _metrics.get("accuracy"),
        "test_macro_f1": _metrics.get("macro_f1"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = get_model()
    texts = [req.text] if isinstance(req.text, str) else req.text
    cleaned = [clean_tweet(t) for t in texts]

    labels = model.predict(cleaned)
    probs = model.predict_proba(cleaned)
    confidences = probs.max(axis=1)

    preds = [
        Prediction(text=t, sentiment=str(lbl), confidence=round(float(c), 4))
        for t, lbl, c in zip(texts, labels, confidences, strict=False)
    ]
    return PredictResponse(predictions=preds)
