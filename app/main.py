"""FastAPI app serving a heart-disease classifier trained with scikit-learn."""

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import HeartDiseaseInput, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "model" / "heart_model.joblib"))
METADATA_PATH = BASE_DIR / "model" / "metadata.json"

FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

MODEL_TYPE = "RandomForestClassifier (scikit-learn Pipeline)"
MODEL_VERSION = "1.0.0"

model = None
model_error: str | None = None
try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:  # pragma: no cover - exercised only if model is missing
    model_error = f"Could not load model from {MODEL_PATH}: {exc}"

metadata: dict = {}
if METADATA_PATH.exists():
    try:
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        metadata = {}

app = FastAPI(
    title="Heart Disease Prediction API",
    description=(
        "Predicts the presence of heart disease from 13 clinical features. "
        "Model: Random Forest trained on the Kaggle Heart Disease dataset "
        "(johnsmith88/heart-disease-dataset)."
    ),
    version=MODEL_VERSION,
)


@app.get("/")
def root():
    return {
        "service": "Heart Disease Prediction API",
        "version": MODEL_VERSION,
        "docs": "/docs",
        "health": "/health",
        "info": "/info",
    }


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail={"status": "error", "model_error": model_error})
    return {"status": "ok", "model_loaded": True}


@app.get("/info")
def info():
    info_data = {
        "model_type": MODEL_TYPE,
        "model_version": MODEL_VERSION,
        "target": "presence of heart disease (1 = disease, 0 = no disease)",
        "features": FEATURES,
        "model_loaded": model is not None,
    }
    if metadata:
        info_data["training"] = metadata
    return info_data


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: HeartDiseaseInput):
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {model_error}")

    row = {feature: getattr(payload, feature) for feature in FEATURES}
    features_df = pd.DataFrame([row], columns=FEATURES)

    try:
        prediction = int(model.predict(features_df)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features_df)[0]
            classes = list(getattr(model, "classes_", [0, 1]))
            if 1 in classes:
                probability = float(proba[classes.index(1)])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return PredictionResponse(
        heart_disease=bool(prediction == 1),
        prediction=prediction,
        probability=probability,
    )
