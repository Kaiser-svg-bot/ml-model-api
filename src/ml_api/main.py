from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI

from src.ml_api.schemas import IrisFeatures, PredictionResponse

ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "iris_model.joblib"

if not ARTIFACT_PATH.exists():
    raise RuntimeError(
        "Model artifact not found. Run 'python3 -m src.ml_api.train' first."
    )

# Load trained model bundle ONCE at server startup (not per request!)
MODEL_BUNDLE = joblib.load(ARTIFACT_PATH)
MODEL = MODEL_BUNDLE["model"]
FEATURE_NAMES = MODEL_BUNDLE["feature_names"]
TARGET_NAMES = MODEL_BUNDLE["target_names"]

app = FastAPI(
    title="Iris ML Prediction API",
    description="Serves a trained Scikit-Learn RandomForest model over HTTP.",
    version="1.0.0",
)


@app.get("/", tags=["Health"])
def health_check():
    """Confirm the server and model are loaded and ready."""
    return {
        "status": "healthy",
        "model_loaded": True,
        "classes": list(TARGET_NAMES),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_species(features: IrisFeatures):
    """Predict Iris flower species and confidence from 4 measurements."""
    # Map clean API fields -> 1-row DataFrame with exact training column names
    row = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    input_df = pd.DataFrame(row, columns=FEATURE_NAMES)

    pred_idx = int(MODEL.predict(input_df)[0])
    probs = MODEL.predict_proba(input_df)[0]

    class_probs = {
        str(name): round(float(prob), 4)
        for name, prob in zip(TARGET_NAMES, probs)
    }

    return PredictionResponse(
        predicted_species=str(TARGET_NAMES[pred_idx]),
        confidence=round(float(probs[pred_idx]), 4),
        class_probabilities=class_probs,
    )