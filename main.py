from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
from typing import List, Optional

app = FastAPI(
    title="Iris Classifier API",
    description="Predict Iris species from 4 numeric features",
    version="1.0.0"
)

# --------- Pydantic Schemas ---------
class PredictionInput(BaseModel):
    sepal_length: float = Field(..., description="Sepal length (cm)")
    sepal_width:  float = Field(..., description="Sepal width (cm)")
    petal_length: float = Field(..., description="Petal length (cm)")
    petal_width:  float = Field(..., description="Petal width (cm)")

class PredictionOutput(BaseModel):
    prediction: str
    confidence: Optional[float] = None

# --------- Load model on startup ---------
model = None
feature_names = None
target_names = None

@app.on_event("startup")
def _load_artifacts():
    global model, feature_names, target_names
    try:
        model = joblib.load("model.pkl")
        feature_names = joblib.load("feature_names.pkl")
        target_names = joblib.load("target_names.pkl")
    except Exception as e:
        # Make it clear at startup itself
        raise RuntimeError(f"Failed to load artifacts: {e}")

# --------- Endpoints ---------
@app.get("/")
def health_check():
    return {"status": "healthy", "message": "Iris Classifier API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[input_data.sepal_length,
                              input_data.sepal_width,
                              input_data.petal_length,
                              input_data.petal_width]], dtype=float)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            pred_idx = int(np.argmax(probs))
            pred_label = str(target_names[pred_idx])
            conf = float(probs[pred_idx])
        else:
            pred_idx = int(model.predict(features)[0])
            pred_label = str(target_names[pred_idx])
            conf = None

        return PredictionOutput(prediction=pred_label, confidence=conf)

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": type(model).__name__ if model is not None else None,
        "problem_type": "classification",
        "features": list(feature_names) if feature_names is not None else None,
        "classes": list(target_names) if target_names is not None else None
    }
