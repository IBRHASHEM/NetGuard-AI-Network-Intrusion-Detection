
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "netguard_intrusion_classifier.joblib"

BATCH_SIZE = 50_000

SEVERITY_MAP = {
    "Normal": "Normal",
    "Backdoor": "Critical",
    "Shellcode": "Critical",
    "Worms": "Critical",
    "Exploits": "High",
    "DoS": "High",
    "Generic": "High",
    "Analysis": "Medium",
    "Fuzzers": "Medium",
    "Reconnaissance": "Medium",
}

model = None
expected_features = []
numeric_columns = []
categorical_columns = []


# ============================================================
# 2. Load Model
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, expected_features
    global numeric_columns, categorical_columns

    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    expected_features = list(model.feature_names_in_)

    preprocessor = model.named_steps["preprocessor"]

    numeric_columns = list(preprocessor.transformers_[0][2])
    categorical_columns = list(preprocessor.transformers_[1][2])

    if set(numeric_columns + categorical_columns) != set(expected_features):
        raise RuntimeError("Model feature configuration is inconsistent.")

    print(f"NetGuard AI model loaded: {MODEL_PATH.name}")
    print(f"Expected features: {len(expected_features)}")

    yield

    model = None


# ============================================================
# 3. FastAPI Application
# ============================================================

app = FastAPI(
    title="NetGuard AI API",
    description="Network Intrusion Detection and Attack Classification",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# 4. Request Schema
# ============================================================

class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        min_length=1,
        max_length=BATCH_SIZE,
        description="Network traffic records to classify.",
    )


# ============================================================
# 5. Health Check
# ============================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


# ============================================================
# 6. Model Metadata
# ============================================================

@app.get("/metadata")
def get_metadata():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    return {
        "model_name": "NetGuard AI",
        "model_type": type(model.named_steps["classifier"]).__name__,
        "features_count": len(expected_features),
        "features": expected_features,
        "classes": [str(item) for item in model.classes_],
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
    }


# ============================================================
# 7. Prediction Endpoint
# ============================================================

@app.post("/predict")
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        input_df = pd.DataFrame(request.records)

        missing_features = [
            feature
            for feature in expected_features
            if feature not in input_df.columns
        ]

        if missing_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Missing required model features.",
                    "missing_features": missing_features,
                },
            )

        # Use only the features expected by the trained model.
        X_input = input_df[expected_features].copy()

        # Validate and convert numeric features.
        for column in numeric_columns:
            original_non_null = X_input[column].notna()

            converted = pd.to_numeric(
                X_input[column],
                errors="coerce",
            )

            invalid_mask = original_non_null & converted.isna()

            if invalid_mask.any():
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid numeric values in feature: {column}",
                )

            if np.isinf(converted.dropna()).any():
                raise HTTPException(
                    status_code=422,
                    detail=f"Infinite values in feature: {column}",
                )

            X_input[column] = converted

        # Preserve categorical inputs.
        for column in categorical_columns:
            X_input[column] = X_input[column].astype("object")

        predictions = model.predict(X_input)
        probabilities = model.predict_proba(X_input)
        confidences = probabilities.max(axis=1) * 100

        results = []

        for prediction, confidence in zip(predictions, confidences):
            attack = str(prediction)

            results.append({
                "predicted_attack": attack,
                "severity": SEVERITY_MAP.get(attack, "Medium"),
                "confidence_percent": round(float(confidence), 2),
                "alert": "Normal" if attack == "Normal" else "Suspicious",
            })

        normal_count = sum(
            item["predicted_attack"] == "Normal"
            for item in results
        )

        return {
            "total_records": len(results),
            "normal_records": normal_count,
            "suspicious_records": len(results) - normal_count,
            "predictions": results,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        ) from error
