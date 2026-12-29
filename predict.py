
from pathlib import Path
import argparse

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "netguard_intrusion_classifier.joblib"
)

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


# ============================================================
# 2. Prediction function
# ============================================================

def predict_file(input_path: Path, output_path: Path) -> None:

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input CSV file not found: {input_path}"
        )

    print("Loading NetGuard AI model...")
    model = joblib.load(MODEL_PATH)

    print("Loading input CSV...")
    data = pd.read_csv(input_path)

    expected_features = list(model.feature_names_in_)

    missing_features = [
        feature
        for feature in expected_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    X = data[expected_features].copy()

    preprocessor = model.named_steps["preprocessor"]

    numeric_columns = list(
        preprocessor.transformers_[0][2]
    )

    categorical_columns = list(
        preprocessor.transformers_[1][2]
    )

    for column in numeric_columns:
        original_non_null = X[column].notna()
        converted = pd.to_numeric(
            X[column],
            errors="coerce"
        )

        invalid_mask = original_non_null & converted.isna()

        if invalid_mask.any():
            raise ValueError(
                f"Invalid numeric values in feature: {column}"
            )

        if np.isinf(converted.dropna()).any():
            raise ValueError(
                f"Infinite values in feature: {column}"
            )

        X[column] = converted

    for column in categorical_columns:
        X[column] = X[column].astype("object")

    print("Predicting network traffic...")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    confidences = probabilities.max(axis=1) * 100

    results = data.copy()

    results["predicted_attack"] = [
        str(item) for item in predictions
    ]

    results["severity"] = [
        SEVERITY_MAP.get(str(item), "Medium")
        for item in predictions
    ]

    results["confidence_percent"] = np.round(
        confidences, 2
    )

    results["alert"] = [
        "Normal" if str(item) == "Normal"
        else "Suspicious"
        for item in predictions
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_path, index=False)

    normal_count = sum(
        str(item) == "Normal"
        for item in predictions
    )

    print("\nPrediction completed.")
    print("Total records:", len(results))
    print("Normal records:", normal_count)
    print("Suspicious records:", len(results) - normal_count)
    print("Output file:", output_path)


# ============================================================
# 3. Command-line interface
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "NetGuard AI - Network Intrusion Detection "
            "and Attack Classification"
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file"
    )

    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Path to output CSV file"
    )

    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    predict_file(input_path, output_path)


if __name__ == "__main__":
    main()
