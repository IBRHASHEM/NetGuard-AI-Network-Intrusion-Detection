from pathlib import Path
from time import perf_counter

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TARGET = "attack_cat"
EXCLUDED = ["id", "label", TARGET]

RANDOM_STATE = 42
N_ESTIMATORS = 200


def build_pipeline(numeric_features, categorical_features, class_weight):

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight=class_weight,
        n_jobs=-1,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def main():

    print("=" * 65)
    print("NETGUARD AI | CLASS WEIGHT EXPERIMENT")
    print("=" * 65)

    print("\n[1/5] Loading training dataset...")

    train = pd.read_csv(DATA / "UNSW_NB15_training-set.csv")

    X = train.drop(columns=EXCLUDED)
    y = train[TARGET]

    print("Training rows:", len(X))
    print("Target classes:", y.nunique())

    print("\n[2/5] Creating stratified validation split...")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Internal training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    print("\nNumeric features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    strategies = [
        ("Unweighted", None),
        ("Balanced Subsample", "balanced_subsample"),
    ]

    results = []

    for name, weight in strategies:

        print("\n" + "=" * 65)
        print("EXPERIMENT:", name)
        print("=" * 65)

        model = build_pipeline(
            numeric_features,
            categorical_features,
            weight,
        )

        start = perf_counter()

        model.fit(X_train, y_train)

        elapsed = perf_counter() - start

        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        balanced = balanced_accuracy_score(y_val, predictions)
        macro_f1 = f1_score(
            y_val, predictions, average="macro", zero_division=0
        )
        weighted_f1 = f1_score(
            y_val, predictions, average="weighted", zero_division=0
        )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Balanced Accuracy": balanced,
            "Macro F1": macro_f1,
            "Weighted F1": weighted_f1,
            "Training Seconds": elapsed,
        })

        print(f"Training time: {elapsed:.2f} seconds")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Balanced Accuracy: {balanced:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(f"Weighted F1: {weighted_f1:.4f}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_val,
                predictions,
                zero_division=0,
                digits=4,
            )
        )

        del model

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPARISON")
    print("=" * 65)

    comparison = pd.DataFrame(results)
    print(comparison.to_string(index=False))

    print("\nExperiment completed.")
    print("Official testing dataset was not used.")
    print("No dataset or model files were modified or saved.")


if __name__ == "__main__":
    main()
