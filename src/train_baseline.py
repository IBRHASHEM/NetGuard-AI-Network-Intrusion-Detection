from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

TARGET = "attack_cat"
EXCLUDED_COLUMNS = ["id", "label", TARGET]

RANDOM_STATE = 42
N_ESTIMATORS = 200


def main():
    print("=" * 65)
    print("NETGUARD AI | RANDOM FOREST BASELINE")
    print("=" * 65)

    # --------------------------------------------------
    # 2. Load official train/test datasets
    # --------------------------------------------------

    print("\n[1/6] Loading datasets...")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    print("Training shape:", train.shape)
    print("Testing shape :", test.shape)

    # --------------------------------------------------
    # 3. Validate dataset structure
    # --------------------------------------------------

    print("\n[2/6] Validating dataset...")

    if TARGET not in train.columns or TARGET not in test.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    if set(train.columns) != set(test.columns):
        raise ValueError("Training and testing columns do not match.")

    if train.isnull().any().any() or test.isnull().any().any():
        raise ValueError("Missing values detected. Stop and investigate.")

    # --------------------------------------------------
    # 4. Separate features and target
    # --------------------------------------------------

    print("\n[3/6] Preparing features and target...")

    feature_columns = [
        column
        for column in train.columns
        if column not in EXCLUDED_COLUMNS
    ]

    X_train = train[feature_columns].copy()
    X_test = test[feature_columns].copy()

    y_train = train[TARGET].copy()
    y_test = test[TARGET].copy()

    numeric_features = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    print("Total features     :", len(feature_columns))
    print("Numeric features   :", len(numeric_features))
    print("Categorical features:", len(categorical_features))
    print("Excluded columns   :", EXCLUDED_COLUMNS)

    # Verify numeric values are finite.
    for name, frame in [("Training", X_train), ("Testing", X_test)]:
        numeric_values = frame[numeric_features].to_numpy(dtype=float)

        if not np.isfinite(numeric_values).all():
            raise ValueError(f"Non-finite numeric values found in {name}.")

    # --------------------------------------------------
    # 5. Build preprocessing and model pipeline
    # --------------------------------------------------

    print("\n[4/6] Building preprocessing pipeline...")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ],
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
        n_jobs=-1,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    # --------------------------------------------------
    # 6. Train and evaluate
    # --------------------------------------------------

    print("\n[5/6] Training Random Forest...")
    print(f"Number of trees: {N_ESTIMATORS}")

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_seconds = perf_counter() - start_time

    print(f"Training completed in {training_seconds:.2f} seconds.")

    print("\n[6/6] Evaluating on official testing set...")

    predictions = model.predict(X_test)

    labels = sorted(y_train.unique())

    print("\n" + "=" * 65)
    print("BASELINE RESULTS")
    print("=" * 65)

    print(f"Accuracy         : {accuracy_score(y_test, predictions):.4f}")
    print(
        f"Balanced Accuracy: "
        f"{balanced_accuracy_score(y_test, predictions):.4f}"
    )
    print(f"Macro F1         : {f1_score(y_test, predictions, average='macro'):.4f}")
    print(f"Weighted F1      : {f1_score(y_test, predictions, average='weighted'):.4f}")

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            zero_division=0,
            digits=4,
        )
    )

    print("\nCONFUSION MATRIX")
    print("Class order:", labels)
    print(confusion_matrix(y_test, predictions, labels=labels))

    print("\nBaseline evaluation completed.")
    print("No source CSV files or model files were modified or saved.")


if __name__ == "__main__":
    main()
