
from pathlib import Path
import time

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_FILE = PROJECT_DIR / "data" / "UNSW_NB15_training-set.csv"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
N_ESTIMATORS = 200

print("=" * 65)
print("NetGuard AI - Random Forest vs Extra Trees")
print("=" * 65)

# ============================================================
# 1. LOAD TRAINING DATA ONLY
# ============================================================

df = pd.read_csv(TRAIN_FILE)

X = df.drop(columns=["id", "label", "attack_cat"])
y = df["attack_cat"]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print(f"\nTraining rows: {len(df):,}")
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")

# ============================================================
# 2. SAME VALIDATION SPLIT FOR BOTH MODELS
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"Internal training rows: {len(X_train):,}")
print(f"Validation rows: {len(X_val):,}")

# ============================================================
# 3. DEFINE MODELS
# ============================================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
        bootstrap=True,
        max_features="sqrt",
        n_jobs=-1,
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
        bootstrap=True,
        max_features="sqrt",
        n_jobs=-1,
    ),
}

results = []

# ============================================================
# 4. TRAIN AND EVALUATE
# ============================================================

for model_name, classifier in models.items():

    print("\n" + "=" * 65)
    print(f"MODEL: {model_name}")
    print("=" * 65)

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

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    start_time = time.time()

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    elapsed = time.time() - start_time

    accuracy = accuracy_score(y_val, predictions)
    balanced_accuracy = balanced_accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_val, predictions, average="weighted", zero_division=0
    )

    print(f"Accuracy:          {accuracy:.6f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.6f}")
    print(f"Macro F1:          {macro_f1:.6f}")
    print(f"Weighted F1:       {weighted_f1:.6f}")
    print(f"Training seconds:  {elapsed:.2f}")

    print("\nPer-class results:")
    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0,
            digits=4,
        )
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Balanced Accuracy": balanced_accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Seconds": elapsed,
    })

# ============================================================
# 5. FINAL COMPARISON
# ============================================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

print(
    comparison.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    )
)

print("\nOfficial testing data was not used.")
print("No source dataset files were modified.")
