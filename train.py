
from pathlib import Path
import time

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
MODEL_PATH = MODEL_DIR / "netguard_intrusion_classifier_candidate.joblib"

RANDOM_STATE = 42
TARGET = "attack_cat"
CATEGORICAL = ["proto", "service", "state"]

# ============================================================
# 2. Load training dataset
# ============================================================

if not TRAIN_FILE.is_file():
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_FILE}")

train_df = pd.read_csv(TRAIN_FILE)

EXCLUDED = ["id", "label", TARGET]
NUMERICAL = [
    column for column in train_df.columns
    if column not in EXCLUDED + CATEGORICAL
]
FEATURES = NUMERICAL + CATEGORICAL

X = train_df[FEATURES].copy()
y = train_df[TARGET].copy()

print("Dataset shape:", train_df.shape)
print("Features:", len(FEATURES))
print("Classes:", y.nunique())

# ============================================================
# 3. Stratified validation split
# ============================================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

# ============================================================
# 4. Preprocessing pipeline
# ============================================================

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, NUMERICAL),
    ("categorical", categorical_pipe, CATEGORICAL),
])

# ============================================================
# 5. Candidate models
# ============================================================

experiments = {
    "RF_unweighted": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "RF_balanced": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "RF_balanced_subsample": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "ExtraTrees_balanced_subsample": ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "RF_leaf_2": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "RF_leaf_4": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        min_samples_leaf=4,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

# ============================================================
# 6. Train and compare
# ============================================================

results = []

for name, estimator in experiments.items():
    print(f"\nTraining: {name}")

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", clone(estimator)),
    ])

    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    predictions = pipeline.predict(X_valid)

    results.append({
        "Model": name,
        "Macro F1": f1_score(
            y_valid, predictions,
            average="macro",
            zero_division=0,
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y_valid, predictions
        ),
        "Accuracy": accuracy_score(y_valid, predictions),
        "Training Seconds": round(elapsed, 2),
        "Pipeline": pipeline,
    })

results_df = pd.DataFrame(results).sort_values(
    ["Macro F1", "Balanced Accuracy"],
    ascending=False,
).reset_index(drop=True)

print("\nValidation results:")
print(
    results_df.drop(columns="Pipeline").to_string(index=False)
)

best_name = results_df.iloc[0]["Model"]
best_estimator = experiments[best_name]

print("\nSelected model:", best_name)

# ============================================================
# 7. Fit selected model on all official training data
# ============================================================

final_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", clone(best_estimator)),
])

start = time.perf_counter()
final_model.fit(X, y)
training_seconds = time.perf_counter() - start

# ============================================================
# 8. Save final model
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(final_model, MODEL_PATH)

print("\nTraining completed.")
print("Selected model:", best_name)
print("Training time:", round(training_seconds, 2), "seconds")
print("Model saved:", MODEL_PATH)
print("Model size (MB):", round(
    MODEL_PATH.stat().st_size / (1024 ** 2), 2
))
