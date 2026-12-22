from pathlib import Path
from time import perf_counter

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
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


def main():

    train = pd.read_csv(DATA / "UNSW_NB15_training-set.csv")

    X = train.drop(columns=EXCLUDED)
    y = train[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    strategies = [
        ("Unweighted", None),
        ("Balanced", "balanced"),
        ("Balanced Subsample", "balanced_subsample"),
    ]

    results = []

    for name, weight in strategies:

        print("\n" + "=" * 65)
        print("MODEL:", name)
        print("=" * 65)

        preprocessor = ColumnTransformer([
            ("numeric", "passthrough", numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=N_ESTIMATORS,
                    random_state=RANDOM_STATE,
                    class_weight=weight,
                    n_jobs=-1,
                ),
            ),
        ])

        start = perf_counter()
        model.fit(X_train, y_train)
        elapsed = perf_counter() - start

        predictions = model.predict(X_val)

        scores = {
            "Model": name,
            "Accuracy": accuracy_score(y_val, predictions),
            "Balanced Accuracy": balanced_accuracy_score(y_val, predictions),
            "Macro F1": f1_score(
                y_val, predictions, average="macro", zero_division=0
            ),
            "Weighted F1": f1_score(
                y_val, predictions, average="weighted", zero_division=0
            ),
            "Seconds": elapsed,
        }

        results.append(scores)

        print(pd.Series(scores).to_string())

        print("\nPer-class results:")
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
    print("FINAL COMPARISON")
    print("=" * 65)

    print(pd.DataFrame(results).to_string(index=False))

    print("\nOfficial testing data was not used.")
    print("No source dataset files were modified.")


if __name__ == "__main__":
    main()
