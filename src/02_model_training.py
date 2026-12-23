#!/usr/bin/env python
# coding: utf-8

# # NetGuard AI — Model Training and Evaluation
# 
# Multiclass classification of UNSW-NB15 traffic into Normal and nine attack categories.
# 
# **Rules:** `attack_cat` is the target. Exclude `id` and `label` from inputs. All preprocessing is inside an sklearn Pipeline. The selected configuration is based on a stratified validation split from the official training set. The official test set is used for final reporting; however, it was also used in earlier exploratory model comparisons and is therefore not an untouched holdout. No automatic blocking is implemented.
# 

# ## 1. Imports and reproducibility

# In[3]:


from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.preprocessing import OneHotEncoder
from IPython.display import display

RANDOM_STATE = 42
TARGET = "attack_cat"
CATEGORICAL = ["proto", "service", "state"]
EXCLUDED = ["id", "label", TARGET]
pd.set_option("display.max_columns", 100)
print("Pandas:", pd.__version__, "| NumPy:", np.__version__)


# ## 2. Load official datasets

# In[4]:


from pathlib import Path
import pandas as pd

# Locate project root automatically
PROJECT_ROOT = Path.cwd().resolve()

while not (PROJECT_ROOT / "pyproject.toml").is_file():
    if PROJECT_ROOT.parent == PROJECT_ROOT:
        raise FileNotFoundError("Could not locate project root.")
    PROJECT_ROOT = PROJECT_ROOT.parent

# Dataset paths
DATA_DIR = PROJECT_ROOT / "data"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

assert TRAIN_FILE.is_file(), f"Training file not found: {TRAIN_FILE}"
assert TEST_FILE.is_file(), f"Testing file not found: {TEST_FILE}"

# Load datasets
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Project root:", PROJECT_ROOT)
print("Training:", train_df.shape, "| Testing:", test_df.shape)


# ## 3. Define model inputs and target

# In[5]:


NUMERICAL = [c for c in train_df.columns if c not in EXCLUDED + CATEGORICAL]
FEATURES = NUMERICAL + CATEGORICAL

X = train_df[FEATURES].copy()
y = train_df[TARGET].copy()
X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].copy()

print("Numerical features:", len(NUMERICAL))
print("Categorical features:", CATEGORICAL)
print("Total inputs:", len(FEATURES))
assert "id" not in FEATURES and "label" not in FEATURES and TARGET not in FEATURES
display(y.value_counts().to_frame("Training samples"))


# ## 4. Stratified validation split (training data only)

# In[6]:


X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print("Fit subset:", X_train.shape, "| Validation:", X_valid.shape)
display(pd.DataFrame({
    "Fit subset": y_train.value_counts(),
    "Validation": y_valid.value_counts()
}).fillna(0).astype(int))


# ## 5. Preprocessing pipeline
# 
# Numerical features use median imputation. Categorical features use most-frequent imputation and One-Hot Encoding. `handle_unknown="ignore"` handles categories appearing only in validation or testing. Tree models do not require feature scaling.

# In[7]:


numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

base_preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, NUMERICAL),
    ("categorical", categorical_pipe, CATEGORICAL)
])

def make_pipeline(estimator):
    return Pipeline([
        ("preprocessor", clone(base_preprocessor)),
        ("classifier", clone(estimator))
    ])


# ## 6. Define controlled experiments

# In[8]:


experiments = {
    "RF_unweighted": RandomForestClassifier(n_estimators=200, class_weight=None, random_state=RANDOM_STATE, n_jobs=-1),
    "RF_balanced": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    "RF_balanced_subsample": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
    "ExtraTrees_balanced_subsample": ExtraTreesClassifier(n_estimators=200, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
    "RF_leaf_2": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1),
    "RF_leaf_4": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1),
}
print("Number of experiments:", len(experiments))


# ## 7. Train and compare using validation data

# In[9]:


validation_rows = []
fitted_models = {}

for name, estimator in experiments.items():
    print("Training:", name)
    model = make_pipeline(estimator)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start
    pred = model.predict(X_valid)
    validation_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_valid, pred),
        "Balanced Accuracy": balanced_accuracy_score(y_valid, pred),
        "Macro F1": f1_score(y_valid, pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_valid, pred, average="weighted", zero_division=0),
        "Training Seconds": elapsed,
    })
    fitted_models[name] = model

validation_results = pd.DataFrame(validation_rows).sort_values(
    ["Macro F1", "Balanced Accuracy"], ascending=False
).reset_index(drop=True)
display(validation_results.round(4))


# ## 8. Select candidate from validation results

# In[10]:


best_name = validation_results.iloc[0]["Model"]
best_validation_model = fitted_models[best_name]
valid_predictions = best_validation_model.predict(X_valid)

print("Selected candidate:", best_name)
print("Selection rule: highest Macro F1, then Balanced Accuracy")
print(classification_report(y_valid, valid_predictions, zero_division=0))


# ## 9. Validation confusion matrix

# In[11]:


fig, ax = plt.subplots(figsize=(10, 8))
ConfusionMatrixDisplay.from_predictions(
    y_valid, valid_predictions,
    labels=best_validation_model.classes_,
    display_labels=best_validation_model.classes_,
    xticks_rotation=45, cmap="Blues", colorbar=False, ax=ax
)
ax.set_title(f"Validation Confusion Matrix — {best_name}")
plt.tight_layout()
plt.show()


# ## 10. Fit selected configuration on all official training data
# 
# The candidate is selected using the internal validation split. A fresh pipeline is now fitted on all official training rows. No test-set results have been used for selection.

# In[12]:


final_model = make_pipeline(experiments[best_name])
start = time.perf_counter()
final_model.fit(X, y)
final_training_seconds = time.perf_counter() - start
print("Final fit complete:", best_name)
print(f"Training time: {final_training_seconds:.2f} seconds")


# ## 11. Final evaluation on official testing set
# 
# Run this section after finalizing the model configuration. These metrics are reported for the official testing set. Because this dataset was also used in earlier exploratory model comparisons, the results should not be interpreted as an evaluation on a completely untouched holdout. Avoid further model tuning based on these results.
# 

# In[13]:


test_predictions = final_model.predict(X_test)
final_metrics = pd.DataFrame([{
    "Model": best_name,
    "Accuracy": accuracy_score(y_test, test_predictions),
    "Balanced Accuracy": balanced_accuracy_score(y_test, test_predictions),
    "Macro F1": f1_score(y_test, test_predictions, average="macro", zero_division=0),
    "Weighted F1": f1_score(y_test, test_predictions, average="weighted", zero_division=0),
}])
display(final_metrics.round(4))
print(classification_report(y_test, test_predictions, zero_division=0))


# ## 12. Official testing confusion matrix

# In[14]:


fig, ax = plt.subplots(figsize=(11, 9))
ConfusionMatrixDisplay.from_predictions(
    y_test, test_predictions,
    labels=final_model.classes_,
    display_labels=final_model.classes_,
    xticks_rotation=45, cmap="Blues", colorbar=False, ax=ax
)
ax.set_title(f"Official Testing Confusion Matrix — {best_name}")
plt.tight_layout()
plt.show()


# ## 13. Per-class testing performance

# In[15]:


report = classification_report(
    y_test, test_predictions, labels=final_model.classes_,
    output_dict=True, zero_division=0
)
per_class_results = pd.DataFrame(report).T
display(per_class_results.loc[list(final_model.classes_), ["precision", "recall", "f1-score", "support"]].round(4))


# ## 14. Save trained pipeline

# In[16]:


import joblib

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "netguard_intrusion_classifier.joblib"
joblib.dump(final_model, MODEL_PATH)
print("Saved:", MODEL_PATH)
print("Size (MB):", round(MODEL_PATH.stat().st_size / (1024 ** 2), 2))


# ## 15. Conclusions and limitations
# 
# Record the validation comparison and final test metrics when the notebook has been executed.
# 
# - Macro F1 and Balanced Accuracy are important because the classes are highly imbalanced.
# - The `Worms` class has very few training examples; its performance estimate is therefore unstable.
# - Results on UNSW-NB15 do not guarantee detection of novel or unseen attacks.
# - The classifier predicts only among the categories represented in its training labels; it is not an open-set or zero-day detector.
# - NetGuard AI's initial scope is detection and alerting, not automatic blocking.
# - The official test set was used in earlier exploratory comparisons, so it is not an untouched holdout. Future model selection must use training-only validation, with a new independent test set reserved for final evaluation.

# ## 16. Reproducibility summary

# In[17]:


print("Random state:", RANDOM_STATE)
print("Selected model:", best_name)
print("Final training rows:", len(X))
print("Final testing rows:", len(X_test))
print("Input feature count:", len(FEATURES))
print("Final training seconds:", round(final_training_seconds, 2))
print("Model artifact:", MODEL_PATH)


# ## Feature Importance

# In[18]:


# ============================================================
# NetGuard AI - Feature Importance Analysis
# Model: RF_leaf_4
# READ-ONLY: Does not modify the model or source datasets
# ============================================================

from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
MODEL_DIR = PROJECT_ROOT / "models"


MODEL_PATH = MODEL_DIR / "netguard_intrusion_classifier.joblib"
# Project artifact


# Load trained model
model = joblib.load(MODEL_PATH)

# Extract classifier and preprocessing pipeline
classifier = model.steps[-1][1]
model_preprocessor = model[:-1]

# Extract transformed feature names
feature_names = model_preprocessor.get_feature_names_out()

# Extract Random Forest feature importance
importances = classifier.feature_importances_

assert len(feature_names) == len(importances), (
    "Feature names and importance dimensions do not match."
)

# Detailed feature importance
importance_df = pd.DataFrame({
    "Encoded_Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    "Importance", ascending=False
).reset_index(drop=True)

print("Top 20 Encoded Features:")
display(importance_df.head(20))

# ------------------------------------------------------------
# Aggregate One-Hot Encoded features into original features
# ------------------------------------------------------------

categorical_features = ["proto", "service", "state"]

def get_original_feature(encoded_name):
    name = encoded_name.split("__", 1)[-1]

    for col in categorical_features:
        if name == col or name.startswith(col + "_"):
            return col

    return name

importance_df["Original_Feature"] = (
    importance_df["Encoded_Feature"].apply(get_original_feature)
)

original_importance = (
    importance_df.groupby("Original_Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

print("\nTop 20 Original Features:")
display(original_importance.head(20))

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------

top_features = original_importance.head(20).sort_values(
    "Importance", ascending=True
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["Original_Feature"],
    top_features["Importance"]
)

plt.xlabel("Aggregated Feature Importance")
plt.ylabel("Original Feature")
plt.title("NetGuard AI - Top 20 Feature Importance (RF_leaf_4)")
plt.tight_layout()
plt.show()


# ## Permutation Feature Importance

# In[19]:


# ============================================================
# NetGuard AI - Permutation Feature Importance
# Validation Dataset ONLY
# READ-ONLY
# ============================================================

from sklearn.inspection import permutation_importance
import pandas as pd
import matplotlib.pyplot as plt

# Use the model trained on the training portion
# of the internal validation split.
# Do NOT use the final model trained on all official training rows.

perm_result = permutation_importance(
    best_validation_model,
    X_valid,
    y_valid,
    scoring="f1_macro",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X_valid.columns,
    "Importance_Mean": perm_result.importances_mean,
    "Importance_Std": perm_result.importances_std
})

permutation_df = permutation_df.sort_values(
    "Importance_Mean",
    ascending=False
).reset_index(drop=True)

print("Top 20 Permutation Feature Importances:")
display(permutation_df.head(20))

# Visualization
top20 = permutation_df.head(20).sort_values(
    "Importance_Mean"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top20["Feature"],
    top20["Importance_Mean"],
    xerr=top20["Importance_Std"]
)

plt.xlabel("Decrease in Validation Macro F1")
plt.ylabel("Feature")
plt.title("NetGuard AI - Permutation Feature Importance")
plt.tight_layout()
plt.show()


# ## Class-Specific Feature Importance

# In[20]:


# ============================================================
# NetGuard AI - Class-Specific Permutation Importance
# Validation Dataset ONLY
# READ-ONLY
# ============================================================

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
import pandas as pd

target_classes = [
    "Analysis",
    "Backdoor",
    "Fuzzers",
    "Exploits"
]

all_class_results = []

for class_name in target_classes:

    print(f"\nAnalyzing class: {class_name}")

    # One-vs-rest F1 score for the selected class
    class_scorer = make_scorer(
        f1_score,
        average="macro",
        labels=[class_name],
        zero_division=0
    )

    result = permutation_importance(
        best_validation_model,
        X_valid,  # IMPORTANT: use all original 42 features
        y_valid,
        scoring=class_scorer,
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    class_df = pd.DataFrame({
        "Class": class_name,
        "Feature": X_valid.columns,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std
    })

    class_df = class_df.sort_values(
        "Importance_Mean",
        ascending=False
    ).reset_index(drop=True)

    all_class_results.append(class_df)

    print(f"\nTop 10 features for {class_name}:")
    display(class_df.head(10).round(5))

class_importance_df = pd.concat(
    all_class_results,
    ignore_index=True
)

print("\nClass-specific analysis completed.")


# ## Validation Error Analysis

# In[21]:


# ============================================================
# NetGuard AI - Validation Error Analysis
# Validation Dataset ONLY
# READ-ONLY
# ============================================================

from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

# Predictions on validation data
y_valid_pred = best_validation_model.predict(X_valid)

labels = list(best_validation_model.classes_)

# Confusion matrix
cm = confusion_matrix(
    y_valid,
    y_valid_pred,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

print("VALIDATION CONFUSION MATRIX:")
display(cm_df)

# ------------------------------------------------------------
# Top misclassification destinations
# ------------------------------------------------------------

target_classes = [
    "Analysis",
    "Backdoor",
    "Fuzzers",
    "Exploits"
]

for class_name in target_classes:

    row = cm_df.loc[class_name].drop(class_name)

    print(f"\n{class_name}: Where are its samples misclassified?")

    print(
        row.sort_values(ascending=False)
        .head(5)
        .to_string()
    )

# ------------------------------------------------------------
# False positives: other classes predicted as this class
# ------------------------------------------------------------

for class_name in target_classes:

    column = cm_df[class_name].drop(class_name)

    print(f"\n{class_name}: Where do false positives come from?")

    print(
        column.sort_values(ascending=False)
        .head(5)
        .to_string()
    )

# ------------------------------------------------------------
# Validation classification report
# ------------------------------------------------------------

print("\nVALIDATION CLASSIFICATION REPORT:")

print(
    classification_report(
        y_valid,
        y_valid_pred,
        labels=labels,
        zero_division=0,
        digits=4
    )
)


# In[22]:


# ============================================================
# NetGuard AI - Actual vs Predicted Class Distribution
# Validation Dataset ONLY
# READ-ONLY
# ============================================================

import pandas as pd

# Actual and predicted class counts
actual_counts = y_valid.value_counts()
predicted_counts = pd.Series(y_valid_pred).value_counts()

distribution_df = pd.DataFrame({
    "Actual_Count": actual_counts,
    "Predicted_Count": predicted_counts
}).fillna(0).astype(int)

distribution_df["Actual_Percent"] = (
    distribution_df["Actual_Count"]
    / len(y_valid) * 100
)

distribution_df["Predicted_Percent"] = (
    distribution_df["Predicted_Count"]
    / len(y_valid) * 100
)

distribution_df["Count_Difference"] = (
    distribution_df["Predicted_Count"]
    - distribution_df["Actual_Count"]
)

distribution_df = distribution_df.sort_values(
    "Count_Difference"
)

print("ACTUAL vs PREDICTED CLASS DISTRIBUTION")

display(
    distribution_df.round(2)
)

print("\nTotal actual samples:", len(y_valid))
print("Total predictions:", len(y_valid_pred))


# In[23]:


# ============================================================
# NetGuard AI - RF Leaf 4 Class Weight Experiment
# Validation ONLY
# Does not overwrite the saved model
# ============================================================

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)
import pandas as pd
import time

# Get RF_leaf_4 configuration
base_rf = clone(experiments["RF_leaf_4"])

weight_options = [
    None,
    "balanced",
    "balanced_subsample"
]

weight_results = []

for weight in weight_options:

    model_name = str(weight) if weight else "None"

    print(f"\nTraining RF_leaf_4 with class_weight={model_name}")

    rf = clone(base_rf).set_params(
        class_weight=weight
    )

    pipeline = make_pipeline(rf)

    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    predictions = pipeline.predict(X_valid)

    weight_results.append({
        "Class_Weight": model_name,
        "Accuracy": accuracy_score(y_valid, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_valid, predictions
        ),
        "Macro_F1": f1_score(
            y_valid, predictions, average="macro"
        ),
        "Weighted_F1": f1_score(
            y_valid, predictions, average="weighted"
        ),
        "Training_Seconds": round(elapsed, 2)
    })

weight_comparison = pd.DataFrame(weight_results)

print("\nCLASS WEIGHT COMPARISON")
display(
    weight_comparison.sort_values(
        "Macro_F1", ascending=False
    ).round(4)
)


# In[24]:


print("Original RF_leaf_4 configuration:")
print(experiments["RF_leaf_4"])

print("\nValidation split:")
print("X_train:", X_train.shape)
print("X_valid:", X_valid.shape)

print("\nPrevious best validation model:")
print(best_validation_model)


# In[25]:


from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)
from sklearn.base import clone
import pandas as pd

# 1. Evaluate the previous best validation model
old_predictions = best_validation_model.predict(X_valid)

print("PREVIOUS BEST VALIDATION MODEL")
print("Accuracy:",
      accuracy_score(y_valid, old_predictions))
print("Balanced Accuracy:",
      balanced_accuracy_score(y_valid, old_predictions))
print("Macro F1:",
      f1_score(y_valid, old_predictions, average="macro"))
print("Weighted F1:",
      f1_score(y_valid, old_predictions, average="weighted"))

# 2. Train a fresh model using the original configuration
fresh_rf = clone(experiments["RF_leaf_4"])
fresh_pipeline = make_pipeline(fresh_rf)

fresh_pipeline.fit(X_train, y_train)
fresh_predictions = fresh_pipeline.predict(X_valid)

print("\nFRESH RF_leaf_4 MODEL")
print("Accuracy:",
      accuracy_score(y_valid, fresh_predictions))
print("Balanced Accuracy:",
      balanced_accuracy_score(y_valid, fresh_predictions))
print("Macro F1:",
      f1_score(y_valid, fresh_predictions, average="macro"))
print("Weighted F1:",
      f1_score(y_valid, fresh_predictions, average="weighted"))

# 3. Compare predictions
print("\nPREDICTION COMPARISON")
print(
    "Identical predictions:",
    (old_predictions == fresh_predictions).all()
)

print(
    "Different predictions:",
    (old_predictions != fresh_predictions).sum()
)

print("\nFRESH MODEL CLASSIFICATION REPORT")
print(classification_report(y_valid, fresh_predictions, zero_division=0))


# In[26]:


import numpy as np
from scipy.sparse import issparse

old_preprocessor = best_validation_model.named_steps["preprocessor"]
new_preprocessor = fresh_pipeline.named_steps["preprocessor"]

old_classifier = best_validation_model.named_steps["classifier"]
new_classifier = fresh_pipeline.named_steps["classifier"]

# 1. Compare classifier parameters
print("CLASSIFIER PARAMETERS")
print(
    "Same parameters:",
    old_classifier.get_params() == new_classifier.get_params()
)

# 2. Compare transformed validation data
old_X_valid = old_preprocessor.transform(X_valid)
new_X_valid = new_preprocessor.transform(X_valid)

print("\nPREPROCESSING COMPARISON")
print("Old transformed shape:", old_X_valid.shape)
print("New transformed shape:", new_X_valid.shape)

if old_X_valid.shape == new_X_valid.shape:

    if issparse(old_X_valid) and issparse(new_X_valid):
        diff = old_X_valid - new_X_valid
        different_values = diff.nnz
        identical = different_values == 0
    else:
        identical = np.array_equal(
            np.asarray(old_X_valid),
            np.asarray(new_X_valid)
        )
        different_values = np.count_nonzero(
            np.asarray(old_X_valid) != np.asarray(new_X_valid)
        )

    print("Identical transformed data:", identical)
    print("Different values:", different_values)

# 3. Compare feature names
old_features = old_preprocessor.get_feature_names_out()
new_features = new_preprocessor.get_feature_names_out()

print("\nFEATURE NAMES")
print("Same feature names:",
      np.array_equal(old_features, new_features))
print("Old feature count:", len(old_features))
print("New feature count:", len(new_features))

# 4. Compare training data
print("\nTRAINING DATA")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print(
    "Training indices identical:",
    X_train.index.equals(y_train.index)
)


# In[27]:


old_rf = best_validation_model.named_steps["classifier"]
new_rf = fresh_pipeline.named_steps["classifier"]

print("RANDOM FOREST COMPARISON")

print("Old random_state:", old_rf.random_state)
print("New random_state:", new_rf.random_state)

print("\nNUMBER OF TREES")
print("Old:", len(old_rf.estimators_))
print("New:", len(new_rf.estimators_))

print("\nFIRST TREE COMPARISON")

old_tree = old_rf.estimators_[0].tree_
new_tree = new_rf.estimators_[0].tree_

print(
    "Same tree structure:",
    np.array_equal(old_tree.children_left, new_tree.children_left)
    and np.array_equal(old_tree.children_right, new_tree.children_right)
)

print(
    "Same tree thresholds:",
    np.array_equal(old_tree.threshold, new_tree.threshold)
)

print("\nPREDICTION COMPARISON")

print(
    "Old predictions:",
    pd.Series(old_predictions).value_counts().sort_index().to_dict()
)

print(
    "New predictions:",
    pd.Series(fresh_predictions).value_counts().sort_index().to_dict()
)


# In[28]:


old_rf = best_validation_model.named_steps["classifier"]
new_rf = fresh_pipeline.named_steps["classifier"]

print("TREE RANDOM STATES")

for i in range(5):
    print(
        f"Tree {i}: "
        f"Old={old_rf.estimators_[i].random_state}, "
        f"New={new_rf.estimators_[i].random_state}"
    )

print("\nMODEL TRAINING METADATA")

for name, model in [
    ("OLD", old_rf),
    ("NEW", new_rf)
]:
    print(f"\n{name}")
    print("n_features_in_:", model.n_features_in_)
    print("n_outputs_:", model.n_outputs_)
    print("classes_:", model.classes_)
    print("n_classes_:", model.n_classes_)
    print("n_estimators:", model.n_estimators)
    print("max_features:", model.max_features)
    print("bootstrap:", model.bootstrap)
    print("max_samples:", model.max_samples)

print("\nTRAINING DATA FINGERPRINT")

print("X_train shape:", X_train.shape)
print("y_train distribution:")
print(y_train.value_counts().sort_index())

print("\nX_train first 5 rows:")
display(X_train.head())


# In[29]:


from sklearn.base import clone
from sklearn.metrics import f1_score, accuracy_score
import numpy as np

# Create two independent models
model_a = make_pipeline(
    clone(experiments["RF_leaf_4"])
)

model_b = make_pipeline(
    clone(experiments["RF_leaf_4"])
)

# Train both models using exactly the same data
model_a.fit(X_train, y_train)
model_b.fit(X_train, y_train)

# Predict validation data
pred_a = model_a.predict(X_valid)
pred_b = model_b.predict(X_valid)

# Compare results
print("REPRODUCIBILITY TEST")

print("Identical predictions:",
      np.array_equal(pred_a, pred_b))

print("Different predictions:",
      np.sum(pred_a != pred_b))

print("\nMODEL A")
print("Accuracy:", accuracy_score(y_valid, pred_a))
print("Macro F1:", f1_score(y_valid, pred_a, average="macro"))

print("\nMODEL B")
print("Accuracy:", accuracy_score(y_valid, pred_b))
print("Macro F1:", f1_score(y_valid, pred_b, average="macro"))

# Compare first tree
tree_a = model_a.named_steps["classifier"].estimators_[0].tree_
tree_b = model_b.named_steps["classifier"].estimators_[0].tree_

print("\nTREE COMPARISON")
print("Same structure:",
      np.array_equal(tree_a.children_left, tree_b.children_left)
      and np.array_equal(tree_a.children_right, tree_b.children_right))


# In[30]:


print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_valid:", X_valid.shape)
print("y_valid:", y_valid.shape)

print("\nTraining target distribution:")
print(y_train.value_counts().sort_index())

print("\nValidation target distribution:")
print(y_valid.value_counts().sort_index())

print("\nTraining index:")
print(X_train.index[:10].tolist())

print("\nValidation index:")
print(X_valid.index[:10].tolist())


# In[36]:


print("=== Prediction consistency check ===")

print(
    "Initial vs current predictions:",
    np.array_equal(valid_predictions, old_predictions)
)

print(
    "Different predictions:",
    np.sum(valid_predictions != old_predictions)
)

print("\nInitial validation metrics:")
print("Accuracy:", accuracy_score(y_valid, valid_predictions))
print("Macro F1:", f1_score(
    y_valid, valid_predictions,
    average="macro",
    zero_division=0
))

print("\nCurrent old model metrics:")
print("Accuracy:", accuracy_score(y_valid, old_predictions))
print("Macro F1:", f1_score(
    y_valid, old_predictions,
    average="macro",
    zero_division=0
))

