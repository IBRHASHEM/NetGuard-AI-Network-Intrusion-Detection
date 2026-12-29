# NetGuard AI
### Intelligent Network Intrusion Detection & Attack Classification

NetGuard AI is a machine-learning-based network traffic analysis application built with **Python, scikit-learn, FastAPI, Streamlit, and Docker**. It analyzes network-flow records and classifies each record as **Normal** or one of nine attack categories from the UNSW-NB15 dataset.

> **Detection and alerting only.** NetGuard AI does not block traffic, quarantine hosts, or modify network devices. It is a decision-support prototype, not a replacement for a production IDS/IPS or security operations process.

## Table of Contents
- [Problem Statement and Proposed Solution](#problem-statement-and-proposed-solution)
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Development and Selection](#model-development-and-selection)
- [Model and Evaluation](#model-and-evaluation)
- [Notebook and Python Scripts](#notebook-and-python-scripts)
- [Application Workflow](#application-workflow)
- [Application Screenshots](#application-screenshots)
- [FastAPI Reference](#fastapi-reference)
- [Project Structure](#project-structure)
- [Run Locally](#run-locally)
- [Run with Docker](#run-with-docker)
- [Detection Results and Logs](#detection-results-and-logs)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)

## Problem Statement and Proposed Solution

### The problem

Enterprise networks generate large volumes of traffic records. Security teams need to identify suspicious activity quickly, distinguish benign traffic from malicious patterns, and prioritize alerts for investigation. Reviewing every flow manually is time-consuming, while simple rule-based detection may not capture every pattern represented in labeled historical traffic.

This project addresses a focused machine-learning problem: **given a network-flow record with the expected UNSW-NB15 features, can a supervised model classify it as normal traffic or one of the known attack categories?**

### Why machine learning?

A supervised multiclass classifier can learn statistical patterns from labeled network-flow records and apply the learned mapping consistently to new records that follow the same feature schema. The model can support an analyst by highlighting suspicious records and assigning a predicted category. It does not replace analyst validation, network monitoring, or signature-based security controls.

### Proposed solution

NetGuard AI implements the following approach:

1. Use the labeled UNSW-NB15 training data to learn normal and attack traffic patterns.
2. Explore class distribution, feature types, relationships, and feature importance to understand the dataset and its limitations.
3. Build a preprocessing-and-classification pipeline for numeric and categorical features.
4. Compare candidate tree-ensemble models and experiment with class weighting and Random Forest leaf-size settings.
5. Evaluate with class-aware metrics, select a model, and serialize the complete pipeline.
6. Expose model inference through FastAPI and provide a Streamlit interface that validates uploaded records, displays predictions, and records policy-based alerts.

The system recognizes the ten labels present in the dataset. It is not designed or validated to identify attack types outside those labels.

## Project Overview

NetGuard AI demonstrates an end-to-end machine-learning workflow for network intrusion detection:
1. Explore and prepare network traffic data.
2. Train and evaluate a multiclass classification model.
3. Serve model inference through a **FastAPI** service.
4. Provide a **Streamlit** dashboard that communicates with the API.
5. Generate severity-based alerts for suspicious records.
6. Keep analysis history and alert records for review.
7. Package the API and dashboard together in a Docker container.

The classifier recognizes these 10 target classes:

| Class | Description |
|---|---|
| Normal | Benign network traffic |
| Analysis | Analysis-related activity |
| Backdoor | Backdoor activity |
| DoS | Denial-of-Service |
| Exploits | Exploitation activity |
| Fuzzers | Fuzzing activity |
| Generic | Generic attack category |
| Reconnaissance | Reconnaissance activity |
| Shellcode | Shellcode-related activity |
| Worms | Worm activity |

## Features

- Upload network traffic in CSV format through the Streamlit interface.
- Validate required columns and numeric feature values before inference.
- Classify records into Normal or a supported attack category.
- Display prediction confidence and alert severity.
- Process large CSV files in batches.
- Provide evaluation metrics when the uploaded CSV includes the ground-truth `attack_cat` column.
- Export analysis results for further review.
- Maintain separate CSV files for analysis history and security alerts.
- Run locally or in Docker.
- Use a dedicated FastAPI inference service, separate from the Streamlit presentation layer.
- Access health, model metadata, and batch prediction endpoints.

## Dataset

This project uses the **UNSW-NB15** network intrusion detection dataset.

Included dataset files:
- `data/UNSW_NB15_training-set.csv`
- `data/UNSW_NB15_testing-set.csv`
- `data/NUSW-NB15_features.csv`
- `data/UNSW-NB15_LIST_EVENTS.csv`

The training and testing CSV files use the dataset's 45-column format. The model uses 42 input features: 39 numeric features and 3 categorical features (`proto`, `service`, and `state`).

The following columns are excluded from model inputs:
- `id`: record identifier.
- `label`: binary target supplied by the dataset.
- `attack_cat`: multiclass target used for training and evaluation.

Categorical features are encoded in the preprocessing pipeline. Unknown categorical values are handled by the encoder configuration.

**Input requirement:** uploaded files must contain the model's expected feature columns with valid values. The application validates the input schema and rejects invalid numeric values rather than producing predictions from malformed data.

## Exploratory Data Analysis

The EDA work is documented in [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb). It examines the training and testing data structure, target distribution, feature types, data quality, and relationships that may help explain class separability.

Key preparation decisions:
- Use `attack_cat` as the multiclass prediction target.
- Exclude `id` because it is a record identifier, not a traffic behavior feature.
- Exclude `label` to avoid including the binary target as an input to the multiclass model.
- Separate numeric and categorical columns and preprocess them in a pipeline.
- Check for missing and non-finite values before model fitting.
- Review class imbalance and per-class metrics rather than relying on accuracy alone.

Feature importance is used as a model-based diagnostic to understand which inputs contribute to the fitted model. It should not be interpreted as proof of causation or as a universal ranking of network threat indicators.

## Model Development and Selection

The model development workflow is documented in [`notebooks/02_model_training.ipynb`](notebooks/02_model_training.ipynb) and the supporting experiment scripts under [`src/`](src/).

The experiments include a Random Forest baseline, a comparison of Random Forest with Extra Trees using a shared stratified validation split, and additional experiments involving class-weight settings and Random Forest minimum leaf sizes. These experiments investigate the trade-off between overall performance and performance on less frequent attack classes. The selected model is `RF_leaf_4`; the metrics below document its measured validation and official test-set performance.

Model selection considers Balanced Accuracy and Macro F1 alongside Accuracy and Weighted F1 because the target classes are imbalanced. The official test set was used in earlier baseline evaluation, so it is not treated as a completely untouched final holdout.

## Model and Evaluation

The selected model is a **Random Forest classifier**:
- Model selection: `RF_leaf_4`
- Number of trees: 200
- `random_state=42`
- Minimum leaf size: 4

The serialized model and preprocessing pipeline are stored in `models/netguard_intrusion_classifier.joblib`.

### Validation results

| Metric | Score |
|---|---:|
| Accuracy | 0.8510 |
| Balanced Accuracy | 0.6181 |
| Macro F1 | 0.5688 |
| Weighted F1 | 0.8654 |

### Official testing-set results

| Metric | Score |
|---|---:|
| Accuracy | 0.7613 |
| Balanced Accuracy | 0.5706 |
| Macro F1 | 0.5372 |
| Weighted F1 | 0.7571 |

The official testing set was also used during earlier baseline evaluation and model comparison in this project. Therefore, these results should **not** be described as performance on a completely untouched final holdout set.

Class-level performance is uneven. The model performs strongly on classes such as Generic and Normal, while minority classes such as Analysis and Backdoor have substantially weaker F1 scores. Accuracy alone does not describe performance across all attack categories; Balanced Accuracy and Macro F1 are included to make class imbalance more visible.

### Model Performance Visualizations

The following figures summarize validation performance, official test-set performance, and feature importance.

#### Validation Confusion Matrix

![Validation Confusion Matrix](reports/figures/validation_confusion_matrix.png)

#### Official Testing-Set Confusion Matrix

![Testing Confusion Matrix](reports/figures/testing_confusion_matrix.png)

#### Random Forest Feature Importance

![Feature Importance](reports/figures/feature_importance.png)

#### Permutation Feature Importance

![Permutation Feature Importance](reports/figures/permutation_feature_importance.png)

## Notebook and Python Scripts

The project keeps the analysis and training notebooks in `notebooks/` and supporting reproducible experiment scripts in `src/`.

| Resource | Purpose |
|---|---|
| `notebooks/01_data_exploration.ipynb` | Dataset exploration and EDA |
| `notebooks/02_model_training.ipynb` | Model training, comparison, evaluation, and selection |
| `src/train_baseline.py` | Reproducible Random Forest baseline experiment |
| `src/compare_rf_vs_extratrees.py` | Random Forest versus Extra Trees comparison |
| `src/compare_rf_leaf_sizes.py` | Random Forest leaf-size experiments |
| `src/compare_rf_weights.py` | Random Forest class-weight experiments |
| `src/compare_class_weights.py` | Additional class-weight comparison |
| `src/analyze_dataset.py` | Dataset analysis helper |

The scripts are supporting experiment implementations; the notebooks remain the primary narrative record of the project workflow. A single consolidated `.py` export of the complete final training notebook is a separate reproducibility improvement and should not be confused with the existing experiment scripts.

## Application Workflow

NetGuard AI uses a two-service architecture:

- **Streamlit (`app.py`)** provides the user interface, CSV upload, analysis views, and downloadable results.
- **FastAPI (`api.py`)** loads the serialized preprocessing/model pipeline and performs validated batch inference.

The workflow is:

1. The user uploads a CSV file through Streamlit.
2. Streamlit validates the uploaded data and sends feature records to the FastAPI `/predict` endpoint in batches.
3. FastAPI validates the required model features and numeric values.
4. The preprocessing pipeline transforms the input features and the classifier predicts a class and confidence score for each record.
5. FastAPI returns predictions, confidence, alert labels, and severity levels to Streamlit.
6. Streamlit displays the analysis and writes the analysis summary and security alerts to application logs.

For local development, the Streamlit application connects to FastAPI at `http://127.0.0.1:8000`. In Docker, both services run in the same container; Streamlit is exposed on port `7860`, while the API listens on the container loopback interface.

## Application Screenshots

The following screenshots show the NetGuard AI Streamlit dashboard and its main analysis views.

| Main Dashboard | Detection Results |
|---|---|
| ![NetGuard AI main dashboard](reports/figures/screenshots/dashboard.jpg) | ![Network intrusion detection results](reports/figures/screenshots/detection_results.jpg) |

| Model Evaluation | Security Alerts |
|---|---|
| ![Model evaluation metrics](reports/figures/screenshots/model_evaluation.jpg) | ![NetGuard AI security alerts](reports/figures/screenshots/security_alerts.jpg) |

### Alert severity policy

Severity is assigned by an application policy; it is **not** a measured estimate of real-world impact or exploitability.

| Severity | Assigned categories |
|---|---|
| Critical | Backdoor, Shellcode, Worms |
| High | Exploits, DoS, Generic |
| Medium | Analysis, Fuzzers, Reconnaissance |
| Normal | Normal |

## FastAPI Reference

The API loads the original trained pipeline from `models/netguard_intrusion_classifier.joblib` when the service starts.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Returns service health and whether the model is loaded. |
| `GET` | `/metadata` | Returns model type, supported classes, and the 42 expected input features. |
| `POST` | `/predict` | Accepts a batch of network-flow records and returns multiclass predictions. |

Interactive API documentation is available at `http://127.0.0.1:8000/docs` when running locally.

`POST /predict` expects a JSON object containing a `records` array. Each record must include all 42 model input features. A request can contain up to 50,000 records; the Streamlit application sends large files to the API in smaller batches.

The response includes `total_records`, `normal_records`, `suspicious_records`, and a `predictions` array. Each prediction contains `predicted_attack`, `severity`, `confidence_percent`, and `alert`.

## Project Structure

```text
NetGuard-AI-Network-Intrusion-Detection/
├── app.py                 # Streamlit dashboard
├── api.py                 # FastAPI inference service
├── train.py               # Reproducible model training script
├── predict.py             # Command-line CSV prediction utility
├── start.sh               # Starts API and Streamlit in Docker
├── Dockerfile
├── .dockerignore
├── pyproject.toml
├── requirements.txt        # Locked runtime dependencies
├── uv.lock
├── data/
│   ├── UNSW_NB15_training-set.csv
│   ├── UNSW_NB15_testing-set.csv
│   ├── NUSW-NB15_features.csv
│   └── UNSW-NB15_LIST_EVENTS.csv
├── models/
│   └── netguard_intrusion_classifier.joblib
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_training.ipynb
├── src/                    # EDA and model experiment scripts
├── reports/
│   └── figures/             # Evaluation plots, confusion matrices, and app screenshots
│       └── screenshots/     # Streamlit application screenshots
└── logs/                    # Created at runtime
    ├── detection_history.csv
    └── security_alerts.csv
```

Runtime log files are created by the application and are not required to be committed to the repository.

## Run Locally

### Requirements
- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Git

### Setup

```bash
git clone https://github.com/IBRHASHEM/NetGuard-AI-Network-Intrusion-Detection.git
cd NetGuard-AI-Network-Intrusion-Detection
uv sync --frozen --no-dev
```

Start the FastAPI inference service in **PowerShell window 1**:

```powershell
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

Start the Streamlit dashboard in **PowerShell window 2**:

```powershell
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) for the dashboard. The API health endpoint is available at [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health), and interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### Optional: command-line predictions

The standalone prediction utility reads a CSV, runs the original trained model, and writes an output CSV with prediction columns:

```powershell
uv run python predict.py --input .\data\UNSW_NB15_testing-set.csv --output .\predictions.csv
```

To retrain the model and save a candidate pipeline under `models/`:

```powershell
uv run python train.py
```

`train.py` writes `models/netguard_intrusion_classifier_candidate.joblib`; it does not overwrite the original deployed model.

## Run with Docker

### Build the image

Run from the repository root:

```bash
docker build -t netguard-ai:1.0 .
```

### Start the container

The container starts FastAPI and Streamlit together. Streamlit listens on container port `7860`; FastAPI listens on `127.0.0.1:8000` inside the container. The following PowerShell example maps host port `7860` to the dashboard and mounts a local logs directory for persistence:

```powershell
New-Item -ItemType Directory -Force .\logs | Out-Null

docker run -d `
  --name netguard-ai `
  -p 7860:7860 `
  -v "${PWD}\logs:/app/logs" `
  netguard-ai:1.0
```

Open [http://localhost:7860](http://localhost:7860).

### Useful Docker commands

```bash
docker ps
docker logs --tail 50 netguard-ai
docker stop netguard-ai
docker start netguard-ai
docker rm netguard-ai
```

## Detection Results and Logs

The application maintains two CSV log files under `logs/`:

| File | Purpose |
|---|---|
| `detection_history.csv` | One summary record for each completed analysis |
| `security_alerts.csv` | Individual suspicious-record alerts |

Where available in uploaded data, alert records can include record identifiers and source/destination network information. The official preprocessed UNSW-NB15 train/test files do not provide source and destination IP address fields, so those values are unavailable when using those files.

Treat uploaded traffic data and generated logs as potentially sensitive security information. Store and share them according to your organization's data-handling policies.

## Limitations

- The model is trained for the ten classes represented in UNSW-NB15. It is **not a validated zero-day or unknown-attack detector**.
- Prediction confidence is a model score, not a guarantee that a prediction is correct.
- Performance varies by class; some minority attack categories have weak F1 performance.
- Severity mapping is a configurable application policy, not a risk assessment based on live threat intelligence.
- The application provides detection and alerting only. It does not automatically block connections or remediate compromised systems.
- The FastAPI service is intended for use by the local Streamlit application in this prototype; the Docker image does not publish the API port externally.
- Results depend on the quality, schema, and representativeness of uploaded data.
- The raw `UNSW-NB15_2.csv` file is not a supported application input; its schema has not been validated for this model pipeline.

## Future Improvements

- Improve minority-class detection through additional data analysis and carefully validated imbalance-handling methods.
- Evaluate on a new, untouched dataset or separately collected network traffic.
- Add explainability features to help analysts understand individual predictions.
- Add authenticated access and role-based permissions.
- Integrate with SIEM or ticketing platforms for alert forwarding.
- Add monitoring for data drift and model performance over time.
- Deploy the application in a controlled hosting environment with appropriate security controls.

## Acknowledgements

- **UNSW Canberra Cyber** for the UNSW-NB15 dataset.
- The open-source Python, scikit-learn, Streamlit, and Docker communities.

Dataset information: [UNSW-NB15 Dataset – UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

---

**NetGuard AI** — Machine Learning for Network Traffic Analysis and Security Alerting.
