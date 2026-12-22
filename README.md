# NetGuard AI
### Intelligent Network Intrusion Detection & Attack Classification

NetGuard AI is a machine-learning-based network traffic analysis application built with **Python, scikit-learn, Streamlit, and Docker**. It analyzes network-flow records and classifies each record as **Normal** or one of nine attack categories from the UNSW-NB15 dataset.

> **Detection and alerting only.** NetGuard AI does not block traffic, quarantine hosts, or modify network devices. It is a decision-support prototype, not a replacement for a production IDS/IPS or security operations process.

## Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Dataset](#dataset)
- [Model and Evaluation](#model-and-evaluation)
- [Application Workflow](#application-workflow)
- [Project Structure](#project-structure)
- [Run Locally](#run-locally)
- [Run with Docker](#run-with-docker)
- [Detection Results and Logs](#detection-results-and-logs)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)

## Project Overview

NetGuard AI demonstrates an end-to-end machine-learning workflow for network intrusion detection:
1. Explore and prepare network traffic data.
2. Train and evaluate a multiclass classification model.
3. Serve predictions through a Streamlit web interface.
4. Generate severity-based alerts for suspicious records.
5. Keep analysis history and alert records for review.
6. Package the application as a Docker container.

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

## Application Workflow

1. The user uploads a CSV file.
2. NetGuard AI checks the input columns and validates feature values.
3. The preprocessing pipeline transforms the input features.
4. The classifier predicts a class and confidence score for each record.
5. The application marks records as Normal or suspicious.
6. Suspicious records receive a policy-based severity level.
7. The analysis summary and alert records are written to application logs.

### Alert severity policy

Severity is assigned by an application policy; it is **not** a measured estimate of real-world impact or exploitability.

| Severity | Assigned categories |
|---|---|
| Critical | Backdoor, Shellcode, Worms |
| High | Exploits, DoS, Generic |
| Medium | Analysis, Fuzzers, Reconnaissance |
| Normal | Normal |

## Project Structure

```text
NetGuard-AI-Network-Intrusion-Detection/
├── app.py
├── Dockerfile
├── .dockerignore
├── pyproject.toml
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
├── src/
└── logs/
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
uv run --no-sync streamlit run app.py
```

Open the local URL displayed by Streamlit (normally [http://localhost:8501](http://localhost:8501)).

## Run with Docker

### Build the image

Run from the repository root:

```bash
docker build -t netguard-ai:1.0 .
```

### Start the container

The following PowerShell example maps host port 8502 to Streamlit's port inside the container and mounts a local logs directory for persistence:

```powershell
New-Item -ItemType Directory -Force .\logs | Out-Null

docker run -d `
  --name netguard-ai `
  -p 8502:8501 `
  -v "${PWD}\logs:/app/logs" `
  netguard-ai:1.0
```

Open [http://localhost:8502](http://localhost:8502).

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
