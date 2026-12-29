from pathlib import Path
from uuid import uuid4
import requests
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    recall_score,
)


# ============================================================
# 1. Application Configuration
# ============================================================

APP_TITLE = "NetGuard AI"
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "netguard_intrusion_classifier.joblib"
LOG_DIR = BASE_DIR / "logs"
SECURITY_ALERTS_LOG = LOG_DIR / "security_alerts.csv"
DETECTION_HISTORY_LOG = LOG_DIR / "detection_history.csv"

BATCH_SIZE = 50000
API_URL = "http://127.0.0.1:8000"
# Initial policy-based severity levels.
# These levels describe alert priority, not confirmed business impact.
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

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
)


# ============================================================
# 2. Helper Functions
# ============================================================

def append_csv_log(dataframe: pd.DataFrame, file_path: Path) -> None:
    """Append rows to a persistent CSV log, creating it if necessary."""
    if dataframe.empty:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(
        file_path,
        mode="a",
        header=not file_path.exists(),
        index=False,
        encoding="utf-8",
    )


def get_optional_column(
    dataframe: pd.DataFrame,
    column_name: str,
    default_value: str = "",
) -> pd.Series:
    """Return an optional source column, or a default value per row."""
    if column_name in dataframe.columns:
        return dataframe[column_name].astype("string").fillna(default_value)

    return pd.Series(default_value, index=dataframe.index, dtype="string")


def build_security_alerts(
    results: pd.DataFrame,
    source_data: pd.DataFrame,
    analysis_id: str,
    detected_at: str,
) -> pd.DataFrame:
    """Build a normalized alert log from suspicious predictions."""
    alerts = results.loc[
        results["predicted_attack"] != "Normal"
    ].copy()

    if alerts.empty:
        return pd.DataFrame(
            columns=[
                "analysis_id",
                "alert_id",
                "detected_at",
                "record_id",
                "source_ip",
                "source_port",
                "destination_ip",
                "destination_port",
                "predicted_attack",
                "severity",
                "confidence_percent",
            ]
        )

    alerts.insert(0, "analysis_id", analysis_id)
    alerts.insert(1, "detected_at", detected_at)

    if "id" in source_data.columns:
        record_ids = source_data.loc[alerts.index, "id"].astype("string")
    else:
        record_ids = pd.Series(
            [str(index + 1) for index in alerts.index],
            index=alerts.index,
            dtype="string",
        )

    alert_log = pd.DataFrame(index=alerts.index)
    alert_log["analysis_id"] = analysis_id
    alert_log["alert_id"] = [
        f"{analysis_id}-{index}" for index in alerts.index
    ]
    alert_log["detected_at"] = detected_at
    alert_log["record_id"] = record_ids
    alert_log["source_ip"] = get_optional_column(
        source_data, "srcip"
    ).loc[alerts.index]
    alert_log["source_port"] = get_optional_column(
        source_data, "sport"
    ).loc[alerts.index]
    alert_log["destination_ip"] = get_optional_column(
        source_data, "dstip"
    ).loc[alerts.index]
    alert_log["destination_port"] = get_optional_column(
        source_data, "dsport"
    ).loc[alerts.index]
    alert_log["predicted_attack"] = alerts["predicted_attack"]
    alert_log["severity"] = alerts["severity"]
    alert_log["confidence_percent"] = alerts["confidence_percent"]

    return alert_log.reset_index(drop=True)


def calculate_evaluation_metrics(
    source_data: pd.DataFrame,
    predictions: pd.Series,
):
    """Calculate evaluation metrics only when actual labels are available."""
    if "attack_cat" not in source_data.columns:
        return None

    actual = source_data["attack_cat"]
    valid_mask = actual.notna()

    if not valid_mask.any():
        return None

    y_true = actual.loc[valid_mask].astype(str)
    y_pred = predictions.loc[valid_mask].astype(str)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            recall_score(
                y_true,
                y_pred,
                labels=y_true.unique(),
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "y_true": y_true,
        "y_pred": y_pred,
    }

def write_analysis_logs(
    results: pd.DataFrame,
    source_data: pd.DataFrame,
    uploaded_filename: str,
    analysis_id: str,
    detected_at: str,
    write_history: bool = True,
    write_alerts: bool = True,
) -> tuple[bool, bool, str]:
    """Write history and alerts independently to persistent CSV logs."""
    alerts = build_security_alerts(
        results=results,
        source_data=source_data,
        analysis_id=analysis_id,
        detected_at=detected_at,
    )

    normal_count = int(
        (results["predicted_attack"] == "Normal").sum()
    )
    suspicious_count = int(len(results) - normal_count)

    severity_counts = (
        alerts["severity"].value_counts()
        if not alerts.empty
        else pd.Series(dtype="int64")
    )

    metrics = calculate_evaluation_metrics(
        source_data,
        results["predicted_attack"],
    )

    history_row = {
        "analysis_id": analysis_id,
        "detected_at": detected_at,
        "uploaded_file": uploaded_filename,
        "total_records": int(len(results)),
        "normal_records": normal_count,
        "suspicious_records": suspicious_count,
        "critical_alerts": int(severity_counts.get("Critical", 0)),
        "high_alerts": int(severity_counts.get("High", 0)),
        "medium_alerts": int(severity_counts.get("Medium", 0)),
        "accuracy": metrics["accuracy"] if metrics else np.nan,
        "balanced_accuracy": (
            metrics["balanced_accuracy"] if metrics else np.nan
        ),
        "macro_f1": metrics["macro_f1"] if metrics else np.nan,
    }

    # A previously successful write is treated as complete. This prevents
    # duplicate history rows if only the alert-log write failed, or vice versa.
    history_written = not write_history
    alerts_written = not write_alerts

    try:
        if write_history:
            append_csv_log(
                pd.DataFrame([history_row]),
                DETECTION_HISTORY_LOG,
            )
            history_written = True

        if write_alerts:
            append_csv_log(
                alerts,
                SECURITY_ALERTS_LOG,
            )
            alerts_written = True

        return history_written, alerts_written, ""

    except Exception as error:
        return history_written, alerts_written, str(error)


# ============================================================
# 3. Application Header
# ============================================================

st.title("🛡️ NetGuard AI")
st.subheader(
    "Intelligent Network Intrusion Detection & Attack Classification"
)

st.markdown(
    """
    Upload a network traffic CSV file to detect normal traffic
    and classify known attack categories.

    **Detection and alerting only — no automatic blocking.**
    """
)

st.divider()


# ============================================================
# 4. Load Trained Model
# ============================================================

# ============================================================
# 4. Connect to FastAPI and Retrieve Model Metadata
# ============================================================

@st.cache_data(ttl=60)
def get_model_metadata():
    response = requests.get(
        f"{API_URL}/metadata",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


try:
    metadata = get_model_metadata()

    expected_features = metadata["features"]
    numeric_columns = metadata["numeric_features"]
    categorical_columns = metadata["categorical_features"]

except requests.RequestException as error:
    st.error(f"Could not connect to NetGuard AI API: {error}")
    st.stop()

except (KeyError, ValueError) as error:
    st.error(f"Invalid API metadata: {error}")
    st.stop()


if set(numeric_columns).intersection(categorical_columns):
    st.error("Model configuration error: overlapping feature groups.")
    st.stop()

if set(numeric_columns + categorical_columns) != set(expected_features):
    st.error("Model configuration error: inconsistent model features.")
    st.stop()

required_categorical = {"proto", "service", "state"}

if not required_categorical.issubset(set(categorical_columns)):
    st.error("Model schema mismatch: required categorical features are missing.")
    st.stop()

# ============================================================
# 6. Upload Network Traffic CSV
# ============================================================

st.header("1. Upload Network Traffic Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        # low_memory=True reduces parser memory pressure.
        # The complete dataframe is still held in memory for inference.
        traffic_df = pd.read_csv(
            uploaded_file,
            low_memory=True,
            memory_map=False,
        )
    except Exception as error:
        st.error(f"Could not read the CSV file: {error}")
        st.stop()

    file_signature = (
        uploaded_file.name,
        uploaded_file.size,
    )

    if st.session_state.get("file_signature") != file_signature:
        st.session_state["file_signature"] = file_signature
        st.session_state.pop("netguard_results", None)
        st.session_state.pop("netguard_analysis_id", None)
        st.session_state.pop("netguard_detected_at", None)

    st.success("CSV file uploaded successfully.")

    st.write("### Uploaded Data Preview")
    st.dataframe(
        traffic_df.head(10),
        use_container_width=True,
    )

    col1, col2 = st.columns(2)
    col1.metric("Total Records", f"{len(traffic_df):,}")
    col2.metric("Total Columns", f"{len(traffic_df.columns)}")

    # ========================================================
    # 7. Validate Input Features
    # ========================================================

    st.header("2. Validate Input Features")

    missing_features = [
        feature
        for feature in expected_features
        if feature not in traffic_df.columns
    ]

    if missing_features:
        st.error(
            f"The uploaded file is missing "
            f"{len(missing_features)} required model features."
        )
        st.code(", ".join(missing_features))
        st.stop()

    st.success(
        f"All {len(expected_features)} required features are available."
    )

    # Only model features are passed to the model.
    # Labels and identifiers are not model inputs.
    X_input = traffic_df[expected_features].copy()

    # ========================================================
    # 8. Prepare Input Data Types and Diagnostics
    # ========================================================

    st.header("3. Input Data Diagnostics")

    st.write(f"Numeric features: **{len(numeric_columns)}**")
    st.write(f"Categorical features: **{len(categorical_columns)}**")

    invalid_counts = {}
    invalid_examples = {}

    for column in numeric_columns:
        original_non_null = X_input[column].notna()

        converted = pd.to_numeric(
            X_input[column],
            errors="coerce",
        )

        invalid_mask = original_non_null & converted.isna()
        invalid_count = int(invalid_mask.sum())

        if invalid_count > 0:
            invalid_counts[column] = invalid_count
            invalid_examples[column] = (
                X_input.loc[invalid_mask, column]
                .astype(str)
                .value_counts()
                .head(10)
            )

        # Infinity is not a valid numeric model input.
        infinite_mask = converted.isin([np.inf, -np.inf])
        infinite_count = int(infinite_mask.sum())

        if infinite_count > 0:
            invalid_counts[column] = (
                invalid_counts.get(column, 0) + infinite_count
            )

        X_input[column] = converted.replace(
            [np.inf, -np.inf],
            np.nan,
        )

    for column in categorical_columns:
        X_input[column] = X_input[column].astype("object")

    if invalid_counts:
        st.error(
            "Invalid values were found in numeric model features. "
            "Analysis is disabled to prevent misleading predictions. "
            "Check the source CSV schema and column alignment."
        )

        diagnostics_df = pd.DataFrame(
            [
                {"Feature": column, "Invalid Values": count}
                for column, count in invalid_counts.items()
            ]
        )
        st.dataframe(
            diagnostics_df,
            use_container_width=True,
        )

        with st.expander("View invalid value examples"):
            for column, examples in invalid_examples.items():
                st.write(f"**{column}**")
                st.dataframe(
                    examples.rename("Count").to_frame(),
                    use_container_width=True,
                )
    else:
        st.success("No invalid numeric values were detected.")

    with st.expander("View Feature Data Types"):
        st.dataframe(
            X_input.dtypes.astype(str)
            .rename("Data Type")
            .to_frame(),
            use_container_width=True,
        )

    with st.expander("View Categorical Feature Examples"):
        for column in categorical_columns:
            st.write(
                f"**{column}:**",
                X_input[column].dropna().unique()[:15].tolist(),
            )

    # ========================================================
    # 9. Intrusion Detection
    # ========================================================

    st.header("4. Intrusion Detection")

    if invalid_counts:
        st.button(
            "🚀 Analyze Network Traffic",
            type="primary",
            disabled=True,
            help="Correct the numeric feature/schema errors before analysis.",
        )
        st.warning(
            "No predictions were generated because the uploaded data "
            "does not match the model's numeric feature schema."
        )
    elif st.button("🚀 Analyze Network Traffic", type="primary"):
        if len(X_input) == 0:
            st.error("The uploaded dataset is empty.")
            st.stop()

        predictions_list = []
        confidence_list = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        total_records = len(X_input)
        total_batches = (
            total_records + BATCH_SIZE - 1
        ) // BATCH_SIZE

        try:
            for batch_number, start in enumerate(
                range(0, total_records, BATCH_SIZE),
                start=1,
            ):
                end = min(start + BATCH_SIZE, total_records)
                X_batch = X_input.iloc[start:end]


                # Send the current batch to FastAPI.
                batch_records = (
                    X_batch.astype(object)
                    .where(pd.notna(X_batch), None)
                    .to_dict(orient="records")
                )

                api_response = requests.post(
                    f"{API_URL}/predict",
                    json={"records": batch_records},
                    timeout=300,
                )

                api_response.raise_for_status()

                batch_results = api_response.json()["predictions"]

                predictions_list.extend(
                    item["predicted_attack"]
                    for item in batch_results
                )

                confidence_list.extend(
                    item["confidence_percent"]
                    for item in batch_results
                )


                progress_bar.progress(batch_number / total_batches)
                status_text.text(
                    f"Processed {end:,} / {total_records:,} records"
                )

            predictions = np.asarray(predictions_list)
            confidence = np.asarray(confidence_list)

            results_df = traffic_df.copy()
            results_df["predicted_attack"] = predictions
            results_df["confidence_percent"] = np.round(
                confidence,
                2,
            )
            results_df["alert"] = np.where(
                predictions == "Normal",
                "Normal",
                "Suspicious",
            )
            results_df["severity"] = (
                pd.Series(predictions, index=results_df.index)
                .map(SEVERITY_MAP)
                .fillna("Medium")
            )

            analysis_id = str(uuid4())
            detected_at = pd.Timestamp.now(tz="UTC").isoformat()

            st.session_state["netguard_results"] = results_df
            st.session_state["netguard_file_signature"] = file_signature
            st.session_state["netguard_analysis_id"] = analysis_id
            st.session_state["netguard_detected_at"] = detected_at

            # Reset per-analysis log markers.
            st.session_state.pop("logged_history_analysis_id", None)
            st.session_state.pop("logged_alerts_analysis_id", None)

            status_text.success(
                f"Analysis completed successfully: "
                f"{total_records:,} records processed."
            )

        except Exception as error:
            st.session_state.pop("netguard_results", None)
            progress_bar.empty()
            status_text.empty()
            st.error(f"Prediction failed: {error}")
            st.stop()

    # ========================================================
    # 10. Display Detection Results
    # ========================================================

    if (
        "netguard_results" in st.session_state
        and st.session_state.get("netguard_file_signature")
        == file_signature
    ):
        results_df = st.session_state["netguard_results"]
        analysis_id = st.session_state["netguard_analysis_id"]
        detected_at = st.session_state["netguard_detected_at"]

        st.header("5. Detection Results")

        normal_count = int(
            (results_df["predicted_attack"] == "Normal").sum()
        )
        suspicious_count = int(len(results_df) - normal_count)

        normal_percentage = (
            normal_count / len(results_df) * 100
            if len(results_df)
            else 0
        )
        suspicious_percentage = (
            suspicious_count / len(results_df) * 100
            if len(results_df)
            else 0
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", f"{len(results_df):,}")
        col2.metric(
            "Normal Traffic",
            f"{normal_count:,}",
            f"{normal_percentage:.2f}%",
        )
        col3.metric(
            "Suspicious Traffic",
            f"{suspicious_count:,}",
            f"{suspicious_percentage:.2f}%",
        )

        st.subheader("Prediction Details")
        prediction_columns = [
            "predicted_attack",
            "severity",
            "confidence_percent",
            "alert",
        ]
        st.dataframe(
            results_df[prediction_columns].head(1000),
            use_container_width=True,
        )

        if len(results_df) > 1000:
            st.caption(
                "Showing the first 1,000 records. "
                "Download the complete results below."
            )

        # ====================================================
        # 11. Model Evaluation
        # ====================================================

        metrics = calculate_evaluation_metrics(
            traffic_df,
            results_df["predicted_attack"],
        )

        if metrics is not None:
            st.header("6. Model Evaluation - Actual vs Predicted")

            col1, col2, col3 = st.columns(3)
            col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            col2.metric(
                "Balanced Accuracy",
                f"{metrics['balanced_accuracy']:.4f}",
            )
            col3.metric("Macro F1", f"{metrics['macro_f1']:.4f}")

            with st.expander("View Classification Report"):
                report = classification_report(
                    metrics["y_true"],
                    metrics["y_pred"],
                    zero_division=0,
                )
                st.code(report)

            st.caption(
                "Actual labels are used only for evaluation, "
                "never as model input."
            )

        # ====================================================
        # 12. Attack Distribution
        # ====================================================

        st.header("7. Attack Distribution")

        distribution = (
            results_df["predicted_attack"]
            .value_counts()
            .rename_axis("Attack Category")
            .reset_index(name="Count")
        )

        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(distribution, use_container_width=True)

        with col2:
            st.bar_chart(
                distribution.set_index("Attack Category")["Count"]
            )

        # ====================================================
        # 13. Security Alerts and Severity
        # ====================================================

        st.header("8. Security Alerts")

        alerts_df = results_df.loc[
            results_df["predicted_attack"] != "Normal"
        ].copy()

        if alerts_df.empty:
            st.success("No suspicious traffic was detected.")
        else:
            st.warning(
                f"{len(alerts_df):,} suspicious records detected."
            )

            severity_summary = (
                alerts_df["severity"]
                .value_counts()
                .reindex(
                    ["Critical", "High", "Medium"],
                    fill_value=0,
                )
            )

            col1, col2, col3 = st.columns(3)
            col1.metric("Critical", f"{severity_summary['Critical']:,}")
            col2.metric("High", f"{severity_summary['High']:,}")
            col3.metric("Medium", f"{severity_summary['Medium']:,}")

            alert_columns = [
                "predicted_attack",
                "severity",
                "confidence_percent",
            ]

            optional_display_columns = [
                column
                for column in ["id", "srcip", "sport", "dstip", "dsport"]
                if column in alerts_df.columns
            ]
            alert_columns = optional_display_columns + alert_columns

            st.dataframe(
                alerts_df[alert_columns].head(1000),
                use_container_width=True,
            )

            if len(alerts_df) > 1000:
                st.caption(
                    "Showing the first 1,000 alerts. "
                    "The complete alert data is available in the export."
                )

        st.caption(
            "Severity is an initial policy-based priority assigned by "
            "predicted attack category. It is not a confirmed measure "
            "of impact or exploitability."
        )

        # ====================================================
        # 14. Persistent Security Logging
        # ====================================================

        st.header("9. Security Event Logging")

        if (
            st.session_state.get("logged_history_analysis_id")
            != analysis_id
            or st.session_state.get("logged_alerts_analysis_id")
            != analysis_id
        ):
            history_written, alerts_written, log_error = write_analysis_logs(
                results=results_df,
                source_data=traffic_df,
                uploaded_filename=uploaded_file.name,
                analysis_id=analysis_id,
                detected_at=detected_at,
                write_history=(
                    st.session_state.get("logged_history_analysis_id")
                    != analysis_id
                ),
                write_alerts=(
                    st.session_state.get("logged_alerts_analysis_id")
                    != analysis_id
                ),
            )

            if history_written:
                st.session_state["logged_history_analysis_id"] = analysis_id

            if alerts_written:
                st.session_state["logged_alerts_analysis_id"] = analysis_id

            if log_error:
                st.error(f"Could not complete security logging: {log_error}")

        history_logged = (
            st.session_state.get("logged_history_analysis_id")
            == analysis_id
        )
        alerts_logged = (
            st.session_state.get("logged_alerts_analysis_id")
            == analysis_id
        )

        if history_logged and alerts_logged:
            st.success("Detection history and security alerts saved.")
        elif history_logged:
            st.warning(
                "Detection history saved. Security alert logging "
                "could not be confirmed."
            )
        else:
            st.warning("Persistent logging has not been completed.")

        st.write(f"**Detection history:** `{DETECTION_HISTORY_LOG}`")
        st.write(f"**Security alerts:** `{SECURITY_ALERTS_LOG}`")

        # ====================================================
        # 15. Export Detection Results
        # ====================================================

        st.header("10. Export Results")

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download Detection Results",
            data=csv_data,
            file_name="netguard_detection_results.csv",
            mime="text/csv",
        )

        alerts_export = build_security_alerts(
            results=results_df,
            source_data=traffic_df,
            analysis_id=analysis_id,
            detected_at=detected_at,
        )

        alerts_csv = alerts_export.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="⬇️ Download Security Alerts",
            data=alerts_csv,
            file_name="netguard_security_alerts.csv",
            mime="text/csv",
        )


# ============================================================
# 16. Application Footer
# ============================================================

st.divider()

st.caption(
    "NetGuard AI | Machine Learning Zoomcamp 2026 | "
    "Network Intrusion Detection & Alerting Prototype"
)

st.caption(
    "This system provides ML-based classification of known "
    "attack categories. It does not automatically block traffic "
    "or guarantee detection of unknown attacks."
)
