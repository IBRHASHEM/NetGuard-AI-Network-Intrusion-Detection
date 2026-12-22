
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)


# ============================================================
# 1. Application Configuration
# ============================================================

APP_TITLE = "NetGuard AI"

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "netguard_intrusion_classifier.joblib"

BATCH_SIZE = 50000

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
)


# ============================================================
# 2. Application Header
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
# 3. Load Trained Model
# ============================================================

@st.cache_resource
def load_model(model_path):

    return joblib.load(model_path)


if not MODEL_PATH.exists():

    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()


try:

    model = load_model(str(MODEL_PATH))

except Exception as error:

    st.error(f"Could not load the model: {error}")
    st.stop()


# ============================================================
# 4. Retrieve Model Features and Preprocessing Configuration
# ============================================================

try:

    expected_features = list(model.feature_names_in_)

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    numeric_columns = list(
        preprocessor.transformers_[0][2]
    )

    categorical_columns = list(
        preprocessor.transformers_[1][2]
    )

except (AttributeError, KeyError, IndexError) as error:

    st.error(
        f"Could not retrieve model preprocessing configuration: {error}"
    )
    st.stop()


# Validate model feature configuration.

if set(numeric_columns).intersection(categorical_columns):

    st.error("Model configuration error: overlapping feature groups.")
    st.stop()


if set(numeric_columns + categorical_columns) != set(expected_features):

    st.error(
        "Model configuration error: preprocessing features "
        "do not match the expected model features."
    )
    st.stop()


required_categorical = {"proto", "service", "state"}

if not required_categorical.issubset(set(categorical_columns)):

    st.error(
        "Model schema mismatch: proto, service and state "
        "must be categorical features."
    )
    st.stop()


# ============================================================
# 5. Upload Network Traffic CSV
# ============================================================

st.header("1. Upload Network Traffic Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
)


if uploaded_file is not None:

    # --------------------------------------------------------
    # Read CSV
    # --------------------------------------------------------

    try:

        traffic_df = pd.read_csv(
            uploaded_file,
            low_memory=False
        )

    except Exception as error:

        st.error(f"Could not read the CSV file: {error}")
        st.stop()


    # Clear previous results when the uploaded file changes.

    file_signature = (
        uploaded_file.name,
        uploaded_file.size
    )

    if st.session_state.get("file_signature") != file_signature:

        st.session_state["file_signature"] = file_signature

        st.session_state.pop("netguard_results", None)


    st.success("CSV file uploaded successfully.")


    # --------------------------------------------------------
    # Dataset Information
    # --------------------------------------------------------

    st.write("### Uploaded Data Preview")

    st.dataframe(
        traffic_df.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Records",
        f"{len(traffic_df):,}"
    )

    col2.metric(
        "Total Columns",
        f"{len(traffic_df.columns)}"
    )


    # ========================================================
    # 6. Validate Input Features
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


    # Select only the features used during model training.
    # Labels and IDs are deliberately excluded.

    X_input = traffic_df[expected_features].copy()

    st.subheader("Non-Numeric Values Investigation")

    for column in ["spkts", "dload", "ct_flw_http_mthd"]:

        converted = pd.to_numeric(X_input[column], errors="coerce")

        invalid_mask = X_input[column].notna() & converted.isna()

        if invalid_mask.any():
            st.write(f"### Column: {column}")

            st.write("Invalid values count:", int(invalid_mask.sum()))

            st.write("Most frequent invalid values:")

            st.dataframe(
                X_input.loc[invalid_mask, column]
                .astype(str)
                .value_counts()
                .head(20)
                .rename_axis("Original Value")
                .reset_index(name="Count"),
                use_container_width=True
            )
        else:
            st.success(f"{column}: No invalid non-numeric values")
    # ========================================================
    # 7. Prepare Input Data Types
    # ========================================================

    st.header("3. Input Data Diagnostics")

    st.write(
        f"Numeric features: **{len(numeric_columns)}**"
    )

    st.write(
        f"Categorical features: **{len(categorical_columns)}**"
    )


    # --------------------------------------------------------
    # Convert numeric columns only.
    # Invalid numeric values become NaN and are handled
    # by the original trained imputer.
    # --------------------------------------------------------

    invalid_counts = {}

    for column in numeric_columns:

        original_non_null = X_input[column].notna()

        converted = pd.to_numeric(
            X_input[column],
            errors="coerce"
        )

        invalid_mask = (
            original_non_null
            & converted.isna()
        )

        invalid_count = int(invalid_mask.sum())

        if invalid_count > 0:

            invalid_counts[column] = invalid_count

        # Replace infinite values with missing values.

        converted = converted.replace(
            [np.inf, -np.inf],
            np.nan
        )

        X_input[column] = converted


    # Preserve categorical columns as categorical/object data.

    for column in categorical_columns:

        X_input[column] = X_input[column].astype("object")


    # --------------------------------------------------------
    # Display Data Diagnostics
    # --------------------------------------------------------

    if invalid_counts:

        st.warning(
            "Some numeric features contain non-numeric values. "
            "These values were converted to missing values."
        )

        diagnostics_df = pd.DataFrame(
            list(invalid_counts.items()),
            columns=["Feature", "Invalid Values"]
        )

        st.dataframe(
            diagnostics_df,
            use_container_width=True
        )

    else:

        st.success(
            "No invalid numeric values were detected."
        )


    with st.expander("View Feature Data Types"):

        st.dataframe(
            X_input.dtypes.astype(str)
            .rename("Data Type")
            .to_frame(),
            use_container_width=True
        )


    with st.expander("View Categorical Feature Examples"):

        for column in categorical_columns:

            st.write(
                f"**{column}:**",
                X_input[column]
                .dropna()
                .unique()[:15].tolist()
            )


    # ========================================================
    # 8. Intrusion Detection
    # ========================================================

    st.header("4. Intrusion Detection")

    if st.button(
        "🚀 Analyze Network Traffic",
        type="primary"
    ):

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
                start=1
            ):

                end = min(
                    start + BATCH_SIZE,
                    total_records
                )

                X_batch = X_input.iloc[start:end]

                # Predict attack categories.

                batch_predictions = model.predict(X_batch)

                # Calculate prediction confidence.

                batch_probabilities = model.predict_proba(X_batch)

                batch_confidence = (
                    batch_probabilities.max(axis=1) * 100
                )

                predictions_list.extend(
                    batch_predictions
                )

                confidence_list.extend(
                    batch_confidence
                )

                progress = batch_number / total_batches

                progress_bar.progress(progress)

                status_text.text(
                    f"Processed {end:,} / {total_records:,} records"
                )


            # ------------------------------------------------
            # Combine Results
            # ------------------------------------------------

            predictions = np.asarray(
                predictions_list
            )

            confidence = np.asarray(
                confidence_list
            )


            results_df = traffic_df.copy()

            results_df["predicted_attack"] = predictions

            results_df["confidence_percent"] = (
                np.round(confidence, 2)
            )

            results_df["alert"] = np.where(
                predictions == "Normal",
                "Normal",
                "Suspicious"
            )


            # Save results in Streamlit session.

            st.session_state["netguard_results"] = results_df

            st.session_state["netguard_file_signature"] = (
                file_signature
            )

            status_text.success(
                f"Analysis completed successfully: "
                f"{total_records:,} records processed."
            )


        except Exception as error:

            st.session_state.pop("netguard_results", None)

            progress_bar.empty()

            status_text.empty()

            st.error(
                f"Prediction failed: {error}"
            )

            st.stop()


    # ========================================================
    # 9. Display Detection Results
    # ========================================================

    if (
        "netguard_results" in st.session_state
        and st.session_state.get("netguard_file_signature")
        == file_signature
    ):

        results_df = st.session_state["netguard_results"]


        st.header("5. Detection Results")


        normal_count = int(
            (results_df["predicted_attack"] == "Normal").sum()
        )

        suspicious_count = (
            len(results_df) - normal_count
        )

        normal_percentage = (
            normal_count / len(results_df) * 100
        )

        suspicious_percentage = (
            suspicious_count / len(results_df) * 100
        )


        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            f"{len(results_df):,}"
        )

        col2.metric(
            "Normal Traffic",
            f"{normal_count:,}",
            f"{normal_percentage:.2f}%"
        )

        col3.metric(
            "Suspicious Traffic",
            f"{suspicious_count:,}",
            f"{suspicious_percentage:.2f}%"
        )


        # ----------------------------------------------------
        # Prediction Details
        # ----------------------------------------------------

        st.subheader("Prediction Details")

        prediction_columns = [
            "predicted_attack",
            "confidence_percent",
            "alert"
        ]

        st.dataframe(
            results_df[prediction_columns].head(1000),
            use_container_width=True
        )

        if len(results_df) > 1000:

            st.caption(
                "Showing the first 1,000 records. "
                "Download the complete results below."
            )


        # ====================================================
        # 10. Model Evaluation
        # ====================================================

        if "attack_cat" in traffic_df.columns:

            st.header(
                "6. Model Evaluation - Actual vs Predicted"
            )

            y_true = traffic_df["attack_cat"]

            y_pred = results_df["predicted_attack"]


            accuracy = accuracy_score(
                y_true,
                y_pred
            )

            balanced_accuracy = balanced_accuracy_score(
                y_true,
                y_pred
            )

            macro_f1 = f1_score(
                y_true,
                y_pred,
                average="macro"
            )


            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Accuracy",
                f"{accuracy:.4f}"
            )

            col2.metric(
                "Balanced Accuracy",
                f"{balanced_accuracy:.4f}"
            )

            col3.metric(
                "Macro F1",
                f"{macro_f1:.4f}"
            )


            with st.expander("View Classification Report"):

                report = classification_report(
                    y_true,
                    y_pred,
                    zero_division=0
                )

                st.code(report)


            st.caption(
                "Actual labels are used only for evaluation, "
                "never as model input."
            )


        # ====================================================
        # 11. Attack Distribution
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

            st.dataframe(
                distribution,
                use_container_width=True
            )

        with col2:

            st.bar_chart(
                distribution.set_index(
                    "Attack Category"
                )["Count"]
            )


        # ====================================================
        # 12. Security Alerts
        # ====================================================

        st.header("8. Security Alerts")

        alerts_df = results_df[
            results_df["predicted_attack"] != "Normal"
        ]


        if alerts_df.empty:

            st.success(
                "No suspicious traffic was detected."
            )

        else:

            st.warning(
                f"{len(alerts_df):,} suspicious records detected."
            )

            alert_columns = [
                "predicted_attack",
                "confidence_percent",
                "alert"
            ]

            st.dataframe(
                alerts_df[alert_columns].head(1000),
                use_container_width=True
            )

            if len(alerts_df) > 1000:

                st.caption(
                    "Showing the first 1,000 alerts. "
                    "The complete alert data is available in the export."
                )


        # ====================================================
        # 13. Export Detection Results
        # ====================================================

        st.header("9. Export Results")

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8-sig")


        st.download_button(
            label="⬇️ Download Detection Results",
            data=csv_data,
            file_name="netguard_detection_results.csv",
            mime="text/csv"
        )


        # ----------------------------------------------------
        # Export Suspicious Alerts Separately
        # ----------------------------------------------------

        alerts_csv = alerts_df.to_csv(
            index=False
        ).encode("utf-8-sig")


        st.download_button(
            label="⬇️ Download Security Alerts",
            data=alerts_csv,
            file_name="netguard_security_alerts.csv",
            mime="text/csv"
        )


# ============================================================
# 14. Application Footer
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
