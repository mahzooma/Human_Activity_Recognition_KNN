import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import os

from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# CUSTOM BURGUNDY THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F8F1E8;
    color: #34252B;
}

header[data-testid="stHeader"] {
    background-color: #F8F1E8;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

.hero {
    background: linear-gradient(120deg, #5B1E32, #7B3048);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #F3E5E8;
    font-size: 16px;
    margin-bottom: 0;
}

.section-title {
    color: #5B1E32;
    font-size: 22px;
    font-weight: 700;
    margin-top: 22px;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E9DCCF;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #7B3048;
}

div[data-testid="stMetricValue"] {
    color: #5B1E32;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #7B3048;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #5B1E32;
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border: 1px dashed #A66A7C;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E9DCCF;
    border-radius: 12px;
}

hr {
    border-color: #E9DCCF;
}

.footer {
    text-align: center;
    color: #806C70;
    font-size: 13px;
    padding-top: 28px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "knn_activity_model.pkl"
SCALER_PATH = BASE_DIR / "activity_scaler.pkl"
FEATURES_PATH = BASE_DIR / "feature_names.csv"


# --------------------------------------------------
# LOAD TRAINED MODEL AND SUPPORTING FILES
# --------------------------------------------------


MODEL_URL = "https://github.com/mahzooma/Human_Activity_Recognition_KNN/releases/download/v1.0/knn_activity_model.pkl"

@st.cache_resource
def load_artifacts():

    if not os.path.exists(MODEL_PATH):
        response = requests.get(MODEL_URL, timeout=120)
        response.raise_for_status()

        with open(MODEL_PATH, "wb") as file:
            file.write(response.content)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    features = pd.read_csv(FEATURES_PATH)["feature"].tolist()

    return model, scaler, features


try:
    model, scaler, expected_features = load_artifacts()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()



# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Human Activity Recognition</h1>
    <p>
        Classify six human activities using smartphone
        sensor data and machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Project Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Algorithm", "KNN")

with col2:
    st.metric("Input Features", "561")

with col3:
    st.metric("Test Accuracy", "88.67%")


st.markdown("---")


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Upload Sensor Feature Data</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a CSV file containing the 561 sensor-derived "
    "features required by the trained model."
)

uploaded_file = st.file_uploader(
    "Choose your CSV file",
    type=["csv"],
    help="Upload a CSV containing the required 561 features."
)


# --------------------------------------------------
# PROCESS UPLOADED FILE
# --------------------------------------------------

if uploaded_file is not None:

    try:

        uploaded_df = pd.read_csv(uploaded_file)

        if uploaded_df.empty:
            st.error("The uploaded CSV file is empty.")
            st.stop()

        # Remove optional target and subject columns
        model_input = uploaded_df.drop(
            columns=["Activity", "subject"],
            errors="ignore"
        )

        # Check missing features
        missing_features = [
            feature for feature in expected_features
            if feature not in model_input.columns
        ]

        # Check unexpected features
        extra_features = [
            feature for feature in model_input.columns
            if feature not in expected_features
        ]

        if missing_features:

            st.error(
                f"Missing {len(missing_features)} required features."
            )

            st.write("Missing feature examples:")
            st.write(missing_features[:10])

        elif extra_features:

            st.error(
                f"Unexpected columns found: {extra_features[:10]}"
            )

        else:

            # Arrange columns in training order
            model_input = model_input[expected_features]

            # Convert values into numeric format
            model_input = model_input.apply(
                pd.to_numeric,
                errors="coerce"
            )

            # Validate missing and non-numeric values
            if model_input.isna().any().any():

                st.error(
                    "The uploaded file contains missing "
                    "or non-numeric values."
                )

            elif not np.isfinite(model_input.to_numpy()).all():

                st.error(
                    "The uploaded file contains infinite values."
                )

            else:

                # Apply saved scaler
                scaled_data = scaler.transform(model_input)

                # Predict activities
                predictions = model.predict(scaled_data)

                # Prepare prediction results
                results = uploaded_df.copy()

                results["Predicted Activity"] = predictions

                st.success(
                    "Activity predictions completed successfully!"
                )

                # ------------------------------------------
                # PREDICTION SUMMARY
                # ------------------------------------------

                st.markdown(
                    '<div class="section-title">Prediction Summary</div>',
                    unsafe_allow_html=True
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Total Records",
                        len(results)
                    )

                with col2:
                    st.metric(
                        "Detected Activities",
                        results["Predicted Activity"].nunique()
                    )

                with col3:
                    st.metric(
                        "Features Processed",
                        len(expected_features)
                    )

                # ------------------------------------------
                # PREDICTION TABLE
                # ------------------------------------------

                st.markdown(
                    '<div class="section-title">Prediction Results</div>',
                    unsafe_allow_html=True
                )

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                # ------------------------------------------
                # ACTIVITY DISTRIBUTION
                # ------------------------------------------


                st.markdown(
                    '<div class="section-title">Activity Distribution</div>',
                    unsafe_allow_html=True
                )

                activity_counts = (
                    results["Predicted Activity"]
                    .value_counts()
                    .sort_values(ascending=True)
                )

                chart_data = pd.DataFrame({
                    "Activity": activity_counts.index,
                    "Number of Records": activity_counts.values
                })

                st.bar_chart(
                    chart_data,
                    x="Activity",
                    y="Number of Records",
                    horizontal=True,
                    height=420,
                    color="#7B3048"
                )



                # ------------------------------------------
                # DOWNLOAD RESULTS
                # ------------------------------------------

                st.markdown(
                    '<div class="section-title">Export Results</div>',
                    unsafe_allow_html=True
                )

                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="human_activity_predictions.csv",
                    mime="text/csv"
                )

    except Exception as error:

        st.error(
            f"An error occurred while processing the file: {error}"
        )


else:

    st.info(
        "Please upload a CSV file to start activity prediction."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    Human Activity Recognition | Machine Learning Project
    <br>
    Powered by Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
