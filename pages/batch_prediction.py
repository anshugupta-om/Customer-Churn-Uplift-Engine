import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import hashlib

from pathlib import Path

from src.predict import (
    load_churn_model,
    predict_churn
)


ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def load_model():

    return load_churn_model()


@st.cache_data
def load_sample_data():

    return pd.read_csv(
        ROOT / "data/raw/Telco-Customer-Churn.csv"
    )


model_bundle = load_model()

feature_columns = model_bundle["feature_columns"]

sample_data = load_sample_data()


st.title("Batch Customer Churn Prediction")

st.caption(
    "Upload customer records, score churn risk "
    "and export prediction results."
)


# Downloadable CSV template

template = sample_data[
    ["customerID"] + feature_columns
].head(5)

st.download_button(

    label="Download Sample CSV Template",

    data=template.to_csv(index=False),

    file_name="customer_prediction_template.csv",

    mime="text/csv"
)


# Upload customer file

uploaded_file = st.file_uploader(

    "Upload Customer CSV",

    type=["csv"]
)


if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    file_digest = hashlib.sha256(
        file_bytes
    ).hexdigest()

    try:

        customer_df = pd.read_csv(
            uploaded_file
        )

    except Exception as error:

        st.error(f"Unable to read CSV: {error}")

        st.stop()


    # Check required columns

    missing_columns = [

        col for col in feature_columns

        if col not in customer_df.columns
    ]

    if missing_columns:

        st.error(
            f"Missing required columns: {missing_columns}"
        )

        st.stop()

    if customer_df.empty:

        st.error("The uploaded file contains no records.")

        st.stop()


    # Data preview

    st.success(
        f"{len(customer_df):,} customer records loaded."
    )

    st.subheader("Uploaded Data Preview")

    st.dataframe(

        customer_df.head(10),

        use_container_width=True
    )


    # Validate numerical columns

    batch_data = customer_df[
        feature_columns
    ].copy()

    numerical_columns = [
        "tenure",
        "SeniorCitizen",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for col in numerical_columns:

        batch_data[col] = pd.to_numeric(

            batch_data[col],

            errors="coerce"
        )

    required_numeric = [
        "tenure",
        "SeniorCitizen",
        "MonthlyCharges"
    ]

    if not np.isfinite(
        batch_data[required_numeric].to_numpy(
            dtype=float
        )
    ).all():

        st.error(
            "Invalid or missing required numerical values."
        )

        st.stop()

    if not batch_data["SeniorCitizen"].isin(
        [0, 1]
    ).all():

        st.error("SeniorCitizen must be 0 or 1.")

        st.stop()

    if (
        ~batch_data["tenure"].between(0, 72)
    ).any() or (
        batch_data["tenure"] % 1 != 0
    ).any():

        st.error(
            "Tenure must be a whole number from 0 to 72."
        )

        st.stop()

    if (batch_data["MonthlyCharges"] < 0).any() or (
        batch_data["TotalCharges"] < 0
    ).any():

        st.error("Charges cannot be negative.")

        st.stop()


    # Run predictions

    if st.button(
        "Run Batch Predictions",
        type="primary"
    ):

        try:

            with st.spinner("Generating predictions..."):

                predictions = predict_churn(
                    batch_data,
                    model_bundle
                )

                results = customer_df[
                    ["customerID"] + feature_columns
                    if "customerID" in customer_df.columns
                    else feature_columns
                ].copy()

                results[
                    "Churn_Probability"
                ] = predictions["Churn_Probability"]

                results[
                    "Predicted_Churn"
                ] = predictions["Predicted_Churn"]

                results[
                    "Prediction"
                ] = predictions["Prediction"]

                results = results.sort_values(

                    "Churn_Probability",

                    ascending=False
                )

                st.session_state["batch_results"] = results

                st.session_state["batch_digest"] = file_digest

        except Exception as error:

            st.error(f"Prediction failed: {error}")


    # Display latest results for this file

    if (

        "batch_results" in st.session_state

        and st.session_state.get(
            "batch_digest"
        ) == file_digest

    ):

        results = st.session_state["batch_results"]

        st.divider()

        st.subheader("Batch Prediction Summary")

        total = len(results)

        high_risk = int(
            results["Predicted_Churn"].sum()
        )

        retained = total - high_risk

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Customers Scored",
            f"{total:,}"
        )

        c2.metric(
            "Predicted Churners",
            f"{high_risk:,}"
        )

        c3.metric(
            "Predicted Retained",
            f"{retained:,}"
        )


        # Prediction distribution

        summary = results["Prediction"].value_counts().reset_index()

        summary.columns = [
            "Prediction",
            "Customers"
        ]

        fig = px.pie(

            summary,

            names="Prediction",

            values="Customers",

            hole=0.50,

            color="Prediction",

            color_discrete_map={

                "Likely to Churn": "#DC2626",

                "Likely to Stay": "#16A34A"
            }
        )

        st.plotly_chart(

            fig,

            use_container_width=True
        )


        # Display sorted prediction results

        st.subheader("Customer Risk Ranking")

        st.dataframe(

            results.head(100),

            use_container_width=True
        )


        # Download results

        export_df = results.copy()

        if "customerID" in export_df.columns:

            export_df["customerID"] = (
                export_df["customerID"]
                .astype(str)
                .str.replace(
                    r"^(\s*[=+\-@])",
                    r"'\1",
                    regex=True
                )
            )

        st.download_button(

            label="Download Prediction Results",

            data=export_df.to_csv(index=False),

            file_name="customer_churn_predictions.csv",

            mime="text/csv"
        )