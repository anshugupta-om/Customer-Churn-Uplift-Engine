import streamlit as st
import pandas as pd

from src.predict import (
    load_churn_model,
    predict_churn
)


@st.cache_resource
def load_model():
    return load_churn_model()


model_bundle = load_model()

st.title("Customer Churn Prediction")

st.caption(
    "Enter customer information to estimate churn risk."
)


with st.form("customer_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Customer Profile")

        gender = st.selectbox(
            "Gender", ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen", ["No", "Yes"]
        )

        partner = st.selectbox(
            "Partner", ["No", "Yes"]
        )

        dependents = st.selectbox(
            "Dependents", ["No", "Yes"]
        )

        tenure = st.slider(
            "Tenure (Months)", 0, 72, 12
        )

        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes"]
        )

    with col2:

        st.subheader("Subscription & Billing")

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    with col3:

        st.subheader("Additional Services")

        online_security = st.selectbox(
            "Online Security", ["No", "Yes"]
        )

        online_backup = st.selectbox(
            "Online Backup", ["No", "Yes"]
        )

        device_protection = st.selectbox(
            "Device Protection", ["No", "Yes"]
        )

        tech_support = st.selectbox(
            "Technical Support", ["No", "Yes"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV", ["No", "Yes"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies", ["No", "Yes"]
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        type="primary"
    )


if submitted:

    # Maintain valid service combinations

    if phone_service == "No":
        multiple_lines = "No phone service"

    if internet_service == "No":

        online_security = "No internet service"
        online_backup = "No internet service"
        device_protection = "No internet service"
        tech_support = "No internet service"
        streaming_tv = "No internet service"
        streaming_movies = "No internet service"

    if tenure == 0:
        total_charges = 0.0

    customer_data = pd.DataFrame([{

        "gender": gender,

        "SeniorCitizen": int(
            senior_citizen == "Yes"
        ),

        "Partner": partner,

        "Dependents": dependents,

        "tenure": tenure,

        "PhoneService": phone_service,

        "MultipleLines": multiple_lines,

        "InternetService": internet_service,

        "OnlineSecurity": online_security,

        "OnlineBackup": online_backup,

        "DeviceProtection": device_protection,

        "TechSupport": tech_support,

        "StreamingTV": streaming_tv,

        "StreamingMovies": streaming_movies,

        "Contract": contract,

        "PaperlessBilling": paperless_billing,

        "PaymentMethod": payment_method,

        "MonthlyCharges": monthly_charges,

        "TotalCharges": total_charges

    }])

    result = predict_churn(
        customer_data,
        model_bundle
    ).iloc[0]

    st.session_state["last_customer_data"] = customer_data

    st.session_state["last_churn_result"] = result.to_dict()


if "last_churn_result" in st.session_state:

    result = st.session_state["last_churn_result"]

    probability = float(
        result["Churn_Probability"]
    )

    threshold = result["Threshold"]

    st.divider()

    st.subheader("Latest Prediction Result")

    c1, c2 = st.columns(2)

    c1.metric(
        "Estimated Churn Probability",
        f"{probability * 100:.2f}%"
    )

    c2.metric(
        "Decision Threshold",
        f"{threshold * 100:.0f}%"
    )

    st.progress(probability)

    if result["Predicted_Churn"] == 1:

        st.error("Prediction: Likely to Churn")

    else:

        st.success("Prediction: Likely to Stay")

    st.caption(
        "The prediction is based on the IBM sample "
        "dataset model, not a validated real-world "
        "future churn forecast."
    )