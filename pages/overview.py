"""Planned Streamlit application. Implement after notebook 08."""
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from src.predict import load_churn_model


ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "outputs" / "reports"


@st.cache_resource
def load_model():

    return load_churn_model()


@st.cache_data
def load_report(filename):

    return pd.read_csv(REPORTS / filename)


# Load saved artifacts

model_bundle = load_model()

test_metrics = load_report(
    "test_model_performance.csv"
).iloc[0]

model_comparison = load_report(
    "final_validation_model_comparison.csv"
)

campaign_comparison = load_report(
    "campaign_comparison.csv"
)


# Dashboard header

st.title("Customer Retention Intelligence")

st.caption(
    "Customer Churn Prediction, Survival Analysis "
    "and Causal Uplift Modelling"
)

st.info(
    "Churn prediction uses the IBM sample dataset. "
    "Cox survival predictions and campaign uplift "
    "results use synthetic demonstration data."
)


# KPI cards

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Customer Records",
    "7,043"
)

col2.metric(
    "Test ROC-AUC",
    f"{test_metrics['ROC-AUC']:.3f}"
)

col3.metric(
    "Test Recall",
    f"{test_metrics['Recall'] * 100:.2f}%"
)

col4.metric(
    "Classification Threshold",
    f"{model_bundle['threshold']:.2f}"
)

st.divider()


# Model performance chart

st.subheader("Validation Model Performance")

fig_models = px.bar(

    model_comparison,

    x="Average Precision",

    y="Model",

    orientation="h",

    color="Average Precision",

    color_continuous_scale="Blues"

)

fig_models.update_yaxes(
    autorange="reversed"
)

st.plotly_chart(
    fig_models,
    use_container_width=True
)


# Campaign comparison chart

st.subheader("Simulated Retention Campaign Impact")

fig_campaign = px.bar(

    campaign_comparison,

    x="Strategy",

    y="Expected_Incremental_Retained",

    color="Strategy",

    text_auto=".2f",

    color_discrete_sequence=[
        "#94A3B8",
        "#2563EB",
        "#16A34A"
    ]

)

fig_campaign.update_layout(
    showlegend=False
)

st.plotly_chart(
    fig_campaign,
    use_container_width=True
)

st.caption(
    "Campaign results represent expected impact "
    "in a synthetic randomized experiment."
)