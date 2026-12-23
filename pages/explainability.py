import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import shap
import joblib

from pathlib import Path
from scipy.special import expit

from src.predict import load_churn_model


ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def load_explainability_resources():

    bundle = load_churn_model()

    pipeline = bundle["model"]

    preprocessor = pipeline.named_steps["preprocessor"]

    classifier = pipeline.named_steps["model"]

    background = np.load(
    ROOT / "models/shap_background.npy",
    allow_pickle=False
    )

    masker = shap.maskers.Independent(
        background,
        max_samples=200
    )

    explainer = shap.LinearExplainer(
        classifier,
        masker
    )

    feature_names = (
        preprocessor
        .named_steps["preprocessing"]
        .get_feature_names_out()
    )

    return preprocessor, explainer, feature_names


st.title("Explainable AI")

st.caption(
    "Understand the factors driving model predictions."
)


# Individual customer explanation

st.subheader("Individual Customer Explanation")

customer_data = st.session_state.get(
    "last_customer_data"
)

result = st.session_state.get(
    "last_churn_result"
)


if customer_data is None or result is None:

    st.info(
        "Generate a customer prediction first "
        "to view its SHAP explanation."
    )

    st.page_link(
        "pages/churn_prediction.py",
        label="Go to Churn Prediction"
    )

else:

    preprocessor, explainer, feature_names = (
        load_explainability_resources()
    )

    transformed_data = pd.DataFrame(

        preprocessor.transform(customer_data),

        columns=feature_names
    )

    explanation = explainer(transformed_data)[0]

    probability = float(
        result["Churn_Probability"]
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Estimated Churn Probability",
        f"{probability * 100:.2f}%"
    )

    c2.metric(
        "Prediction",
        result["Prediction"]
    )


    # Prepare customer-specific SHAP contributions

    explanation_df = pd.DataFrame({

        "Feature": feature_names,

        "SHAP_Value": explanation.values
    })

    explanation_df["Absolute_Impact"] = (
        explanation_df["SHAP_Value"].abs()
    )

    explanation_df["Direction"] = np.where(

        explanation_df["SHAP_Value"] > 0,

        "Increases Churn Risk",

        "Decreases Churn Risk"
    )

    explanation_df["Feature"] = (
        explanation_df["Feature"]
        .str.replace(
            r"^(num|cat|bin)__",
            "",
            regex=True
        )
    )

    top_features = (
        explanation_df
        .nlargest(10, "Absolute_Impact")
        .sort_values("SHAP_Value")
    )


    # Interactive SHAP contribution chart

    fig = px.bar(

        top_features,

        x="SHAP_Value",

        y="Feature",

        color="Direction",

        orientation="h",

        color_discrete_map={
            "Increases Churn Risk": "#DC2626",
            "Decreases Churn Risk": "#16A34A"
        }
    )

    fig.add_vline(
        x=0,
        line_dash="dash"
    )

    fig.update_layout(

        title="Top Factors Influencing This Prediction",

        xaxis_title="SHAP Contribution (Log-Odds)",

        yaxis_title=None,

        legend_title=None
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    # SHAP waterfall chart

    with st.expander("View Detailed SHAP Waterfall"):

        shap.plots.waterfall(
            explanation,
            max_display=12,
            show=False
        )

        waterfall_fig = plt.gcf()

        st.pyplot(waterfall_fig)

        plt.close(waterfall_fig)


    # Verify explanation consistency

    reconstructed_probability = expit(

        float(explanation.base_values)

        + explanation.values.sum()
    )

    if np.isclose(
        probability,
        reconstructed_probability
    ):

        st.caption(
            "SHAP explanation mathematically verified."
        )

    else:

        st.warning(
            "Explanation and prediction do not match."
        )

    st.caption(
        "SHAP values explain model behaviour. "
        "They do not establish causal effects."
    )


st.divider()


# Global feature importance

st.subheader("Global Model Feature Importance")

importance_df = pd.read_csv(
    ROOT / "outputs/reports/shap_feature_importance.csv"
)

top_global = (
    importance_df
    .nlargest(15, "Mean_Absolute_SHAP")
    .sort_values("Mean_Absolute_SHAP")
    .copy()
)

top_global["Feature"] = (
    top_global["Feature"].str.replace(
        r"^(num|cat|bin)__",
        "",
        regex=True
    )
)

global_fig = px.bar(

    top_global,

    x="Mean_Absolute_SHAP",

    y="Feature",

    orientation="h",

    color_discrete_sequence=["#2563EB"],

    labels={
        "Mean_Absolute_SHAP": "Mean Absolute SHAP Value"
    }
)

global_fig.update_layout(
    yaxis_title=None
)

st.plotly_chart(
    global_fig,
    use_container_width=True
)