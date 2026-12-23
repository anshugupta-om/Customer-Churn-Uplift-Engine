import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@st.cache_data
def load_survival_data():

    return pd.read_csv(
        ROOT / "outputs/reports/survival_curves.csv"
    )


@st.cache_data
def load_cox_parameters():

    with open(
        ROOT / "models/synthetic_cox_parameters.json"
    ) as file:

        return json.load(file)


st.title("Customer Survival Analysis")


tab1, tab2 = st.tabs([

    "Exploratory Retention Curves",

    "Synthetic Cox Simulator"
])


# Exploratory Kaplan-Meier curves

with tab1:

    st.info(
        "These curves use assumed event and censoring "
        "definitions from the IBM snapshot dataset. "
        "They are not validated future retention forecasts."
    )

    survival_df = load_survival_data()

    segments = survival_df["Segment"].unique().tolist()

    selected_segments = st.multiselect(

        "Select Customer Segments",

        options=segments,

        default=segments
    )

    if selected_segments:

        filtered_df = survival_df[
            survival_df["Segment"].isin(
                selected_segments
            )
        ]

        fig = px.line(

            filtered_df,

            x="Month",

            y="Survival_Probability",

            color="Segment",

            line_shape="hv",

            hover_data=["At_Risk"]
        )

        fig.update_yaxes(

            tickformat=".0%",

            range=[0, 1.05]
        )

        fig.update_layout(

            title="Estimated Customer Survival by Segment",

            xaxis_title="Tenure (Months)",

            yaxis_title="Estimated Survival"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "Select at least one customer segment."
        )


# Interactive synthetic Cox model

with tab2:

    st.warning(
        "This simulator is trained on synthetic "
        "longitudinal survival data."
    )

    params = load_cox_parameters()

    c1, c2, c3 = st.columns(3)

    with c1:

        month_to_month = st.selectbox(

            "Month-to-Month Contract",

            ["No", "Yes"]
        )

    with c2:

        support = st.selectbox(

            "Technical Support at Signup",

            ["Yes", "No"]
        )

    with c3:

        monthly_charges = st.slider(

            "Monthly Charges",

            20, 120, 60
        )


    profile = np.array([

        int(month_to_month == "Yes"),

        int(support == "Yes"),

        (monthly_charges - 60) / 20
    ])

    coefficients = np.array(
        params["coefficients"]
    )

    reference_hazard = np.array(
        params["reference_hazard"]
    )

    relative_hazard = np.exp(
        profile @ coefficients
    )

    survival_probability = np.exp(

        -reference_hazard * relative_hazard
    )

    prediction_df = pd.DataFrame({

        "Month": params["months"],

        "Survival_Probability": survival_probability
    })

    horizon = st.slider(

        "Retention Time Horizon (Months)",

        min_value=6,

        max_value=48,

        value=12,

        step=6
    )

    selected_probability = prediction_df.loc[

        prediction_df["Month"] == horizon,

        "Survival_Probability"

    ].iloc[0]

    st.metric(

        f"Simulated Survival at {horizon} Months",

        f"{selected_probability:.2%}"
    )

    cox_fig = px.line(

        prediction_df,

        x="Month",

        y="Survival_Probability",

        color_discrete_sequence=["#16A34A"]
    )

    cox_fig.update_yaxes(

        tickformat=".0%",

        range=[0, 1.05]
    )

    cox_fig.update_layout(

        title="Synthetic Customer Survival Prediction",

        xaxis_title="Months",

        yaxis_title="Survival Probability"
    )

    st.plotly_chart(

        cox_fig,

        use_container_width=True
    )