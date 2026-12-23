import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path

from src.uplift import predict_uplift


ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "outputs" / "reports"


@st.cache_resource
def load_uplift_model():

    return joblib.load(
        ROOT / "models/uplift_model.joblib"
    )


@st.cache_data
def load_gain_curve():

    return pd.read_csv(
        REPORTS / "uplift_gain_curve.csv"
    ).sort_values(
        "Customer_Fraction"
    ).reset_index(drop=True)


st.title("Causal Uplift Modelling")

st.warning(
    "This module uses a synthetic randomized retention "
    "experiment. Predictions and campaign impact are "
    "demonstrations, not validated real-world results."
)


tab1, tab2 = st.tabs([

    "Customer Offer Simulator",

    "Campaign Coverage Analysis"
])


# Customer offer simulator

with tab1:

    st.subheader("Estimate Retention Offer Impact")

    with st.form("uplift_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            tenure = st.slider(
                "Tenure (Months)",
                1, 72, 12
            )

            monthly_charges = st.slider(
                "Monthly Charges",
                20, 120, 80
            )

            complaints = st.slider(
                "Prior Complaints",
                0, 5, 1
            )

        with col2:

            month_to_month = st.selectbox(
                "Month-to-Month Contract",
                ["Yes", "No"]
            )

            tech_support = st.selectbox(
                "Technical Support",
                ["No", "Yes"]
            )

        submitted = st.form_submit_button(
            "Estimate Offer Impact",
            type="primary"
        )


    if submitted:

        customer_data = pd.DataFrame([{

            "Tenure": tenure,

            "MonthlyCharges": monthly_charges,

            "MonthToMonth": int(
                month_to_month == "Yes"
            ),

            "HasTechSupport": int(
                tech_support == "Yes"
            ),

            "PriorComplaints": complaints
        }])

        result = predict_uplift(

            customer_data,

            load_uplift_model()

        ).iloc[0]

        st.session_state["last_uplift_result"] = (
            result.to_dict()
        )


    if "last_uplift_result" in st.session_state:

        result = st.session_state["last_uplift_result"]

        st.divider()

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Retention Without Offer",

            f"{result['P_Without_Offer']:.2%}"
        )

        c2.metric(

            "Retention With Offer",

            f"{result['P_With_Offer']:.2%}"
        )

        c3.metric(

            "Estimated Uplift",

            f"{result['Estimated_Uplift'] * 100:+.2f} pp"
        )


        probability_df = pd.DataFrame({

            "Scenario": [
                "Without Offer",
                "With Offer"
            ],

            "Retention_Probability": [

                result["P_Without_Offer"],

                result["P_With_Offer"]
            ]
        })

        fig = px.bar(

            probability_df,

            x="Scenario",

            y="Retention_Probability",

            color="Scenario",

            color_discrete_sequence=[
                "#64748B",
                "#16A34A"
            ],

            text_auto=".1%"
        )

        fig.update_yaxes(

            tickformat=".0%",

            range=[0, 1.10]
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if result["Estimated_Uplift"] > 0:

            st.success(
                "Simulated Recommendation: "
                "Potential Offer Candidate"
            )

        else:

            st.warning(
                "Simulated Recommendation: "
                "Do Not Prioritize"
            )

        st.caption(
            "This recommendation considers predicted "
            "uplift only, not actual campaign profitability."
        )


# Campaign coverage analysis

with tab2:

    st.subheader("Campaign Targeting Strategies")

    gain_df = load_gain_curve()

    total_customers = len(gain_df) - 1

    coverage = st.slider(

        "Campaign Coverage (%)",

        min_value=5,

        max_value=100,

        value=20,

        step=5
    )

    target_count = int(
        total_customers * coverage / 100
    )

    selected_gain = gain_df.iloc[target_count]

    st.metric(
        "Customers Targeted",
        f"{target_count:,}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(

        "Random Targeting Gain",

        f"{selected_gain['Random_Gain']:.1f}"
    )

    c2.metric(

        "Risk-Based Targeting Gain",

        f"{selected_gain['Risk_Gain']:.1f}"
    )

    c3.metric(

        "Uplift-Based Targeting Gain",

        f"{selected_gain['Uplift_Gain']:.1f}"
    )


    plot_df = gain_df.copy()

    plot_df["Coverage (%)"] = (
        plot_df["Customer_Fraction"] * 100
    )

    long_df = plot_df.melt(

        id_vars="Coverage (%)",

        value_vars=[
            "Uplift_Gain",
            "Risk_Gain",
            "Random_Gain"
        ],

        var_name="Strategy",

        value_name="Estimated_Gain"
    )

    fig_gain = px.line(

        long_df,

        x="Coverage (%)",

        y="Estimated_Gain",

        color="Strategy",

        color_discrete_map={
            "Uplift_Gain": "#16A34A",
            "Risk_Gain": "#2563EB",
            "Random_Gain": "#94A3B8"
        }
    )

    fig_gain.add_vline(

        x=coverage,

        line_dash="dash"
    )

    fig_gain.update_layout(

        title="Cumulative Campaign Gain",

        yaxis_title="Estimated Incremental Retained Customers"
    )

    st.plotly_chart(

        fig_gain,

        use_container_width=True
    )

    st.caption(
        "Gains are inverse-propensity-weighted estimates "
        "from the held-out synthetic experiment."
    )

    st.subheader("Fixed 20% Campaign Comparison")

    campaign_df = pd.read_csv(

        REPORTS / "campaign_comparison.csv"
    )

    st.dataframe(

        campaign_df.round(2),

        hide_index=True,

        use_container_width=True
    )