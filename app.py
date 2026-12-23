import streamlit as st


st.set_page_config(

    page_title="Customer Retention Intelligence",

    page_icon="📊",

    layout="wide",

    initial_sidebar_state="expanded"
)


navigation = st.navigation([

    st.Page(
        "pages/overview.py",
        title="Overview",
        icon="📊",
        default=True
    ),

    st.Page(
        "pages/churn_prediction.py",
        title="Churn Prediction",
        icon="🔍"
    ),
    
    st.Page(
        "pages/explainability.py",
        title="Explainable AI",
        icon="🧠"
    ),
    
    st.Page(
    "pages/survival_analysis.py",
    title="Survival Analysis",
    icon="📈"
   ),
    st.Page(
    "pages/uplift_modelling.py",
    title="Uplift Modelling",
    icon="🎯"
   ),
    st.Page(
    "pages/batch_prediction.py",
    title="Batch Prediction",
    icon="📁"
    )

])

navigation.run()