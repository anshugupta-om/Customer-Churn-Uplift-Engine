"""Batch and individual inference. Planned; implementation pending."""
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_churn_model():

    model_path = ROOT / "models" / "churn_model.joblib"

    return joblib.load(model_path)


def predict_churn(customer_data, model_bundle):

    model = model_bundle["model"]

    threshold = model_bundle["threshold"]

    feature_columns = model_bundle["feature_columns"]

    missing_columns = [
        col for col in feature_columns
        if col not in customer_data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    X = customer_data[feature_columns].copy()

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return pd.DataFrame({

        "Churn_Probability": probabilities,

        "Threshold": threshold,

        "Predicted_Churn": predictions,

        "Prediction": [
            "Likely to Churn" if p == 1
            else "Likely to Stay"
            for p in predictions
        ]

    }, index=customer_data.index)