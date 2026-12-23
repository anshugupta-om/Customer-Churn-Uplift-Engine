import unittest
import json
import joblib
import pandas as pd
import numpy as np
import shap

from pathlib import Path
from scipy.special import expit

from src.predict import (
    load_churn_model,
    predict_churn
)

from src.uplift import predict_uplift


ROOT = Path(__file__).resolve().parents[1]


class TestRetentionEngine(unittest.TestCase):

    def test_churn_prediction(self):

        model = load_churn_model()

        sample = pd.read_csv(
            ROOT / "data/raw/Telco-Customer-Churn.csv"
        ).head(5)

        predictions = predict_churn(
            sample,
            model
        )

        self.assertEqual(
            len(predictions),
            5
        )

        self.assertTrue(
            predictions["Churn_Probability"]
            .between(0, 1).all()
        )

        expected = (
            predictions["Churn_Probability"]
            >= model["threshold"]
        ).astype(int)

        np.testing.assert_array_equal(

            predictions["Predicted_Churn"],

            expected
        )


    def test_shap_explanation(self):

        bundle = load_churn_model()

        pipeline = bundle["model"]

        sample = pd.read_csv(
            ROOT / "data/raw/Telco-Customer-Churn.csv"
        )[bundle["feature_columns"]].head(1)

        transformed = (
            pipeline
            .named_steps["preprocessor"]
            .transform(sample)
        )

        background = np.load(
            ROOT / "models/shap_background.npy",
            allow_pickle=False
        )

        explainer = shap.LinearExplainer(

            pipeline.named_steps["model"],

            shap.maskers.Independent(
                background,
                max_samples=200
            )
        )

        explanation = explainer(transformed)[0]

        reconstructed = expit(

            float(explanation.base_values)

            + explanation.values.sum()
        )

        actual = pipeline.predict_proba(
            sample
        )[0, 1]

        self.assertAlmostEqual(
            actual,
            reconstructed,
            places=6
        )


    def test_uplift_prediction(self):

        bundle = joblib.load(
            ROOT / "models/uplift_model.joblib"
        )

        customer = pd.DataFrame([{

            "Tenure": 12,

            "MonthlyCharges": 80,

            "MonthToMonth": 1,

            "HasTechSupport": 0,

            "PriorComplaints": 1
        }])

        predictions = predict_uplift(
            customer,
            bundle
        )

        self.assertTrue(
            predictions["Estimated_Uplift"]
            .between(-1, 1).all()
        )

        np.testing.assert_allclose(

            predictions["Estimated_Uplift"],

            predictions["P_With_Offer"]
            - predictions["P_Without_Offer"]
        )


    def test_survival_model(self):

        with open(
            ROOT / "models/synthetic_cox_parameters.json"
        ) as file:

            params = json.load(file)

        hazard = np.array(
            params["reference_hazard"]
        )

        survival = np.exp(-hazard)

        self.assertTrue(
            np.all(
                (survival >= 0) &
                (survival <= 1)
            )
        )

        self.assertTrue(
            np.all(np.diff(survival) <= 1e-8)
        )


if __name__ == "__main__":

    unittest.main()