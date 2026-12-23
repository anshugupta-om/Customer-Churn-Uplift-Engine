
import pandas as pd
import numpy as np


def predict_uplift(customer_data, model_bundle):

    feature_columns = model_bundle["feature_columns"]

    X = customer_data[feature_columns].copy()

    X = X.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Customer inputs must be finite numbers.")

    control_model = model_bundle["control_model"]

    treatment_model = model_bundle["treatment_model"]

    p_without_offer = control_model.predict_proba(
        X
    )[:, 1]

    p_with_offer = treatment_model.predict_proba(
        X
    )[:, 1]

    uplift = p_with_offer - p_without_offer

    predictions = pd.DataFrame({

        "P_Without_Offer": p_without_offer,

        "P_With_Offer": p_with_offer,

        "Estimated_Uplift": uplift,

        "Recommendation": np.where(

            uplift > 0,

            "Potential Offer Candidate",

            "Do Not Prioritize"
        )

    })

    return predictions
