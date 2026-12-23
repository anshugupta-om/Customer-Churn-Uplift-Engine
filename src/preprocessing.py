import pandas as pd


def clean_customer_features(df):

    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    mask = (
        (df["tenure"] == 0) &
        (df["TotalCharges"].isna())
    )

    df.loc[mask, "TotalCharges"] = 0.0

    df = df.drop(
        columns=["customerID", "split", "Churn"],
        errors="ignore"
    )

    return df
