
import pandas as pd
import numpy as np


def add_customer_features(df):

    df = df.copy()

    # Customer tenure segmentation
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49+ Months"
        ]
    ).astype(object)

    # Historical average monthly spending
    df["AvgMonthlySpend"] = (
        df["TotalCharges"] /
        df["tenure"].replace(0, np.nan)
    )

    # Difference between current and historical charges
    df["MonthlyChargeDifference"] = (
        df["MonthlyCharges"] -
        df["AvgMonthlySpend"]
    )

    # Number of additional subscribed services
    addon_services = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["AddonServiceCount"] = (
        df[addon_services] == "Yes"
    ).sum(axis=1)

    # Support and security subscriptions
    df["SupportSecurityCount"] = (
        df[["TechSupport", "OnlineSecurity"]] == "Yes"
    ).sum(axis=1)

    return df
