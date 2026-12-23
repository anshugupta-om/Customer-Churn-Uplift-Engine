
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer

from src.preprocessing import clean_customer_features
from src.features import add_customer_features


def build_preprocessor(use_engineered_features=True):

    numerical_features = [
        "tenure", "MonthlyCharges", "TotalCharges"
    ]

    binary_features = ["SeniorCitizen"]

    categorical_features = [
        "gender", "Partner", "Dependents",
        "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]

    if use_engineered_features:

        numerical_features += [
            "AvgMonthlySpend",
            "MonthlyChargeDifference",
            "AddonServiceCount",
            "SupportSecurityCount"
        ]

        categorical_features += ["TenureGroup"]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    binary_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    column_transformer = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
        ("bin", binary_pipeline, binary_features)
    ])

    steps = [
        ("cleaning", FunctionTransformer(
            clean_customer_features,
            validate=False
        ))
    ]

    if use_engineered_features:

        steps.append(
            ("feature_engineering", FunctionTransformer(
                add_customer_features,
                validate=False
            ))
        )

    steps.append(("preprocessing", column_transformer))

    return Pipeline(steps)
