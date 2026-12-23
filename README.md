# Customer Churn & Uplift Modelling Engine

An end-to-end machine learning project for customer retention intelligence, combining churn classification, explainable AI, exploratory survival analysis, and causal uplift modelling in a six-page Streamlit dashboard.

**Built by Anshu Gupta** · Python 3.11 · Jupyter Notebook · VS Code · Streamlit

> **Project scope:** Churn classification is evaluated on IBM's fictional telecom sample dataset. Kaplan–Meier results are exploratory estimates from that snapshot. Cox regression and the randomized retention campaign are explicitly synthetic demonstrations, not validated forecasts or real business outcomes.

## 1. Business problem

Customer churn can lead to recurring revenue loss, while indiscriminate retention offers can waste campaign resources. This project explores three distinct questions:

- **Churn prediction:** Which customers have a higher model-estimated propensity to churn?
- **Survival analysis:** How can retention patterns be represented over time, including censored observations?
- **Uplift modelling:** Which customers are predicted to benefit most from a hypothetical retention intervention?

The application illustrates how these components can inform retention analysis while keeping their assumptions and limitations explicit.

## 2. Project highlights

| Milestone | Result |
|---|---:|
| IBM sample records | 7,043 |
| Raw dataset columns | 21 |
| Training / validation / held-out test | 4,225 / 1,409 / 1,409 |
| Raw predictors / engineered predictors / encoded features | 19 / 24 / 53 |
| Selected classifier | Tuned Logistic Regression |
| Held-out test ROC-AUC | 0.843 (rounded) |
| Held-out test recall | 67.91% |
| Held-out test Average Precision | ~0.64 (rounded from the test curve) |
| Validation-selected decision threshold | 0.39 |
| Functional Streamlit pages | 6 |
| Automated integration smoke tests | 4 passed locally |

See [held-out model performance](outputs/reports/test_model_performance.csv), [validation model comparison](outputs/reports/final_validation_model_comparison.csv), and [threshold comparison](outputs/reports/threshold_comparison.csv) for the saved experiment results.

## 3. Technology stack

| Area | Tools |
|---|---|
| Programming and development | Python, Jupyter Notebook, VS Code |
| Data processing and analysis | Pandas, NumPy, Matplotlib, Seaborn |
| Classification and pipelines | Scikit-learn, LightGBM |
| Model tuning | GridSearchCV, RandomizedSearchCV, StratifiedKFold |
| Explainable AI | SHAP |
| Survival analysis | Lifelines |
| Causal uplift modelling | LightGBM T-Learner (two-model implementation) |
| Application and interactive charts | Streamlit, Plotly |
| Model serialization and portable artifacts | Joblib, NumPy, JSON |
| Testing | Python unittest |

## 4. System architecture

```mermaid
flowchart LR
    DATA["IBM Telco sample"] --> EDA["EDA & train/validation/test split"]
    EDA --> PREP["Cleaning, feature engineering & preprocessing"]
    PREP --> TRAIN["Classifier training & cross-validation"]
    TRAIN --> EVAL["Validation threshold selection & held-out evaluation"]
    EVAL --> CHURN["Saved churn pipeline"]
    CHURN --> SHAP["SHAP explanations"]
    DATA --> KM["Exploratory Kaplan–Meier curves"]
    SYN["Separate simulated cohorts"] --> COX["Synthetic Cox regression"]
    SYN --> UPLIFT["Synthetic randomized experiment & T-Learner"]
    CHURN --> APP["Streamlit dashboard"]
    SHAP --> APP
    KM --> APP
    COX --> APP
    UPLIFT --> APP
```

Training occurs in notebooks; application pages use reusable Python modules, saved model artifacts, and generated reports. The dashboard does not retrain models on demand.

## 5. Data and modelling workflow

### Dataset

The original [IBM Telco Customer Churn sample CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) contains a fictional telecom customer population, including subscription characteristics, account tenure, charges, services, and a churn label.

The dataset is downloaded on demand by `src/data_loader.py` and checked against the expected SHA-256 digest:

```text
16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

The source and checksum are retained in [data documentation](data/raw/README.md). The raw CSV is excluded from version control; obtain it through the downloader.

### Data understanding and exploratory analysis

- Inspected all 21 columns, customer ID uniqueness, target labels, missing values, and numerical distributions.
- Identified 11 blank total-charge values in the full sample, with seven in the training partition.
- Measured churn rates by contract, service, billing, and customer tenure groups.
- Created a fixed stratified 60/20/20 development split using random state 42.
- Restricted detailed feature exploration and data-driven preprocessing decisions to the training partition.

### Preprocessing and feature engineering

The reusable classification pipeline:

1. Removes identifiers and target/split columns.
2. Converts total charges to a numeric type; zero-tenure blank total charges are assigned zero under a documented assumption.
3. Creates five candidate features: tenure group, historical average monthly spending, monthly charge difference, add-on service count, and support/security count.
4. Imputes residual numerical and categorical missing values.
5. Standardizes numerical features and one-hot encodes categorical features.
6. Preserves the fitted preprocessing pipeline with the classifier.

Preprocessing is fitted independently inside cross-validation folds. The held-out test set is not used for model selection or threshold tuning.

## 6. Churn classifier experiments

### Validation comparison

| Model | Accuracy | ROC-AUC | Average Precision |
|---|---:|---:|---:|
| Tuned Logistic Regression **(selected)** | 0.8034 | 0.8368 | **0.6481** |
| Logistic Regression | 0.8041 | 0.8366 | 0.6477 |
| Tuned LightGBM | 0.7956 | **0.8373** | 0.6367 |
| LightGBM | 0.7963 | 0.8317 | 0.6305 |
| Random Forest | 0.7878 | 0.8168 | 0.6074 |
| Decision Tree | 0.7424 | 0.6628 | 0.3890 |
| Dummy Classifier | 0.7346 | 0.5000 | 0.2654 |

Average Precision was prioritized for model selection because of class imbalance. Tuned LightGBM was a competitive challenger by ROC-AUC, but tuned Logistic Regression achieved the best validation Average Precision and was selected for deployment. The selected regularization parameter was `C=10` with feature engineering enabled.

### Threshold optimization

| Validation metric | Default threshold 0.50 | Selected threshold 0.39 |
|---|---:|---:|
| Accuracy | 80.34% | 79.35% |
| Precision | 66.33% | 60.00% |
| Recall | 52.67% | 66.58% |
| F1 score | 0.5872 | 0.6312 |

The threshold was chosen to maximize validation F1 over a fixed grid. It increased validation recall by 13.91 percentage points, with a trade-off in precision. The frozen classifier and threshold subsequently achieved approximately 0.843 ROC-AUC and 67.91% recall on the 1,409-record test partition.

## 7. Explainable AI

SHAP is used to explain the selected Logistic Regression model:

- Global feature importance and beeswarm plots.
- Individual customer contribution charts and waterfall plots.
- Mathematical verification that the base value plus feature contributions reconstructs the model's predicted log-odds.
- A portable numerical SHAP background of 200 training samples for live dashboard explanations.

SHAP explains the model's behavior; it does not identify causal drivers.

## 8. Survival analysis

### Exploratory Kaplan–Meier analysis

Retention curves are displayed overall and by contract segment using the observed tenure and churn fields as an illustrative duration/event representation. The underlying sample is a snapshot, not a complete longitudinal enrollment-to-churn cohort. The resulting curves are therefore exploratory and depend on assumed censoring definitions.

### Synthetic Cox proportional hazards experiment

A separate synthetic cohort of 4,000 customers provides baseline characteristics, simulated event times, independent follow-up durations, and censoring.

| Metric | Synthetic result |
|---|---:|
| Training concordance index | 0.6567 |
| Test concordance index | 0.6603 |

The Cox dashboard simulator uses exported numerical parameters that were checked against the fitted Lifelines model. Its survival curves demonstrate the method and must not be represented as real customer forecasts.

## 9. Causal uplift modelling

The IBM snapshot lacks randomized retention treatment indicators and experimental outcomes. A separate **synthetic randomized campaign** of 12,000 customers therefore simulates offer assignment and 90-day retention.

A LightGBM T-Learner fits two models independently:

```text
Estimated uplift = P(retained | offer) − P(retained | no offer)
```

The simulated population has a known heterogeneous treatment effect, enabling direct evaluation on 3,600 held-out simulated customers.

| Metric | Synthetic test result |
|---|---:|
| True average treatment effect | 9.32 percentage points |
| Estimated average treatment effect | 10.55 percentage points |
| PEHE (RMSE) | 0.0618 |
| Uplift ranking Spearman correlation | 0.8572 |

### Simulated campaign impact

For a fixed 20% coverage budget (720 simulated customers):

| Targeting strategy | Expected incremental retained | Estimated IPW gain |
|---|---:|---:|
| Random targeting | 67.13 | 85.6 |
| Risk-based targeting | 112.93 | 128.0 |
| Uplift-based targeting | **165.42** | **180.0** |

The synthetic expected gain under uplift targeting was approximately **2.46× the random-targeting gain** and **46.5% higher than risk-based targeting**. These are results of a controlled simulation, not actual customers retained, revenue, or campaign impact.

The notebook also computes propensity-weighted cumulative gain curves, AUUC, and an explicitly defined Qini-style area-above-random score.

## 10. Streamlit dashboard

| Page | Functionality |
|---|---|
| Overview | Held-out classifier KPIs, validation comparison, and simulated campaign impact |
| Churn Prediction | Individual customer form, estimated churn probability, and threshold-based decision |
| Explainable AI | Live customer-specific SHAP contributions, waterfall plot, and global importance |
| Survival Analysis | Interactive exploratory retention curves and synthetic Cox simulator |
| Uplift Modelling | Synthetic offer-effect simulator and campaign coverage comparison |
| Batch Prediction | CSV template, customer scoring, risk ranking, and downloadable results |

The application uses a consistent dark navy theme configured in `.streamlit/config.toml`.

## 11. Repository structure

Selected functional files and required artifacts:

```text
customer-churn-uplift-engine/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_building.ipynb
│   ├── 06_model_evaluation.ipynb
│   ├── 07_shap_explainability.ipynb
│   ├── 08_uplift_modelling.ipynb
│   └── 09_survival_analysis.ipynb
├── models/
│   ├── churn_model.joblib
│   ├── shap_background.npy
│   ├── synthetic_cox_parameters.json
│   └── uplift_model.joblib
├── outputs/
│   ├── plots/
│   └── reports/
├── pages/
│   ├── overview.py
│   ├── churn_prediction.py
│   ├── explainability.py
│   ├── survival_analysis.py
│   ├── uplift_modelling.py
│   └── batch_prediction.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── model_pipeline.py
│   ├── predict.py
│   └── uplift.py
├── tests/
│   └── test_smoke.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 12. Installation and local execution

### Prerequisites

- Python 3.11 (developed locally with Python 3.11.8).
- Git to clone the repository once published.
- Internet access for the first dataset download and dependency installation.
- The saved model artifacts and generated report CSV files listed above.

### Windows (PowerShell)

From the cloned or extracted project root:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m pip check

python -m src.data_loader
```

The dependency file records the tested local environment. On other operating systems, use compatible platform-specific dependencies.

### Launch the dashboard

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

### Reproduce the modelling experiments

```powershell
python -m notebook
```

Run notebooks 01–07 in sequence. Notebook 01 regenerates the split assignments; notebooks 05 and 06 train, tune, evaluate and save the classifier, and notebook 07 generates explainability artifacts. Run notebooks 08 and 09 independently for the synthetic uplift and survival modules. Use the same environment/kernel and seed for reproducibility.

If model artifacts or report files are missing, rebuild them with the corresponding notebooks before launching the application.

## 13. Automated tests

From the project root, run:

```powershell
python -m unittest discover -s tests -v
```

The smoke tests check:

- Churn prediction output and threshold-based classification.
- SHAP reconstruction of a model prediction.
- Uplift probability-difference consistency.
- Numerical bounds and monotonicity of the portable survival curve.

All four automated smoke tests passed in the local development environment. The six application pages were also tested locally, including CSV upload and download. These tests do not establish production readiness.

## 14. Limitations and future improvements

- The IBM data is a fictional, retrospective sample rather than a longitudinal production scoring cohort. Prospective validation is necessary before use on real customers.
- Predictive performance metrics do not establish calibrated future churn probabilities, fairness across customer groups, or financial impact.
- Snapshot-based Kaplan–Meier estimates are illustrative; Cox and uplift experiments rely on simulated data and known assumptions.
- Real retention recommendations require randomized or otherwise appropriately identified intervention data, offer costs, uncertainty analysis, and policy validation.
- Additional input validation, monitoring, calibration, drift detection, and end-to-end UI tests would be needed for production deployment.

## 15. Author

**Anshu Gupta**

Machine learning portfolio project — customer retention analytics, model explainability, survival modelling, and causal uplift estimation.

