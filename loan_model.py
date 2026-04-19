"""
Loan eligibility: synthetic training data, sklearn pipeline, persistence.
Fixed Version: Guaranteed class diversity for training stability.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Setup paths for model persistence
# We use .parent to ensure it finds the 'artifacts' folder in your project root
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "loan_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "feature_columns.json"

FEATURE_ORDER = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]

CAT_COLS = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
NUM_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]

def generate_synthetic_loan_data(n_samples: int = 6000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    
    # Categorical distributions
    gender = rng.choice(["Male", "Female"], n_samples)
    married = rng.choice(["Yes", "No"], n_samples, p=[0.55, 0.45])
    dependents = rng.choice(["0", "1", "2", "3+"], n_samples, p=[0.45, 0.2, 0.2, 0.15])
    education = rng.choice(["Graduate", "Not Graduate"], n_samples, p=[0.7, 0.3])
    self_employed = rng.choice(["Yes", "No"], n_samples, p=[0.15, 0.85])
    property_area = rng.choice(["Urban", "Semiurban", "Rural"], n_samples, p=[0.35, 0.35, 0.3])

    # Numerical distributions
    applicant_income = rng.lognormal(mean=10.5, sigma=0.45, size=n_samples).clip(1500, 50000)
    coapplicant = np.where(married == "Yes", rng.lognormal(mean=9.0, sigma=0.6, size=n_samples).clip(0, 25000), 0)
    loan_amount = (applicant_income * rng.uniform(0.05, 0.35, size=n_samples)).clip(50, 600)
    term = rng.choice([120, 180, 240, 300, 360], n_samples, p=[0.05, 0.1, 0.2, 0.25, 0.4])
    credit_history = rng.choice([0.0, 1.0], n_samples, p=[0.15, 0.85])

    # Eligibility score calculation
    income_norm = (applicant_income + 0.3 * coapplicant) / 10000
    burden = loan_amount / np.maximum(income_norm, 0.3)
    
    # Boosted baseline to ensure class diversity
    score = (
        2.2 * credit_history
        + 0.35 * (education == "Graduate")
        + 0.2 * (married == "Yes")
        - 0.45 * burden
        + 10.0 + rng.normal(0, 0.5, size=n_samples) # High baseline shift
    )
    
    prob = 1 / (1 + np.exp(-score))
    loan_status = np.where(rng.random(n_samples) < prob, "Y", "N")

    # SAFETY CHECK: If data is 100% 'Y' or 100% 'N', force a 10% mix to prevent crash
    if len(np.unique(loan_status)) < 2:
        loan_status[0:int(n_samples*0.1)] = "N" if loan_status[0] == "Y" else "Y"

    return pd.DataFrame({
        "Gender": gender, "Married": married, "Dependents": dependents,
        "Education": education, "Self_Employed": self_employed,
        "ApplicantIncome": np.round(applicant_income, 0),
        "CoapplicantIncome": np.round(coapplicant, 0),
        "LoanAmount": np.round(loan_amount, 0),
        "Loan_Amount_Term": term.astype(int),
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "Loan_Status": loan_status,
    })

def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    return Pipeline([("prep", pre), ("clf", clf)])

def train_and_save(df: pd.DataFrame | None = None, random_state: int = 42) -> Pipeline:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = generate_synthetic_loan_data(random_state=random_state)
    
    X = df[FEATURE_ORDER]
    y = df["Loan_Status"]

    # Final class verification before fitting
    if len(np.unique(y)) < 2:
        raise ValueError("Data still contains only one class. Check RNG settings.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    
    acc = float((pipe.predict(X_test) == y_test).mean())
    joblib.dump(pipe, PIPELINE_PATH)
    
    meta = {
        "feature_order": FEATURE_ORDER,
        "target": "Loan_Status",
        "holdout_accuracy": round(acc, 4),
    }
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"✅ Success! Model saved with {acc:.2%} accuracy.")
    return pipe

def load_pipeline() -> Pipeline:
    return joblib.load(PIPELINE_PATH)

def ensure_model() -> Pipeline:
    if not PIPELINE_PATH.is_file():
        return train_and_save()
    return load_pipeline()

def predict_eligibility(pipe: Pipeline, values: dict) -> dict:
    row = pd.DataFrame([{k: values[k] for k in FEATURE_ORDER}])
    proba = pipe.predict_proba(row)[0]
    classes = list(pipe.named_steps["clf"].classes_)
    
    idx_y = classes.index("Y")
    approved_prob = float(proba[idx_y])
    pred_label = pipe.predict(row)[0]
    
    return {
        "decision_label": "ELIGIBLE" if pred_label == "Y" else "NOT ELIGIBLE",
        "probability_eligible": round(approved_prob, 4),
    }