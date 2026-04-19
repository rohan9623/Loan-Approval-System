"""Streamlit UI for loan eligibility. Run: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from loan_model import (
    CAT_COLS,
    FEATURE_ORDER,
    NUM_COLS,
    ensure_model,
    predict_eligibility,
)

st.set_page_config(page_title="Loan Eligibility", layout="centered")
st.title("Loan eligibility prediction")
st.caption("Model loads automatically; first run may take a few seconds to train.")

pipe = ensure_model()

with st.form("loan_form"):
    st.subheader("Applicant details")
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self employed", ["No", "Yes"])
    with c2:
        applicant_income = st.number_input("Applicant income (monthly)", min_value=0, value=5000, step=100)
        co_income = st.number_input("Co-applicant income (monthly)", min_value=0, value=0, step=100)
        loan_amount = st.number_input("Loan amount (thousands)", min_value=1, value=120, step=1)
        term = st.selectbox("Loan term (months)", [120, 180, 240, 300, 360], index=4)
        credit = st.selectbox("Credit history meets guidelines", ["Yes (1)", "No (0)"])
        area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])

    submitted = st.form_submit_button("Predict eligibility")

if submitted:
    credit_val = 1.0 if credit.startswith("Yes") else 0.0
    values = {
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": int(applicant_income),
        "CoapplicantIncome": int(co_income),
        "LoanAmount": int(loan_amount),
        "Loan_Amount_Term": int(term),
        "Credit_History": float(credit_val),
        "Property_Area": area,
    }
    for k in FEATURE_ORDER:
        if k not in values:
            st.error(f"Internal error: missing {k}")
            st.stop()

    result = predict_eligibility(pipe, values)

    st.divider()
    if result["decision_label"] == "ELIGIBLE":
        st.success(f"**{result['decision_label']}** — estimated chance of approval: **{result['probability_eligible']:.1%}**")
    else:
        st.error(f"**{result['decision_label']}** — estimated chance of approval: **{result['probability_eligible']:.1%}**")

    st.metric("P(eligible)", f"{result['probability_eligible']:.4f}")
    st.metric("P(not eligible)", f"{result['probability_not_eligible']:.4f}")

with st.expander("Field reference"):
    st.write("Categorical:", ", ".join(CAT_COLS))
    st.write("Numeric:", ", ".join(NUM_COLS))
