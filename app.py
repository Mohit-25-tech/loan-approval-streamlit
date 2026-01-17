import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load("model.pkl")
ohe = joblib.load("ohe.pkl")
le = joblib.load("le.pkl")          
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Loan Approval Prediction", layout="centered")

st.title("🏦 Loan Approval Prediction System")
st.write("Enter applicant details to predict loan approval")


Education_Level = st.selectbox(
    "Education Level",
    ["Graduate", "Not Graduate"]
)

edu_encoded = 1 if Education_Level == "Graduate" else 0

Employment_Status = st.selectbox(
    "Employment Status",
    ["Salaried", "Self-employed"]
)

Marital_Status = st.selectbox(
    "Marital Status",
    ["Married", "Single"]
)

Loan_Purpose = st.selectbox(
    "Loan Purpose",
    ["Personal", "Business", "Car", "Home"]
)

Property_Area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

Gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

Employer_Category = st.selectbox(
    "Employer Category",
    ["Private", "Government"]
)

Applicant_Income = st.number_input("Applicant Income", min_value=0.0)
Coapplicant_Income = st.number_input("Coapplicant Income", min_value=0.0)
Age = st.number_input("Age", min_value=18)
Dependents = st.number_input("Dependents", min_value=0)
Credit_Score = st.number_input("Credit Score", min_value=300)
Existing_Loans = st.number_input("Existing Loans", min_value=0)
DTI_Ratio = st.number_input("DTI Ratio", min_value=0.0)
Savings = st.number_input("Savings", min_value=0.0)
Collateral_Value = st.number_input("Collateral Value", min_value=0.0)
Loan_Amount = st.number_input("Loan Amount", min_value=0.0)
Loan_Term = st.number_input("Loan Term (months)", min_value=6)


if st.button("Predict Loan Approval"):

    cat_df = pd.DataFrame([{
        "Employment_Status": Employment_Status,
        "Marital_Status": Marital_Status,
        "Loan_Purpose": Loan_Purpose,
        "Property_Area": Property_Area,
        "Gender": Gender,
        "Employer_Category": Employer_Category
    }])

    cat_df = cat_df[ohe.feature_names_in_]
    cat_encoded = ohe.transform(cat_df)

    X = np.concatenate([
        [[
            edu_encoded,
            Applicant_Income,
            Coapplicant_Income,
            Age,
            Dependents,
            Credit_Score,
            Existing_Loans,
            DTI_Ratio,
            Savings,
            Collateral_Value,
            Loan_Amount,
            Loan_Term
        ]],
        cat_encoded
    ], axis=1)


    X_scaled = scaler.transform(X)


    prediction = model.predict(X_scaled)


    result = le.inverse_transform(prediction)[0]

    if result == "Yes":
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")
