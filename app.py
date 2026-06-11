import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/loan_model.pkl")

st.title("Loan Approval Prediction System")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)
loan_amount = st.number_input("Loan Amount", min_value=0, value=120)
loan_term = st.number_input("Loan Term", min_value=0, value=360)

credit_history = st.selectbox("Credit History", [1, 0])
property_area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "Gender": [1 if gender == "Male" else 0],
        "Married": [1 if married == "Yes" else 0],
        "Dependents": [0],
        "Education": [1 if education == "Graduate" else 0],
        "Self_Employed": [1 if self_employed == "Yes" else 0],
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [coapplicant_income],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [loan_term],
        "Credit_History": [credit_history],
        "Property_Area": [1]
    })

    prediction = model.predict(input_data)[0]

    prob = model.predict_proba(input_data)[0][1 ]

    st.write(f"Approval Probability: {prob:.2%}")   

    if prediction == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")