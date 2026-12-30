import streamlit as st
import pandas as pd
import joblib

st.title("Loan Eligibility and Credit Risk Prediction")
st.write("Enter the applicant information below")

applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Co-applicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_amount_term = st.number_input("Loan Amount Term", min_value=0)

credit_history = st.selectbox("Credit History", [0, 1])
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
property_area = st.selectbox("Property Area", ["Urban", "Rural", "Semiurban"])

input_data = pd.DataFrame({
    "ApplicantIncome": [applicant_income],
    "CoapplicantIncome": [coapplicant_income],
    "LoanAmount": [loan_amount],
    "Loan_Amount_Term": [loan_amount_term],
    "Credit_History": [credit_history],
    "Gender_Male": [1 if gender == "Male" else 0],
    "Married_Yes": [1 if married == "Yes" else 0],
    "Dependents_1": [1 if dependents == "1" else 0],
    "Dependents_2": [1 if dependents == "2" else 0],
    "Dependents_3+": [1 if dependents == "3+" else 0],
    "Education_Not Graduate": [1 if education == "Not Graduate" else 0],
    "Self_Employed_Yes": [1 if self_employed == "Yes" else 0],
    "Property_Area_Semiurban": [1 if property_area == "Semiurban" else 0],
    "Property_Area_Urban": [1 if property_area == "Urban" else 0]
})

columns = joblib.load("loan_model_columns.pkl")
input_data = input_data.reindex(columns=columns, fill_value=0)

model = joblib.load("loan_eligibility_model.pkl")

if st.button("Predict Loan Eligibility"):
    prediction = model.predict(input_data)[0]

    if prediction == "Y":
        st.success("Congratulations! Loan Eligible.")
    else:
        st.error("Sorry, Loan Not Eligible.")
