import streamlit as st
import joblib
import numpy as np
import pandas as pd

model = joblib.load('attrition_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("Employee Attrition Predictor")
st.write("Enter employee details to predict attrition risk")

age = st.slider("Age", 18, 60, 30)
monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
overtime = st.selectbox("OverTime", ["Yes", "No"])
years_at_company = st.slider("Years at Company", 0, 40, 5)
job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)

overtime_val = 1 if overtime == "Yes" else 0

# NOTE: input array must match your training feature order exactly
input_data = np.array([[age, monthly_income, overtime_val, years_at_company, job_satisfaction]])

if st.button("Predict"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]
    if prediction[0] == 1:
        st.error(f"High Attrition Risk: {probability*100:.1f}%")
    else:
        st.success(f"Low Attrition Risk: {probability*100:.1f}%")
