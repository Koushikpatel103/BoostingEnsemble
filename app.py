import streamlit as st
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Risk Prediction",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

st.title("🏦 Loan Default / Credit Risk Prediction")
st.markdown("Evaluate borrower risk using **Boosting Ensemble (XGBoost)**")
st.markdown("---")

# ---------------- INPUT SECTION ----------------
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Applicant Financial Details")

    income = st.number_input("Applicant Income", 1500, 50000, 5000)
    co_income = st.number_input("Coapplicant Income", 0, 20000, 2000)
    loan_amount = st.number_input("Loan Amount", 50, 500, 150)
    loan_term = st.selectbox("Loan Term", [360, 180, 120, 240])
    credit_history = st.selectbox("Credit History", [0, 1])

    predict_btn = st.button("🔍 Predict Risk")

# ---------------- PREDICTION LOGIC ----------------
if predict_btn:

    input_data = np.array([[income, co_income,
                            loan_amount, loan_term,
                            credit_history]])

    input_scaled = scaler.transform(input_data)
    prob = model.predict_proba(input_scaled)[0][1]

    decision = "Low Risk (Approve)" if prob <= 0.5 else "High Risk (Reject)"
    color = "green" if prob <= 0.5 else "red"

    with col1:
        st.markdown("---")
        st.metric("Default Probability", f"{prob:.2f}")

        st.markdown(
            f"<h3 style='color:{color};'>Decision: {decision}</h3>",
            unsafe_allow_html=True
        )

    with col2:
        st.subheader("📊 Risk Gauge")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Risk Score (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 50], 'color': "lightgreen"},
                    {'range': [50, 100], 'color': "lightcoral"}
                ],
            }
        ))

        st.plotly_chart(fig_gauge, use_container_width=True)

    st.markdown("---")

    # ---------------- FEATURE VISUALIZATION ----------------
    st.subheader("📈 Applicant Profile")

    df_bar = pd.DataFrame({
        "Feature": ["Income", "Co-Income", "Loan Amount", "Loan Term", "Credit History"],
        "Value": [income, co_income, loan_amount, loan_term, credit_history]
    })

    fig_bar = px.bar(df_bar, x="Feature", y="Value", text="Value")
    st.plotly_chart(fig_bar, use_container_width=True)

else:
    with col2:
        st.info("Enter applicant details and click **Predict Risk**")

st.markdown("---")
st.markdown("✅ Model powered by **Boosting-based Machine Learning (XGBoost)**")
