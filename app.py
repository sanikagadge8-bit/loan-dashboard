import streamlit as st
import pandas as pd
import numpy as np
import joblib
from utils.preprocessing import transform_input

# ---------------------------
# Load Artifacts
# ---------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model/loan_model.joblib")
    encoders = joblib.load("model/encoders.joblib")
    feature_columns = joblib.load("model/feature_columns.joblib")
    return model, encoders, feature_columns

try:
    model, encoders, feature_columns_final = load_artifacts()
except Exception as e:
    st.error("⚠️ Could not load model artifacts. Run train_model.py first.\n\nError: " + str(e))
    st.stop()

# ---------------------------
# Sidebar Navigation
# ---------------------------
st.set_page_config(page_title="Loan App", page_icon="💳", layout="wide")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Loan Application & EMI Calculator", "Loan Repayment Schedule"])

# Initialize session state for form clearing
if 'form_key' not in st.session_state:
    st.session_state['form_key'] = 0

# ---------------------------
# Page 1: Loan Application & EMI Calculator
# ---------------------------
if page == "Loan Application & EMI Calculator":
    st.title("Loan Application & EMI Calculator")
    tabs = st.tabs(["Loan Application", "EMI Calculator"])

    # --- Loan Application Tab ---
    with tabs[0]:
        st.header("Loan Application Form")
        tab1, tab2, tab3 = st.tabs(["Applicant Details", "Financials", "Loan & Property"])

        # Dynamic key for form reset
        with st.form(key=f"loan_form_{st.session_state['form_key']}"):

            # Tab 1: Applicant Details
            with tab1:
                st.subheader("Personal & Employment")
                name = st.text_input("Full Name *", help="Applicant's full name.")
                tab1_col1, tab1_col2 = st.columns(2)
                with tab1_col1:
                    age = st.number_input("Age *", min_value=18, max_value=100, value=30)
                    gender = st.selectbox("Gender *", ["Male", "Female", "Other"])
                    marital_status = st.selectbox("Marital Status *", ["Single","Married","Divorced","Widowed"])
                with tab1_col2:
                    education = st.selectbox("Education *", ["Graduate", "Not Graduate"])
                    occupation = st.selectbox("Occupation *", ["Business","Teacher","Engineer","Doctor","Unemployed","Farmer","Others"])
                    self_employed = st.selectbox("Self Employed *", ["Yes","No"])

            # Tab 2: Financials
            with tab2:
                st.subheader("Income & Credit History")
                tab2_col1, tab2_col2 = st.columns(2)
                with tab2_col1:
                    applicant_income = st.number_input("Applicant Income (₹) *", min_value=0, value=45000, step=1000)
                    coapplicant_income = st.number_input("Coapplicant Income (₹)", min_value=0, value=0, step=1000)
                with tab2_col2:
                    cibil_score = st.slider("CIBIL Score *", 300, 900, 750)
                st.markdown("---")
                st.subheader("Past Credit Status")
                tab2_col3, tab2_col4 = st.columns(2)
                with tab2_col3:
                    past_loan = st.selectbox("Previous Loan Taken? *", ["Yes","No"])
                with tab2_col4:
                    credit_history = st.selectbox("Credit History Rating *", [1.0, 0.0],
                        format_func=lambda x: "Good (1.0)" if x==1.0 else "Poor (0.0)")

            # Tab 3: Loan & Property
            with tab3:
                st.subheader("Loan Requirements")
                tab3_col1, tab3_col2 = st.columns(2)
                with tab3_col1:
                    loan_intent = st.selectbox("Loan Intent *", ["personal","medical","housing","business","education","vehicle"])
                    loan_amount = st.number_input("Requested Loan Amount (₹) *", min_value=1000, value=150000, step=5000)
                with tab3_col2:
                    loan_amount_term = st.selectbox("Loan Term (Months) *", [60,120,180,240,360])
                    property_area = st.selectbox("Property Area *", ["Urban","Rural","Semiurban"])

            submitted = st.form_submit_button("🔮 Predict Loan Approval")
            clear_btn = st.form_submit_button("Clear Form")

        if submitted:
            # Build row for prediction
            row = {
                "Loan_Intent": loan_intent,
                "Age": age,
                "Gender": gender,
                "Education": education,
                "Occupation": occupation,
                "Marital_Status": marital_status,
                "Self_Employed": self_employed,
                "CIBIL_Score": cibil_score,
                "Past_Loan": past_loan,
                "Credit_History": credit_history,
                "ApplicantIncome": applicant_income,
                "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount,
                "Loan_Amount_Term": loan_amount_term,
                "Property_Area": property_area,
                "Dependents": "0",
                "LoanAmount_Applied": loan_amount
            }

            df_row = transform_input(row, encoders, feature_columns_final)

            proba = model.predict_proba(df_row)[0][1]
            if proba >= 0.5:
                st.success(f"✅ **{name.upper()}, YOUR LOAN IS APPROVED**\nModel Confidence: {proba*100:.1f}%")
            else:
                st.error(f"❌ **{name.upper()}, YOUR LOAN IS REJECTED**\nModel Confidence (Rejection): {(1-proba)*100:.1f}%")

        if clear_btn:
            st.session_state['form_key'] += 1
            st.rerun()

    # --- EMI Calculator Tab ---
    with tabs[1]:
        st.header("Loan EMI Calculator")
        principal = st.number_input("Loan Amount (₹)", min_value=1000, value=100000, step=1000, key="emi_principal")
        annual_rate = st.number_input("Annual Interest Rate (%)", min_value=0.1, value=8.5, step=0.1, key="emi_rate")
        term_months = st.number_input("Loan Term (Months)", min_value=1, value=60, step=1, key="emi_term")
        if st.button("Calculate EMI", key="emi_btn"):
            r = annual_rate / 12 / 100
            n = term_months
            if r > 0:
                emi = (principal * r * (1 + r) ** n) / ((1 + r) ** n - 1)
            else:
                emi = principal / n
            st.success(f"Monthly EMI: ₹{emi:,.2f}")
            balances, remaining = [], principal
            for _ in range(1, n+1):
                interest = remaining * r
                principal_paid = emi - interest
                remaining -= principal_paid
                balances.append(max(remaining, 0))
            st.line_chart(pd.DataFrame({"Remaining Loan Balance": balances}, index=range(1, n+1)))

# ---------------------------
# Page 2: Loan Repayment Schedule
# ---------------------------
elif page == "Loan Repayment Schedule":
    st.title("📅 Loan Repayment Schedule (Amortization Table)")

    principal = st.number_input("Loan Amount (₹)", min_value=1000, value=100000, step=1000, key="schedule_principal")
    annual_rate = st.number_input("Annual Interest Rate (%)", min_value=0.1, value=8.5, step=0.1, key="schedule_rate")
    term_months = st.number_input("Loan Term (Months)", min_value=1, value=60, step=1, key="schedule_term")

    if st.button("Generate Repayment Schedule"):
        r = annual_rate / 12 / 100
        n = term_months
        if r > 0:
            emi = (principal * r * (1 + r) ** n) / ((1 + r) ** n - 1)
        else:
            emi = principal / n

        schedule, balance = [], principal
        for i in range(1, n+1):
            interest = balance * r
            principal_paid = emi - interest
            balance -= principal_paid
            schedule.append({
                "Month": i,
                "EMI": round(emi, 2),
                "Interest Paid": round(interest, 2),
                "Principal Paid": round(principal_paid, 2),
                "Remaining Balance": round(max(balance, 0), 2)
            })

        df_schedule = pd.DataFrame(schedule)
        st.dataframe(df_schedule, use_container_width=True)
        csv = df_schedule.to_csv(index=False).encode('utf-8')
        st.download_button("⬇ Download as CSV", csv, "repayment_schedule.csv", "text/csv")
