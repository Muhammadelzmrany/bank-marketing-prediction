from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon=":bank:",
    layout="centered",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "svm_bank_model.pkl"


@st.cache_resource(show_spinner="Loading prediction model...")
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("The trained model file `svm_bank_model.pkl` was not found.")
    st.stop()

model = load_model()

st.title("Bank Marketing Prediction App")
st.write("Predict whether a client is likely to subscribe to a bank term deposit.")

with st.sidebar:
    st.header("Client Information")

    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    duration = st.number_input("Duration", min_value=0, value=100)
    campaign = st.number_input("Campaign", min_value=1, value=1)
    pdays = st.number_input("Pdays", min_value=0, value=999)
    previous = st.number_input("Previous", min_value=0, value=0)
    emp_var_rate = st.number_input("Employment Variation Rate", value=1.1)
    cons_price_idx = st.number_input("Consumer Price Index", value=93.994)
    cons_conf_idx = st.number_input("Consumer Confidence Index", value=-36.4)
    euribor3m = st.number_input("Euribor 3 Month Rate", value=4.857)
    nr_employed = st.number_input("Number of Employees", value=5191.0)

    job = st.selectbox(
        "Job",
        [
            "admin.",
            "blue-collar",
            "entrepreneur",
            "housemaid",
            "management",
            "retired",
            "self-employed",
            "services",
            "student",
            "technician",
            "unemployed",
            "unknown",
        ],
    )

    marital = st.selectbox(
        "Marital Status",
        ["divorced", "married", "single", "unknown"],
    )

    education = st.selectbox(
        "Education",
        [
            "basic.4y",
            "basic.6y",
            "basic.9y",
            "high.school",
            "illiterate",
            "professional.course",
            "university.degree",
            "unknown",
        ],
    )

    default = st.selectbox(
        "Has Credit in Default?",
        ["no", "yes", "unknown"],
    )

    housing = st.selectbox(
        "Has Housing Loan?",
        ["no", "yes", "unknown"],
    )

    loan = st.selectbox(
        "Has Personal Loan?",
        ["no", "yes", "unknown"],
    )

    contact = st.selectbox(
        "Contact Communication Type",
        ["cellular", "telephone"],
    )

    month = st.selectbox(
        "Last Contact Month",
        ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    )

    day_of_week = st.selectbox(
        "Last Contact Day of Week",
        ["mon", "tue", "wed", "thu", "fri"],
    )

    poutcome = st.selectbox(
        "Previous Campaign Outcome",
        ["failure", "nonexistent", "success"],
    )

input_data = pd.DataFrame(
    {
        "age": [age],
        "job": [job],
        "marital": [marital],
        "education": [education],
        "default": [default],
        "housing": [housing],
        "loan": [loan],
        "contact": [contact],
        "month": [month],
        "day_of_week": [day_of_week],
        "duration": [duration],
        "campaign": [campaign],
        "pdays": [pdays],
        "previous": [previous],
        "poutcome": [poutcome],
        "emp.var.rate": [emp_var_rate],
        "cons.price.idx": [cons_price_idx],
        "cons.conf.idx": [cons_conf_idx],
        "euribor3m": [euribor3m],
        "nr.employed": [nr_employed],
    }
)

st.subheader("Input Data")
st.dataframe(input_data)

if st.button("Predict", type="primary"):
    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == "yes":
        st.success("The client is likely to subscribe to a term deposit.")
    else:
        st.error("The client is not likely to subscribe to a term deposit.")

    st.write("Predicted class:", prediction)
