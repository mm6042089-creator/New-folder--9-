import streamlit as st
import pandas as pd
import sklearn
import joblib
print(joblib.__version__)
print(sklearn.__version__)

# Load model and scaler
model = joblib.load("AdaBoostClassifier.pkl")
scaler = joblib.load("Scaler.pkl")

# Page title
st.set_page_config(page_title="Churn Detection", page_icon="📊")

st.title("Churn Detection")
st.write("This project predicts whether a customer is likely to churn.")

# Inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)

gender = st.radio(
    "Gender",
    ["Male", "Female"]
)

tenure = st.number_input(
    "Tenure",
    min_value=0,
    max_value=100,
    value=10
)

freq = st.number_input(
    "Usage Frequency",
    min_value=0,
    max_value=100,
    value=20
)

support_calls = st.number_input(
    "Support Calls",
    min_value=0,
    max_value=100,
    value=2
)

delay = st.number_input(
    "Payment Delay",
    min_value=0,
    max_value=100,
    value=0
)

sub_type = st.radio(
    "Subscription Type",
    ["Basic", "Standard", "Premium"]
)

contract_len = st.radio(
    "Contract Length",
    ["Monthly", "Quarterly", "Annual"]
)

total_spend = st.number_input(
    "Total Spend",
    min_value=0.0,
    value=500.0
)

last_interaction = st.number_input(
    "Last Interaction",
    min_value=0,
    max_value=100,
    value=10
)

# Predict button
if st.button("Predict"):

    # Encode values
    gender = 1 if gender == "Male" else 0

    sub_dict = {
        "Basic": 0,
        "Standard": 1,
        "Premium": 2
    }

    contract_dict = {
        "Monthly": 0,
        "Quarterly": 1,
        "Annual": 2
    }

    subscription = sub_dict[sub_type]
    contract = contract_dict[contract_len]

    # Create dataframe
    data = pd.DataFrame(
        [[
            age,
            gender,
            tenure,
            freq,
            support_calls,
            delay,
            subscription,
            contract,
            total_spend,
            last_interaction
        ]],
        columns=[
            "Age",
            "Gender",
            "Tenure",
            "Usage Frequency",
            "Support Calls",
            "Payment Delay",
            "Subscription Type",
            "Contract Length",
            "Total Spend",
            "Last Interaction"
        ]
    )

    # Scale
    scaled = scaler.transform(data)

    # Prediction
    prediction = model.predict(scaled)

    # Output
    if prediction[0] == 1:
        st.error("⚠️ The customer is likely to Churn.")
    else:
        st.success("✅ The customer is NOT likely to Churn.")