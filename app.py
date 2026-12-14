import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np

# Load saved files
model = joblib.load("models/customer_churn_model.pkl")
scaler = joblib.load("models/customer_churn_scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")
st.write("Machine Learning and Explainable AI (XAI)")

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        subscription_length = st.number_input(
            "Subscription Length (Months)", min_value=0, value=12
        )
        satisfaction = st.number_input(
            "Customer Satisfaction Score (1-10)",
            min_value=1, max_value=10, value=7
        )
        watch_time = st.number_input(
            "Daily Watch Time (Hours)",
            min_value=0.0, max_value=24.0, value=2.0
        )
        engagement = st.number_input(
            "Engagement Rate (1-10)",
            min_value=1, max_value=10, value=7
        )
        support = st.number_input(
            "Support Queries Logged", min_value=0, value=1
        )
        age = st.number_input(
            "Age", min_value=1, max_value=100, value=25
        )
        income = st.number_input(
            "Monthly Income ($)", min_value=0.0, value=3000.0
        )

    with col2:
        offers = st.number_input(
            "Promotional Offers Used", min_value=0, value=1
        )
        profiles = st.number_input(
            "Number of Profiles Created", min_value=1, value=2
        )

        device = st.selectbox(
            "Device Used Most Often",
            ["Desktop", "Laptop", "Mobile", "Smart TV", "Tablet"]
        )

        genre = st.selectbox(
            "Genre Preference",
            ["Action", "Thriller", "Comedy", "Drama",
             "Romance", "Sci-Fi", "Documentary"]
        )

        region = st.selectbox(
            "Region",
            ["Africa", "Asia", "Europe",
             "North America", "South America"]
        )

        payment = st.selectbox(
            "Payment History",
            ["Delayed", "On-Time"]
        )

        plan = st.selectbox(
            "Subscription Plan",
            ["Basic", "Premium", "Standard"]
        )

    submitted = st.form_submit_button("Predict Churn")

if submitted:

    customer = {
        "Subscription Length (Months)": subscription_length,
        "Customer Satisfaction Score (1-10)": satisfaction,
        "Daily Watch Time (Hours)": watch_time,
        "Engagement Rate (1-10)": engagement,
        "Support Queries Logged": support,
        "Age": age,
        "Monthly Income ($)": income,
        "Promotional Offers Used": offers,
        "Number of Profiles Created": profiles,
    }

    # One-hot encoding
    for value in ["Laptop", "Mobile", "Smart TV", "Tablet"]:
        customer[f"Device Used Most Often_{value}"] = int(device == value)

    for value in ["Comedy", "Documentary", "Drama",
                  "Romance", "Sci-Fi", "Thriller"]:
        customer[f"Genre Preference_{value}"] = int(genre == value)

    for value in ["Asia", "Europe", "North America", "South America"]:
        customer[f"Region_{value}"] = int(region == value)

    customer["Payment History (On-Time/Delayed)_On-Time"] = int(
        payment == "On-Time"
    )

    customer["Subscription Plan_Premium"] = int(plan == "Premium")
    customer["Subscription Plan_Standard"] = int(plan == "Standard")

    input_data = pd.DataFrame([customer])
    input_data = input_data.reindex(
        columns=feature_columns, fill_value=0
    )

    # Scale input data
    scaled_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(scaled_data)[0]
    probability = model.predict_proba(scaled_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")
    else:
        st.success("✅ Customer is likely to Stay")

    st.write(f"Predicted Churn Probability: {probability:.2%}")

    # SHAP Explanation
    st.subheader("🔍 SHAP Explanation")
    st.write("Understand which features influenced the churn prediction.")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(scaled_data)

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[1])[0]
    else:
        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:
            values = shap_array[0, :, 1]
        else:
            values = shap_array[0]

    feature_impact = pd.Series(
        values,
        index=feature_columns
    )

    top_features = feature_impact.reindex(
        feature_impact.abs().sort_values(ascending=False).head(10).index
    ).sort_values()

    fig, ax = plt.subplots(figsize=(9, 5))
    top_features.plot(kind="barh", ax=ax)

    ax.set_title("Top 10 Features Affecting Churn Prediction")
    ax.set_xlabel("SHAP Impact on Churn")
    ax.set_ylabel("Customer Features")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Positive SHAP values push the prediction towards Churn. "
        "Negative values push it towards Stay."
    )

