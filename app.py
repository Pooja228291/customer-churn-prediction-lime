
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

# --------------------------------
# PAGE SETTINGS
# --------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction - LIME",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# LOAD SAVED MODEL FILES
# --------------------------------
model = joblib.load("models/customer_churn_model.pkl")
scaler = joblib.load("models/customer_churn_scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# --------------------------------
# PAGE TITLE
# --------------------------------
st.title("📊 Customer Churn Prediction")
st.subheader("Explainable AI using LIME")
st.write(
    "Predict customer churn using Machine Learning "
    "and understand the prediction using LIME."
)

st.divider()

# --------------------------------
# CUSTOMER DETAILS FORM
# --------------------------------
st.subheader("Enter Customer Details")

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        subscription_length = st.number_input(
            "Subscription Length (Months)",
            min_value=0, value=12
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
            "Support Queries Logged",
            min_value=0, value=1
        )

        age = st.number_input(
            "Age", min_value=1, max_value=100, value=25
        )

        income = st.number_input(
            "Monthly Income ($)",
            min_value=0.0, value=3000.0
        )

    with col2:
        offers = st.number_input(
            "Promotional Offers Used",
            min_value=0, value=1
        )

        profiles = st.number_input(
            "Number of Profiles Created",
            min_value=1, value=2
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

# --------------------------------
# PREDICTION AND LIME EXPLANATION
# --------------------------------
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

    # Device encoding
    for value in ["Laptop", "Mobile", "Smart TV", "Tablet"]:
        customer[f"Device Used Most Often_{value}"] = int(
            device == value
        )

    # Genre encoding
    for value in [
        "Comedy", "Documentary", "Drama",
        "Romance", "Sci-Fi", "Thriller"
    ]:
        customer[f"Genre Preference_{value}"] = int(
            genre == value
        )

    # Region encoding
    for value in [
        "Asia", "Europe", "North America", "South America"
    ]:
        customer[f"Region_{value}"] = int(
            region == value
        )

    # Payment encoding
    customer[
        "Payment History (On-Time/Delayed)_On-Time"
    ] = int(payment == "On-Time")

    # Subscription plan encoding
    customer["Subscription Plan_Premium"] = int(
        plan == "Premium"
    )

    customer["Subscription Plan_Standard"] = int(
        plan == "Standard"
    )

    # Convert input into DataFrame
    input_data = pd.DataFrame([customer])

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale input
    scaled_data = scaler.transform(input_data)

    # --------------------------------
    # PREDICTION RESULT
    # --------------------------------
    prediction = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0]

    churn_index = list(model.classes_).index(1)
    probability = probabilities[churn_index]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Customer is likely to Churn")
    else:
        st.success("✅ Customer is likely to Stay")

    st.write(
        f"**Predicted Churn Probability: {probability:.2%}**"
    )

    # --------------------------------
    # LIME EXPLANATION
    # --------------------------------
    st.divider()
    st.subheader("🔍 LIME Explanation")

    st.write(
        "LIME explains how individual customer features "
        "influence this prediction."
    )

    try:
        # LIME uses the scaled training-feature space.
        # The model receives scaled values, so explain
        # the same representation.
        explainer = LimeTabularExplainer(
            training_data=np.asarray(
                scaler.transform(
                    pd.DataFrame(
                        np.zeros((1, len(feature_columns))),
                        columns=feature_columns
                    )
                )
            ),
            feature_names=list(feature_columns),
            class_names=["Stay", "Churn"],
            mode="classification",
            discretize_continuous=True,
            random_state=42
        )

        explanation = explainer.explain_instance(
            data_row=np.asarray(scaled_data[0]),
            predict_fn=model.predict_proba,
            num_features=10,
            labels=[churn_index]
        )

        lime_list = explanation.as_list(
            label=churn_index
        )

        lime_data = pd.DataFrame(
            lime_list,
            columns=["Feature", "LIME Impact"]
        )

        lime_data = lime_data.sort_values(
            by="LIME Impact"
        )

        # --------------------------------
        # LIME GRAPH
        # --------------------------------
        st.subheader("Top 10 Features Affecting Prediction")

        fig, ax = plt.subplots(figsize=(10, 6))

        colors = [
            "#F28C28" if value > 0 else "#2878D0"
            for value in lime_data["LIME Impact"]
        ]

        ax.barh(
            lime_data["Feature"],
            lime_data["LIME Impact"],
            color=colors
        )

        ax.axvline(0, color="black", linewidth=0.8)

        ax.set_xlabel("LIME Impact")
        ax.set_ylabel("Customer Features")
        ax.set_title("LIME Feature Contribution")

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "🟠 Orange: Supports Churn prediction | "
            "🔵 Blue: Supports Stay prediction"
        )

        # --------------------------------
        # FEATURE CONTRIBUTION TABLE
        # --------------------------------
        st.subheader("Feature Contribution Details")

        st.dataframe(
            lime_data.sort_values(
                by="LIME Impact",
                key=lambda column: column.abs(),
                ascending=False
            ),
            use_container_width=True
        )

        st.info(
            "LIME provides a local explanation for this "
            "individual customer prediction. The explanation "
            "is an approximation around the selected input."
        )

    except Exception as e:
        st.error("Unable to generate LIME explanation.")
        st.exception(e)
