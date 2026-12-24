
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pycaret.classification import load_model
from sklearn.preprocessing import OrdinalEncoder
from lime.lime_tabular import LimeTabularExplainer


# PAGE SETTINGS

st.set_page_config(
    page_title="Netflix LIME Analysis",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Netflix Customer Churn Prediction")
st.header("📈 LIME Explainability")

st.write(
    "Predict customer churn and understand individual predictions using LIME."
)

st.divider()


# LOAD DATA AND MODEL

@st.cache_resource
def load_assets():

    df = pd.read_csv("netflix_customer_churn.csv")

    model = load_model("netflix_clean_model")

    X = df.drop(columns=[
        "customer_id",
        "watch_hours",
        "last_login_days",
        "avg_watch_time_per_day",
        "churned"
    ], errors="ignore")

    # CATEGORICAL COLUMNS

    categorical_cols = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    X_encoded = X.copy()

    X_encoded[categorical_cols] = encoder.fit_transform(
        X_encoded[categorical_cols]
    )

    X_encoded = X_encoded.astype(float)

    # LIME CATEGORICAL FEATURES

    categorical_features = [
        X.columns.get_loc(col)
        for col in categorical_cols
    ]

    categorical_names = {
        X.columns.get_loc(col): list(encoder.categories_[i])
        for i, col in enumerate(categorical_cols)
    }

    # PREDICTION FUNCTION

    def predict_function(data):

        data = pd.DataFrame(
            data,
            columns=X.columns
        )

        for i, col in enumerate(categorical_cols):

            values = np.rint(data[col]).astype(int)

            values = np.clip(
                values,
                0,
                len(encoder.categories_[i]) - 1
            )

            data[col] = encoder.categories_[i][values]

        probabilities = model.predict_proba(data)

        if isinstance(probabilities, pd.DataFrame):
            probabilities = probabilities.to_numpy()

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        # ENSURE TWO CLASS PROBABILITIES

        if probabilities.ndim == 1:
            probabilities = np.column_stack((
                1 - probabilities,
                probabilities
            ))

        elif probabilities.shape[1] == 1:
            probabilities = np.column_stack((
                1 - probabilities[:, 0],
                probabilities[:, 0]
            ))

        if probabilities.shape[1] != 2:
            raise ValueError(
                f"Expected 2 probability columns, got {probabilities.shape}"
            )

        return probabilities

    # CREATE LIME EXPLAINER

    lime_explainer = LimeTabularExplainer(
        training_data=X_encoded.to_numpy(),
        feature_names=X.columns.tolist(),
        class_names=["Not Churned", "Churned"],
        categorical_features=categorical_features,
        categorical_names=categorical_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    # RETURN ALL OBJECTS

    return (
        model,
        X,
        X_encoded,
        encoder,
        categorical_cols,
        lime_explainer,
        predict_function
    )


# LOAD ASSETS

try:

    (
        model,
        X,
        X_encoded,
        encoder,
        categorical_cols,
        lime_explainer,
        predict_function
    ) = load_assets()

    st.success("Model loaded successfully!")

except Exception as e:

    st.error(f"Model Loading Error: {e}")
    st.stop()


# CUSTOMER INPUT FORM

st.subheader("Enter Customer Details")

with st.form("customer_form"):

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=25
    )

    gender = st.selectbox(
        "Gender",
        ["Female", "Male", "Other"]
    )

    subscription_type = st.selectbox(
        "Subscription Type",
        ["Basic", "Standard", "Premium"]
    )

    region = st.selectbox(
        "Region",
        [
            "Asia",
            "Europe",
            "North America",
            "South America",
            "Africa"
        ]
    )

    device = st.selectbox(
        "Device",
        ["Mobile", "TV", "Laptop", "Tablet"]
    )

    monthly_fee = st.number_input(
        "Monthly Fee",
        min_value=0.0,
        value=9.99
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Credit Card",
            "Debit Card",
            "PayPal",
            "Gift Card",
            "Crypto"
        ]
    )

    number_of_profiles = st.number_input(
        "Number of Profiles",
        min_value=1,
        max_value=10,
        value=1
    )

    favorite_genre = st.selectbox(
        "Favorite Genre",
        [
            "Drama",
            "Comedy",
            "Action",
            "Thriller",
            "Romance"
        ]
    )

    submit = st.form_submit_button("Predict Churn")


# PREDICTION AND LIME EXPLANATION

if submit:

    new_customer = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "subscription_type": subscription_type,
        "region": region,
        "device": device,
        "monthly_fee": monthly_fee,
        "payment_method": payment_method,
        "number_of_profiles": number_of_profiles,
        "favorite_genre": favorite_genre
    }])

    try:

        # CUSTOMER PREDICTION

        result = int(model.predict(new_customer)[0])

        probability = float(
            model.predict_proba(new_customer)[0][1]
        )

        st.divider()
        st.subheader("Prediction Result")

        if result == 1:

            st.error(
                "⚠️ Customer is predicted to Churn."
            )

        else:

            st.success(
                "✅ Customer is predicted Not to Churn."
            )

        st.write(
            f"Churn Probability: {probability:.2%}"
        )

        # ENCODE CUSTOMER DATA

        encoded_customer = new_customer.copy()

        encoded_customer[categorical_cols] = encoder.transform(
            encoded_customer[categorical_cols]
        )

        encoded_customer = encoded_customer.astype(float)

        customer_array = encoded_customer.to_numpy()

        # LIME EXPLANATION

        st.divider()
        st.header("📈 LIME Explainability")

        with st.spinner("Generating LIME explanation..."):

            explanation = lime_explainer.explain_instance(
                data_row=customer_array[0],
                predict_fn=predict_function,
                num_features=9,
                labels=(1,)
            )

        # LIME BAR CHART

        st.subheader("Individual Customer Explanation")

        lime_fig = explanation.as_pyplot_figure(
            label=1
        )

        st.pyplot(lime_fig)

        plt.close(lime_fig)

        # FEATURE CONTRIBUTIONS

        st.subheader("Feature Contributions")

        contributions = explanation.as_list(label=1)

        for feature, contribution in contributions:

            st.write(
                f"**{feature}** : {contribution:.4f}"
            )

        st.success(
            "LIME analysis completed successfully!"
        )

    except Exception as e:

        st.error(
            f"Prediction or LIME Error: {e}"
        )
