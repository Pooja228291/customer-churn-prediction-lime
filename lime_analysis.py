# -*- coding: utf-8 -*-
"""
Created on Tue Dec 22 23:57:13 2026

@author: VARSHINI G B
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pycaret.classification import load_model
from sklearn.preprocessing import OrdinalEncoder
from lime.lime_tabular import LimeTabularExplainer


# STEP 1: LOAD DATA AND MODEL

print("Loading dataset and model...")

df = pd.read_csv("netflix_customer_churn.csv")
model = load_model("netflix_clean_model")

X = df.drop(columns=[
    "customer_id",
    "watch_hours",
    "last_login_days",
    "avg_watch_time_per_day",
    "churned"
], errors="ignore")

print("Dataset loaded:", X.shape)


# STEP 2: ENCODE CATEGORICAL FEATURES

X_encoded = X.copy()

categorical_cols = X_encoded.select_dtypes(
    include=["object", "category"]
).columns.tolist()

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

X_encoded[categorical_cols] = encoder.fit_transform(
    X_encoded[categorical_cols]
)

X_encoded = X_encoded.astype(float)

categorical_features = [
    X.columns.get_loc(col)
    for col in categorical_cols
]

categorical_names = {
    X.columns.get_loc(col): list(encoder.categories_[i])
    for i, col in enumerate(categorical_cols)
}


# STEP 3: PREDICTION FUNCTION

def predict_function(data):

    data = pd.DataFrame(data, columns=X.columns)

    for i, col in enumerate(categorical_cols):

        values = np.rint(data[col]).astype(int)

        values = np.clip(
            values,
            0,
            len(encoder.categories_[i]) - 1
        )

        data[col] = encoder.categories_[i][values]

    return model.predict_proba(data)


# STEP 4: CREATE LIME EXPLAINER

explainer = LimeTabularExplainer(
    training_data=X_encoded.to_numpy(),
    feature_names=X.columns.tolist(),
    class_names=["Not Churned", "Churned"],
    categorical_features=categorical_features,
    categorical_names=categorical_names,
    mode="classification",
    discretize_continuous=True
)


# STEP 5: EXPLAIN ONE CUSTOMER

customer_index = 0

explanation = explainer.explain_instance(
    X_encoded.to_numpy()[customer_index],
    predict_function,
    num_features=len(X.columns)
)


# STEP 6: DISPLAY LIME EXPLANATION

print("\n========== LIME EXPLANATION ==========")

print("Customer index:", customer_index)

print("\nFeature contributions:")
print(explanation.as_list())

fig = explanation.as_pyplot_figure()
plt.tight_layout()
plt.show()
explanation.save_to_file("lime_explanation.html")

print("LIME explanation saved successfully!")
print("\nLIME analysis completed!")

