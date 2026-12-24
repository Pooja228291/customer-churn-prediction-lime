
"""Netflix churn: XGBoost with PyCaret. Python 3.11, run in Spyder (F5)."""

import os
import pandas as pd
import matplotlib.pyplot as plt

from pycaret.classification import (
    setup, create_model, predict_model, plot_model,
    finalize_model, save_model, pull
)

# Use the folder where this script is saved
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. Load data
df = pd.read_csv("netflix_customer_churn.csv")

# 2. Data processing
print(df.head())
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

before = len(df)
df = df.drop_duplicates()
df = df.dropna()

# STEP 1: DATA LEAKAGE AND FEATURE ANALYSIS

print("\n========== DATASET ANALYSIS ==========")

print("\nAll Columns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nChurn Distribution:")
print(df["churned"].value_counts())

numeric_cols = df.select_dtypes(include="number").columns.tolist()
numeric_cols = [col for col in numeric_cols if col != "churned"]

print("\nNumeric Features by Churn:")
print(df.groupby("churned")[numeric_cols].mean().round(3))

corr = df[numeric_cols].corr().abs()

print("\nHighly Correlated Feature Pairs:")
for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        if corr.iloc[i, j] > 0.90:
            print(
                corr.columns[i],
                "<->",
                corr.columns[j],
                ":",
                round(corr.iloc[i, j], 3)
            )

feature_cols = [
    col for col in df.columns
    if col not in ["customer_id", "churned"]
]

conflicts = df.groupby(feature_cols, dropna=False)["churned"].nunique()

print("\nIdentical Feature Rows With Different Churn Labels:")
print((conflicts > 1).sum())

print("\n========== ANALYSIS COMPLETED ==========")

print("Rows removed:", before - len(df))
print("Rows remaining:", len(df))

# STEP 2: IMPORTANT FEATURE CHECK

print("\n========== FEATURE CHECK ==========")

check_cols = [
    "watch_hours",
    "last_login_days",
    "monthly_fee",
    "number_of_profiles",
    "avg_watch_time_per_day"
]

print("\nMean values:")
print(df.groupby("churned")[check_cols].mean().round(3).T)

print("\nMedian values:")
print(df.groupby("churned")[check_cols].median().round(3).T)

print("\nCorrelation with churn:")
print(
    df[check_cols + ["churned"]]
    .corr(numeric_only=True)["churned"]
    .sort_values(ascending=False)
)

print("\n========== FEATURE CHECK COMPLETED ==========")

# STEP 3: FORMULA CHECK

print("\n========== FORMULA CHECK ==========")

df["calculated_avg"] = (
    df["watch_hours"] / (df["last_login_days"] + 1)
)

df["difference"] = (
    df["avg_watch_time_per_day"] - df["calculated_avg"]
).abs()

print("Average difference:", df["difference"].mean())
print("Maximum difference:", df["difference"].max())

print(
    "Rows with difference below 0.001:",
    (df["difference"] < 0.001).sum()
)

print("Total rows:", len(df))

print("\n========== FORMULA CHECK COMPLETED ==========")

# 3. Check data balance
print(df["churned"].value_counts())
print((df["churned"].value_counts(normalize=True) * 100).round(1))

df["churned"].value_counts().sort_index().plot.bar(
    title="0 = stayed, 1 = churned", rot=0
)
plt.show()

# 4. Churn % by category
for col in [
    "subscription_type", "payment_method", "gender",
    "region", "device", "favorite_genre"
]:
    rate = df.groupby(col)["churned"].mean().sort_values() * 100
    print(rate.round(1))
    rate.plot.barh(title=f"Churn % by {col}")
    plt.tight_layout()
    plt.show()

# 5. Setup: 80% train, 20% test
setup(
    data=df,
    target="churned",
    ignore_features=[
        "customer_id",
        "avg_watch_time_per_day",
        "calculated_avg",
        "difference"
    ],
    train_size=0.8,
    fold=5,
    session_id=42
)

# 6. XGBoost model (5-fold cross validation)
model = create_model("xgboost")
print(pull())

# 7. Accuracy on test data
predict_model(model)
print(pull())

# 8. Charts (saved as PNG files in the same folder)
for plot in ["confusion_matrix", "auc", "feature"]:
    plot_model(model, plot=plot, save=True)

# 9. Save the final model
save_model(finalize_model(model), "netflix_xgboost_model")
# STEP: DISPLAY FEATURE IMPORTANCE

print("\n========== FEATURE IMPORTANCE ==========")

plot_model(model, plot="feature")

print("\n========== FEATURE IMPORTANCE COMPLETED ==========")
# STEP 10: CONFUSION MATRIX ANALYSIS

print("\n========== CONFUSION MATRIX ANALYSIS ==========")

plot_model(model, plot="confusion_matrix", save=True)

print("\nConfusion Matrix generated successfully!")

print("\n========== CONFUSION MATRIX COMPLETED ==========")
# STEP 10: CONFUSION MATRIX ANALYSIS

print("\n========== CONFUSION MATRIX ANALYSIS ==========")

plot_model(model, plot="confusion_matrix", save=True)

print("\nConfusion Matrix generated successfully!")

print("\n========== CONFUSION MATRIX COMPLETED ==========")
# STEP 11: ROC-AUC CURVE ANALYSIS

print("\n========== ROC-AUC ANALYSIS ==========")

plot_model(model, plot="auc", save=True)

print("\nROC-AUC Curve generated successfully!")

print("\n========== ROC-AUC ANALYSIS COMPLETED ==========")
# 7. Accuracy on test data
predict_model(model)
print(pull())
predictions = predict_model(model)
from sklearn.metrics import confusion_matrix, classification_report

print("\n========== DETAILED EVALUATION ==========")

predictions = predict_model(model)

print("\nAvailable columns:")
print(predictions.columns.tolist())

print("\nConfusion Matrix:")
print(confusion_matrix(
    predictions["churned"],
    predictions["prediction_label"],
    labels=[0, 1]
))

print("\nClassification Report:")
print(classification_report(
    predictions["churned"],
    predictions["prediction_label"],
    labels=[0, 1],
    zero_division=0
))

print("\n========== EVALUATION COMPLETED ==========")
# STEP 13: FEATURE LEAKAGE CHECK

from pycaret.classification import setup, create_model, pull

print("\n========== FEATURE LEAKAGE CHECK ==========")

# Remove behavioral features for comparison
df_check = df.drop(
    columns=["watch_hours", "last_login_days"],
    errors="ignore"
)

# Create a separate PyCaret experiment
setup(
    data=df_check,
    target="churned",
    ignore_features=["customer_id", "avg_watch_time_per_day"],
    train_size=0.8,
    fold=5,
    session_id=42,
    verbose=False
)

# Train XGBoost without those two features
model_check = create_model("xgboost")

print("\nModel Performance Without Behavioral Features:")
print(pull())

print("\n========== LEAKAGE CHECK COMPLETED ==========")
# STEP 14: FINAL MODEL VALIDATION

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\n========== FINAL MODEL VALIDATION ==========")

# Predict using model without behavioral features
final_predictions = predict_model(model_check)

# Actual and predicted values
y_true = final_predictions["churned"]
y_pred = final_predictions["prediction_label"]

# Accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\nFinal Test Accuracy:",
      round(accuracy * 100, 2), "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

print("\n========== FINAL VALIDATION COMPLETED ==========")
# STEP 15: SAVE FINAL MODEL

from pycaret.classification import save_model

save_model(
    model_check,
    "netflix_final_churn_model"
)

print("\nFinal Model Saved Successfully!")
# STEP 16: NEW CUSTOMER PREDICTION

from pycaret.classification import load_model, predict_model
import pandas as pd

# Load saved model
final_model = load_model("netflix_final_churn_model")

# New customer data
new_customer = pd.DataFrame([{
    "age": 25,
    "gender": "Female",
    "subscription_type": "Basic",
    "region": "Asia",
    "device": "Mobile",
    "monthly_fee": 9.99,
    "payment_method": "Credit Card",
    "number_of_profiles": 1,
    "favorite_genre": "Drama",
    "calculated_avg": 0.0,
    "difference": 0.0
}])

# Predict churn
prediction = predict_model(
    final_model,
    data=new_customer
)

print("\n========== NEW CUSTOMER PREDICTION ==========")
print(prediction[["prediction_label", "prediction_score"]])
print("\n========== PREDICTION COMPLETED ==========")

# STEP 17: CREATE CLEAN MODEL FOR SHAP AND LIME

from pycaret.classification import setup, create_model, save_model

print("\n========== CLEAN MODEL TRAINING ==========")

# Remove original behavioral and derived features
df_clean = df.drop(
    columns=[
        "customer_id",
        "watch_hours",
        "last_login_days",
        "avg_watch_time_per_day",
        "calculated_avg",
        "difference"
    ],
    errors="ignore"
).copy()

print("Clean dataset shape:", df_clean.shape)
print("Clean features:")
print(df_clean.columns.tolist())

# Setup clean experiment
setup(
    data=df_clean,
    target="churned",
    train_size=0.8,
    fold=5,
    session_id=42,
    verbose=False
)

# Train XGBoost
clean_model = create_model("xgboost")

print("\nClean Model Performance:")
print(pull())

# Save clean model
save_model(
    clean_model,
    "netflix_clean_model"
)

print("\nClean model saved successfully!")
