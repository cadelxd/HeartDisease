"""
Heart Disease Prediction — Interactive Prediction with Missing-Data Handling + SHAP Explainability
--------------------------------------------------------------------------------------------------
Loads trained model, scaler, and imputer. Accepts user input (allowing skips),
fills missing values using the imputer, predicts the probability of heart disease,
and provides both visual and textual explanations using SHAP.
"""

import joblib
import pandas as pd
import shap
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ---------------- Load model, scaler, imputer ----------------
print("Loading model, scaler, and imputer...")
model = joblib.load("best_heart_model.joblib")
scaler = joblib.load("scaler.joblib")
imputer = joblib.load("imputer.joblib")
print("Model, scaler, and imputer loaded successfully.\n")

# ---------------- Define feature names ----------------
feature_names = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

# ---------------- Take user input ----------------
print("Please enter the following details for prediction (press Enter to skip any):\n")
user_data = {}
for feature in feature_names:
    raw = input(f"Enter {feature}: ").strip()
    value = float(raw) if raw else np.nan  # allow missing input
    user_data[feature] = value

# Convert to DataFrame
df = pd.DataFrame([user_data])
print("\nRaw Input:")
print(df.to_string(index=False))

# ---------------- Handle missing inputs using imputer ----------------
df_imputed = pd.DataFrame(imputer.transform(df), columns=feature_names)

# ---------------- Scale the input ----------------
X_scaled = scaler.transform(df_imputed)

# ---------------- Predict probability ----------------
try:
    prob = model.predict_proba(X_scaled)[0][1]
except AttributeError:
    # For ANN or models returning raw probabilities
    prob = model.predict(X_scaled)[0]
    if isinstance(prob, (list, np.ndarray)):
        prob = prob.item()

prediction = int(prob >= 0.5)
label = "Heart Disease Likely" if prediction == 1 else "No Heart Disease"

print(f"\nPredicted Probability of Heart Disease: {prob*100:.2f}%")
print(f"Prediction: {label}")

# ---------------- SHAP Explainability ----------------
print("\nGenerating SHAP explanations...")

# Choose correct SHAP explainer based on model type
try:
    if "xgboost" in str(type(model)).lower():
        explainer = shap.TreeExplainer(model)
    elif "randomforest" in str(type(model)).lower() or "decisiontree" in str(type(model)).lower():
        explainer = shap.TreeExplainer(model)
    elif "keras" in str(type(model)).lower():
        explainer = shap.DeepExplainer(model.model_, X_scaled)
    else:
        explainer = shap.Explainer(model.predict, X_scaled)
except Exception as e:
    print("Falling back to generic SHAP Explainer:", e)
    explainer = shap.Explainer(model, X_scaled)

# Compute SHAP values
shap_values = explainer(df_imputed)
shap_array = shap_values.values[0] if hasattr(shap_values, "values") else shap_values[0].values

# ---- Textual Reasoning ----
shap_df = pd.DataFrame({
    "Feature": feature_names,
    "Value": df_imputed.iloc[0],
    "SHAP Impact": shap_array
}).sort_values(by="SHAP Impact", ascending=False)

risk_increasing = shap_df[shap_df["SHAP Impact"] > 0].head(3)
risk_decreasing = shap_df[shap_df["SHAP Impact"] < 0].tail(3)

explanation = "\nExplanation:\n"
if not risk_increasing.empty:
    explanation += "The following factors increased your predicted heart disease risk:\n"
    for _, row in risk_increasing.iterrows():
        explanation += f"  • {row['Feature']} = {row['Value']} (contributed +{row['SHAP Impact']:.3f})\n"
if not risk_decreasing.empty:
    explanation += "\nThe following factors helped reduce your predicted risk:\n"
    for _, row in risk_decreasing.iterrows():
        explanation += f"  • {row['Feature']} = {row['Value']} (contributed {row['SHAP Impact']:.3f})\n"

top_feature = shap_df.iloc[0]["Feature"]
top_strength = shap_df.iloc[0]["SHAP Impact"]
if top_strength > 0:
    summary_reason = f"\nOverall, '{top_feature}' had the strongest effect in increasing your risk."
else:
    summary_reason = f"\nOverall, '{top_feature}' had the strongest effect in lowering your risk."

print(explanation)
print(summary_reason)

# ---- SHAP Visualization (for experts) ----
plt.title("Feature Importance (SHAP Values)")
shap.summary_plot(shap_values, df_imputed, feature_names=feature_names, plot_type="bar", show=False)
plt.tight_layout()
plt.show()

try:
    shap.plots.waterfall(shap_values[0])
except Exception:
    print("Waterfall plot not supported for this model.")
