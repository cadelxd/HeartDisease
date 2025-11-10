from django.shortcuts import render
import joblib
import pandas as pd
import numpy as np
import shap

# Load once at startup
model = joblib.load("best_heart_model.joblib")
scaler = joblib.load("scaler.joblib")
imputer = joblib.load("imputer.joblib")

feature_names = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

def predict_form(request):
    return render(request, 'predict_form.html', {"features": feature_names})

def predict_result(request):
    if request.method == "POST":
        user_input = []
        for feature in feature_names:
            value = request.POST.get(feature)
            user_input.append(float(value) if value else np.nan)

        df = pd.DataFrame([user_input], columns=feature_names)
        df_imputed = pd.DataFrame(imputer.transform(df), columns=feature_names)
        X_scaled = scaler.transform(df_imputed)

        try:
            prob = model.predict_proba(X_scaled)[0][1]
        except AttributeError:
            prob = model.predict(X_scaled)[0]
            if isinstance(prob, (list, np.ndarray)):
                prob = prob.item()

        prediction = int(prob >= 0.5)
        label = "Heart Disease Likely" if prediction == 1 else "No Heart Disease"

        # SHAP explanation
        explainer = shap.Explainer(model.predict, X_scaled)
        shap_values = explainer(df_imputed)
        shap_array = shap_values.values[0]
        shap_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": df_imputed.iloc[0],
            "SHAP Impact": shap_array
        }).sort_values(by="SHAP Impact", ascending=False)

        risk_up = shap_df[shap_df["SHAP Impact"] > 0].head(3)
        risk_down = shap_df[shap_df["SHAP Impact"] < 0].tail(3)

        reasoning = []
        if not risk_up.empty:
            reasoning.append("Factors increasing your risk:")
            for _, row in risk_up.iterrows():
                reasoning.append(f"{row['Feature']} = {row['Value']} (impact +{row['SHAP Impact']:.3f})")
        if not risk_down.empty:
            reasoning.append("Factors reducing your risk:")
            for _, row in risk_down.iterrows():
                reasoning.append(f"{row['Feature']} = {row['Value']} (impact {row['SHAP Impact']:.3f})")

        return render(request, 'predict_result.html', {
            "prob": round(prob * 100, 2),
            "label": label,
            "reasoning": reasoning
        })
