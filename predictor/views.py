from django.shortcuts import render
import joblib
import pandas as pd
import numpy as np
import shap
import os
import tempfile
from dotenv import load_dotenv
import google.generativeai as genai
import json

# Load environment variables and Gemini API key
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Load ML model and preprocessing tools
model = joblib.load("best_heart_model.joblib")
scaler = joblib.load("scaler.joblib")
imputer = joblib.load("imputer.joblib")

feature_names = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

# Friendly feature labels for readable explanations
feature_labels = {
    "age": "Older age",
    "sex": "Male gender",
    "cp": "Type of chest pain",
    "trestbps": "Resting blood pressure",
    "chol": "Cholesterol level",
    "fbs": "High fasting blood sugar",
    "restecg": "Abnormal ECG reading",
    "thalach": "Higher maximum heart rate",
    "exang": "Exercise-induced angina",
    "oldpeak": "ST depression level",
    "slope": "ST segment slope",
    "ca": "Number of major vessels",
    "thal": "Thalassemia condition"
}


def predict_form(request):
    return render(request, 'predict_form.html', {"features": feature_names})


def extract_with_gemini(file_path):
    """
    Use Gemini to parse the uploaded medical record and extract patient data.
    Returns a dictionary of features → values.
    """
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = (
        "You are a medical data extraction system. "
        "Read the attached medical report carefully and extract only the following 13 fields, using the exact keys below: "
        "age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal. "
        "\n\n"
        "Rules for encoding:\n"
        "- sex: 1 = male, 0 = female\n"
        "- cp (chest pain type): 0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic\n"
        "- fbs (fasting blood sugar): 1 = true if >120 mg/dL, else 0\n"
        "- restecg (resting ECG): 0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy\n"
        "- exang (exercise-induced angina): 1 = yes, 0 = no\n"
        "- slope (ST segment slope): 0 = upsloping, 1 = flat, 2 = downsloping\n"
        "- ca (number of major vessels): integer from 0 to 3\n"
        "- thal: 0 = normal, 1 = fixed defect, 2 = reversible defect\n\n"
        "For all numerical values (age, trestbps, chol, thalach, oldpeak), provide them as numbers without units. "
        "If any field is missing, uncertain, or not found in the report, set it to null. "
        "\n\n"
        "Output Format Requirements:\n"
        "- Return ONLY a valid JSON object (no markdown, no text, no explanation).\n"
        "- JSON must contain all 13 keys listed above, even if values are null.\n"
        "- Do not include code fences, comments, or additional text before or after the JSON.\n"
        "\n"
        "Example of expected output:\n"
        "{\n"
        "  \"age\": 63,\n"
        "  \"sex\": 1,\n"
        "  \"cp\": 3,\n"
        "  \"trestbps\": 145,\n"
        "  \"chol\": 233,\n"
        "  \"fbs\": 1,\n"
        "  \"restecg\": 0,\n"
        "  \"thalach\": 150,\n"
        "  \"exang\": 0,\n"
        "  \"oldpeak\": 2.3,\n"
        "  \"slope\": 0,\n"
        "  \"ca\": 0,\n"
        "  \"thal\": 1\n"
        "}"
    )

    uploaded_file = genai.upload_file(file_path)
    response = model.generate_content([prompt, uploaded_file])

    text = response.text.strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    json_str = text[start:end]
    try:
        data = json.loads(json_str)
    except Exception:
        data = {}

    return data


def predict_result(request):
    if request.method == "POST":
        df = None

        # --- CASE 1: File uploaded ---
        if "medical_report" in request.FILES and request.FILES["medical_report"]:
            uploaded_file = request.FILES["medical_report"]
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                for chunk in uploaded_file.chunks():
                    tmp_file.write(chunk)
                tmp_path = tmp_file.name

            extracted_data = extract_with_gemini(tmp_path)
            df = pd.DataFrame([{key: extracted_data.get(key, np.nan) for key in feature_names}])
            os.remove(tmp_path)

        # --- CASE 2: Manual Input ---
        else:
            user_input = []
            for feature in feature_names:
                val = request.POST.get(feature)
                user_input.append(float(val) if val else np.nan)
            df = pd.DataFrame([user_input], columns=feature_names)

        # --- Predict Pipeline ---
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

        # --- SHAP Explanation ---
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

        # --- Human-readable reasoning (no numbers shown) ---
        reasoning = []
        if not risk_up.empty:
            for _, row in risk_up.iterrows():
                label_text = feature_labels.get(row["Feature"], row["Feature"])
                reasoning.append(f" {label_text} contributed to higher risk.")

        if not risk_down.empty:
            for _, row in risk_down.iterrows():
                label_text = feature_labels.get(row["Feature"], row["Feature"])
                reasoning.append(f" {label_text} contributed to lower risk.")

        if not reasoning:
            reasoning.append("No strong contributing factors were detected for this prediction.")

        return render(request, 'predict_result.html', {
            "prob": round(prob * 100, 2),
            "label": label,
            "reasoning": reasoning
        })
