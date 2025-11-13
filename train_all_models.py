"""
Heart Disease Prediction — Final Training Script (with SMOTENC + XGBoost + ANN)
-------------------------------------------------------------------------------
Adds SMOTENC for class balancing, trains 8 models, calculates ROC-AUC,
runs cross-validation, and saves best-performing model.
"""

import pandas as pd
import numpy as np
import joblib
from statistics import mean, stdev
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

from imblearn.over_sampling import SMOTENC

from xgboost import XGBClassifier
from scikeras.wrappers import KerasClassifier
from tensorflow import keras


# ---------- DATA HANDLING ----------
def load_and_clean_data(path: str):
    df = pd.read_csv(path)
    df.drop_duplicates(inplace=True)

    target_col = "target"
    X = df.drop(columns=[target_col])
    y = df[target_col]

    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    joblib.dump(imputer, "imputer.joblib")

    print("Imputer saved as 'imputer.joblib'")
    return X_imputed, y


def preprocess_data(X, y):
    """Train-test split FIRST (to avoid SMOTE data leakage)."""
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )


# ---------- ANN ----------
def build_ann_model(input_dim: int):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ---------- METRICS ----------
def evaluate_model(name, model, X_test, y_test):
    if hasattr(model, "predict_proba"):
        y_pred_prob = model.predict_proba(X_test)[:, 1]
    else:
        pred = model.predict(X_test)
        y_pred_prob = pred if pred.ndim == 1 else pred[:, 0]

    y_pred = np.round(y_pred_prob)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_pred_prob)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred, digits=3))

    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc
    }


# ---------- MAIN ----------
def main():
    data_path = "heart_combined.csv"
    X, y = load_and_clean_data(data_path)

    X_train, X_test, y_train, y_test = preprocess_data(X, y)

    # ---------- SMOTENC ----------
    categorical_features = [1,2,5,6,8,10,11,12]  # sex, cp, fbs, restecg, exang, slope, ca, thal

    smote = SMOTENC(categorical_features=categorical_features, random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print(f"SMOTENC applied: Train size before = {len(X_train)}, after = {len(X_train_res)}")

    # ---------- SCALING ----------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, "scaler.joblib")

    # ---------- MODELS ----------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(kernel="linear", probability=True),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42
        ),
        "Keras ANN": KerasClassifier(
            model=build_ann_model,
            model__input_dim=X_train_scaled.shape[1],
            epochs=80,
            batch_size=16,
            verbose=0
        )
    }

    print("\nTraining models...\n")
    results = []

    for name, model in models.items():
        model.fit(X_train_scaled, y_train_res)
        metrics = evaluate_model(name, model, X_test_scaled, y_test)
        results.append(metrics)

    # ---------- WEIGHTED VOTING ----------
    print("\nTraining Weighted Voting Ensemble...")

    ensemble_estimators = [
        ("xgb", models["XGBoost"]),
        ("rf", models["Random Forest"]),
        ("svm", models["Support Vector Machine"]),
        ("lr", models["Logistic Regression"]),
        ("nb", models["Naive Bayes"])
    ]

    ensemble_weights = [5, 4, 3, 2, 2]

    voting_clf = VotingClassifier(
        estimators=ensemble_estimators,
        voting="soft",
        weights=ensemble_weights
    )

    voting_clf.fit(X_train_scaled, y_train_res)
    ensemble_metrics = evaluate_model("Weighted Voting Ensemble", voting_clf, X_test_scaled, y_test)
    results.append(ensemble_metrics)

    # ---------- SUMMARY ----------
    results_df = pd.DataFrame(results)
    results_df.sort_values(by="ROC-AUC", ascending=False, inplace=True)

    print("\nModel Performance Summary:")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_model = voting_clf if "Voting" in best_model_name else models[best_model_name]

    # 5-FOLD CV (using AUC now)
    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring="roc_auc")
    print(f"\n5-Fold CV ROC-AUC: {mean(cv_scores):.3f} ± {stdev(cv_scores):.3f}")

    joblib.dump(best_model, "best_heart_model.joblib")

    print(f"\nBest Model: {best_model_name}")
    print("Model saved as 'best_heart_model.joblib'")
    print("Scaler saved as 'scaler.joblib'")


if __name__ == "__main__":
    main()
