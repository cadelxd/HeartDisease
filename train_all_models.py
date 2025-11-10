"""
Heart Disease Prediction — Final Training Script (with XGBoost + ANN)
--------------------------------------------------------------------
Trains 8 ML models including XGBoost and ANN, evaluates performance,
runs cross-validation, and saves the best-performing model, scaler, and imputer.
"""

import pandas as pd
import numpy as np
import joblib
from statistics import mean, stdev
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from scikeras.wrappers import KerasClassifier
from tensorflow import keras


# ---------- Data Handling ----------
def load_and_clean_data(path: str):
    """Load dataset, clean it, impute missing values (features only), and return X, y."""
    df = pd.read_csv(path)
    df.drop_duplicates(inplace=True)

    # Identify target column
    target_col = "target" if "target" in df.columns else df.columns[-1]

    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Fit imputer only on features (not the target)
    imputer = SimpleImputer(strategy="median")
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    # Save the imputer for later use in prediction
    joblib.dump(imputer, "imputer.joblib")
    print("Imputer saved as 'imputer.joblib'")

    return X_imputed, y


def preprocess_data(X, y):
    """Split data and apply standard scaling."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ---------- ANN ----------
def build_ann_model(input_dim: int):
    """Build and compile a simple Keras ANN model."""
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ---------- Evaluation ----------
def evaluate_model(name, model, X_test, y_test):
    """Evaluate model performance and return key metrics."""
    y_pred = model.predict(X_test)
    if hasattr(y_pred, "ravel"):
        y_pred = y_pred.ravel()
    y_pred = np.round(y_pred).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n{name}")
    print(classification_report(y_test, y_pred, digits=3))

    return {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}


# ---------- Main ----------
def main():
    data_path = "heart.csv"
    X, y = load_and_clean_data(data_path)
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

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
            eval_metric='logloss',
            random_state=42
        ),
        "Keras ANN": KerasClassifier(
            model=build_ann_model,
            model__input_dim=X_train.shape[1],
            epochs=100,
            batch_size=16,
            verbose=0
        )
    }

    print("Training models...\n")
    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)

    # Weighted Voting Ensemble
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
        voting='soft',
        weights=ensemble_weights
    )
    voting_clf.fit(X_train, y_train)
    ensemble_metrics = evaluate_model("Weighted Voting Ensemble", voting_clf, X_test, y_test)
    results.append(ensemble_metrics)

    # Summary
    results_df = pd.DataFrame(results)
    results_df.sort_values(by="Accuracy", ascending=False, inplace=True)
    print("\nModel Performance Summary:")
    print(results_df.to_string(index=False))

    # Cross-validation on best model
    best_model_name = results_df.iloc[0]["Model"]
    best_model = voting_clf if "Voting" in best_model_name else models[best_model_name]

    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='accuracy')
    print(f"\n5-Fold CV Accuracy: {mean(cv_scores):.3f} ± {stdev(cv_scores):.3f}")

    # Save model and scaler
    joblib.dump(best_model, "best_heart_model.joblib")
    joblib.dump(scaler, "scaler.joblib")

    print(f"\nBest Model: {best_model_name}")
    print("Model saved as 'best_heart_model.joblib'")
    print("Scaler saved as 'scaler.joblib'")


if __name__ == "__main__":
    main()
