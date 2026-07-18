"""
train_model.py
---------------
Trains a heart-disease-risk classifier on heart_data.csv (see generate_data.py)
and saves the fitted pipeline (scaler + model) to heart_model.joblib.

Run:
    python generate_data.py
    python train_model.py
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_bp",
    "cholesterol",
    "fasting_blood_sugar",
    "resting_ecg",
    "max_heart_rate",
    "exercise_angina",
    "oldpeak",
    "slope",
    "n_major_vessels",
    "thalassemia",
    "smoker",
    "diabetes",
    "family_history",
    "bmi",
    "physically_active",
]
TARGET = "target"
DATA_PATH = "heart_data.csv"
MODEL_PATH = "heart_model.joblib"


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=6,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        ),
    }

    best_name, best_pipe, best_auc = None, None, -1
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)
        auc = roc_auc_score(y_test, probs)
        acc = accuracy_score(y_test, preds)
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.3f}   ROC-AUC: {auc:.3f}")
        print(classification_report(y_test, preds, target_names=["low_risk", "high_risk"]))
        if auc > best_auc:
            best_name, best_pipe, best_auc = name, pipe, auc

    print(f"\nBest model: {best_name} (ROC-AUC={best_auc:.3f})")
    joblib.dump({"pipeline": best_pipe, "features": FEATURES, "model_name": best_name}, MODEL_PATH)
    print(f"Saved trained pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
