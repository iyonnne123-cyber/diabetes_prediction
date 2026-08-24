"""
Diabetes Risk Prediction — Application
========================================
Assignment 01: Intelligent System Development

This script realizes the "Application" and "System Demonstration" requirements
(Sections 19-20 of the notebook) as a standalone, runnable program.

Pipeline implemented:
    User / Environment -> Input -> Feature Representation -> ML Model -> Prediction -> Output

Usage:
    python app.py
"""

import joblib
import pandas as pd

MODEL_PATH = "diabetes_model.joblib"


def load_system(model_path: str = MODEL_PATH):
    """Load the trained model and the feature schema it expects."""
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["features"]


def predict_diabetes_risk(model, feature_columns, patient: dict) -> dict:
    """
    Convert a raw patient record (dict) into the same feature representation
    used during training, then produce a prediction and probability.

    Expected keys in `patient`:
        age (float), hypertension (0/1), heart_disease (0/1),
        bmi (float), HbA1c_level (float), blood_glucose_level (float)
    """
    missing = [c for c in feature_columns if c not in patient]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    row = pd.DataFrame([{col: patient[col] for col in feature_columns}])
    pred = model.predict(row)[0]
    proba = model.predict_proba(row)[0][1]
    label = "Diabetic (risk flagged)" if pred == 1 else "Non-diabetic (low risk)"

    return {
        "prediction": int(pred),
        "probability_diabetic": round(float(proba), 4),
        "label": label,
    }


def main():
    model, feature_columns = load_system()
    print(f"Loaded model. Expected input features: {feature_columns}\n")

    demo_cases = [
        {
            "age": 25, "hypertension": 0, "heart_disease": 0,
            "bmi": 22.0, "HbA1c_level": 5.0, "blood_glucose_level": 90,
        },
        {
            "age": 62, "hypertension": 1, "heart_disease": 1,
            "bmi": 33.5, "HbA1c_level": 8.2, "blood_glucose_level": 210,
        },
        {
            "age": 45, "hypertension": 0, "heart_disease": 0,
            "bmi": 27.8, "HbA1c_level": 6.0, "blood_glucose_level": 135,
        },
    ]

    for i, case in enumerate(demo_cases, 1):
        result = predict_diabetes_risk(model, feature_columns, case)
        print(f"Case {i}: input = {case}")
        print(f"   -> Prediction: {result['label']} (P(diabetic) = {result['probability_diabetic']})\n")


if __name__ == "__main__":
    main()
