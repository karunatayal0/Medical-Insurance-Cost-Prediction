"""
predict.py
Command-Line Interface (CLI) & Python API for predicting annual medical insurance cost
using the trained ML regression pipeline.
"""

import os
import pickle
import sys
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best_insurance_model.pkl")


def load_model_bundle(model_path: str = MODEL_PATH) -> dict:
    if os.path.exists(model_path):
        try:
            with open(model_path, "rb") as f:
                return pickle.load(f)
        except (ModuleNotFoundError, AttributeError, ValueError):
            # Handles cross-version NumPy 1.x / 2.x pickle differences transparently
            print("Detected Python/NumPy version difference in saved pickle; rebuilding model locally...")
    import train_model
    train_model.main()
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict_cost(patient_data: dict, bundle: dict | None = None) -> dict:
    if bundle is None:
        bundle = load_model_bundle()

    pipeline = bundle["pipeline"]
    df_in = pd.DataFrame([patient_data])
    pred_annual = float(max(1200.0, pipeline.predict(df_in)[0]))
    pred_monthly = pred_annual / 12.0

    risk_factors = []
    if patient_data["smoker"] == "yes":
        risk_factors.append("Active smoker (major premium multiplier)")
    if float(patient_data["bmi"]) >= 30.0:
        risk_factors.append(f"Obese BMI ({patient_data['bmi']})")
    elif float(patient_data["bmi"]) >= 25.0:
        risk_factors.append(f"Overweight BMI ({patient_data['bmi']})")
    if patient_data["blood_pressure"] == "hypertension":
        risk_factors.append("Hypertension")
    elif patient_data["blood_pressure"] == "elevated":
        risk_factors.append("Elevated blood pressure")
    if patient_data["diabetic"] == "yes":
        risk_factors.append("Diabetic condition")
    if int(patient_data["claim_history"]) >= 2:
        risk_factors.append(f"Multiple prior claims ({patient_data['claim_history']})")
    if patient_data["exercise_frequency"] == "high":
        risk_factors.append("High exercise frequency (wellness discount)")

    if pred_annual < 16000:
        risk_tier = "Low Risk"
    elif pred_annual < 32000:
        risk_tier = "Moderate Risk"
    else:
        risk_tier = "High Risk"

    return {
        "predicted_annual_usd": round(pred_annual, 2),
        "predicted_monthly_usd": round(pred_monthly, 2),
        "risk_tier": risk_tier,
        "risk_factors": risk_factors if risk_factors else ["Healthy baseline profile"],
        "model_used": bundle["best_model_name"],
        "model_test_r2_pct": bundle["metrics"]["test_accuracy_pct"],
    }


def run_demo():
    bundle = load_model_bundle()
    samples = [
        {
            "label": "Young Healthy Non-Smoker",
            "data": {
                "age": 24, "sex": "female", "bmi": 22.4, "children": 0,
                "smoker": "no", "region": "southwest", "blood_pressure": "normal",
                "diabetic": "no", "exercise_frequency": "high", "claim_history": 0,
            },
        },
        {
            "label": "Middle-Aged Moderate Profile",
            "data": {
                "age": 45, "sex": "male", "bmi": 28.5, "children": 2,
                "smoker": "no", "region": "northeast", "blood_pressure": "elevated",
                "diabetic": "no", "exercise_frequency": "moderate", "claim_history": 1,
            },
        },
        {
            "label": "High-Risk Obese Smoker with Comorbidities",
            "data": {
                "age": 54, "sex": "male", "bmi": 34.8, "children": 1,
                "smoker": "yes", "region": "southeast", "blood_pressure": "hypertension",
                "diabetic": "yes", "exercise_frequency": "none", "claim_history": 3,
            },
        },
    ]

    print(f"\nMedical Insurance Cost Predictor — Model: {bundle['best_model_name']} (Test R²: {bundle['metrics']['test_accuracy_pct']}%)")
    print("=" * 80)
    for s in samples:
        res = predict_cost(s["data"], bundle)
        print(f"\nProfile: {s['label']}")
        print(f"  Predicted Annual Cost : ${res['predicted_annual_usd']:,.2f} / year (${res['predicted_monthly_usd']:,.2f} / month)")
        print(f"  Risk Tier             : {res['risk_tier']}")
        print(f"  Key Drivers           : {', '.join(res['risk_factors'])}")
    print("=" * 80)


def run_interactive():
    bundle = load_model_bundle()
    print("\n--- Interactive Medical Insurance Cost Predictor ---")
    patient = {
        "age": int(input("Age (18-64) [e.g. 35]: ") or 35),
        "sex": (input("Sex (male/female) [male]: ") or "male").strip().lower(),
        "bmi": float(input("BMI (16.0-49.5) [e.g. 26.5]: ") or 26.5),
        "children": int(input("Number of children (0-5) [1]: ") or 1),
        "smoker": (input("Smoker? (yes/no) [no]: ") or "no").strip().lower(),
        "region": (input("Region (northeast/northwest/southeast/southwest) [northeast]: ") or "northeast").strip().lower(),
        "blood_pressure": (input("Blood Pressure (normal/elevated/hypertension) [normal]: ") or "normal").strip().lower(),
        "diabetic": (input("Diabetic? (yes/no) [no]: ") or "no").strip().lower(),
        "exercise_frequency": (input("Exercise (none/low/moderate/high) [moderate]: ") or "moderate").strip().lower(),
        "claim_history": int(input("Prior annual claims (0-5) [0]: ") or 0),
    }
    res = predict_cost(patient, bundle)
    print("\nPrediction Result:")
    print(f"  Estimated Annual Premium : ${res['predicted_annual_usd']:,.2f}")
    print(f"  Estimated Monthly Cost   : ${res['predicted_monthly_usd']:,.2f}")
    print(f"  Risk Classification      : {res['risk_tier']}")
    print(f"  Key Risk Drivers         : {', '.join(res['risk_factors'])}")


if __name__ == "__main__":
    if "--interactive" in sys.argv:
        run_interactive()
    else:
        run_demo()
