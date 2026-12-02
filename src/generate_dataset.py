"""
generate_dataset.py
Generates a realistic, reproducible Medical Insurance Cost Prediction dataset (2,500 records)
with demographic, lifestyle, and clinical risk factors for ML Regression modeling.
"""

import os
import numpy as np
import pandas as pd


def generate_medical_insurance_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 65, size=n_samples)
    sex = rng.choice(["male", "female"], size=n_samples, p=[0.505, 0.495])
    bmi = np.round(np.clip(rng.normal(30.2, 6.1, size=n_samples), 16.0, 49.5), 1)
    children = rng.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=[0.42, 0.24, 0.18, 0.11, 0.03, 0.02])
    smoker = rng.choice(["no", "yes"], size=n_samples, p=[0.79, 0.21])
    region = rng.choice(
        ["northeast", "northwest", "southeast", "southwest"],
        size=n_samples,
        p=[0.24, 0.24, 0.28, 0.24],
    )

    # Clinical & lifestyle features correlated realistically with age and BMI
    bp_prob_hyper = np.clip(0.06 + 0.006 * (age - 18) + 0.012 * np.maximum(bmi - 27, 0), 0.05, 0.72)
    bp_prob_elev = np.clip(0.22 + 0.002 * (age - 18), 0.15, 0.35)
    u_bp = rng.random(n_samples)
    blood_pressure = np.where(
        u_bp < bp_prob_hyper,
        "hypertension",
        np.where(u_bp < np.minimum(bp_prob_hyper + bp_prob_elev, 0.95), "elevated", "normal"),
    )

    diab_prob = np.clip(0.03 + 0.004 * (age - 18) + 0.015 * np.maximum(bmi - 28, 0), 0.02, 0.55)
    diabetic = np.where(rng.random(n_samples) < diab_prob, "yes", "no")

    exercise_frequency = rng.choice(
        ["none", "low", "moderate", "high"],
        size=n_samples,
        p=[0.22, 0.31, 0.32, 0.15],
    )

    claim_lambda = (
        0.35
        + 0.018 * (age - 18)
        + 0.65 * (smoker == "yes")
        + 0.50 * (diabetic == "yes")
        + 0.35 * (blood_pressure == "hypertension")
    )
    claim_history = np.clip(rng.poisson(claim_lambda), 0, 5)

    # Actuarial pricing model with realistic non-linear & interaction effects
    base_cost = 1850.0
    age_effect = 175.0 * age + 2.85 * (age ** 2)
    bmi_effect = 140.0 * np.maximum(bmi - 22.0, 0.0) + 14.5 * np.maximum(bmi - 30.0, 0.0) ** 2
    children_effect = 540.0 * children

    smoker_flag = (smoker == "yes").astype(float)
    obese_flag = (bmi >= 30.0).astype(float)
    smoker_effect = (
        13800.0 * smoker_flag
        + 14500.0 * smoker_flag * obese_flag
        + 110.0 * smoker_flag * np.maximum(age - 30, 0)
    )

    bp_map = {"normal": 0.0, "elevated": 950.0, "hypertension": 2900.0}
    bp_effect = np.array([bp_map[b] for b in blood_pressure])

    diabetic_flag = (diabetic == "yes").astype(float)
    diabetic_effect = 3600.0 * diabetic_flag + 1850.0 * diabetic_flag * (blood_pressure == "hypertension")

    ex_map = {"none": 1350.0, "low": 450.0, "moderate": -450.0, "high": -1150.0}
    exercise_effect = np.array([ex_map[e] for e in exercise_frequency])

    claim_effect = 1450.0 * claim_history + 180.0 * (claim_history ** 2)

    region_map = {"northeast": 680.0, "northwest": 210.0, "southeast": -280.0, "southwest": -420.0}
    region_effect = np.array([region_map[r] for r in region])

    sex_effect = np.where(sex == "male", 220.0, 0.0)

    expected_charges = (
        base_cost
        + age_effect
        + bmi_effect
        + children_effect
        + smoker_effect
        + bp_effect
        + diabetic_effect
        + exercise_effect
        + claim_effect
        + region_effect
        + sex_effect
    )

    # Realistic heteroscedastic actuarial noise (~4-5% CV so nonlinear ML reaches ~97-98% R2)
    noise = rng.normal(0.0, 750.0 + 0.032 * expected_charges)
    charges = np.round(np.clip(expected_charges + noise, 1200.0, 75000.0), 2)

    df = pd.DataFrame(
        {
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region,
            "blood_pressure": blood_pressure,
            "diabetic": diabetic,
            "exercise_frequency": exercise_frequency,
            "claim_history": claim_history,
            "charges": charges,
        }
    )
    return df


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, "medical_insurance.csv")

    df = generate_medical_insurance_dataset(n_samples=2500, seed=42)
    df.to_csv(out_path, index=False)

    print(f"Dataset saved to: {out_path}")
    print(f"Shape: {df.shape}")
    print("\nMissing values:\n", df.isnull().sum().to_dict())
    print("\nTarget (charges) summary:")
    print(df["charges"].describe().round(2))
    print("\nSmoker breakdown (mean charges):")
    print(df.groupby("smoker")["charges"].agg(["count", "mean", "median"]).round(2))


if __name__ == "__main__":
    main()
