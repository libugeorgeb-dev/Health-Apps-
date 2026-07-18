"""
generate_data.py
-----------------
Creates a SYNTHETIC heart-health dataset (heart_data.csv) that mimics the
statistical relationships found in well-known clinical risk factors for
heart disease (age, blood pressure, cholesterol, blood sugar, exercise
tolerance, etc.).

This is NOT real patient data. It is generated from a probabilistic model
so the accompanying app has something realistic to train on. Swap this out
for a real, ethically-sourced clinical dataset if you want a production
tool.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 4000


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.normal(54, 9, n_samples).clip(28, 85)
    sex = rng.integers(0, 2, n_samples)  # 1 = male, 0 = female

    # Chest pain type: 0 typical angina, 1 atypical, 2 non-anginal, 3 asymptomatic
    chest_pain = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.15, 0.2, 0.3, 0.35])

    resting_bp = (110 + (age - 40) * 0.6 + rng.normal(0, 12, n_samples)).clip(90, 200)
    cholesterol = (180 + (age - 40) * 1.1 + rng.normal(0, 35, n_samples)).clip(120, 400)
    fasting_bs = (rng.random(n_samples) < (0.08 + (cholesterol > 260) * 0.15)).astype(int)

    resting_ecg = rng.choice([0, 1, 2], size=n_samples, p=[0.6, 0.25, 0.15])

    max_hr = (208 - 0.7 * age + rng.normal(0, 12, n_samples)).clip(70, 210)
    exercise_angina = (rng.random(n_samples) < (0.15 + (chest_pain == 0) * 0.25)).astype(int)

    oldpeak = rng.gamma(1.4, 0.9, n_samples).clip(0, 6.2)
    slope = rng.choice([0, 1, 2], size=n_samples, p=[0.15, 0.45, 0.4])

    n_major_vessels = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.55, 0.25, 0.13, 0.07])
    thalassemia = rng.choice([1, 2, 3], size=n_samples, p=[0.05, 0.55, 0.4])

    smoker = (rng.random(n_samples) < 0.28).astype(int)
    diabetes = (rng.random(n_samples) < 0.15 + fasting_bs * 0.2).astype(int)
    family_history = (rng.random(n_samples) < 0.22).astype(int)
    bmi = (26 + (age - 50) * 0.03 + rng.normal(0, 4, n_samples)).clip(16, 45)
    physically_active = (rng.random(n_samples) < 0.45).astype(int)

    # ---- Latent risk score (logistic combination of the factors above) ----
    z = (
        -6.2
        + 0.045 * age
        + 0.55 * sex
        + 0.9 * (chest_pain == 0)
        + 0.015 * (resting_bp - 120)
        + 0.008 * (cholesterol - 200)
        + 0.5 * fasting_bs
        + 0.35 * (resting_ecg > 0)
        - 0.02 * (max_hr - 150)
        + 0.85 * exercise_angina
        + 0.32 * oldpeak
        + 0.4 * (slope == 0)
        + 0.55 * n_major_vessels
        + 0.5 * (thalassemia == 3)
        + 0.6 * smoker
        + 0.7 * diabetes
        + 0.5 * family_history
        + 0.04 * (bmi - 25)
        - 0.35 * physically_active
        + rng.normal(0, 0.6, n_samples)  # noise
    )
    prob = 1 / (1 + np.exp(-z))
    target = (rng.random(n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "age": age.round(0).astype(int),
            "sex": sex,
            "chest_pain_type": chest_pain,
            "resting_bp": resting_bp.round(0).astype(int),
            "cholesterol": cholesterol.round(0).astype(int),
            "fasting_blood_sugar": fasting_bs,
            "resting_ecg": resting_ecg,
            "max_heart_rate": max_hr.round(0).astype(int),
            "exercise_angina": exercise_angina,
            "oldpeak": oldpeak.round(2),
            "slope": slope,
            "n_major_vessels": n_major_vessels,
            "thalassemia": thalassemia,
            "smoker": smoker,
            "diabetes": diabetes,
            "family_history": family_history,
            "bmi": bmi.round(1),
            "physically_active": physically_active,
            "target": target,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("heart_data.csv", index=False)
    print(f"Wrote {len(df)} rows to heart_data.csv")
    print(f"Positive (at-risk) rate: {df['target'].mean():.2%}")
