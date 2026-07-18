"""
predict.py
----------
Loads heart_model.joblib and predicts a heart-disease risk probability for
one person, either interactively (prompts you for each value) or via
command-line flags.

Examples:
    python predict.py --interactive
    python predict.py --age 58 --sex 1 --chest_pain_type 0 --resting_bp 150 \\
        --cholesterol 280 --fasting_blood_sugar 1 --resting_ecg 1 \\
        --max_heart_rate 120 --exercise_angina 1 --oldpeak 2.3 --slope 0 \\
        --n_major_vessels 2 --thalassemia 3 --smoker 1 --diabetes 0 \\
        --family_history 1 --bmi 29.5 --physically_active 0

DISCLAIMER: This tool uses a model trained on SYNTHETIC data and is for
educational / demonstration purposes only. It is NOT a medical device and
must never be used to make real health decisions. Always consult a
qualified healthcare professional.
"""

import argparse

import joblib
import pandas as pd

MODEL_PATH = "heart_model.joblib"

FIELD_HELP = {
    "age": "Age in years",
    "sex": "Sex (1 = male, 0 = female)",
    "chest_pain_type": "Chest pain type (0=typical angina, 1=atypical, 2=non-anginal, 3=asymptomatic)",
    "resting_bp": "Resting blood pressure (mm Hg)",
    "cholesterol": "Serum cholesterol (mg/dl)",
    "fasting_blood_sugar": "Fasting blood sugar > 120 mg/dl? (1 = yes, 0 = no)",
    "resting_ecg": "Resting ECG result (0=normal, 1=ST-T abnormality, 2=LV hypertrophy)",
    "max_heart_rate": "Maximum heart rate achieved during exercise",
    "exercise_angina": "Exercise-induced angina? (1 = yes, 0 = no)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of the peak exercise ST segment (0=downsloping, 1=flat, 2=upsloping)",
    "n_major_vessels": "Number of major vessels colored by fluoroscopy (0-3)",
    "thalassemia": "Thalassemia (1=fixed defect, 2=normal, 3=reversible defect)",
    "smoker": "Current smoker? (1 = yes, 0 = no)",
    "diabetes": "Has diabetes? (1 = yes, 0 = no)",
    "family_history": "Family history of heart disease? (1 = yes, 0 = no)",
    "bmi": "Body mass index",
    "physically_active": "Regularly physically active? (1 = yes, 0 = no)",
}


def prompt_for_inputs() -> dict:
    print("Answer the following questions (numbers only).\n")
    answers = {}
    for field, help_text in FIELD_HELP.items():
        while True:
            raw = input(f"{help_text}\n  {field} = ").strip()
            try:
                answers[field] = float(raw)
                break
            except ValueError:
                print("  Please enter a numeric value.")
    return answers


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict heart-health risk from clinical inputs.")
    parser.add_argument("--interactive", action="store_true", help="Prompt for each value interactively")
    for field, help_text in FIELD_HELP.items():
        parser.add_argument(f"--{field}", type=float, help=help_text)
    return parser


def risk_bucket(prob: float) -> str:
    if prob < 0.2:
        return "Low"
    if prob < 0.5:
        return "Moderate"
    if prob < 0.75:
        return "High"
    return "Very High"


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    bundle = joblib.load(MODEL_PATH)
    pipeline, features = bundle["pipeline"], bundle["features"]

    if args.interactive or not any(getattr(args, f) is not None for f in FIELD_HELP):
        values = prompt_for_inputs()
    else:
        missing = [f for f in FIELD_HELP if getattr(args, f) is None]
        if missing:
            parser.error(f"Missing required fields: {', '.join(missing)} (or use --interactive)")
        values = {f: getattr(args, f) for f in FIELD_HELP}

    row = pd.DataFrame([{f: values[f] for f in features}])
    prob = pipeline.predict_proba(row)[0, 1]
    bucket = risk_bucket(prob)

    print("\n" + "=" * 44)
    print(f" Estimated heart-disease risk: {prob:.1%}")
    print(f" Risk category: {bucket}")
    print("=" * 44)
    print(
        "\nThis estimate comes from a model trained on SYNTHETIC data and is "
        "for educational purposes only. It is not a diagnosis. Please talk "
        "to a doctor about your real heart health, especially if this "
        "result concerns you."
    )


if __name__ == "__main__":
    main()
