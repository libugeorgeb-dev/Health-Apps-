# Heart Health Risk Predictor

A small Python machine-learning project that estimates a person's heart
disease risk from common clinical risk factors (age, blood pressure,
cholesterol, exercise tolerance, etc.).

**⚠️ Important:** This is an educational demo. The model is trained on
**synthetic data** generated to mimic real-world clinical relationships —
it is *not* real patient data and this tool is *not* a medical device.
Never use it to make actual health decisions. Always consult a doctor.

## What's included

| File | Purpose |
|---|---|
| `generate_data.py` | Creates `heart_data.csv`, a synthetic dataset of 4,000 patient profiles with a realistic risk model baked in. |
| `train_model.py` | Trains and compares a Logistic Regression and a Random Forest classifier, keeps the better one, and saves it to `heart_model.joblib`. |
| `predict.py` | Command-line tool to get a risk prediction for one person, either interactively or via flags. |
| `heart_health_app.html` | A friendlier, visual, browser-based version of the same risk calculator (client-side, no install needed). |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Generate the synthetic training data
python generate_data.py

# 2. Train the model (prints accuracy / ROC-AUC for both candidate models)
python train_model.py

# 3a. Get a prediction interactively
python predict.py --interactive

# 3b. ...or pass every value as a flag
python predict.py --age 58 --sex 1 --chest_pain_type 0 --resting_bp 150 \
  --cholesterol 280 --fasting_blood_sugar 1 --resting_ecg 1 \
  --max_heart_rate 120 --exercise_angina 1 --oldpeak 2.3 --slope 0 \
  --n_major_vessels 2 --thalassemia 3 --smoker 1 --diabetes 0 \
  --family_history 1 --bmi 29.5 --physically_active 0
```

Or just open `heart_health_app.html` in a browser for a point-and-click
version with sliders — no Python required.

## Inputs the model uses

- Age, sex
- Chest pain type
- Resting blood pressure, cholesterol
- Fasting blood sugar, resting ECG result
- Max heart rate, exercise-induced angina, ST depression (oldpeak), ST slope
- Number of major vessels, thalassemia result
- Smoking, diabetes, family history, BMI, physical activity

## Swapping in real data

If you want to move beyond the synthetic demo, replace `heart_data.csv`
with a real, ethically-sourced, properly licensed clinical dataset that has
the same column names (or update `FEATURES` in `train_model.py`), then
re-run `train_model.py`. Any real deployment should be validated by
medical professionals before being used for anything beyond education.

## Desktop app (recommended — easiest to use)

```bash
python heart_app_gui.py
```

This opens a real desktop window (built with Tkinter, included with Python
— no extra install) with sliders and toggles for every risk factor and a
live-updating risk panel. On first run it will automatically generate the
training data and train the model for you if they don't exist yet, so this
one file is all you need to get started.
