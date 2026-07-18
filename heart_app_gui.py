"""
heart_app_gui.py
-----------------
A standalone desktop app (Tkinter, ships with Python — nothing extra to
install besides scikit-learn/joblib/pandas) for the Heart Health Risk
Predictor.

Run it with:
    python heart_app_gui.py

On first run it will automatically generate the synthetic training data
and train the model if heart_model.joblib doesn't exist yet, so this file
works standalone — no need to run the other scripts first.

DISCLAIMER: Educational demo only, trained on SYNTHETIC data. Not a
medical device. Not a diagnosis. Always consult a real doctor.
"""

import os
import subprocess
import sys
import tkinter as tk
from tkinter import ttk

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "heart_model.joblib")
DATA_PATH = os.path.join(HERE, "heart_data.csv")


def ensure_model_ready(status_callback=None):
    """Generate data / train model if they don't exist yet."""
    if not os.path.exists(DATA_PATH):
        if status_callback:
            status_callback("Generating training data...")
        subprocess.run([sys.executable, os.path.join(HERE, "generate_data.py")], cwd=HERE, check=True)
    if not os.path.exists(MODEL_PATH):
        if status_callback:
            status_callback("Training model (first run only)...")
        subprocess.run([sys.executable, os.path.join(HERE, "train_model.py")], cwd=HERE, check=True)


# ---------------------------------------------------------------- styling --
BG = "#EEF1F6"
PANEL = "#FFFFFF"
INK = "#152238"
INK_SOFT = "#4B5A72"
TEAL = "#0B6E4F"
TEAL_SOFT = "#E4F2EC"
GOLD = "#8A6A15"
GOLD_SOFT = "#FAF1DD"
RED = "#A5313C"
RED_SOFT = "#FBE7E9"
DEEP = "#0D1B2E"

FONT_H1 = ("Georgia", 20, "bold")
FONT_H2 = ("Georgia", 13, "bold")
FONT_BODY = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_MONO = ("Consolas", 10)
FONT_RISK = ("Georgia", 34, "bold")


class HeartApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Pulse Check — Heart Health Estimator")
        self.geometry("900x680")
        self.configure(bg=BG)
        self.minsize(820, 620)

        self.bundle = None
        self.vars = {}

        self._build_loading_screen()
        self.after(150, self._load_model)

    # ---------------------------------------------------------- loading --
    def _build_loading_screen(self):
        self.loading_frame = tk.Frame(self, bg=BG)
        self.loading_frame.pack(fill="both", expand=True)
        tk.Label(
            self.loading_frame, text="Pulse Check", font=FONT_H1, bg=BG, fg=INK
        ).pack(pady=(220, 6))
        self.status_label = tk.Label(
            self.loading_frame, text="Starting up...", font=FONT_BODY, bg=BG, fg=INK_SOFT
        )
        self.status_label.pack()

    def _set_status(self, text):
        self.status_label.config(text=text)
        self.update_idletasks()

    def _load_model(self):
        try:
            ensure_model_ready(self._set_status)
            self._set_status("Loading model...")
            self.bundle = joblib.load(MODEL_PATH)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Error: {exc}")
            return
        self.loading_frame.destroy()
        self._build_main_ui()

    # ---------------------------------------------------------- main ui --
    def _build_main_ui(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=24, pady=(20, 10))
        tk.Label(header, text="Pulse Check", font=FONT_H1, bg=BG, fg=INK).pack(anchor="w")
        tk.Label(
            header,
            text="Adjust the profile below and click Calculate to estimate heart-disease risk.",
            font=FONT_SMALL, bg=BG, fg=INK_SOFT,
        ).pack(anchor="w")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 10))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # ---- scrollable left panel (inputs) ----
        left_container = tk.Frame(body, bg=BG)
        left_container.grid(row=0, column=0, sticky="nsew", padx=(0, 16))

        canvas = tk.Canvas(left_container, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas, bg=BG)
        scroll_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)

        self._build_inputs(scroll_frame)

        # ---- right panel (result) ----
        right = tk.Frame(body, bg=DEEP, padx=20, pady=20)
        right.grid(row=0, column=1, sticky="nsew")
        self._build_result_panel(right)

        # ---- footer disclaimer ----
        disclaimer = tk.Label(
            self,
            text=(
                "Not a medical device. Trained on synthetic data for educational use only. "
                "This is not a diagnosis — please consult a licensed healthcare professional."
            ),
            font=FONT_SMALL, bg=TEAL_SOFT, fg=TEAL, wraplength=850, justify="left",
            padx=14, pady=10,
        )
        disclaimer.pack(fill="x", padx=24, pady=(0, 18))

        self._calculate()  # initial calculation with defaults

    # ------------------------------------------------------------ inputs --
    def _section(self, parent, num, title, sub):
        card = tk.Frame(parent, bg=PANEL, highlightbackground="#D7DCE6", highlightthickness=1)
        card.pack(fill="x", pady=(0, 14), ipady=6)
        head = tk.Frame(card, bg=PANEL)
        head.pack(fill="x", padx=18, pady=(14, 2))
        tk.Label(head, text=num, font=FONT_MONO, bg=PANEL, fg=TEAL).pack(side="left", padx=(0, 8))
        tk.Label(head, text=title, font=FONT_H2, bg=PANEL, fg=INK).pack(side="left")
        tk.Label(card, text=sub, font=FONT_SMALL, bg=PANEL, fg=INK_SOFT).pack(
            anchor="w", padx=18, pady=(0, 8)
        )
        inner = tk.Frame(card, bg=PANEL)
        inner.pack(fill="x", padx=18, pady=(0, 6))
        return inner

    def _slider(self, parent, key, label, lo, hi, default, resolution=1, unit=""):
        var = tk.DoubleVar(value=default)
        self.vars[key] = var
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=6)
        top = tk.Frame(row, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text=label, font=FONT_BODY, bg=PANEL, fg=INK).pack(side="left")
        val_lbl = tk.Label(top, text=f"{default}{unit}", font=FONT_MONO, bg=PANEL, fg=TEAL)
        val_lbl.pack(side="right")

        def on_change(_evt=None):
            v = var.get()
            v = round(v, 1) if resolution < 1 else int(v)
            val_lbl.config(text=f"{v}{unit}")
            self._calculate_debounced()

        scale = tk.Scale(
            row, from_=lo, to=hi, orient="horizontal", variable=var, resolution=resolution,
            showvalue=False, bg=PANEL, troughcolor="#D7DCE6", highlightthickness=0,
            fg=TEAL, activebackground=TEAL, sliderrelief="flat", command=lambda e: on_change(),
        )
        scale.pack(fill="x")
        return var

    def _dropdown(self, parent, key, label, options, default_index=0):
        var = tk.StringVar(value=options[default_index][0])
        self.vars[key] = var
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=6)
        tk.Label(row, text=label, font=FONT_BODY, bg=PANEL, fg=INK).pack(anchor="w")
        combo = ttk.Combobox(
            row, values=[o[0] for o in options], state="readonly", font=FONT_BODY
        )
        combo.current(default_index)
        combo.pack(fill="x", pady=(4, 0))
        combo.bind("<<ComboboxSelected>>", lambda e: self._calculate_debounced())
        self._dropdown_maps = getattr(self, "_dropdown_maps", {})
        self._dropdown_maps[key] = {o[0]: o[1] for o in options}
        self._dropdown_widgets = getattr(self, "_dropdown_widgets", {})
        self._dropdown_widgets[key] = combo
        return combo

    def _toggle(self, parent, key, label, default=False):
        var = tk.BooleanVar(value=default)
        self.vars[key] = var
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=4)
        tk.Label(row, text=label, font=FONT_BODY, bg=PANEL, fg=INK).pack(side="left")
        chk = tk.Checkbutton(
            row, variable=var, bg=PANEL, activebackground=PANEL,
            command=self._calculate_debounced,
        )
        chk.pack(side="right")
        return var

    def _build_inputs(self, parent):
        s1 = self._section(parent, "01", "Demographics", "Basic profile")
        self._slider(s1, "age", "Age", 28, 85, 54)
        self._dropdown(s1, "sex", "Sex", [("Male", 1), ("Female", 0)])
        self._slider(s1, "bmi", "BMI", 16, 45, 26, resolution=0.1)

        s2 = self._section(parent, "02", "Vitals & labs", "Blood pressure, cholesterol, blood sugar")
        self._slider(s2, "resting_bp", "Resting blood pressure", 90, 200, 130, unit=" mmHg")
        self._slider(s2, "cholesterol", "Cholesterol", 120, 400, 220, unit=" mg/dl")
        self._toggle(s2, "fasting_blood_sugar", "Fasting blood sugar > 120 mg/dl")

        s3 = self._section(parent, "03", "Cardiac test results", "Chest pain, ECG, exercise stress test")
        self._dropdown(s3, "chest_pain_type", "Chest pain type", [
            ("Typical angina", 0), ("Atypical angina", 1),
            ("Non-anginal pain", 2), ("Asymptomatic", 3)], default_index=3)
        self._dropdown(s3, "resting_ecg", "Resting ECG", [
            ("Normal", 0), ("ST-T abnormality", 1), ("LV hypertrophy", 2)])
        self._slider(s3, "max_heart_rate", "Max heart rate achieved", 70, 210, 150, unit=" bpm")
        self._slider(s3, "oldpeak", "ST depression (oldpeak)", 0, 6.2, 1.0, resolution=0.1)
        self._dropdown(s3, "slope", "ST segment slope", [
            ("Downsloping", 0), ("Flat", 1), ("Upsloping", 2)], default_index=1)
        self._dropdown(s3, "n_major_vessels", "Major vessels colored", [
            ("0", 0), ("1", 1), ("2", 2), ("3", 3)])
        self._dropdown(s3, "thalassemia", "Thalassemia result", [
            ("Normal", 2), ("Fixed defect", 1), ("Reversible defect", 3)])
        self._toggle(s3, "exercise_angina", "Exercise-induced angina")

        s4 = self._section(parent, "04", "Lifestyle & history", "Habits and family background")
        self._toggle(s4, "smoker", "Current smoker")
        self._toggle(s4, "diabetes", "Diabetes")
        self._toggle(s4, "family_history", "Family history of heart disease")
        self._toggle(s4, "physically_active", "Regularly physically active", default=True)

        btn = tk.Button(
            parent, text="Calculate Risk", font=("Segoe UI", 11, "bold"),
            bg=TEAL, fg="white", activebackground="#0a5c42", relief="flat",
            padx=16, pady=10, command=self._calculate, cursor="hand2",
        )
        btn.pack(fill="x", pady=(6, 20))

    # ------------------------------------------------------------ result --
    def _build_result_panel(self, right):
        tk.Label(
            right, text="ESTIMATED RISK", font=("Consolas", 10), bg=DEEP, fg="#7FA99B"
        ).pack(anchor="w")
        self.risk_number = tk.Label(right, text="—%", font=FONT_RISK, bg=DEEP, fg="white")
        self.risk_number.pack(anchor="w", pady=(4, 4))
        self.risk_badge = tk.Label(
            right, text="Calculating...", font=("Segoe UI", 10, "bold"),
            bg=TEAL_SOFT, fg=TEAL, padx=12, pady=4,
        )
        self.risk_badge.pack(anchor="w", pady=(0, 16))

        self.risk_desc = tk.Label(
            right, text="", font=FONT_SMALL, bg=DEEP, fg="#C3CBDA",
            wraplength=280, justify="left",
        )
        self.risk_desc.pack(anchor="w", pady=(0, 18))

        tk.Frame(right, bg="#2a3a52", height=1).pack(fill="x", pady=(0, 14))
        tk.Label(
            right, text="TOP CONTRIBUTING FACTORS", font=("Consolas", 9), bg=DEEP, fg="#8FA0BD"
        ).pack(anchor="w", pady=(0, 8))
        self.factor_frame = tk.Frame(right, bg=DEEP)
        self.factor_frame.pack(fill="x")

    def _get_raw_values(self):
        raw = {}
        for key, var in self.vars.items():
            if isinstance(var, tk.BooleanVar):
                raw[key] = 1 if var.get() else 0
            elif isinstance(var, tk.StringVar):
                raw[key] = self._dropdown_maps[key][var.get()]
            else:
                raw[key] = var.get()
        return raw

    def _calculate_debounced(self):
        if hasattr(self, "_debounce_job"):
            self.after_cancel(self._debounce_job)
        self._debounce_job = self.after(200, self._calculate)

    def _calculate(self):
        if self.bundle is None:
            return
        raw = self._get_raw_values()
        pipeline, features = self.bundle["pipeline"], self.bundle["features"]
        row = pd.DataFrame([{f: raw[f] for f in features}])
        prob = pipeline.predict_proba(row)[0, 1]

        self.risk_number.config(text=f"{prob*100:.1f}%")

        if prob < 0.20:
            name, bg, fg = "Low risk", TEAL_SOFT, TEAL
            desc = "Profile shows few active risk factors. Keep up healthy habits and routine checkups."
        elif prob < 0.50:
            name, bg, fg = "Moderate risk", GOLD_SOFT, GOLD
            desc = "A few factors are pushing risk upward. Worth discussing with a doctor at your next visit."
        elif prob < 0.75:
            name, bg, fg = "High risk", RED_SOFT, RED
            desc = "Several risk factors are compounding. A clinical evaluation is strongly advised."
        else:
            name, bg, fg = "Very high risk", "#F6D9DC", "#8F1F2A"
            desc = "Multiple significant risk factors present. Please seek a professional cardiac evaluation."

        self.risk_badge.config(text=name, bg=bg, fg=fg)
        self.risk_desc.config(text=desc)

        # Feature-importance-ish contributions (uses model coefficients if available)
        for w in self.factor_frame.winfo_children():
            w.destroy()

        contributions = self._estimate_contributions(raw)
        for label, val in contributions[:4]:
            row_f = tk.Frame(self.factor_frame, bg=DEEP)
            row_f.pack(fill="x", pady=3)
            tk.Label(row_f, text=label, font=FONT_SMALL, bg=DEEP, fg="#DBE1EC").pack(side="left")
            tk.Label(
                row_f, text=f"+{val:.2f}", font=("Consolas", 9, "bold"), bg=DEEP, fg="white"
            ).pack(side="right")

    def _estimate_contributions(self, v):
        # Same qualitative weighting used to build the synthetic training data,
        # shown here as an explainability aid (not the literal trained coefficients).
        contribs = [
            ("Age", 0.045 * v["age"]),
            ("Sex (male)", 0.55 * v["sex"]),
            ("Typical angina", 0.9 * (1 if v["chest_pain_type"] == 0 else 0)),
            ("Blood pressure", 0.015 * (v["resting_bp"] - 120)),
            ("Cholesterol", 0.008 * (v["cholesterol"] - 200)),
            ("Fasting blood sugar", 0.5 * v["fasting_blood_sugar"]),
            ("Abnormal resting ECG", 0.35 * (1 if v["resting_ecg"] > 0 else 0)),
            ("Exercise angina", 0.85 * v["exercise_angina"]),
            ("ST depression", 0.32 * v["oldpeak"]),
            ("Downsloping ST", 0.4 * (1 if v["slope"] == 0 else 0)),
            ("Major vessels", 0.55 * v["n_major_vessels"]),
            ("Reversible defect", 0.5 * (1 if v["thalassemia"] == 3 else 0)),
            ("Smoking", 0.6 * v["smoker"]),
            ("Diabetes", 0.7 * v["diabetes"]),
            ("Family history", 0.5 * v["family_history"]),
            ("BMI", 0.04 * (v["bmi"] - 25)),
        ]
        contribs = [c for c in contribs if c[1] > 0.02]
        contribs.sort(key=lambda c: c[1], reverse=True)
        return contribs


if __name__ == "__main__":
    app = HeartApp()
    app.mainloop()
