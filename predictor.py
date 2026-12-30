import os
import joblib
import pandas as pd

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

_model = None


def get_model():
    """Load and cache the trained scikit-learn pipeline once in memory."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at '{MODEL_PATH}'. Run 'python train.py' first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_churn(features: dict) -> dict:
    """Run churn prediction for a single customer feature dictionary."""
    model = get_model()
    input_df = pd.DataFrame([features])

    # Coerce TotalCharges in case a blank string or string number is passed
    if "TotalCharges" in input_df.columns:
        input_df["TotalCharges"] = pd.to_numeric(input_df["TotalCharges"], errors="coerce")

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    return {
        "churn_prediction": prediction,
        "churn_label": "Yes" if prediction == 1 else "No",
        "churn_probability": round(probability, 4),
    }
