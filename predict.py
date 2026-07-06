"""
predict.py — The middleman between the web server and the ML model.

How it works:
  1. A user clicks "Predict" on the frontend.
  2. The Express server catches that request and spawns this script.
  3. Express passes the input data as a JSON string to this script.
  4. This script loads our saved model, makes the prediction, and prints JSON back.
  
I did this so I could write the web layer in Node.js (which I'm good at) 
and keep the ML layer entirely in Python (where ML belongs).
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd

from utils import FEATURE_COLUMNS, COLUMNS_TO_SCALE, apply_scaler

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"


def get_risk_reasons(features: dict) -> list[str]:
    """
    Rule-based explanation layer that maps dominant feature values to
    human-readable fraud risk factors.

    This is transparent model explainability — important in regulated
    industries like banking where decisions must be explainable to customers.
    """
    reasons = []

    if features["avg_amount_ratio"] > 10:
        reasons.append(f"Transaction amount is {features['avg_amount_ratio']:.1f}x above customer average")

    if features["distance_from_home"] > 150 and features["time_since_last_trans"] < 15:
        reasons.append(
            f"Physically impossible: {features['distance_from_home']:.0f} miles from home "
            f"but last transaction was only {features['time_since_last_trans']:.0f} min ago"
        )
    elif features["distance_from_home"] > 200:
        reasons.append(f"Transaction originated {features['distance_from_home']:.0f} miles from home")

    if features["declined_last_24h"] >= 2:
        reasons.append(f"{int(features['declined_last_24h'])} declined transactions in past 24 hours (card testing pattern)")

    if features["foreign_transaction"] == 1:
        reasons.append("Transaction flagged as foreign / out-of-country")

    if features["online_transaction"] == 1 and features["avg_amount_ratio"] > 5:
        reasons.append("High-value card-not-present (online) transaction")

    if features["transaction_amount"] > 2000:
        reasons.append(f"Unusually large transaction amount (₹{features['transaction_amount']:.2f})")

    return reasons if reasons else ["Transaction profile within normal parameters"]


def get_confidence(probability: float) -> str:
    """
    Translate raw model probability into a human-readable confidence tier.
    Probabilities near 0.5 mean the model is uncertain — shown as Low confidence.
    """
    distance_from_boundary = abs(probability - 0.5)
    if distance_from_boundary > 0.35:
        return "High"
    elif distance_from_boundary > 0.15:
        return "Medium"
    else:
        return "Low"


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No input provided"}))
        sys.exit(1)

    try:
        features = json.loads(sys.argv[1])
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"Invalid JSON: {e}"}))
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Build a single-row DataFrame with features in the correct order
    input_df = pd.DataFrame([features], columns=FEATURE_COLUMNS)

    # Apply the same scaler that was fit during training
    input_scaled = apply_scaler(input_df, scaler)

    fraud_probability = float(model.predict_proba(input_scaled)[0][1])
    is_fraud = fraud_probability >= 0.5
    reasons = get_risk_reasons(features)
    confidence = get_confidence(fraud_probability)

    result = {
        "is_fraud": bool(is_fraud),
        "risk_percent": round(fraud_probability * 100, 1),
        "confidence": confidence,
        "verdict": "FRAUD" if is_fraud else "GENUINE",
        "reasons": reasons,
    }

    print(json.dumps(result))


if __name__ == "__main__":
    main()
