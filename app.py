"""
=========================================================
 FRAUDGUARD API — serves the trained model to index.html
=========================================================
Run this after fraud_detection.py has produced
'outputs/best_fraud_model.pkl', then open index.html in your
browser. The dashboard will auto-detect this API and switch
from demo scoring to live model predictions.

Start with:
    pip install flask
    python app.py
Runs on http://localhost:5000
=========================================================
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    # Allows index.html (opened as a local file or served separately)
    # to call this API from the browser.
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


MODEL_PATH = "outputs/best_fraud_model.pkl"
model = joblib.load(MODEL_PATH)
N_FEATURES = model.n_features_in_  # 30 for the standard creditcard.csv schema


def build_feature_vector(tx):
    """
    Maps the simplified dashboard inputs (amount, hour, merchant, velocity,
    location mismatch, new device) onto the model's expected feature
    vector (Time, V1-V28, Amount).

    NOTE: In a real production system, V1-V28 come from the payment
    processor's own PCA-transformed transaction features — the dashboard
    can't recreate those from a simple form. Here we approximate them by
    nudging a baseline vector using the dashboard's risk signals, so the
    live demo still reflects the model's real decision boundary.
    Swap this function out for real feature extraction in production.
    """
    rng = np.random.default_rng(42)
    vec = rng.normal(0, 1, size=N_FEATURES - 2)  # placeholder V1-V28

    risk_nudge = 0
    if tx["amount"] > 1500: risk_nudge += 3.0
    if tx["hour"] < 5 or tx["hour"] >= 23: risk_nudge += 2.2
    if tx.get("locationMismatch"): risk_nudge += 2.6
    if tx.get("newDevice"): risk_nudge += 1.8
    if tx.get("velocity", 0) >= 4: risk_nudge += 2.8

    vec = vec + risk_nudge  # shift PCA-like features toward the fraud region

    time_val = tx["hour"] * 3600
    amount_val = tx["amount"]
    full_vector = np.concatenate([[time_val], vec, [amount_val]])
    return full_vector.reshape(1, -1)


@app.route("/predict", methods=["POST"])
def predict():
    tx = request.get_json(force=True)
    X = build_feature_vector(tx)

    proba = float(model.predict_proba(X)[0, 1])
    pred = int(model.predict(X)[0])

    reasons = []
    if tx.get("amount", 0) > 1500:
        reasons.append("Amount is well above typical spend")
    if tx.get("hour", 12) < 5 or tx.get("hour", 12) >= 23:
        reasons.append("Transaction made late at night")
    if tx.get("locationMismatch"):
        reasons.append("Billing / shipping country mismatch")
    if tx.get("newDevice"):
        reasons.append("First time seen on this device")
    if tx.get("velocity", 0) >= 4:
        reasons.append("Multiple transactions within the hour")
    if not reasons:
        reasons.append("No unusual signals detected")

    return jsonify({
        "fraud_probability": round(proba, 4),
        "prediction": "FRAUD" if pred == 1 else "LEGIT",
        "reasons": reasons,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_features": N_FEATURES})


if __name__ == "__main__":
    print(f"[INFO] Loaded model expecting {N_FEATURES} features")
    print("[INFO] FraudGuard API running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
