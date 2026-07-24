"""
Fraud detection model — logistic regression
--------------------------------------------
Trains on data/credit_card_fraud_10k.csv, evaluates on a held-out test
split, and prints the fitted scaler + coefficients in the exact format
the frontend (frontend/fraud_risk_ledger.html) expects, so the two stay
in sync if you retrain on new data.

Usage:
    pip install pandas numpy scikit-learn
    python model/train_model.py
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
)

DATA_PATH = "data/credit_card_fraud_10k.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.25

NUMERIC_FEATURES = [
    "amount",
    "transaction_hour",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age",
]


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # Basic data-quality checks (fixes the notebook's silent df.duplicated())
    n_dupes = df.duplicated().sum()
    n_nulls = df.isna().sum().sum()
    print(f"Rows: {len(df):,} | Duplicate rows: {n_dupes} | Null cells: {n_nulls}")

    categories = sorted(df["merchant_category"].unique())
    for c in categories:
        df[f"cat_{c}"] = (df["merchant_category"] == c).astype(int)

    return df, categories


def build_features(df, categories):
    feature_cols = NUMERIC_FEATURES + [f"cat_{c}" for c in categories]
    X = df[feature_cols].values
    y = df["is_fraud"].values
    return X, y, feature_cols


def train_and_evaluate(X, y, feature_cols):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    )
    model.fit(X_train_s, y_train)

    probs = model.predict_proba(X_test_s)[:, 1]
    preds = model.predict(X_test_s)

    print("\n--- Held-out test performance ---")
    print(f"AUC-ROC: {roc_auc_score(y_test, probs):.4f}")
    print(f"AUC-PR : {average_precision_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds, digits=3))
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, preds))

    return model, scaler


def export_for_frontend(model, scaler, feature_cols, out_path="model/model_params.json"):
    """
    Dumps the fitted params in the same shape the JS scorer in
    frontend/fraud_risk_ledger.html expects (FEATURES/MEAN/SCALE/COEF/INTERCEPT).
    Re-run this after retraining on new data, then copy the arrays into the
    <script> block of the HTML frontend to keep it in sync.
    """
    params = {
        "features": feature_cols,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }
    with open(out_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"\nExported model parameters -> {out_path}")
    return params


if __name__ == "__main__":
    df, categories = load_data()
    X, y, feature_cols = build_features(df, categories)
    model, scaler = train_and_evaluate(X, y, feature_cols)
    export_for_frontend(model, scaler, feature_cols)
