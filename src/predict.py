
import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "nexus_late_delivery_model.joblib"

THRESHOLD = 0.30


def load_model():
    """Load the trained NEXUS prediction pipeline."""
    return joblib.load(MODEL_PATH)


def predict_late_delivery(input_data):
    """Validate input and predict late-delivery probabilities."""

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if input_data.empty:
        raise ValueError("Input data cannot be empty.")

    model = load_model()

    # Get expected feature names from the trained pipeline
    expected_features = model.feature_names_in_

    # Check for missing columns
    missing_features = [
        feature for feature in expected_features
        if feature not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Keep features in the original training order
    input_data = input_data[expected_features].copy()

    if input_data.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    # Generate predictions
    probabilities = model.predict_proba(input_data)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    return pd.DataFrame({
        "Late_Delivery_Probability": probabilities,
        "Predicted_Status": [
            "Late" if prediction == 1 else "Non-Late"
            for prediction in predictions
        ]
    })
