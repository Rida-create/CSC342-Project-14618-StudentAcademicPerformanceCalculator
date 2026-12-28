"""
Dedicated inference and academic support indication module.

Loads the actual saved Keras model and Joblib preprocessing pipeline,
validates user inputs, generates real regression predictions, clips output
to the 0-20 grade scale for presentation, and applies the configurable
academic support threshold rule.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import config
from src.utils import load_json


@dataclass
class PredictionResult:
    """Structured prediction output returned to the application."""

    raw_predicted_grade: float
    predicted_grade: float
    was_clipped: bool
    support_needed: bool
    support_threshold: float
    support_message: str
    disclaimer: str


def load_artifacts(
    model_path: Path = config.BEST_MODEL_PATH,
    preprocessor_path: Path = config.PREPROCESSOR_PATH,
    metadata_path: Path = config.METADATA_PATH,
) -> tuple[tf.keras.Model, Any, dict[str, Any]]:
    """
    Load the trained Keras model, fitted Scikit-learn preprocessor, and metadata.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at {model_path}. Please run training first."
        )
    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"Preprocessor file not found at {preprocessor_path}. Please run preprocessing/training first."
        )

    model = tf.keras.models.load_model(model_path)
    preprocessor = joblib.load(preprocessor_path)
    metadata = load_json(metadata_path) if metadata_path.exists() else {}
    return model, preprocessor, metadata


def validate_student_input(
    student_data: dict[str, Any],
    expected_features: list[str],
) -> pd.DataFrame:
    """
    Validate incoming student feature dictionary and build a single-row DataFrame
    with columns ordered identically to the training input schema.
    """
    for forbidden in config.EXCLUDED_FEATURES + [config.TARGET_COLUMN]:
        if forbidden in student_data:
            raise ValueError(
                f"Forbidden feature '{forbidden}' must not be supplied for early prediction."
            )

    missing_cols = [col for col in expected_features if col not in student_data]
    if missing_cols:
        raise ValueError(f"Missing required input feature(s): {missing_cols}")

    ordered_row = {col: student_data[col] for col in expected_features}
    df_input = pd.DataFrame([ordered_row])
    return df_input


def predict_student_grade(
    student_data: dict[str, Any],
    model: tf.keras.Model,
    preprocessor: Any,
    expected_features: list[str],
    support_threshold: float = config.SUPPORT_THRESHOLD,
) -> PredictionResult:
    """
    Preprocess a student's attributes, run ANN inference, clip grade to [0, 20],
    and evaluate the configurable academic support threshold rule.
    """
    df_input = validate_student_input(student_data, expected_features)
    X_transformed = preprocessor.transform(df_input).astype(np.float32)

    expected_dim = model.input_shape[-1]
    if X_transformed.shape[1] != expected_dim:
        raise ValueError(
            f"Feature dimension mismatch: preprocessor produced {X_transformed.shape[1]} "
            f"features, but model expects {expected_dim}."
        )

    raw_pred = float(model.predict(X_transformed, verbose=0)[0][0])
    if not np.isfinite(raw_pred):
        raise ValueError(f"Model produced a non-finite prediction: {raw_pred}")

    clipped_pred = float(np.clip(raw_pred, config.GRADE_MIN, config.GRADE_MAX))
    was_clipped = abs(clipped_pred - raw_pred) > 1e-6

    support_needed = clipped_pred < support_threshold
    if support_needed:
        support_message = (
            f"Potential academic support needed (Predicted G3 = {clipped_pred:.2f} "
            f"< threshold {support_threshold:.1f}/20)."
        )
    else:
        support_message = (
            f"No immediate support flag based on this threshold "
            f"(Predicted G3 = {clipped_pred:.2f} >= threshold {support_threshold:.1f}/20)."
        )

    disclaimer = (
        "Note: This is an estimated regression output from an educational ANN prototype "
        "trained without prior grades (G1/G2). The support flag is a simple demonstration "
        "threshold rule, not a validated institutional intervention policy."
    )

    return PredictionResult(
        raw_predicted_grade=round(raw_pred, 4),
        predicted_grade=round(clipped_pred, 2),
        was_clipped=was_clipped,
        support_needed=support_needed,
        support_threshold=float(support_threshold),
        support_message=support_message,
        disclaimer=disclaimer,
    )
