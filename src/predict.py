import joblib, numpy as np, pandas as pd, tensorflow as tf
import config
from src.utils import load_json

def load_artifacts():
    return (tf.keras.models.load_model(config.MODELS / "best_model.keras"),
            joblib.load(config.MODELS / "preprocessor.pkl"),
            load_json(config.MODELS / "model_metadata.json"))

def predict(values, model, prep, meta):
    for name, spec in meta["features"].items():
        if values.get(name) is None:
            raise ValueError(f"Missing value: {name}")
        if "options" in spec and values[name] not in spec["options"]:
            raise ValueError(f"Unknown category for {name}: {values[name]}")
        if "min" in spec and not spec["min"] <= values[name] <= spec["max"]:
            raise ValueError(f"{name} must be {spec['min']} to {spec['max']}")
    X = prep.transform(pd.DataFrame([values])[list(meta["features"])])
    raw = float(model.predict(X, verbose=0)[0, 0])
    if not np.isfinite(raw):
        raise ValueError("The model returned an invalid number")
    grade = float(np.clip(raw, 0, 20))  # clipped for display only
    return grade, grade < config.SUPPORT_THRESHOLD
