import json
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path):
    with open(path) as f:
        return json.load(f)

def metrics(y, pred):
    mse = float(mean_squared_error(y, pred))
    return {"MAE": float(mean_absolute_error(y, pred)), "MSE": mse, "RMSE": float(np.sqrt(mse))}
