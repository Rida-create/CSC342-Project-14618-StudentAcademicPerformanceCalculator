"""
Utility functions for reproducibility, file I/O, and directory management.
"""

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist, returning the Path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_global_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def save_json(data: dict[str, Any], path: Path) -> None:
    """Serialize a dictionary to a formatted JSON file."""
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
