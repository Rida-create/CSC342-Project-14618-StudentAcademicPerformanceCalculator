"""
Central configuration module for the Student Academic Performance Calculator.

Contains reproducible random seeds, file paths, feature exclusions,
data splitting proportions, ANN hyperparameters, and academic support thresholds.
"""

from pathlib import Path

# Base project directory (relative to this config.py file)
BASE_DIR: Path = Path(__file__).resolve().parent

# Reproducibility
RANDOM_SEED: int = 42

# Dataset paths & target configuration
DATASET_DIR: Path = BASE_DIR / "dataset"
DATASET_PATH: Path = DATASET_DIR / "student-por.csv"
DATASET_INFO_PATH: Path = DATASET_DIR / "dataset_information.txt"
UCI_DATASET_URL: str = "https://archive.ics.uci.edu/dataset/320/student+performance"
UCI_ZIP_URL: str = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

TARGET_COLUMN: str = "G3"
EXCLUDED_FEATURES: list[str] = ["G1", "G2"]

# Grade range & Academic Support Threshold
GRADE_MIN: float = 0.0
GRADE_MAX: float = 20.0
SUPPORT_THRESHOLD: float = 10.0  # Predicted G3 < 10 -> Potential academic support needed

# Data splitting proportions (must sum to 1.0)
TRAIN_SIZE: float = 0.70
VAL_SIZE: float = 0.15
TEST_SIZE: float = 0.15

# Model & artifact paths
MODELS_DIR: Path = BASE_DIR / "models"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.keras"
BASELINE_MODEL_PATH: Path = MODELS_DIR / "baseline_model.keras"
IMPROVED_MODEL_PATH: Path = MODELS_DIR / "improved_model.keras"
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.pkl"
METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"

# Results & output paths
RESULTS_DIR: Path = BASE_DIR / "results"
EDA_RESULTS_DIR: Path = RESULTS_DIR / "exploratory_analysis"
TRAINING_HISTORY_DIR: Path = RESULTS_DIR / "training_history"
EVALUATION_RESULTS_DIR: Path = RESULTS_DIR / "evaluation"
COMPARISON_RESULTS_DIR: Path = RESULTS_DIR / "model_comparison"
SCREENSHOTS_DIR: Path = BASE_DIR / "screenshots"

# Training hyperparameters
BATCH_SIZE: int = 32
MAX_EPOCHS: int = 100
LEARNING_RATE: float = 0.001
DROPOUT_RATE: float = 0.30
EARLY_STOPPING_PATIENCE: int = 12
HIDDEN_UNITS_1: int = 64
HIDDEN_UNITS_2: int = 32
