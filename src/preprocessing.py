"""
Data preprocessing and reproducible dataset splitting module.

Implements Scikit-learn ColumnTransformer pipelines for numerical imputation/scaling
and categorical imputation/one-hot encoding. Fits strictly on training data to
prevent data leakage, and saves the fitted preprocessor with Joblib.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.utils import ensure_dir


@dataclass
class PreparedData:
    """Container for split raw DataFrames, transformed arrays, and metadata."""

    X_train_raw: pd.DataFrame
    X_val_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    input_columns: list[str]
    numerical_columns: list[str]
    categorical_columns: list[str]
    transformed_feature_names: list[str]
    missing_values_found: int
    duplicates_found: int
    duplicates_removed: int


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = config.TARGET_COLUMN,
    excluded_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate input features (X) and target variable (y).

    Explicitly excludes G1, G2, and G3 from X to prevent target leakage
    and enforce early-stage prediction.
    """
    if excluded_cols is None:
        excluded_cols = config.EXCLUDED_FEATURES

    drop_cols = list(set(excluded_cols + [target_col]))
    missing_required = [c for c in [target_col] if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing target column(s): {missing_required}")

    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    y = df[target_col].astype(np.float32).copy()
    return X, y


def build_preprocessor(
    numerical_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """
    Construct a Scikit-learn ColumnTransformer for numerical and categorical features.

    - Numerical: Median imputation + StandardScaler
    - Categorical: Most-frequent imputation + OneHotEncoder(handle_unknown='ignore')
    """
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_and_split_data(
    df: pd.DataFrame,
    save_preprocessor: bool = True,
    preprocessor_path: Path = config.PREPROCESSOR_PATH,
) -> PreparedData:
    """
    Inspect missing values/duplicates, split data (70/15/15), fit preprocessor
    on training data only, and transform train/val/test sets.
    """
    missing_values_found = int(df.isnull().sum().sum())
    duplicates_found = int(df.duplicated().sum())
    duplicates_removed = 0

    df_clean = df.copy()
    if duplicates_found > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)
        duplicates_removed = duplicates_found

    X, y = separate_features_and_target(df_clean)

    input_columns = list(X.columns)
    numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=[np.number]).columns.tolist()

    # Reproducible 70% / 15% / 15% split
    # First split: 70% train, 30% temp (val + test)
    X_train_raw, X_temp_raw, y_train_s, y_temp_s = train_test_split(
        X,
        y,
        test_size=(config.VAL_SIZE + config.TEST_SIZE),
        random_state=config.RANDOM_SEED,
        shuffle=True,
    )

    # Second split: divide remaining 30% equally -> 15% val, 15% test
    val_ratio_of_temp = config.VAL_SIZE / (config.VAL_SIZE + config.TEST_SIZE)
    X_val_raw, X_test_raw, y_val_s, y_test_s = train_test_split(
        X_temp_raw,
        y_temp_s,
        test_size=(1.0 - val_ratio_of_temp),
        random_state=config.RANDOM_SEED,
        shuffle=True,
    )

    # Fit preprocessor ONLY on training data to prevent data leakage
    preprocessor = build_preprocessor(numerical_columns, categorical_columns)
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_val = preprocessor.transform(X_val_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    transformed_feature_names = list(preprocessor.get_feature_names_out())

    if save_preprocessor:
        ensure_dir(preprocessor_path.parent)
        joblib.dump(preprocessor, preprocessor_path)

    return PreparedData(
        X_train_raw=X_train_raw.reset_index(drop=True),
        X_val_raw=X_val_raw.reset_index(drop=True),
        X_test_raw=X_test_raw.reset_index(drop=True),
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train_s.to_numpy(dtype=np.float32),
        y_val=y_val_s.to_numpy(dtype=np.float32),
        y_test=y_test_s.to_numpy(dtype=np.float32),
        preprocessor=preprocessor,
        input_columns=input_columns,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
        transformed_feature_names=transformed_feature_names,
        missing_values_found=missing_values_found,
        duplicates_found=duplicates_found,
        duplicates_removed=duplicates_removed,
    )


def get_feature_schema(df: pd.DataFrame) -> dict[str, Any]:
    """
    Extract feature schema (numerical ranges and categorical unique values)
    from the raw dataset for validation and Streamlit UI form generation.
    """
    X, _ = separate_features_and_target(df)
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    schema: dict[str, Any] = {
        "input_columns": list(X.columns),
        "numerical": {},
        "categorical": {},
    }
    for col in num_cols:
        schema["numerical"][col] = {
            "min": int(X[col].min()),
            "max": int(X[col].max()),
            "median": int(round(X[col].median())),
        }
    for col in cat_cols:
        schema["categorical"][col] = sorted(X[col].dropna().unique().tolist())

    return schema


if __name__ == "__main__":
    from src.data_loader import load_raw_dataset

    raw_df = load_raw_dataset()
    prepared = prepare_and_split_data(raw_df, save_preprocessor=True)
    print(f"Missing values found: {prepared.missing_values_found}")
    print(f"Duplicates found: {prepared.duplicates_found} (removed: {prepared.duplicates_removed})")
    print(f"Train split: {prepared.X_train.shape[0]} samples, {prepared.X_train.shape[1]} transformed features")
    print(f"Val split:   {prepared.X_val.shape[0]} samples")
    print(f"Test split:  {prepared.X_test.shape[0]} samples")
    print(f"Preprocessor saved to: {config.PREPROCESSOR_PATH}")
