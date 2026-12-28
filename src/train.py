"""
Model training and validation-based model selection module.

Trains both Model A (Baseline MLP) and Model B (Improved MLP with Dropout
and Early Stopping) on identical data splits, records full training histories
and durations, selects the best model using validation loss, and saves
models/best_model.keras alongside models/model_metadata.json.
"""

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

import config
from src.data_loader import download_uci_dataset, load_raw_dataset
from src.model_builder import build_baseline_model, build_improved_model
from src.preprocessing import PreparedData, prepare_and_split_data
from src.utils import ensure_dir, save_json, set_global_seed


def train_models(prepared: PreparedData) -> dict[str, Any]:
    """
    Train Model A (Baseline) and Model B (Improved), select the best model
    based on validation loss, and persist model artifacts and metadata.
    """
    ensure_dir(config.MODELS_DIR)
    ensure_dir(config.TRAINING_HISTORY_DIR)

    input_dim = prepared.X_train.shape[1]

    # --- Train Model A: Baseline MLP (64 -> 32 -> 1) ---
    set_global_seed(config.RANDOM_SEED)
    baseline_model = build_baseline_model(
        input_dim=input_dim,
        learning_rate=config.LEARNING_RATE,
    )

    t0 = time.perf_counter()
    baseline_hist = baseline_model.fit(
        prepared.X_train,
        prepared.y_train,
        validation_data=(prepared.X_val, prepared.y_val),
        epochs=config.MAX_EPOCHS,
        batch_size=config.BATCH_SIZE,
        verbose=1,
    )
    baseline_duration = time.perf_counter() - t0
    baseline_model.save(config.BASELINE_MODEL_PATH)

    baseline_val_loss, baseline_val_mae = baseline_model.evaluate(
        prepared.X_val, prepared.y_val, verbose=0
    )
    baseline_train_loss = float(baseline_hist.history["loss"][-1])
    baseline_epochs_completed = len(baseline_hist.history["loss"])

    save_json(
        {k: [float(v) for v in vals] for k, vals in baseline_hist.history.items()},
        config.TRAINING_HISTORY_DIR / "baseline_history.json",
    )

    # --- Train Model B: Improved MLP (64 -> Dropout(0.30) -> 32 -> 1) ---
    set_global_seed(config.RANDOM_SEED)
    improved_model = build_improved_model(
        input_dim=input_dim,
        learning_rate=config.LEARNING_RATE,
        dropout_rate=config.DROPOUT_RATE,
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )
    checkpoint = ModelCheckpoint(
        filepath=str(config.IMPROVED_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=0,
    )

    t1 = time.perf_counter()
    improved_hist = improved_model.fit(
        prepared.X_train,
        prepared.y_train,
        validation_data=(prepared.X_val, prepared.y_val),
        epochs=config.MAX_EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stopping, checkpoint],
        verbose=1,
    )
    improved_duration = time.perf_counter() - t1

    improved_val_loss, improved_val_mae = improved_model.evaluate(
        prepared.X_val, prepared.y_val, verbose=0
    )
    best_epoch_idx = int(np.argmin(improved_hist.history["val_loss"]))
    improved_train_loss = float(improved_hist.history["loss"][best_epoch_idx])
    improved_epochs_completed = len(improved_hist.history["loss"])

    save_json(
        {k: [float(v) for v in vals] for k, vals in improved_hist.history.items()},
        config.TRAINING_HISTORY_DIR / "improved_history.json",
    )

    # --- Model Selection strictly via Validation Loss ---
    if float(improved_val_loss) <= float(baseline_val_loss):
        selected_key = "improved"
        selected_name = "Model B: Improved MLP (64 -> Dropout(0.30) -> 32 -> 1)"
        selected_model = improved_model
        selected_val_loss = float(improved_val_loss)
        selected_epochs = improved_epochs_completed
        selected_duration = improved_duration
        selected_dropout = config.DROPOUT_RATE
    else:
        selected_key = "baseline"
        selected_name = "Model A: Baseline MLP (64 -> 32 -> 1)"
        selected_model = baseline_model
        selected_val_loss = float(baseline_val_loss)
        selected_epochs = baseline_epochs_completed
        selected_duration = baseline_duration
        selected_dropout = 0.0

    selected_model.save(config.BEST_MODEL_PATH)

    metadata: dict[str, Any] = {
        "selected_key": selected_key,
        "selected_model_name": selected_name,
        "architecture": {
            "type": "Multilayer Perceptron (MLP) Regression",
            "input_dim": int(input_dim),
            "hidden_layer_1": {"units": config.HIDDEN_UNITS_1, "activation": "relu"},
            "dropout_rate": float(selected_dropout),
            "hidden_layer_2": {"units": config.HIDDEN_UNITS_2, "activation": "relu"},
            "output_layer": {"units": 1, "activation": "linear"},
        },
        "input_feature_names": prepared.input_columns,
        "numerical_features": prepared.numerical_columns,
        "categorical_features": prepared.categorical_columns,
        "transformed_feature_names": prepared.transformed_feature_names,
        "target_name": config.TARGET_COLUMN,
        "excluded_features": config.EXCLUDED_FEATURES,
        "optimizer": "Adam",
        "learning_rate": float(config.LEARNING_RATE),
        "loss": "Mean Squared Error (MSE)",
        "batch_size": int(config.BATCH_SIZE),
        "max_epochs": int(config.MAX_EPOCHS),
        "epochs_completed": int(selected_epochs),
        "dropout_rate": float(selected_dropout),
        "early_stopping_patience": int(config.EARLY_STOPPING_PATIENCE)
        if selected_key == "improved"
        else None,
        "random_seed": int(config.RANDOM_SEED),
        "best_validation_loss": round(selected_val_loss, 6),
        "training_time_seconds": round(float(selected_duration), 3),
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "data_summary": {
            "train_samples": int(prepared.X_train.shape[0]),
            "val_samples": int(prepared.X_val.shape[0]),
            "test_samples": int(prepared.X_test.shape[0]),
            "missing_values_found": int(prepared.missing_values_found),
            "duplicates_found": int(prepared.duplicates_found),
        },
        "models_summary": {
            "baseline": {
                "name": "Model A: Baseline MLP (64 -> 32 -> 1)",
                "epochs_completed": int(baseline_epochs_completed),
                "training_time_seconds": round(float(baseline_duration), 3),
                "final_train_loss": round(float(baseline_train_loss), 6),
                "val_loss": round(float(baseline_val_loss), 6),
                "val_mae": round(float(baseline_val_mae), 6),
            },
            "improved": {
                "name": "Model B: Improved MLP (64 -> Dropout(0.30) -> 32 -> 1)",
                "epochs_completed": int(improved_epochs_completed),
                "best_epoch": int(best_epoch_idx + 1),
                "training_time_seconds": round(float(improved_duration), 3),
                "train_loss_at_best_epoch": round(float(improved_train_loss), 6),
                "val_loss": round(float(improved_val_loss), 6),
                "val_mae": round(float(improved_val_mae), 6),
            },
        },
    }

    save_json(metadata, config.METADATA_PATH)

    return {
        "metadata": metadata,
        "baseline_history": baseline_hist.history,
        "improved_history": improved_hist.history,
        "baseline_model": baseline_model,
        "improved_model": improved_model,
        "selected_model": selected_model,
    }


if __name__ == "__main__":
    dataset_path = download_uci_dataset()
    raw_df = load_raw_dataset(dataset_path)
    prepared_data = prepare_and_split_data(raw_df, save_preprocessor=True)
    results = train_models(prepared_data)
    meta = results["metadata"]
    print("\n=== TRAINING COMPLETE ===")
    print(f"Selected Model: {meta['selected_model_name']}")
    print(f"Best Validation Loss (MSE): {meta['best_validation_loss']:.4f}")
    print(f"Saved best model to: {config.BEST_MODEL_PATH}")
    print(f"Saved metadata to:   {config.METADATA_PATH}")
