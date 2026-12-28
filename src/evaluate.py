"""
Model evaluation and comparison module.

Evaluates trained models on the untouched test dataset using Scikit-learn
regression metrics (MAE, MSE, RMSE), generates training history plots,
actual-vs-predicted scatter plots, residual distributions, and model
comparison tables/charts.
"""

from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error

import config
from src.data_loader import load_raw_dataset
from src.preprocessing import PreparedData, prepare_and_split_data
from src.utils import ensure_dir, load_json, save_json


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, MSE, and RMSE using Scikit-learn."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
    }


def _plot_training_curves(
    baseline_hist: dict[str, list[float]],
    improved_hist: dict[str, list[float]],
) -> None:
    """Save training vs validation loss and MAE plots for both configurations."""
    ensure_dir(config.TRAINING_HISTORY_DIR)
    sns.set_theme(style="whitegrid")

    # 1. Loss Curves (Selected/Comparison)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(baseline_hist["loss"], label="Train Loss (MSE)", color="#2563EB", linewidth=1.8)
    axes[0].plot(baseline_hist["val_loss"], label="Val Loss (MSE)", color="#DC2626", linewidth=1.8)
    axes[0].set_title("Model A (Baseline MLP): Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()

    axes[1].plot(improved_hist["loss"], label="Train Loss (MSE)", color="#2563EB", linewidth=1.8)
    axes[1].plot(improved_hist["val_loss"], label="Val Loss (MSE)", color="#DC2626", linewidth=1.8)
    best_ep = int(np.argmin(improved_hist["val_loss"])) + 1
    axes[1].axvline(best_ep, color="#059669", linestyle="--", label=f"Best Epoch ({best_ep})")
    axes[1].set_title("Model B (Improved MLP + Dropout + EarlyStopping): Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(config.TRAINING_HISTORY_DIR / "training_vs_validation_loss.png", dpi=150)
    plt.close(fig)

    # 2. MAE Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(baseline_hist["mae"], label="Train MAE", color="#0D9488", linewidth=1.8)
    axes[0].plot(baseline_hist["val_mae"], label="Val MAE", color="#D97706", linewidth=1.8)
    axes[0].set_title("Model A (Baseline MLP): MAE", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean Absolute Error (Grade Points)")
    axes[0].legend()

    axes[1].plot(improved_hist["mae"], label="Train MAE", color="#0D9488", linewidth=1.8)
    axes[1].plot(improved_hist["val_mae"], label="Val MAE", color="#D97706", linewidth=1.8)
    axes[1].axvline(best_ep, color="#059669", linestyle="--", label=f"Best Epoch ({best_ep})")
    axes[1].set_title("Model B (Improved MLP + Dropout + EarlyStopping): MAE", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Absolute Error (Grade Points)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(config.TRAINING_HISTORY_DIR / "training_vs_validation_mae.png", dpi=150)
    plt.close(fig)


def _plot_evaluation_figures(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    selected_name: str,
) -> None:
    """Generate actual vs predicted scatter plot and residual distribution."""
    ensure_dir(config.EVALUATION_RESULTS_DIR)
    sns.set_theme(style="whitegrid")

    # 1. Actual vs Predicted Grades
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(y_test, y_pred, alpha=0.72, color="#2563EB", edgecolors="white", linewidth=0.5, s=55)
    min_val = min(float(y_test.min()), float(y_pred.min()), 0.0)
    max_val = max(float(y_test.max()), float(y_pred.max()), 20.0)
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.8, label="Ideal Prediction (y = x)")
    ax.set_title(f"Actual vs. Predicted Final Grades (Test Set)\n{selected_name}", fontweight="bold")
    ax.set_xlabel("Actual Final Grade (G3)")
    ax.set_ylabel("Predicted Final Grade (G3)")
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 21)
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.EVALUATION_RESULTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 2. Residual Distribution
    residuals = y_test - y_pred
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, bins=20, kde=True, ax=ax, color="#7C3AED")
    ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Zero Residual")
    ax.axvline(float(np.mean(residuals)), color="#059669", linestyle=":", linewidth=1.6, label=f"Mean = {np.mean(residuals):.2f}")
    ax.set_title("Test Set Residual Distribution (Actual - Predicted)", fontweight="bold")
    ax.set_xlabel("Residual (Actual G3 - Predicted G3)")
    ax.set_ylabel("Frequency")
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.EVALUATION_RESULTS_DIR / "residual_distribution.png", dpi=150)
    plt.close(fig)


def _plot_model_comparison(comparison_df: pd.DataFrame) -> None:
    """Generate a bar chart comparing Model A and Model B on key metrics."""
    ensure_dir(config.COMPARISON_RESULTS_DIR)
    sns.set_theme(style="whitegrid")

    metrics = ["Validation Loss (MSE)", "Test MAE", "Test MSE", "Test RMSE"]
    x = np.arange(len(metrics))
    width = 0.35

    row_a = comparison_df.iloc[0]
    row_b = comparison_df.iloc[1]
    vals_a = [row_a[m] for m in metrics]
    vals_b = [row_b[m] for m in metrics]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars1 = ax.bar(x - width / 2, vals_a, width, label="Model A (Baseline MLP)", color="#64748B")
    bars2 = ax.bar(x + width / 2, vals_b, width, label="Model B (Improved MLP)", color="#2563EB")

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Error / Loss Value (Lower is Better)")
    ax.set_title("Model Configuration Comparison: Baseline vs. Improved MLP", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(config.COMPARISON_RESULTS_DIR / "model_comparison_chart.png", dpi=150)
    plt.close(fig)


def evaluate_all(prepared: PreparedData) -> dict[str, Any]:
    """
    Load saved models, histories, and metadata, evaluate on the untouched test set,
    and save all comparison tables, metrics, and diagnostic plots.
    """
    ensure_dir(config.EVALUATION_RESULTS_DIR)
    ensure_dir(config.COMPARISON_RESULTS_DIR)

    metadata = load_json(config.METADATA_PATH)
    baseline_hist = load_json(config.TRAINING_HISTORY_DIR / "baseline_history.json")
    improved_hist = load_json(config.TRAINING_HISTORY_DIR / "improved_history.json")

    baseline_model = tf.keras.models.load_model(config.BASELINE_MODEL_PATH)
    improved_model = tf.keras.models.load_model(config.IMPROVED_MODEL_PATH)
    best_model = tf.keras.models.load_model(config.BEST_MODEL_PATH)

    # Evaluate both configurations on the untouched test set for final comparison reporting
    y_pred_baseline = baseline_model.predict(prepared.X_test, verbose=0).flatten()
    y_pred_improved = improved_model.predict(prepared.X_test, verbose=0).flatten()
    y_pred_best = best_model.predict(prepared.X_test, verbose=0).flatten()

    metrics_baseline = compute_regression_metrics(prepared.y_test, y_pred_baseline)
    metrics_improved = compute_regression_metrics(prepared.y_test, y_pred_improved)
    metrics_best = compute_regression_metrics(prepared.y_test, y_pred_best)

    m_base_meta = metadata["models_summary"]["baseline"]
    m_imp_meta = metadata["models_summary"]["improved"]

    comparison_rows = [
        {
            "Model Configuration": m_base_meta["name"],
            "Epochs Completed": m_base_meta["epochs_completed"],
            "Training Time (s)": m_base_meta["training_time_seconds"],
            "Training Loss (MSE)": round(m_base_meta["final_train_loss"], 4),
            "Validation Loss (MSE)": round(m_base_meta["val_loss"], 4),
            "Test MAE": metrics_baseline["mae"],
            "Test MSE": metrics_baseline["mse"],
            "Test RMSE": metrics_baseline["rmse"],
        },
        {
            "Model Configuration": m_imp_meta["name"],
            "Epochs Completed": m_imp_meta["epochs_completed"],
            "Training Time (s)": m_imp_meta["training_time_seconds"],
            "Training Loss (MSE)": round(m_imp_meta["train_loss_at_best_epoch"], 4),
            "Validation Loss (MSE)": round(m_imp_meta["val_loss"], 4),
            "Test MAE": metrics_improved["mae"],
            "Test MSE": metrics_improved["mse"],
            "Test RMSE": metrics_improved["rmse"],
        },
    ]
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(config.COMPARISON_RESULTS_DIR / "model_comparison.csv", index=False)
    save_json({"comparison": comparison_rows}, config.COMPARISON_RESULTS_DIR / "model_comparison.json")

    # Save final test evaluation metrics for the selected model
    eval_report = {
        "selected_model": metadata["selected_model_name"],
        "test_samples": int(len(prepared.y_test)),
        "test_metrics": metrics_best,
        "residual_mean": round(float(np.mean(prepared.y_test - y_pred_best)), 4),
        "residual_std": round(float(np.std(prepared.y_test - y_pred_best)), 4),
    }
    save_json(eval_report, config.EVALUATION_RESULTS_DIR / "evaluation_metrics.json")

    # Generate all required plots
    _plot_training_curves(baseline_hist, improved_hist)
    _plot_evaluation_figures(prepared.y_test, y_pred_best, metadata["selected_model_name"])
    _plot_model_comparison(comparison_df)

    return {
        "evaluation": eval_report,
        "comparison_df": comparison_df,
    }


if __name__ == "__main__":
    raw_df = load_raw_dataset()
    prepared_data = prepare_and_split_data(raw_df, save_preprocessor=False)
    out = evaluate_all(prepared_data)
    print("\n=== TEST SET EVALUATION (SELECTED MODEL) ===")
    print(out["evaluation"])
    print("\n=== MODEL COMPARISON TABLE ===")
    print(out["comparison_df"].to_string(index=False))
