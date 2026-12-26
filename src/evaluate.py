import joblib, numpy as np, pandas as pd, tensorflow as tf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from src.preprocessing import get_splits
from src.utils import load_json, save_json, metrics

def save(path):
    plt.tight_layout(); plt.savefig(config.RESULTS / path, dpi=150); plt.close()

def main():
    _, _, X_test, y_train, _, y_test = get_splits()
    prep = joblib.load(config.MODELS / "preprocessor.pkl")
    meta = load_json(config.MODELS / "model_metadata.json")
    A_test = prep.transform(X_test)
    rows, preds = [], {}
    for name, run in meta["runs"].items():
        model = tf.keras.models.load_model(config.MODELS / f"{name}_model.keras")
        preds[name] = model.predict(A_test, verbose=0).ravel()
        rows.append({"Model": name, "Epochs": run["epochs"], "Time (s)": run["seconds"],
                     "Train loss": run["train_loss"], "Val loss": run["val_loss"],
                     **{f"Test {k}": v for k, v in metrics(y_test, preds[name]).items()}})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(config.RESULTS / "model_comparison" / "comparison.csv", index=False)
    print(table.to_string(index=False))

    pred = preds[meta["selected"]]
    final = metrics(y_test, pred)
    # Reference point: always predict the training mean
    final["mean_baseline"] = metrics(y_test, np.full(len(y_test), y_train.mean()))
    save_json(final, config.RESULTS / "evaluation" / "metrics.json")
    print(final)

    for key, label in [("loss", "MSE loss"), ("mae", "MAE")]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, name in zip(axes, meta["runs"]):
            h = pd.read_csv(config.RESULTS / "training_history" / f"{name}.csv")
            ax.plot(h[key], label="Training"); ax.plot(h[f"val_{key}"], label="Validation")
            ax.set(title=name, xlabel="Epoch", ylabel=label); ax.legend()
        save(f"training_history/{key}.png")

    plt.scatter(y_test, pred, alpha=0.6); plt.plot([0, 20], [0, 20], "k--")
    plt.xlabel("Actual G3"); plt.ylabel("Predicted G3"); save("evaluation/actual_vs_predicted.png")
    plt.hist(y_test - pred, bins=20)
    plt.xlabel("Residual (actual - predicted)"); plt.ylabel("Students"); save("evaluation/residuals.png")
    table.set_index("Model")[["Test MAE", "Test RMSE"]].plot.bar(rot=0)
    save("model_comparison/comparison.png")

if __name__ == "__main__":
    main()
