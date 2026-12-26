import shutil, time
from datetime import datetime, timezone
import joblib, pandas as pd, tensorflow as tf
import config
from src.preprocessing import get_splits, build_preprocessor
from src.model_builder import build_model
from src.utils import save_json

def main():
    tf.keras.utils.set_random_seed(config.SEED)
    tf.config.experimental.enable_op_determinism()
    X_train, X_val, X_test, y_train, y_val, _ = get_splits()
    print("Split sizes:", len(X_train), len(X_val), len(X_test))
    prep = build_preprocessor(X_train)
    A_train, A_val = prep.fit_transform(X_train), prep.transform(X_val)
    joblib.dump(prep, config.MODELS / "preprocessor.pkl")

    runs = {}
    for name, dropout in [("baseline", 0.0), ("improved", config.DROPOUT)]:
        tf.keras.utils.set_random_seed(config.SEED)
        model = build_model(A_train.shape[1], dropout)
        path = config.MODELS / f"{name}_model.keras"
        callbacks = []
        if name == "improved":
            callbacks = [
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PATIENCE,
                                                 restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True)]
        start = time.time()
        hist = model.fit(A_train, y_train, validation_data=(A_val, y_val), epochs=config.EPOCHS,
                         batch_size=config.BATCH_SIZE, callbacks=callbacks, verbose=2)
        seconds = time.time() - start
        if name == "baseline":
            model.save(path)
        model = tf.keras.models.load_model(path)
        pd.DataFrame(hist.history).to_csv(
            config.RESULTS / "training_history" / f"{name}.csv", index=False)
        runs[name] = {"epochs": len(hist.history["loss"]), "seconds": seconds,
                      "train_loss": float(model.evaluate(A_train, y_train, verbose=0)[0]),
                      "val_loss": float(model.evaluate(A_val, y_val, verbose=0)[0]),
                      "dropout": dropout}

    best = min(runs, key=lambda n: runs[n]["val_loss"])
    shutil.copy(config.MODELS / f"{best}_model.keras", config.MODELS / "best_model.keras")

    features = {}
    for c in X_train.columns:
        s = X_train[c]
        if pd.api.types.is_numeric_dtype(s):
            features[c] = {"min": int(s.min()), "max": int(s.max()), "default": int(s.median())}
        else:
            features[c] = {"options": sorted(s.unique().tolist()), "default": s.mode()[0]}

    save_json({
        "selected": best, "architecture": "64-32-1" if best == "baseline" else "64-Dropout-32-1",
        "features": features, "target": config.TARGET, "input_dim": int(A_train.shape[1]),
        "optimizer": "Adam", "learning_rate": config.LEARNING_RATE, "loss": "mse",
        "batch_size": config.BATCH_SIZE, "epochs_completed": runs[best]["epochs"],
        "dropout": runs[best]["dropout"], "seed": config.SEED,
        "best_val_loss": runs[best]["val_loss"], "runs": runs,
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "timestamp": datetime.now(timezone.utc).isoformat()},
        config.MODELS / "model_metadata.json")
    print("Selected by validation loss:", best)

if __name__ == "__main__":
    main()
