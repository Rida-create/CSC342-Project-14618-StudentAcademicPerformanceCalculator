"""
Artificial Neural Network (MLP) architecture definitions using TensorFlow/Keras.

Provides two regression configurations:
- Model A (Baseline): Input -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Linear)
- Model B (Improved): Input -> Dense(64, ReLU) -> Dropout(0.30) -> Dense(32, ReLU) -> Dense(1, Linear)
"""

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam

import config


def build_baseline_model(
    input_dim: int,
    learning_rate: float = config.LEARNING_RATE,
) -> tf.keras.Model:
    """
    Build Model A: Baseline Multilayer Perceptron (64 -> 32 -> 1) for regression.
    """
    model = Sequential(
        [
            Input(shape=(input_dim,), name="input_layer"),
            Dense(config.HIDDEN_UNITS_1, activation="relu", name="hidden_1"),
            Dense(config.HIDDEN_UNITS_2, activation="relu", name="hidden_2"),
            Dense(1, activation="linear", name="output_layer"),
        ],
        name="Baseline_MLP_64_32_1",
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_improved_model(
    input_dim: int,
    learning_rate: float = config.LEARNING_RATE,
    dropout_rate: float = config.DROPOUT_RATE,
) -> tf.keras.Model:
    """
    Build Model B: Improved Multilayer Perceptron with Dropout (64 -> Dropout -> 32 -> 1).
    """
    model = Sequential(
        [
            Input(shape=(input_dim,), name="input_layer"),
            Dense(config.HIDDEN_UNITS_1, activation="relu", name="hidden_1"),
            Dropout(dropout_rate, name="dropout_1"),
            Dense(config.HIDDEN_UNITS_2, activation="relu", name="hidden_2"),
            Dense(1, activation="linear", name="output_layer"),
        ],
        name="Improved_MLP_64_Dropout_32_1",
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model
