import tensorflow as tf
from tensorflow.keras import layers
import config

def build_model(input_dim, dropout=0.0):
    stack = [tf.keras.Input(shape=(input_dim,)), layers.Dense(64, activation="relu")]
    if dropout:
        stack.append(layers.Dropout(dropout))
    stack += [layers.Dense(32, activation="relu"), layers.Dense(1, activation="linear")]
    model = tf.keras.Sequential(stack)
    model.compile(optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
                  loss="mse", metrics=["mae"])
    return model
