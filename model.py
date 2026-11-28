"""Model definitions."""
from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from .data import IMG_SHAPE, NUM_CLASSES


def build_baseline() -> keras.Model:
    """The original architecture: Conv2D -> Flatten -> Dense."""
    return keras.Sequential(
        [
            layers.Input(shape=IMG_SHAPE),
            layers.Conv2D(32, (3, 3), strides=(1, 1), padding="valid", activation="relu"),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="baseline_cnn",
    )


def build_improved(dropout: float = 0.3) -> keras.Model:
    """A deeper CNN with pooling and dropout; fewer parameters, better generalization."""
    return keras.Sequential(
        [
            layers.Input(shape=IMG_SHAPE),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dropout(dropout),
            layers.Dense(128, activation="relu"),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="improved_cnn",
    )


MODELS = {"baseline": build_baseline, "improved": build_improved}


def build_model(name: str) -> keras.Model:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODELS)}")
    return MODELS[name]()
