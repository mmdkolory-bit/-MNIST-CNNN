"""Data loading and preprocessing."""
from __future__ import annotations

import numpy as np
from tensorflow import keras

IMG_SHAPE = (28, 28, 1)
NUM_CLASSES = 10


def preprocess(images: np.ndarray) -> np.ndarray:
    """Add a channel axis and scale pixel values to [0, 1]."""
    return images.reshape((-1, *IMG_SHAPE)).astype("float32") / 255.0


def load_mnist():
    """Return ((x_train, y_train), (x_test, y_test)) preprocessed."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    return (preprocess(x_train), y_train), (preprocess(x_test), y_test)
