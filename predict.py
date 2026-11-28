"""Predict digits from image files with a trained model.

Usage:
    python -m mnist_cnn.predict --model-path outputs/improved/best_model.keras digit.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras


def load_image(path: Path, invert: bool = False) -> np.ndarray:
    img = Image.open(path).convert("L").resize((28, 28))
    arr = np.asarray(img, dtype="float32") / 255.0
    if invert:  # MNIST is white digit on black background
        arr = 1.0 - arr
    return arr.reshape(1, 28, 28, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--invert", action="store_true",
                   help="Use for dark digits on a white background.")
    args = p.parse_args()

    model = keras.models.load_model(args.model_path)
    for path in args.images:
        probs = model.predict(load_image(path, args.invert), verbose=0)[0]
        print(f"{path}: digit={probs.argmax()} confidence={probs.max():.3f}")


if __name__ == "__main__":
    main()
