"""Training entry point.

Usage:
    python -m mnist_cnn.train --model improved --epochs 10
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .data import load_mnist
from .model import MODELS, build_model
from .plots import plot_confusion_matrix, plot_history, plot_misclassified


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a CNN on MNIST.")
    p.add_argument("--model", choices=list(MODELS), default="improved")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-split", type=float, default=0.1,
                   help="Fraction of the training set used for validation.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out = args.output_dir / args.model
    out.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist()

    model = build_model(args.model)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(out / "best_model.keras",
                                           monitor="val_loss", save_best_only=True),
    ]

    # Validation is carved out of the TRAIN set; the test set is only used once, at the end.
    history = model.fit(
        x_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.val_split,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    print(classification_report(y_test, y_pred, digits=4))

    plot_history(history, out / "training_curves.png")
    plot_confusion_matrix(confusion_matrix(y_test, y_pred), out / "confusion_matrix.png")
    plot_misclassified(x_test, y_test, y_pred, out / "misclassified.png")

    metrics = {
        "model": args.model,
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "parameters": int(model.count_params()),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Artifacts saved to: {out}")


if __name__ == "__main__":
    main()
