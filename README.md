# MNIST Handwritten Digit Classification with CNN

A clean, reproducible TensorFlow/Keras project that classifies handwritten digits
from the [MNIST](http://yann.lecun.com/exdb/mnist/) dataset (60,000 train / 10,000 test
images, 28×28 grayscale) using Convolutional Neural Networks.

The project started from a course notebook (kept in `notebooks/`) and was refactored into a
modular package with a CLI, evaluation reports, and tests.

## Features
- Two architectures: `baseline` (original notebook model) and `improved` (2×Conv + MaxPool + Dropout)
- Reproducible training (fixed seed), early stopping and best-model checkpointing
- Validation split taken from the training set — the test set is used only for the final evaluation
- Automatic reports: training curves, confusion matrix, misclassified samples, per-class metrics, `metrics.json`
- Inference script for your own images
- Unit tests (`pytest`)

## Project structure
```
mnist-cnn-classifier/
├── src/mnist_cnn/
│   ├── data.py        # loading & preprocessing
│   ├── model.py       # baseline and improved CNNs
│   ├── train.py       # training + evaluation CLI
│   ├── predict.py     # inference on image files
│   └── plots.py       # visualizations
├── notebooks/         # original notebook + Colab runner
├── tests/
├── outputs/           # generated results (plots, metrics)
├── requirements.txt
└── pyproject.toml
```

## Installation
```bash
git clone https://github.com/<your-username>/mnist-cnn-classifier.git
cd mnist-cnn-classifier
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Usage
Train and evaluate:
```bash
python -m mnist_cnn.train --model improved --epochs 10
python -m mnist_cnn.train --model baseline --epochs 10
```
Options: `--batch-size`, `--lr`, `--val-split`, `--seed`, `--output-dir`.

Results are saved to `outputs/<model>/`:
`training_curves.png`, `confusion_matrix.png`, `misclassified.png`, `metrics.json`, `best_model.keras`.

Predict on your own image (white digit on black background, or pass `--invert`):
```bash
python -m mnist_cnn.predict --model-path outputs/improved/best_model.keras my_digit.png
```

Or run everything with no local setup: open `notebooks/run_in_colab.ipynb` in Google Colab.

Run tests:
```bash
pytest
```

## Models
| Model | Architecture |
|-------|--------------|
| baseline | Conv2D(32, 3×3) → Flatten → Dense(128) → Dense(10) |
| improved | Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dropout(0.3) → Dense(128) → Dense(10) |

## Results

### Reference numbers (from public Keras examples, NOT measured by this repo)
Official Keras examples with a similar architecture (Conv → MaxPool → Conv → MaxPool → Dropout → Dense)
report roughly **~99% test accuracy** on MNIST (the Keras "Simple MNIST convnet" example, and ~99.25%
after 12 epochs for the older Keras `mnist_cnn.py` example). The `improved` model here is expected to land in a similar range;
the `baseline` (single conv layer, no pooling) is expected to be slightly lower and to overfit faster.

### Measured results of this repository
> Run the training commands above, then replace the placeholders with your actual numbers
> (printed at the end of training and saved in `outputs/<model>/metrics.json`).

| Model | Test accuracy | Parameters |
|-------|---------------|------------|
| baseline | _TBD_ | _TBD_ |
| improved | _TBD_ | _TBD_ |

After training, embed the generated plots, e.g.
`![curves](outputs/improved/training_curves.png)`.

## Notes
- The baseline has no pooling, so Flatten feeds ~21.6k features into Dense(128) — roughly 2.8M parameters, which overfits quickly. The improved model reduces this substantially.

## License
MIT — see [LICENSE](LICENSE).
