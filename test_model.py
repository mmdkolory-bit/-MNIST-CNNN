import numpy as np
import pytest

from mnist_cnn.data import preprocess
from mnist_cnn.model import MODELS, build_model


def test_preprocess_shape_and_range():
    raw = np.random.randint(0, 256, size=(5, 28, 28), dtype=np.uint8)
    out = preprocess(raw)
    assert out.shape == (5, 28, 28, 1)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.parametrize("name", list(MODELS))
def test_model_output_is_probability_distribution(name):
    model = build_model(name)
    probs = model.predict(np.random.rand(4, 28, 28, 1).astype("float32"), verbose=0)
    assert probs.shape == (4, 10)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("nope")
