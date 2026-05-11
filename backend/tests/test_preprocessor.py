from app.services.preprocessor import preprocess

from .conftest import png_bytes


def test_preprocess_returns_batched_tensor():
    raw = png_bytes(size=(80, 60))
    tensor, orig = preprocess(raw, size=32)
    assert tensor.shape == (1, 32, 32, 3)
    assert tensor.dtype.name == "float32"
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0
    assert orig == (60, 80)
