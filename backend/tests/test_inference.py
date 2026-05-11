from app.services.inference import LABELS, predict_from_bytes

from .conftest import png_bytes


def test_predict_returns_normalised_scores():
    raw = png_bytes()
    scores, _ = predict_from_bytes(raw)
    assert set(scores) == set(LABELS)
    total = sum(scores.values())
    assert 0.99 <= total <= 1.01
    for v in scores.values():
        assert 0.0 <= v <= 1.0


def test_predict_is_cached_for_same_bytes():
    raw = png_bytes(color=(10, 20, 30))
    a, _ = predict_from_bytes(raw)
    b, _ = predict_from_bytes(raw)
    assert a == b
