from app.services.inference import (
    EMOTION_LABELS,
    INDICATOR_LABELS,
    _derive_indicators,
    predict_from_bytes,
)

from .conftest import png_bytes


def test_predict_returns_normalised_emotion_and_indicators():
    raw = png_bytes()
    result = predict_from_bytes(raw)
    # 7-class emotion view from the stub
    assert result.emotion is not None
    assert set(result.emotion) == set(EMOTION_LABELS)
    total_emotion = sum(result.emotion.values())
    assert 0.99 <= total_emotion <= 1.01
    for v in result.emotion.values():
        assert 0.0 <= v <= 1.0

    # 3-class derived indicators
    assert set(result.indicators) == set(INDICATOR_LABELS)
    total_ind = sum(result.indicators.values())
    assert 0.99 <= total_ind <= 1.01


def test_predict_is_cached_for_same_bytes():
    raw = png_bytes(color=(10, 20, 30))
    a = predict_from_bytes(raw)
    b = predict_from_bytes(raw)
    assert a.emotion == b.emotion
    assert a.indicators == b.indicators


def test_derive_indicators_maps_correctly():
    emotion = {
        "angry": 0.05, "disgust": 0.05, "fear": 0.20,
        "happy": 0.10, "neutral": 0.30, "sad": 0.25, "surprise": 0.05,
    }
    ind = _derive_indicators(emotion)
    # raw before renorm: depression=0.25, anxiety=0.20, neutral=0.30+0.10=0.40 → total 0.85
    assert abs(ind["depression"] - 0.25 / 0.85) < 1e-6
    assert abs(ind["anxiety"]    - 0.20 / 0.85) < 1e-6
    assert abs(ind["neutral"]    - 0.40 / 0.85) < 1e-6
    assert abs(sum(ind.values()) - 1.0) < 1e-6


def test_derive_indicators_handles_zero_input():
    # all zero emotions → uniform 1/3
    ind = _derive_indicators({lbl: 0.0 for lbl in EMOTION_LABELS})
    for v in ind.values():
        assert abs(v - 1/3) < 1e-6
