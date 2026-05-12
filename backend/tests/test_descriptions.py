"""Description generator covers the typical output combinations."""
from app.services.descriptions import describe


def _emo(**kw):
    """Helper: build a 7-class emotion dict with the rest zero."""
    base = {"angry": 0.0, "disgust": 0.0, "fear": 0.0, "happy": 0.0,
            "neutral": 0.0, "sad": 0.0, "surprise": 0.0}
    base.update(kw)
    # auto-normalise so callers can pass plausible relative scores
    total = sum(base.values()) or 1.0
    return {k: v / total for k, v in base.items()}


def _ind(**kw):
    base = {"depression": 0.0, "anxiety": 0.0, "neutral": 0.0}
    base.update(kw)
    total = sum(base.values()) or 1.0
    return {k: v / total for k, v in base.items()}


def test_no_face_returns_clear_message():
    d = describe(emotion=None, indicators=_ind(neutral=1), face_detected=False)
    assert "couldn't reliably detect a face" in d


def test_clearly_happy():
    d = describe(
        emotion=_emo(happy=0.85, neutral=0.10, surprise=0.05),
        indicators=_ind(neutral=0.90, depression=0.05, anxiety=0.05),
        face_detected=True,
    )
    assert "bright" in d or "positive" in d
    assert "calm" in d.lower() or "No notable" in d


def test_sad_face_yields_low_mood_callout():
    d = describe(
        emotion=_emo(sad=0.65, neutral=0.20, fear=0.15),
        indicators=_ind(depression=0.65, neutral=0.20, anxiety=0.15),
        face_detected=True,
    )
    assert "low-mood" in d


def test_fearful_face_yields_anxiety_callout():
    d = describe(
        emotion=_emo(fear=0.55, surprise=0.25, neutral=0.20),
        indicators=_ind(anxiety=0.55, neutral=0.30, depression=0.15),
        face_detected=True,
    )
    assert "anxiety-like" in d


def test_uncertain_emotion_reads_as_inconclusive():
    # No emotion dominates, no indicator above 40%
    d = describe(
        emotion=_emo(angry=0.18, disgust=0.16, fear=0.14, happy=0.14,
                     neutral=0.14, sad=0.14, surprise=0.10),
        indicators=_ind(depression=0.33, anxiety=0.33, neutral=0.34),
        face_detected=True,
    )
    assert "inconclusive" in d or "isn't confident" in d


def test_legacy_three_class_path():
    """Old 3-class checkpoint — emotion is None, only indicators."""
    d = describe(
        emotion=None,
        indicators=_ind(neutral=0.70, depression=0.10, anxiety=0.20),
        face_detected=True,
    )
    # Should still produce a sensible 2-sentence summary
    assert "neutral" in d.lower() or "calm" in d.lower()
    assert d.count(".") >= 1  # at least one sentence


def test_description_is_short():
    """Sanity: never produce a wall of text."""
    d = describe(
        emotion=_emo(happy=0.50, neutral=0.30, surprise=0.20),
        indicators=_ind(neutral=0.80, depression=0.10, anxiety=0.10),
        face_detected=True,
    )
    # 2–3 sentences, well under 350 chars
    assert len(d) < 350
    assert 1 <= d.count(".") <= 4
