from app.services.session_aggregator import EMOTION_LABELS, summarise


def _emo(**kw):
    base = {lbl: 0.0 for lbl in EMOTION_LABELS}
    base.update(kw)
    total = sum(base.values()) or 1.0
    return {k: v / total for k, v in base.items()}


def _frame(t, top, *, face=True, emotion=None, top_indicator="neutral"):
    return {
        "timestamp_ms": t,
        "emotion": emotion or _emo(**{top: 1.0}),
        "indicators": {"depression": 0.0, "anxiety": 0.0, "neutral": 1.0},
        "top_emotion": top,
        "top_indicator": top_indicator,
        "indicator_confidence": 1.0,
        "face_detected": face,
    }


def test_empty_session():
    s = summarise([], duration_ms=0)
    assert s["frame_count"] == 0
    assert s["dominant_emotion"] is None
    assert s["distress_pct"] == 0.0
    assert s["face_detected_pct"] == 0.0
    assert s["emotion_transitions"] == 0


def test_dominant_emotion_picks_highest_mean():
    frames = [_frame(t, "happy") for t in range(0, 6000, 2000)]
    frames.append(_frame(6000, "neutral"))
    s = summarise(frames, duration_ms=8000)
    assert s["dominant_emotion"] == "happy"
    assert s["frame_count"] == 4
    assert s["face_detected_pct"] == 1.0


def test_emotion_transitions_counts_shifts():
    frames = [
        _frame(0, "happy"),
        _frame(2000, "happy"),
        _frame(4000, "sad"),       # 1 transition
        _frame(6000, "sad"),
        _frame(8000, "neutral"),   # 2 transitions
        _frame(10000, "happy"),    # 3 transitions
    ]
    s = summarise(frames, duration_ms=12000)
    assert s["emotion_transitions"] == 3


def test_distress_pct():
    # 6 frames; 4 of them sad/fear/angry → 4/6 ≈ 0.667
    frames = [
        _frame(0, "happy"),
        _frame(2000, "sad"),
        _frame(4000, "fear"),
        _frame(6000, "angry"),
        _frame(8000, "neutral"),
        _frame(10000, "sad"),
    ]
    s = summarise(frames, duration_ms=12000)
    assert abs(s["distress_pct"] - 4 / 6) < 1e-6


def test_no_face_frames_excluded_from_distress_and_transitions():
    frames = [
        _frame(0, "happy", face=True),
        _frame(2000, "sad", face=False),    # skipped from both
        _frame(4000, "sad", face=True),     # this counts as transition vs happy
        _frame(6000, "happy", face=True),   # +1 transition
    ]
    s = summarise(frames, duration_ms=8000)
    # transitions across face-detected frames: happy -> sad -> happy = 2
    assert s["emotion_transitions"] == 2
    # face detected pct = 3/4
    assert abs(s["face_detected_pct"] - 0.75) < 1e-6
    # distress = 1/3 (only one sad face-detected frame among 3 face frames)
    assert abs(s["distress_pct"] - 1 / 3) < 1e-6


def test_emotion_means_sum_to_one_per_label_avg():
    frames = [_frame(0, "happy"), _frame(2000, "sad")]
    s = summarise(frames, duration_ms=4000)
    # mean of (1.0, 0.0) for happy = 0.5; same for sad
    assert abs(s["emotion_means"]["happy"] - 0.5) < 1e-6
    assert abs(s["emotion_means"]["sad"] - 0.5) < 1e-6


def test_hmm_absorbs_single_frame_flicker():
    """A weak one-frame 'angry' spike between strong neutral frames should
    be absorbed by Viterbi smoothing — the raw counter sees 2 transitions
    (neutral->angry, angry->neutral), the smoothed counter sees 0."""
    weak_angry = {
        "angry": 0.45, "disgust": 0.0, "fear": 0.0, "happy": 0.0,
        "neutral": 0.40, "sad": 0.10, "surprise": 0.05,
    }
    strong_neutral = {
        "angry": 0.02, "disgust": 0.0, "fear": 0.02, "happy": 0.02,
        "neutral": 0.90, "sad": 0.02, "surprise": 0.02,
    }
    frames = [_frame(t, "neutral", emotion=strong_neutral) for t in range(0, 20000, 2000)]
    frames[5] = _frame(10000, "angry", emotion=weak_angry)  # one flicker

    s = summarise(frames, duration_ms=20000)
    assert s["emotion_transitions_raw"] == 2
    assert s["emotion_transitions"] == 0
    assert s["dominant_emotion_smoothed"] == "neutral"


def test_hmm_preserves_sustained_burst():
    """A strong 3-frame happy burst should survive smoothing — the
    evidence overwhelms the stickiness prior."""
    strong_happy = {
        "angry": 0.0, "disgust": 0.0, "fear": 0.0, "happy": 0.92,
        "neutral": 0.04, "sad": 0.02, "surprise": 0.02,
    }
    strong_neutral = {
        "angry": 0.02, "disgust": 0.0, "fear": 0.02, "happy": 0.02,
        "neutral": 0.90, "sad": 0.02, "surprise": 0.02,
    }
    seq = ["neutral"] * 4 + ["happy"] * 3 + ["neutral"] * 4
    frames = [
        _frame(i * 2000, top,
               emotion=strong_happy if top == "happy" else strong_neutral)
        for i, top in enumerate(seq)
    ]
    s = summarise(frames, duration_ms=22000)
    # raw and smoothed both = 2 transitions (neutral -> happy -> neutral)
    assert s["emotion_transitions_raw"] == 2
    assert s["emotion_transitions"] == 2
