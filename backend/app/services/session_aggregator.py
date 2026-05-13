"""
Compute summary statistics for a telehealth session from its captured frames.

Designed for clinician review — the metrics are descriptive, not diagnostic:

* `dominant_emotion` — which emotion topped the most frames
* `emotion_means` — average score per emotion across the session
* `emotion_transitions` — how many times the top emotion *changed* between
  frames (a proxy for "emotional volatility")
* `distress_pct` — fraction of face-detected frames where sad/fear/angry
  was the top emotion (proxy for time-spent-in-negative-affect)
* `face_detected_pct` — fraction of frames where a face was visible
  (signals video quality / patient framing)
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

from .emotion_hmm import smooth as _viterbi_smooth

EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
DISTRESS_EMOTIONS = {"sad", "fear", "angry"}


def _empty_means() -> Dict[str, float]:
    return {label: 0.0 for label in EMOTION_LABELS}


def summarise(frames: List[Mapping], duration_ms: int) -> Dict:
    """Return a dict shaped like SessionSummary. Pure function — no IO.

    Volatility metrics use HMM/Viterbi smoothing over the per-frame
    emotion distributions (see services/emotion_hmm.py) so a single
    noisy frame can't masquerade as a real mood change. The raw,
    per-frame transition count is preserved as `emotion_transitions_raw`
    for debugging; `emotion_transitions` is the smoothed count and is
    what the UI shows.
    """
    n = len(frames)
    if n == 0:
        return {
            "duration_ms": int(duration_ms),
            "frame_count": 0,
            "face_detected_pct": 0.0,
            "dominant_emotion": None,
            "emotion_means": _empty_means(),
            "emotion_transitions": 0,
            "emotion_transitions_raw": 0,
            "dominant_emotion_smoothed": None,
            "distress_pct": 0.0,
        }

    # mean per emotion
    means = _empty_means()
    counts_with_emotion = 0
    for f in frames:
        em = f.get("emotion")
        if not em:
            continue
        counts_with_emotion += 1
        for label in EMOTION_LABELS:
            means[label] += float(em.get(label, 0.0))
    if counts_with_emotion > 0:
        for label in EMOTION_LABELS:
            means[label] /= counts_with_emotion
    else:
        # legacy 3-class records — leave means at zero, fall through
        pass

    # face detected percentage
    face_pct = sum(1 for f in frames if f.get("face_detected")) / n

    # dominant emotion = the one with highest mean (if we have emotion data)
    dominant = None
    if counts_with_emotion > 0:
        dominant = max(means, key=means.get)

    # Raw per-frame transition count (kept for debugging / regression).
    raw_transitions = 0
    prev_top = None
    for f in frames:
        if not f.get("face_detected"):
            continue
        top = f.get("top_emotion") or f.get("top_indicator")
        if prev_top is not None and top != prev_top:
            raw_transitions += 1
        prev_top = top

    # HMM-smoothed transition count + smoothed dominant emotion. Viterbi
    # over the per-frame emotion distributions collapses sub-second
    # flickers into clinically-meaningful runs (see emotion_hmm.py).
    smoothed = _viterbi_smooth(frames)
    transitions = smoothed.transition_count
    dominant_smoothed = smoothed.dominant

    # distress % among face-detected frames
    distress_frames = 0
    face_frames = 0
    for f in frames:
        if not f.get("face_detected"):
            continue
        face_frames += 1
        top = f.get("top_emotion")
        if top in DISTRESS_EMOTIONS:
            distress_frames += 1
    distress_pct = (distress_frames / face_frames) if face_frames else 0.0

    return {
        "duration_ms": int(duration_ms),
        "frame_count": n,
        "face_detected_pct": face_pct,
        "dominant_emotion": dominant,
        "emotion_means": means,
        "emotion_transitions": transitions,
        "emotion_transitions_raw": raw_transitions,
        "dominant_emotion_smoothed": dominant_smoothed,
        "distress_pct": distress_pct,
    }
