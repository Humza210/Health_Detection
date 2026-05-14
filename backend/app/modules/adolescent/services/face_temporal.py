"""
Face-temporal model — Phase A stub.

The production model is a CNN-LSTM trained from scratch:
  frames ─► CNN backbone (per-frame embedding, 128-d) ─► LSTM over time
  ─► hidden state ─► dense head → construct softmax + arousal/valence

For now, this stub aggregates the per-frame emotion distributions (from
the Telehealth FER pipeline) over the screening window into a coarse
per-construct vector. It exists so the end-to-end screening flow is
demonstrable while the real model is being trained. The interface
(`analyse_face_sequence`) is what the real model will replace — no
upstream caller needs to change.

Replacement plan (Phase B):
  1. C++ pybind11 ring-buffer for the per-frame embeddings (constant-time
     sliding window).
  2. PyTorch / TF CNN-LSTM trained on AFEW-VA + AffWild2.
  3. Swap the implementation of `analyse_face_sequence` to call the
     trained model; keep this stub behind `if not _MODEL_LOADED`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

# Construct weights — which emotions contribute to which construct.
# Each row sums to 1.0 over emotion classes, hand-tuned by clinical
# intuition rather than learned. The real model replaces this whole
# matrix with a trained one.
_CONSTRUCT_WEIGHTS: Dict[str, Dict[str, float]] = {
    "social_anxiety":  {"fear": 0.55, "sad": 0.15, "neutral": 0.10, "disgust": 0.10, "surprise": 0.10},
    "school_stress":   {"fear": 0.35, "angry": 0.25, "sad": 0.20, "neutral": 0.20},
    "low_mood":        {"sad": 0.65, "neutral": 0.20, "disgust": 0.15},
    "withdrawal":      {"neutral": 0.50, "sad": 0.40, "disgust": 0.10},
    "irritability":    {"angry": 0.65, "disgust": 0.25, "fear": 0.10},
    "sleep_distress":  {"neutral": 0.45, "sad": 0.35, "disgust": 0.20},
    "peer_conflict":   {"angry": 0.50, "fear": 0.30, "disgust": 0.20},
    "somatic":         {"disgust": 0.50, "fear": 0.30, "sad": 0.20},
}


@dataclass
class FaceTemporalOutput:
    construct_scores: Dict[str, float]
    frame_count: int
    face_detected_pct: float


def _frame_emotion_mean(frames: Iterable[Mapping]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    n = 0
    for f in frames:
        em = f.get("emotion") if isinstance(f, dict) else getattr(f, "emotion", None)
        if not em:
            continue
        n += 1
        for k, v in em.items():
            totals[k] = totals.get(k, 0.0) + float(v)
    if n == 0:
        return {}
    return {k: v / n for k, v in totals.items()}


def analyse_face_sequence(frames: Iterable[Mapping]) -> FaceTemporalOutput:
    """Reduce a screening's per-frame predictions to construct magnitudes.

    Inputs are the FramePrediction dicts collected during the screening.
    Output is a 0..1 score per construct, plus simple quality metrics.

    PHASE A STUB: linear projection of mean-emotion onto the construct
    matrix above. PHASE B replaces this entire function body with a
    CNN-LSTM inference call.
    """
    frames_list = list(frames)
    if not frames_list:
        return FaceTemporalOutput(
            construct_scores={k: 0.0 for k in _CONSTRUCT_WEIGHTS},
            frame_count=0,
            face_detected_pct=0.0,
        )

    face_pct = sum(
        1 for f in frames_list
        if (f.get("face_detected") if isinstance(f, dict) else getattr(f, "face_detected", True))
    ) / len(frames_list)

    mean_emotions = _frame_emotion_mean(frames_list)

    scores: Dict[str, float] = {}
    for construct, weights in _CONSTRUCT_WEIGHTS.items():
        s = 0.0
        for emotion, w in weights.items():
            s += w * mean_emotions.get(emotion, 0.0)
        # clamp into [0, 1]; the linear combination is already bounded by
        # the weight rows summing to 1.0, but the per-emotion means can be
        # softmaxed and we may exceed 1.0 if multiple emotions co-fire.
        scores[construct] = max(0.0, min(1.0, s))

    return FaceTemporalOutput(
        construct_scores=scores,
        frame_count=len(frames_list),
        face_detected_pct=face_pct,
    )
