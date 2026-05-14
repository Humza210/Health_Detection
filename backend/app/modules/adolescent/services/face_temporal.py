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

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Dict, Iterable, Mapping, Optional

log = logging.getLogger(__name__)

# Optional torch import — we lazy-load it inside the trained-model class
# so the stub path doesn't pay the torch import cost on every cold start.
_torch = None
_AdolescentFaceTemporalNet = None  # type: ignore


def _ensure_torch():
    global _torch, _AdolescentFaceTemporalNet
    if _torch is not None:
        return _torch
    try:
        import torch  # noqa: F401
        from ml.adolescent.face_temporal_model import AdolescentFaceTemporalNet
    except Exception as exc:  # noqa: BLE001
        log.debug("torch / face_temporal_model not importable: %s", exc)
        return None
    _torch = torch
    _AdolescentFaceTemporalNet = AdolescentFaceTemporalNet
    return _torch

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


# ---------------------------------------------------------------------
# Trained-model adapter (Phase B-2). When ADOLESCENT_FACE_MODEL_PATH
# points at a stage-2 checkpoint produced by ml/adolescent/
# train_face_temporal.py, this class loads it lazily and exposes
# `predict_from_crops(crops)` returning per-construct sigmoid scores.
#
# The runtime aggregator on /finalise still uses `analyse_face_sequence`
# (the stub) until a follow-up commit persists raw face crops per
# screening — at that point the composer will prefer the trained model
# when one is loaded and fall back to the stub when not.
# ---------------------------------------------------------------------
_MODEL_PATH_ENV = "ADOLESCENT_FACE_MODEL_PATH"
_model_singleton: Optional["TrainedFaceTemporalModel"] = None
_model_lock = Lock()


class TrainedFaceTemporalModel:
    """Wrapper around the trained AdolescentFaceTemporalNet.

    Designed for inference only — keeps the model in eval() mode on
    CPU, no autograd. Loads once per process; the singleton is shared
    across requests.
    """

    INPUT_SIZE = 64
    NORMALISE_MEAN = (0.485, 0.456, 0.406)
    NORMALISE_STD = (0.229, 0.224, 0.225)

    def __init__(self, checkpoint_path: str):
        torch = _ensure_torch()
        if torch is None:
            raise RuntimeError("torch / model package not importable")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        self.constructs = ckpt.get("constructs")
        net = _AdolescentFaceTemporalNet()
        sd = ckpt.get("state_dict") or ckpt
        net.load_state_dict(sd, strict=False)
        net.eval()
        self.net = net
        log.info("loaded face-temporal checkpoint: %s", checkpoint_path)

    def predict_from_crops(self, crops) -> Dict[str, float]:
        """`crops` is a (T, 3, 64, 64) numpy array (or torch tensor) of
        already-normalised face crops. Returns a dict {construct: 0..1}."""
        torch = _ensure_torch()
        if torch is None:
            return {}
        if not torch.is_tensor(crops):
            crops = torch.as_tensor(crops, dtype=torch.float32)
        if crops.dim() == 4:
            crops = crops.unsqueeze(0)   # (1, T, 3, 64, 64)
        with torch.no_grad():
            scores = self.net.predict_constructs(crops)[0]
        return {name: float(scores[i].item()) for i, name in enumerate(self.constructs)}


def get_trained_model() -> Optional[TrainedFaceTemporalModel]:
    """Lazy singleton accessor. Returns None if no checkpoint is
    configured or loading fails — callers should fall back to
    `analyse_face_sequence` (the stub) in that case."""
    global _model_singleton
    if _model_singleton is not None:
        return _model_singleton
    path = os.environ.get(_MODEL_PATH_ENV, "").strip()
    if not path or not Path(path).is_file():
        return None
    with _model_lock:
        if _model_singleton is not None:
            return _model_singleton
        try:
            _model_singleton = TrainedFaceTemporalModel(path)
        except Exception as exc:  # noqa: BLE001
            log.warning("face-temporal checkpoint load failed: %s", exc)
            return None
        return _model_singleton
