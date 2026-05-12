"""
Inference service.

The trained CNN outputs 7 FER-2013 emotion classes
(angry, disgust, fear, happy, neutral, sad, surprise). On top of that we
*derive* a 3-class wellbeing indicator (depression / anxiety / neutral) by
mapping the relevant emotion probabilities — this is a transparent
post-processing step, not a separate model.

Falls back to a deterministic hash-based stub when no checkpoint is loaded
(used by CI and pre-training deploys). For backward compatibility we also
detect 3-output legacy checkpoints and surface only the `indicators` field.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import get_settings
from ..utils.algorithms import LRUCache
from .face_detector import crop_face, detect_largest_face
from .preprocessor import decode_image, preprocess

log = logging.getLogger(__name__)

EMOTION_LABELS: Tuple[str, ...] = (
    "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise",
)
INDICATOR_LABELS: Tuple[str, ...] = ("depression", "anxiety", "neutral")


def _derive_indicators(emotion: Dict[str, float]) -> Dict[str, float]:
    """Map 7-class emotion probabilities to the 3-class wellbeing proxy.

    Transparent mapping:
      depression   = P(sad)
      anxiety      = P(fear)
      neutral_pool = P(neutral) + P(happy)

    Then renormalised so the three sum to 1.0. Other emotions (angry,
    disgust, surprise) intentionally aren't routed into the indicators —
    they're available in the emotion view.
    """
    raw = {
        "depression": emotion.get("sad", 0.0),
        "anxiety":    emotion.get("fear", 0.0),
        "neutral":    emotion.get("neutral", 0.0) + emotion.get("happy", 0.0),
    }
    total = sum(raw.values())
    if total <= 0.0:
        return {"depression": 1 / 3, "anxiety": 1 / 3, "neutral": 1 / 3}
    return {k: v / total for k, v in raw.items()}


class PredictionResult:
    __slots__ = ("emotion", "indicators", "face_detected")

    def __init__(
        self,
        emotion: Optional[Dict[str, float]],
        indicators: Dict[str, float],
        face_detected: bool,
    ) -> None:
        self.emotion = emotion
        self.indicators = indicators
        self.face_detected = face_detected


class _ModelWrapper:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self._loaded = False
        self._output_size: int = 0

    def _try_load(self) -> None:
        path = Path(get_settings().model_path)
        if not path.exists():
            log.warning("Model checkpoint not found at %s — using stub classifier", path)
            return
        try:  # pragma: no cover - heavy import only when checkpoint exists
            import tensorflow as tf  # noqa: WPS433

            self._model = tf.keras.models.load_model(str(path))
            self._output_size = int(self._model.output_shape[-1])
            log.info(
                "Loaded CNN model from %s (output_size=%d)",
                path, self._output_size,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to load model: %s — falling back to stub", exc)
            self._model = None
            self._output_size = 0

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._try_load()
            self._loaded = True

    @property
    def output_size(self) -> int:
        self.ensure_loaded()
        return self._output_size or 7  # default to 7 (new architecture)

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        self.ensure_loaded()
        if self._model is not None:
            return self._model.predict(tensor, verbose=0)[0]
        # Deterministic stub: 7 hash-derived softmax values
        digest = hashlib.sha256(tensor.tobytes()).digest()
        raw = np.array([digest[i] for i in range(7)], dtype=np.float32)
        exp = np.exp(raw - raw.max())
        return exp / exp.sum()


_model = _ModelWrapper()
_cache: Optional[LRUCache[str, PredictionResult]] = None


def _get_cache() -> LRUCache[str, PredictionResult]:
    global _cache
    if _cache is None:
        _cache = LRUCache(capacity=get_settings().prediction_cache_size)
    return _cache


def _content_key(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def predict_from_bytes(raw: bytes) -> PredictionResult:
    """Run the full pipeline: face crop → resize/normalize → CNN → emotions
    (7-class) + derived wellbeing indicators (3-class). Cached by image
    content hash so repeat uploads skip recomputation."""
    if not raw:
        raise ValueError("empty image payload")

    key = _content_key(raw)
    cache = _get_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached

    rgb = decode_image(raw)
    box = detect_largest_face(rgb)
    face_detected = box is not None
    if face_detected:
        rgb = crop_face(rgb, box)  # type: ignore[arg-type]
        # re-encode crop to bytes so preprocess() runs the same code path
        from PIL import Image
        import io

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        raw_for_pp = buf.getvalue()
    else:
        raw_for_pp = raw

    tensor, _ = preprocess(raw_for_pp, size=get_settings().model_input_size)
    probs = _model.predict(tensor)

    if len(probs) == 7:
        emotion = {EMOTION_LABELS[i]: float(probs[i]) for i in range(7)}
        indicators = _derive_indicators(emotion)
    elif len(probs) == 3:
        # legacy checkpoint: only indicators, no emotion view
        emotion = None
        indicators = {INDICATOR_LABELS[i]: float(probs[i]) for i in range(3)}
    else:
        raise RuntimeError(f"unexpected model output size: {len(probs)}")

    result = PredictionResult(emotion=emotion, indicators=indicators, face_detected=face_detected)
    cache.put(key, result)
    return result


def cache_stats() -> Dict[str, int]:
    return _get_cache().stats()
