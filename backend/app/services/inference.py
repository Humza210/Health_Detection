"""
Inference service.

Lazily loads the Keras model on first use; falls back to a deterministic
hash-based pseudo-classifier when no checkpoint is available (so the API,
frontend, and CI can all run end-to-end without a 200 MB weights file).
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from ..config import get_settings
from ..utils.algorithms import LRUCache
from .face_detector import crop_face, detect_largest_face
from .preprocessor import decode_image, preprocess

log = logging.getLogger(__name__)

LABELS = ("depression", "anxiety", "neutral")


class _ModelWrapper:
    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()
        self._loaded = False

    def _try_load(self) -> None:
        path = Path(get_settings().model_path)
        if not path.exists():
            log.warning("Model checkpoint not found at %s — using stub classifier", path)
            return
        try:  # pragma: no cover - heavy import only when checkpoint exists
            import tensorflow as tf  # noqa: WPS433

            self._model = tf.keras.models.load_model(str(path))
            log.info("Loaded CNN model from %s", path)
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to load model: %s — falling back to stub", exc)
            self._model = None

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._try_load()
            self._loaded = True

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        self.ensure_loaded()
        if self._model is not None:
            return self._model.predict(tensor, verbose=0)[0]
        # Deterministic stub: derive softmax-ish scores from a hash of the
        # tensor so identical inputs return identical outputs.
        digest = hashlib.sha256(tensor.tobytes()).digest()
        raw = np.array([digest[0], digest[1], digest[2]], dtype=np.float32)
        exp = np.exp(raw - raw.max())
        return exp / exp.sum()


_model = _ModelWrapper()
_cache: Optional[LRUCache[str, Tuple[Dict[str, float], bool]]] = None


def _get_cache() -> LRUCache[str, Tuple[Dict[str, float], bool]]:
    global _cache
    if _cache is None:
        _cache = LRUCache(capacity=get_settings().prediction_cache_size)
    return _cache


def _content_key(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def predict_from_bytes(raw: bytes) -> Tuple[Dict[str, float], bool]:
    """Return (label→prob mapping, face_detected)."""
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
    scores = {label: float(probs[i]) for i, label in enumerate(LABELS)}
    result = (scores, face_detected)
    cache.put(key, result)
    return result


def cache_stats() -> Dict[str, int]:
    return _get_cache().stats()
