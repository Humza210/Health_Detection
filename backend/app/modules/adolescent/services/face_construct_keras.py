"""
Keras-backed face construct predictor.

When `face_construct.keras` is present at the configured path, this
module loads it once and exposes `predict_from_frames` returning the
8 construct sigmoid scores averaged across the supplied frames.

This is the production path for the Adolescent face construct
estimator — replaces the heuristic stub in `face_temporal.py` once a
trained checkpoint ships. The two paths produce the same `(name,
score)` dict shape so callers can switch over without further changes.

Env vars:
  ADOLESCENT_FACE_MODEL_PATH — full path to face_construct.keras
                               (defaults to
                               backend/ml/checkpoints/adolescent/
                               face_construct.keras).
"""
from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

log = logging.getLogger(__name__)

_INPUT_SIZE = 64
_DEFAULT_CHECKPOINT = "backend/ml/checkpoints/adolescent/face_construct.keras"
_MODEL_PATH_ENV = "ADOLESCENT_FACE_MODEL_PATH"

# Must stay in sync with ml/adolescent/keras_models.py::CONSTRUCTS.
CONSTRUCTS = (
    "social_anxiety",
    "school_stress",
    "low_mood",
    "withdrawal",
    "irritability",
    "sleep_distress",
    "peer_conflict",
    "somatic",
)

_model = None
_lock = Lock()


def _resolve_path() -> Optional[Path]:
    explicit = os.environ.get(_MODEL_PATH_ENV, "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    p = Path(_DEFAULT_CHECKPOINT)
    return p if p.is_file() else None


def _load():
    global _model
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        path = _resolve_path()
        if path is None:
            return None
        try:
            from tensorflow import keras  # noqa: WPS433
            _model = keras.models.load_model(str(path), compile=False)
            log.info("face_construct: loaded checkpoint %s", path)
        except Exception as exc:  # noqa: BLE001
            log.warning("face_construct: failed to load %s: %s", path, exc)
            return None
        return _model


def is_available() -> bool:
    return _load() is not None


def predict_from_data_urls(frame_data_urls: List[str]) -> Dict[str, float]:
    """Decode a small batch of `data:image/...;base64,...` URLs and run
    the construct estimator. Returns a {construct: score} dict with
    scores in [0, 1], averaged across the supplied frames."""
    model = _load()
    if model is None or not frame_data_urls:
        return {}

    import numpy as np            # noqa: WPS433
    from PIL import Image          # noqa: WPS433

    batch = np.empty((len(frame_data_urls), _INPUT_SIZE, _INPUT_SIZE, 3),
                     dtype=np.float32)
    for i, url in enumerate(frame_data_urls):
        try:
            _, _, b64 = url.partition(",")
            raw = base64.b64decode(b64, validate=False)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img = img.resize((_INPUT_SIZE, _INPUT_SIZE), Image.BILINEAR)
            batch[i] = np.asarray(img, dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            log.debug("face_construct: frame %d decode failed: %s", i, exc)
            return {}

    preds = model.predict(batch, verbose=0)  # (N, 8) sigmoids
    mean = preds.mean(axis=0)
    return {name: float(mean[i]) for i, name in enumerate(CONSTRUCTS)}


__all__ = ["CONSTRUCTS", "is_available", "predict_from_data_urls"]
