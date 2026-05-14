"""
Age gate — refuses screenings for users outside the adolescent age band.

The Adolescent module is designed and trained for high-school students
(roughly 13-18). Letting an arbitrary adult or child run a session and
receive construct estimates would (a) produce miscalibrated output,
(b) misrepresent the platform's scope, and (c) create liability around
non-clinical "assessment" of a population the model wasn't designed
for. So the front door runs a face-age estimator first and hard-refuses
when the estimate falls outside the cushioned [13-1, 19+2] band.

The estimator is a from-scratch Keras CNN trained on UTKFace via the
unified Colab notebook in ml/adolescent/. The checkpoint is loaded
lazily on first request and cached process-wide.

Env vars:
  ADOLESCENT_AGE_GATE_PATH      — full path to age_estimator.keras
                                  (defaults to ml/checkpoints/adolescent/
                                  age_estimator.keras if unset).
  ADOLESCENT_AGE_GATE_BYPASS    — non-empty string disables the gate
                                  entirely. Use only for dev / demo.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import List, Optional

log = logging.getLogger(__name__)

# Match the constants in ml/adolescent/keras_models.py — duplicated here
# so the backend doesn't import the training-time module (which imports
# tensorflow.keras eagerly).
_INPUT_SIZE = 64
_AGE_GATE_MIN = 13.0
_AGE_GATE_MAX = 19.0
_AGE_GATE_LOWER_CUSHION = 1.0
_AGE_GATE_UPPER_CUSHION = 2.0

_DEFAULT_CHECKPOINT = "backend/ml/checkpoints/adolescent/age_estimator.keras"
_MODEL_PATH_ENV = "ADOLESCENT_AGE_GATE_PATH"
_BYPASS_ENV = "ADOLESCENT_AGE_GATE_BYPASS"

# Gate-pass tokens are short-lived. The frontend completes the gate,
# receives a token, and includes it in the body of POST /screenings.
# The server validates the token + that it hasn't expired. This means
# a refused user can't bypass by just calling /screenings directly.
_TOKEN_TTL_SECONDS = 600
_active_tokens: dict[str, float] = {}
_tokens_lock = Lock()


@dataclass
class AgeGateDecision:
    pass_: bool
    estimated_age: float
    confidence: float          # 0..1 — proxy from per-frame variance
    reason: str                # "ok" | "out_of_band_young" | "out_of_band_old" | "no_face" | "bypass"
    token: Optional[str]       # set iff pass_ is True


# -----------------------------------------------------------------
# Model loading (lazy)
# -----------------------------------------------------------------
_model = None
_model_lock = Lock()


def _resolve_checkpoint_path() -> Optional[Path]:
    explicit = os.environ.get(_MODEL_PATH_ENV, "").strip()
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    # Fall back to the default committed location.
    p = Path(_DEFAULT_CHECKPOINT)
    return p if p.is_file() else None


def _load_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        path = _resolve_checkpoint_path()
        if path is None:
            return None
        try:
            # Lazy import — tensorflow is heavy and the runtime stub
            # path works without it.
            from tensorflow import keras  # type: ignore
            _model = keras.models.load_model(str(path), compile=False)
            log.info("age_gate: loaded checkpoint %s", path)
        except Exception as exc:  # noqa: BLE001
            log.warning("age_gate: failed to load %s: %s", path, exc)
            return None
        return _model


# -----------------------------------------------------------------
# Image decoding (frame bytes -> (N, 64, 64, 3) numpy array)
# -----------------------------------------------------------------
def _decode_frames(frame_data_urls: List[str]):
    """Each entry is a `data:image/jpeg;base64,...` URL from the browser.

    Returns a (N, 64, 64, 3) float32 numpy array in [0, 255], or None
    if any frame fails to decode (we refuse the gate rather than silently
    dropping frames).
    """
    import numpy as np                # local — keep cold start light
    from PIL import Image

    out = np.empty((len(frame_data_urls), _INPUT_SIZE, _INPUT_SIZE, 3), dtype=np.float32)
    for i, url in enumerate(frame_data_urls):
        try:
            _, _, b64 = url.partition(",")
            raw = base64.b64decode(b64, validate=False)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img = img.resize((_INPUT_SIZE, _INPUT_SIZE), Image.BILINEAR)
            out[i] = np.asarray(img, dtype=np.float32)
        except Exception as exc:  # noqa: BLE001
            log.debug("age_gate: frame %d failed to decode: %s", i, exc)
            return None
    return out


# -----------------------------------------------------------------
# Public API
# -----------------------------------------------------------------
def is_bypassed() -> bool:
    return bool(os.environ.get(_BYPASS_ENV, "").strip())


def evaluate(frame_data_urls: List[str]) -> AgeGateDecision:
    """Run the gate on the provided frames. Frames should be a small
    batch (we recommend 6-8) of the same person captured from the
    webcam during pre-flight."""

    if is_bypassed():
        token = _issue_token()
        return AgeGateDecision(
            pass_=True, estimated_age=-1.0, confidence=0.0,
            reason="bypass", token=token,
        )

    if not frame_data_urls:
        return AgeGateDecision(False, -1.0, 0.0, "no_face", None)

    model = _load_model()
    if model is None:
        # Fail-open ONLY when no checkpoint is configured. This keeps
        # local dev runnable; production must ship with the checkpoint
        # in place or have ADOLESCENT_AGE_GATE_BYPASS set explicitly.
        log.warning("age_gate: no model configured — failing open")
        return AgeGateDecision(
            pass_=True, estimated_age=-1.0, confidence=0.0,
            reason="bypass", token=_issue_token(),
        )

    batch = _decode_frames(frame_data_urls)
    if batch is None:
        return AgeGateDecision(False, -1.0, 0.0, "no_face", None)

    import numpy as np  # noqa: WPS433
    preds = model.predict(batch, verbose=0).reshape(-1)
    est_age = float(np.mean(preds))
    std = float(np.std(preds))
    # Confidence proxy: tighter inter-frame agreement = higher conf.
    # std ~ 1.5 maps to 0.5; std ~ 0 maps to ~1.0.
    confidence = max(0.0, min(1.0, 1.0 - (std / 3.0)))

    low = _AGE_GATE_MIN - _AGE_GATE_LOWER_CUSHION
    high = _AGE_GATE_MAX + _AGE_GATE_UPPER_CUSHION

    if est_age < low:
        return AgeGateDecision(False, est_age, confidence, "out_of_band_young", None)
    if est_age > high:
        return AgeGateDecision(False, est_age, confidence, "out_of_band_old", None)
    return AgeGateDecision(True, est_age, confidence, "ok", _issue_token())


def consume_token(token: str) -> bool:
    """Validate + consume a one-time gate-pass token. Returns True iff
    the token was issued by `evaluate` and is still within its TTL."""
    if is_bypassed():
        return True
    if not token:
        return False
    with _tokens_lock:
        issued_at = _active_tokens.pop(token, None)
    if issued_at is None:
        return False
    return (time.time() - issued_at) <= _TOKEN_TTL_SECONDS


def _issue_token() -> str:
    token = secrets.token_urlsafe(32)
    with _tokens_lock:
        _active_tokens[token] = time.time()
        # opportunistic garbage collection
        cutoff = time.time() - _TOKEN_TTL_SECONDS
        for t, ts in list(_active_tokens.items()):
            if ts < cutoff:
                _active_tokens.pop(t, None)
    return token


__all__ = ["AgeGateDecision", "evaluate", "consume_token", "is_bypassed"]
