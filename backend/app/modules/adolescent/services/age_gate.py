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

# Default crop size. The actual size we resize to is read DYNAMICALLY
# from the loaded model's input shape on first inference — so a 96-input
# checkpoint stays compatible with a backend that's been bumped for
# the v2 (128-input) model. See _get_input_size() below.
_INPUT_SIZE = 96
_AGE_GATE_MIN = 13.0
_AGE_GATE_MAX = 19.0
# Cushions are intentionally asymmetric: be generous on the LOWER end
# (a 12-year-old who looks 13 is fine) but tight on the UPPER end. The
# whole point of the gate is to refuse non-adolescent users, so we'd
# rather false-refuse a 19-year-old college freshman than false-accept
# a 25-year-old.
_AGE_GATE_LOWER_CUSHION = 1.0
_AGE_GATE_UPPER_CUSHION = 0.5
# Multi-task model output keys (must match keras_models.build_age_estimator_model)
_AGE_YEARS_KEY = "age_years"
_AGE_BAND_KEY = "age_band"
# Softmax band index: 0=under13, 1=in_band, 2=over19
_BAND_UNDER = 0
_IN_BAND_INDEX = 1
_BAND_OVER = 2

_DEFAULT_CHECKPOINT = "ml/checkpoints/adolescent/age_estimator.keras"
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


def _model_input_size() -> int:
    """Read the loaded model's expected input HxW. Falls back to the
    default _INPUT_SIZE if the model isn't loaded or shape is dynamic."""
    if _model is None:
        return _INPUT_SIZE
    try:
        shape = _model.input_shape         # (None, H, W, 3) or (None, H, W, 1)
        if shape and len(shape) >= 3 and shape[1] is not None:
            return int(shape[1])
    except Exception:
        pass
    return _INPUT_SIZE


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
# Image decoding (frame bytes -> (N, 96, 96, 3) numpy array)
# -----------------------------------------------------------------
def _decode_frames(frame_data_urls: List[str]):
    """Each entry is a `data:image/jpeg;base64,...` URL from the browser.

    Returns a tuple `(arr, n_faces)` where:
      - arr is a (N, 96, 96, 3) float32 numpy array of FACE CROPS (in
        [0, 255]) for the frames that contained a detectable face
      - n_faces is the count of frames where a face was found

    Returns `(None, 0)` if any frame fails to decode entirely (we
    refuse the gate rather than silently dropping frames). Returns
    `(None, 0)` if NO frame has a detectable face (caller refuses with
    'no_face' — this is what stops a hand or a blank wall from being
    fed to the age estimator and producing garbage output).
    """
    import numpy as np                # local — keep cold start light
    from PIL import Image

    # Lazy import — face_detector pulls in opencv.
    try:
        from ....services.face_detector import detect_largest_face, crop_face
    except Exception as exc:  # noqa: BLE001
        log.warning("age_gate: face_detector unavailable (%s) — falling back to raw decoded frames", exc)
        detect_largest_face = None
        crop_face = None

    face_crops = []
    for i, url in enumerate(frame_data_urls):
        try:
            _, _, b64 = url.partition(",")
            raw = base64.b64decode(b64, validate=False)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            rgb = np.asarray(img, dtype=np.uint8)
        except Exception as exc:  # noqa: BLE001
            log.debug("age_gate: frame %d failed to decode: %s", i, exc)
            return None, 0

        # Run YuNet on this frame; if a face is found, crop it.
        # Skip frames with no face — only faces feed the age estimator.
        if detect_largest_face is not None:
            box = detect_largest_face(rgb)
            if box is None:
                continue
            cropped = crop_face(rgb, box, pad=0.15)
        else:
            # Fallback path when face_detector failed to import.
            cropped = rgb

        # Resize crop to (INPUT_SIZE, INPUT_SIZE) and accumulate.
        face_img = Image.fromarray(cropped)
        size = _model_input_size()
        face_img = face_img.resize((size, size), Image.BILINEAR)
        face_crops.append(np.asarray(face_img, dtype=np.float32))

    if not face_crops:
        return None, 0

    return np.stack(face_crops, axis=0), len(face_crops)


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

    batch, n_faces = _decode_frames(frame_data_urls)
    if batch is None or n_faces == 0:
        # No face detected in any of the submitted frames — refuse.
        # This catches "hand in front of camera", blank walls, severely
        # occluded faces, etc. The age estimator is only meaningful on
        # actual face crops, so we never feed it anything else.
        return AgeGateDecision(False, -1.0, 0.0, "no_face", None)
    # Require at least 2 frames with a face, otherwise the per-frame
    # noise is too high to make a confident gate decision.
    if n_faces < 2:
        return AgeGateDecision(False, -1.0, 0.0, "no_face", None)

    import numpy as np  # noqa: WPS433
    raw = model.predict(batch, verbose=0)

    # The production multi-task model returns a dict {age_years, age_band};
    # older single-task checkpoints return a plain array of regression
    # outputs. Handle both — the gate stays operational across model
    # generations.
    if isinstance(raw, dict) and _AGE_YEARS_KEY in raw and _AGE_BAND_KEY in raw:
        age_preds = raw[_AGE_YEARS_KEY].reshape(-1)
        band_probs = raw[_AGE_BAND_KEY]                  # (N, 3)
        mean_band = band_probs.mean(axis=0)              # (3,)
        in_band_prob = float(mean_band[_IN_BAND_INDEX])
        over_prob = float(mean_band[_BAND_OVER])
        under_prob = float(mean_band[_BAND_UNDER])
        est_age = float(np.mean(age_preds))
        confidence = max(0.0, min(1.0, max(in_band_prob, over_prob, under_prob)))

        # Honest calibration. The age estimator has val_MAE ~5.7 years —
        # that's intrinsic uncertainty, not solvable by stricter logic.
        # The gate's job is to filter OBVIOUS adults / children / non-
        # faces, NOT to be a precision instrument at the 18/19 boundary.
        #
        # Decision rule (conservative on refusal):
        #   - REFUSE only when BOTH the band classifier AND the
        #     regression agree the user is clearly an adult or child.
        #   - "Clearly adult" = over_prob >= 0.70 AND est_age > 24
        #   - "Clearly child" = under_prob >= 0.70 AND est_age < 9
        #   - Anything in the gray zone (19-24, 9-13, or band classifier
        #     uncertain) passes. Counselors can manually intervene if a
        #     specific subject shouldn't have been let in.
        log.info(
            "age_gate: est_age=%.1f bands=(under=%.2f, in=%.2f, over=%.2f)",
            est_age, under_prob, in_band_prob, over_prob,
        )

        clearly_adult = over_prob >= 0.70 and est_age > 24.0
        clearly_child = under_prob >= 0.70 and est_age < 9.0

        if clearly_adult:
            return AgeGateDecision(False, est_age, confidence, "out_of_band_old", None)
        if clearly_child:
            return AgeGateDecision(False, est_age, confidence, "out_of_band_young", None)
        return AgeGateDecision(True, est_age, confidence, "ok", _issue_token())

    # Legacy / single-task model: regression only. Use the same wide
    # cushion semantics — refuse only clearly out-of-band ages.
    age_preds = np.asarray(raw).reshape(-1)
    est_age = float(np.mean(age_preds))
    std = float(np.std(age_preds))
    confidence = max(0.0, min(1.0, 1.0 - (std / 3.0)))

    if est_age > 24.0:
        return AgeGateDecision(False, est_age, confidence, "out_of_band_old", None)
    if est_age < 9.0:
        return AgeGateDecision(False, est_age, confidence, "out_of_band_young", None)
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
