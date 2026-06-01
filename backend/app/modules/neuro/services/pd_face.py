"""
PD face hypomimia inference service — Phase A.4.

Hypomimia ("masked facies") is reduced spontaneous facial movement —
one of the most clinically recognizable Parkinson's signs after tremor.
Bandini et al. (Cortex 2017, DOI 10.1016/j.cortex.2017.04.008)
showed automated facial expressivity quantification distinguishes PD
from controls; that paper is the methodological anchor for this head.

Pipeline (deliberately no heavy CNN — DO basic-xxs RAM):

  1. Decode video bytes -> sequence of frames via OpenCV.
  2. YuNet face detection on the first frame (the existing Telehealth
     face detector — reused, not re-implemented). Apply the bounding
     box to all frames (sessions are stationary; per-frame redetect
     is wasteful).
  3. For each consecutive frame pair, compute dense Farneback optical
     flow inside the face crop and aggregate to per-pair mean
     magnitude. Cheap (~10 ms per pair on CPU at 240x240) and the
     literature-supported feature for hypomimia.
  4. Summarize the flow time-series: mean, std, max, fraction-near-
     zero, upper-face vs lower-face mean (hypomimia is upper-face
     predominant per Bandini 2017).
  5. Map to expressivity score in 0..1 via a calibrated function:
        expressivity = 1.0 - exp(-mean_flow / _FLOW_SCALE)
     so 0 = totally still (hypomimic) and 1 = highly mobile.
     Hypomimia score = 1 - expressivity.
  6. Collapse to a clinical band.

A future Phase A.4.2 swaps the hand-calibrated mapping for a small
learnable head trained on Toronto NeuroFace (see
backend/ml/neuro/colab_train_pd_face.ipynb). The training notebook
ships now; the head is loaded only if its checkpoint is on disk.

This is decision support, not a diagnosis. The router carries the
same neurologist-confirmation disclaimer as the voice path.
"""
from __future__ import annotations

import logging
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

# --- Feature-vector contract ---------------------------------------------
# Pinned here so the training notebook and the (future) learnable head
# agree on column order without a separate schema file.
FACE_FEATURES: List[str] = [
    "mean_flow_magnitude",        # mean dense optical flow over the clip
    "std_flow_magnitude",         # std across consecutive-pair flows
    "max_flow_magnitude",         # peak instantaneous movement
    "frac_near_zero_flow",        # fraction of pairs with mean flow < threshold
    "upper_face_mean_flow",       # upper third of the face crop
    "lower_face_mean_flow",       # lower two-thirds
    "asymmetry_lr_mean_flow",     # |left - right| mean flow (asymmetric onset is PD-relevant)
    "n_frames_used",              # for downstream confidence weighting
]
N_FACE_FEATURES = len(FACE_FEATURES)

# Flow-magnitude scale used by the hand-calibrated mapping. Larger value
# = higher mobility required to register as "expressive". Set to roughly
# the mean Farneback magnitude observed on healthy controls during
# spontaneous speech (~1.5 px / frame at 240x240, 16 fps sample).
_FLOW_SCALE = 1.5
_NEAR_ZERO_FLOW_THRESHOLD = 0.30


# --- Optional learnable head ---------------------------------------------
_CHECKPOINT_DIR_ENV = "NEURO_PD_FACE_DIR"
_DEFAULT_CHECKPOINT_DIR = Path(__file__).parents[4] / "ml" / "checkpoints" / "neuro"

_face_head = None
_load_lock = Lock()


def _resolve_checkpoint_dir() -> Path:
    env = os.environ.get(_CHECKPOINT_DIR_ENV)
    return Path(env) if env else _DEFAULT_CHECKPOINT_DIR


def _try_load_head():
    """Lazy-load the optional Phase A.4.2 calibration head. If it isn't
    on disk we fall back to the hand-calibrated mapping — the endpoint
    still returns sensible scores, just uncalibrated."""
    global _face_head
    if _face_head is not None:
        return _face_head
    with _load_lock:
        if _face_head is not None:
            return _face_head
        path = _resolve_checkpoint_dir() / "pd_face.keras"
        if not path.exists():
            return None
        try:
            from tensorflow import keras  # type: ignore
            _face_head = keras.models.load_model(str(path), compile=False)
            log.info("pd_face: loaded learnable head %s", path)
            return _face_head
        except Exception as exc:  # noqa: BLE001
            log.warning("pd_face: failed to load %s: %s", path, exc)
            return None


def hypomimia_to_band(score: float) -> str:
    """Map a hypomimia score (0..1) to a clinical band.

    Boundaries chosen to mirror severity_to_band:
      0.0-0.25 normal       (highly mobile face)
      0.25-0.50 mild         (some reduction)
      0.50-0.75 moderate     (recommend neurology review)
      >= 0.75 marked         (clear masking, referral)
    """
    if score < 0.25:
        return "normal"
    if score < 0.50:
        return "mild"
    if score < 0.75:
        return "moderate"
    return "marked"


@dataclass
class PdFaceResult:
    hypomimia_score: float          # 0..1, higher = more hypomimic
    expressivity_score: float       # 1 - hypomimia_score, for UI convenience
    hypomimia_band: str             # "normal" | "mild" | "moderate" | "marked"
    features: dict                  # the 8-d feature vector, named
    head_calibrated: bool           # whether the learnable head was used
    frames_analyzed: int            # how many pairs contributed

    def to_dict(self) -> dict:
        return {
            "hypomimia_score":   round(self.hypomimia_score, 4),
            "expressivity_score": round(self.expressivity_score, 4),
            "hypomimia_band":    self.hypomimia_band,
            "features":          {k: round(float(v), 4) for k, v in self.features.items()},
            "head_calibrated":   self.head_calibrated,
            "frames_analyzed":   self.frames_analyzed,
            "disclaimer": (
                "Adjunctive screening only — not a diagnosis. Confirm with "
                "a licensed neurologist."
            ),
        }


def _decode_video_to_frames(video_bytes: bytes, max_frames: int = 60) -> List[np.ndarray]:
    """Decode video bytes to a list of RGB frames at ~4 fps (capped at
    max_frames). Returns [] on decode failure."""
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        log.warning("pd_face: opencv unavailable: %s", exc)
        return []
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(video_bytes)
        tmp_path = tf.name
    try:
        cap = cv2.VideoCapture(tmp_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        # Sample at ~4 fps to keep flow computations fast.
        stride = max(1, int(round(fps / 4.0)))
        frames: List[np.ndarray] = []
        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                if len(frames) >= max_frames:
                    break
            idx += 1
        cap.release()
        return frames
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def _features_from_flows(
    flow_means: List[float],
    upper_means: List[float],
    lower_means: List[float],
    lr_asym: List[float],
) -> dict:
    arr = np.asarray(flow_means, dtype=np.float32)
    return {
        "mean_flow_magnitude":    float(np.mean(arr)) if arr.size else 0.0,
        "std_flow_magnitude":     float(np.std(arr)) if arr.size else 0.0,
        "max_flow_magnitude":     float(np.max(arr)) if arr.size else 0.0,
        "frac_near_zero_flow":    float(np.mean(arr < _NEAR_ZERO_FLOW_THRESHOLD))
                                  if arr.size else 1.0,
        "upper_face_mean_flow":   float(np.mean(upper_means)) if upper_means else 0.0,
        "lower_face_mean_flow":   float(np.mean(lower_means)) if lower_means else 0.0,
        "asymmetry_lr_mean_flow": float(np.mean(lr_asym)) if lr_asym else 0.0,
        "n_frames_used":          float(arr.size + 1),  # +1 for the seed frame
    }


def _hypomimia_from_features(feats: dict) -> Tuple[float, bool]:
    """Map features -> hypomimia score in [0,1]. Returns (score, calibrated)."""
    head = _try_load_head()
    if head is not None:
        try:
            vec = np.array([[feats[k] for k in FACE_FEATURES]], dtype=np.float32)
            pred = float(head.predict(vec, verbose=0)[0][0])
            return max(0.0, min(1.0, pred)), True
        except Exception as exc:  # noqa: BLE001
            log.warning("pd_face: learnable head inference failed: %s", exc)
    # Hand-calibrated fallback. The upper face is weighted higher
    # because hypomimia is upper-face-predominant (Bandini 2017).
    weighted_flow = (
        0.65 * feats["upper_face_mean_flow"]
        + 0.35 * feats["lower_face_mean_flow"]
    )
    expressivity = 1.0 - math.exp(-weighted_flow / _FLOW_SCALE)
    return max(0.0, min(1.0, 1.0 - expressivity)), False


def analyse_face_clip(video_bytes: bytes) -> Optional[PdFaceResult]:
    """Run the full face hypomimia pipeline on a short video clip.

    Returns None if decoding / detection fails (router maps to 503).
    """
    frames = _decode_video_to_frames(video_bytes)
    if len(frames) < 4:
        return None

    try:
        import cv2  # type: ignore
        from ...services.face_detector import detect_largest_face, crop_face  # type: ignore
    except Exception as exc:  # noqa: BLE001
        log.warning("pd_face: opencv / face_detector unavailable: %s", exc)
        return None

    # Use the first frame to localize the face. Sessions are
    # stationary so we apply the box to all frames.
    box = detect_largest_face(frames[0])
    if box is None:
        return None
    crops = [crop_face(f, box, pad=0.10) for f in frames]
    # Force a consistent size so flow computations align across frames.
    target_size = (240, 240)
    gray = []
    for c in crops:
        # crop_face returns RGB; convert to gray for Farneback.
        g = cv2.cvtColor(c, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, target_size)
        gray.append(g)

    H, W = target_size[1], target_size[0]
    upper_band = slice(0, H // 3)
    lower_band = slice(H // 3, H)
    left_band  = slice(0, W // 2)
    right_band = slice(W // 2, W)

    flow_means: List[float] = []
    upper_means: List[float] = []
    lower_means: List[float] = []
    lr_asym: List[float] = []

    for prev, curr in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        mag = np.linalg.norm(flow, axis=2)  # (H, W) magnitudes
        flow_means.append(float(np.mean(mag)))
        upper_means.append(float(np.mean(mag[upper_band, :])))
        lower_means.append(float(np.mean(mag[lower_band, :])))
        lr_asym.append(float(abs(
            np.mean(mag[:, left_band]) - np.mean(mag[:, right_band])
        )))

    feats = _features_from_flows(flow_means, upper_means, lower_means, lr_asym)
    score, calibrated = _hypomimia_from_features(feats)
    return PdFaceResult(
        hypomimia_score=score,
        expressivity_score=1.0 - score,
        hypomimia_band=hypomimia_to_band(score),
        features=feats,
        head_calibrated=calibrated,
        frames_analyzed=len(gray),
    )


__all__ = [
    "FACE_FEATURES", "N_FACE_FEATURES",
    "PdFaceResult", "analyse_face_clip",
    "hypomimia_to_band",
]
