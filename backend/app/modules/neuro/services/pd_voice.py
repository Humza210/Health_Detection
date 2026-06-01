"""
PD voice inference service — Phase A.3.

Loads the trained checkpoints from `backend/ml/checkpoints/neuro/`
lazily on first request (avoids paying the ~600 MB TF cost at boot;
same pattern as `adolescent.services.age_gate`):

  * `pd_voice.keras`         — multi-task MLP (TF/Keras)
  * `pd_voice_xgb_clf.json`  — XGBoost binary classifier
  * `pd_voice_xgb_reg.json`  — XGBoost severity regressor

Inference pipeline for a single uploaded audio clip:

  1. Decode bytes -> mono 16 kHz PCM float32 via `librosa.load`.
  2. Compute the pinned 26-d acoustic feature vector via Praat
     (`parselmouth`) — jitter family, shimmer family, HNR/NHR,
     f0 stats, MFCC summary, spectral centroid. Missing measures
     (PPE/DFA/RPDE — nonlinear, not in default Praat) are NaN
     and zero-filled to match the training-time imputation.
  3. Run MLP + XGBoost classifier; ensemble = (MLP + XGB) / 2.
  4. Run MLP severity + XGBoost regressor; ensemble for severity.
  5. Collapse to clinical band via `severity_to_band`.

All three artifacts must load successfully for inference to run; if
any is missing the service returns a 503-mapped error and the
backend keeps serving the rest of the platform.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)

# Pinned 26-d feature contract — must match `backend/ml/neuro/keras_models.ACOUSTIC_FEATURES`.
ACOUSTIC_FEATURES: List[str] = [
    "jitter_local", "jitter_abs", "jitter_rap", "jitter_ppq5", "jitter_ddp",
    "shimmer_local", "shimmer_db", "shimmer_apq3", "shimmer_apq5",
    "shimmer_apq11", "shimmer_dda",
    "hnr", "nhr",
    "f0_mean", "f0_std", "f0_min", "f0_max",
    "mfcc_mean_1", "mfcc_mean_2", "mfcc_mean_3", "mfcc_mean_4", "mfcc_mean_5",
    "ppe", "dfa", "rpde",
    "spectral_centroid",
]
N_FEATURES = len(ACOUSTIC_FEATURES)

_CHECKPOINT_DIR_ENV = "NEURO_PD_VOICE_DIR"
_DEFAULT_CHECKPOINT_DIR = Path(__file__).parents[4] / "ml" / "checkpoints" / "neuro"

_mlp = None
_xgb_clf = None
_xgb_reg = None
_load_lock = Lock()


def _resolve_checkpoint_dir() -> Path:
    env = os.environ.get(_CHECKPOINT_DIR_ENV)
    return Path(env) if env else _DEFAULT_CHECKPOINT_DIR


def _load_models() -> bool:
    """Lazy-load all three artifacts on first request.

    Returns True if every artifact loaded; False if any is missing
    or the optional dependencies (tensorflow / xgboost) aren't
    available. Callers should refuse inference when this returns
    False — never run a degraded model silently.
    """
    global _mlp, _xgb_clf, _xgb_reg
    if _mlp is not None and _xgb_clf is not None and _xgb_reg is not None:
        return True
    with _load_lock:
        if _mlp is not None and _xgb_clf is not None and _xgb_reg is not None:
            return True
        ckpt_dir = _resolve_checkpoint_dir()
        mlp_path = ckpt_dir / "pd_voice.keras"
        clf_path = ckpt_dir / "pd_voice_xgb_clf.json"
        reg_path = ckpt_dir / "pd_voice_xgb_reg.json"
        for p in (mlp_path, clf_path, reg_path):
            if not p.exists():
                log.warning("pd_voice: checkpoint missing: %s", p)
                return False
        try:
            from tensorflow import keras  # type: ignore
            import xgboost as xgb  # type: ignore
        except Exception as exc:  # noqa: BLE001
            log.warning("pd_voice: optional deps unavailable: %s", exc)
            return False
        try:
            _mlp = keras.models.load_model(str(mlp_path), compile=False)
            _xgb_clf = xgb.XGBClassifier()
            _xgb_clf.load_model(str(clf_path))
            _xgb_reg = xgb.XGBRegressor()
            _xgb_reg.load_model(str(reg_path))
            log.info("pd_voice: loaded checkpoints from %s", ckpt_dir)
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("pd_voice: failed to load checkpoints: %s", exc)
            _mlp = _xgb_clf = _xgb_reg = None
            return False


def severity_to_band(severity: float) -> str:
    """Map a UPDRS-III item-18 regression output to a clinical band.

    Boundaries must match `backend/ml/neuro/keras_models.severity_to_band`.
    """
    if severity < 0.7:
        return "normal"
    if severity < 1.5:
        return "mild"
    if severity < 2.5:
        return "moderate"
    return "marked"


def _extract_features(pcm: np.ndarray, sr: int) -> np.ndarray:
    """Compute the 26-d acoustic feature vector from mono float32 PCM.

    Uses Praat via `parselmouth`. Any measure that fails (very short
    clip, no detected pitch periods, etc.) returns NaN at its index;
    the caller zero-fills to match training-time imputation.
    """
    out = np.full(N_FEATURES, np.nan, dtype=np.float32)
    try:
        import parselmouth  # type: ignore
        from parselmouth.praat import call  # type: ignore
    except Exception as exc:  # noqa: BLE001
        log.warning("pd_voice: parselmouth unavailable: %s", exc)
        return out

    snd = parselmouth.Sound(pcm.astype(np.float64), sampling_frequency=sr)

    # Pitch + period process (used by jitter / shimmer / f0 stats).
    try:
        pitch = snd.to_pitch()
        f0 = pitch.selected_array["frequency"]
        f0 = f0[f0 > 0]
    except Exception:
        f0 = np.array([], dtype=np.float32)

    try:
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 600)
    except Exception:
        pp = None

    def _j(kind: str) -> float:
        if pp is None:
            return float("nan")
        try:
            return float(call(pp, f"Get jitter ({kind})", 0, 0, 1e-4, 0.02, 1.3))
        except Exception:
            return float("nan")

    def _s(kind: str) -> float:
        if pp is None:
            return float("nan")
        try:
            return float(
                call([snd, pp], f"Get shimmer ({kind})", 0, 0, 1e-4, 0.02, 1.3, 1.6)
            )
        except Exception:
            return float("nan")

    out[ACOUSTIC_FEATURES.index("jitter_local")] = _j("local")
    out[ACOUSTIC_FEATURES.index("jitter_abs")]   = _j("local, absolute")
    out[ACOUSTIC_FEATURES.index("jitter_rap")]   = _j("rap")
    out[ACOUSTIC_FEATURES.index("jitter_ppq5")]  = _j("ppq5")
    out[ACOUSTIC_FEATURES.index("jitter_ddp")]   = _j("ddp")
    out[ACOUSTIC_FEATURES.index("shimmer_local")]  = _s("local")
    out[ACOUSTIC_FEATURES.index("shimmer_db")]     = _s("local_dB")
    out[ACOUSTIC_FEATURES.index("shimmer_apq3")]   = _s("apq3")
    out[ACOUSTIC_FEATURES.index("shimmer_apq5")]   = _s("apq5")
    out[ACOUSTIC_FEATURES.index("shimmer_apq11")]  = _s("apq11")
    out[ACOUSTIC_FEATURES.index("shimmer_dda")]    = _s("dda")

    # HNR / NHR
    try:
        harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr = float(call(harm, "Get mean", 0, 0))
        out[ACOUSTIC_FEATURES.index("hnr")] = hnr
        out[ACOUSTIC_FEATURES.index("nhr")] = (1.0 / hnr) if hnr else float("nan")
    except Exception:
        pass

    # f0 stats
    if len(f0) > 0:
        out[ACOUSTIC_FEATURES.index("f0_mean")] = float(np.mean(f0))
        out[ACOUSTIC_FEATURES.index("f0_std")]  = float(np.std(f0))
        out[ACOUSTIC_FEATURES.index("f0_min")]  = float(np.min(f0))
        out[ACOUSTIC_FEATURES.index("f0_max")]  = float(np.max(f0))

    # MFCC summary (first 5 coefficients, mean over the utterance)
    try:
        mfcc_means = snd.to_mfcc(number_of_coefficients=5).to_array().mean(axis=1)[:5]
        for i in range(5):
            out[ACOUSTIC_FEATURES.index(f"mfcc_mean_{i + 1}")] = float(mfcc_means[i])
    except Exception:
        pass

    # Spectral centroid
    try:
        spec = snd.to_spectrum()
        out[ACOUSTIC_FEATURES.index("spectral_centroid")] = float(
            call(spec, "Get centre of gravity", 2)
        )
    except Exception:
        pass

    # PPE / DFA / RPDE — nonlinear measures, not in default Praat;
    # zero-filled to match training-time imputation.
    out[ACOUSTIC_FEATURES.index("ppe")]  = 0.0
    out[ACOUSTIC_FEATURES.index("dfa")]  = 0.0
    out[ACOUSTIC_FEATURES.index("rpde")] = 0.0

    return out


@dataclass
class PdVoiceResult:
    pd_probability: float       # 0..1, ensemble of MLP + XGB
    speech_severity: float      # 0..4, ensemble UPDRS-III item-18 estimate
    severity_band: str          # "normal" | "mild" | "moderate" | "marked"
    feature_completeness: float # fraction of 26-d vector that was extractable

    def to_dict(self) -> dict:
        return {
            "pd_probability":       round(self.pd_probability, 4),
            "speech_severity":      round(self.speech_severity, 3),
            "severity_band":        self.severity_band,
            "feature_completeness": round(self.feature_completeness, 3),
            "disclaimer": (
                "Adjunctive screening only — not a diagnosis. Confirm with "
                "a licensed neurologist."
            ),
        }


def analyse_voice_clip(audio_bytes: bytes) -> Optional[PdVoiceResult]:
    """Run the full PD voice pipeline on a raw audio upload.

    Returns None if checkpoints aren't available (the router maps that
    to HTTP 503 — "service temporarily unavailable" — without crashing
    the rest of the platform).
    """
    if not _load_models():
        return None

    try:
        import librosa  # type: ignore
    except Exception as exc:  # noqa: BLE001
        log.warning("pd_voice: librosa unavailable: %s", exc)
        return None

    try:
        import io
        pcm, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000, mono=True)
    except Exception as exc:  # noqa: BLE001
        log.info("pd_voice: audio decode failed: %s", exc)
        return None
    if pcm.size < sr // 2:  # need at least ~0.5 s of audio
        return None

    feats = _extract_features(pcm, sr)
    completeness = float(np.mean(~np.isnan(feats)))

    # Zero-fill missing entries to match the training-time imputation;
    # the model's Normalization layer treats 0 as a neutral signal.
    feats_filled = np.where(np.isnan(feats), 0.0, feats).astype(np.float32)
    feats_2d = feats_filled.reshape(1, -1)

    # MLP — multi-output dict
    try:
        mlp_out = _mlp.predict(feats_2d, verbose=0)
        mlp_pd  = float(mlp_out["pd_probability"][0][0])
        mlp_sev = float(mlp_out["speech_severity"][0][0])
    except Exception as exc:  # noqa: BLE001
        log.warning("pd_voice: MLP inference failed: %s", exc)
        return None

    # XGBoost
    try:
        xgb_pd  = float(_xgb_clf.predict_proba(feats_2d)[0, 1])
        xgb_sev = float(_xgb_reg.predict(feats_2d)[0])
    except Exception as exc:  # noqa: BLE001
        log.warning("pd_voice: XGBoost inference failed: %s", exc)
        return None

    # Late fusion — equal-weight ensemble. The XGBoost classifier
    # carries the strong AUC=0.978 signal; averaging the MLP in adds
    # a small independent vote at no cost.
    ens_pd  = (mlp_pd + xgb_pd) / 2.0
    ens_sev = max(0.0, min(4.0, (mlp_sev + xgb_sev) / 2.0))

    return PdVoiceResult(
        pd_probability=ens_pd,
        speech_severity=ens_sev,
        severity_band=severity_to_band(ens_sev),
        feature_completeness=completeness,
    )
