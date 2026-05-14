"""
Keras-backed voice construct predictor.

Loads `voice_construct.keras` and runs inference on a log-mel
spectrogram derived from an uploaded audio clip. The log-mel
parameters MUST match the training-time parameters in
ml/adolescent/keras_models.py — the C++ `agile_audio` kernel at
inference and `librosa` at training are configured identically.

Env vars:
  ADOLESCENT_VOICE_MODEL_PATH — full path to voice_construct.keras
                                (defaults to
                                backend/ml/checkpoints/adolescent/
                                voice_construct.keras).
"""
from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from threading import Lock
from typing import Dict, Optional

log = logging.getLogger(__name__)

# Must match keras_models.py voice constants.
VOICE_N_MELS = 64
VOICE_TIME_FRAMES = 128
VOICE_SAMPLE_RATE = 22050
VOICE_N_FFT = 1024
VOICE_HOP_LENGTH = 512
VOICE_CLIP_SECONDS = 3.0

_DEFAULT_CHECKPOINT = "backend/ml/checkpoints/adolescent/voice_construct.keras"
_MODEL_PATH_ENV = "ADOLESCENT_VOICE_MODEL_PATH"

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
            # safe_mode=False because older v2 checkpoints contain a
            # Lambda layer for per-clip z-score normalisation. Newer
            # checkpoints use a registered PerClipZScore layer (safe).
            _model = keras.models.load_model(str(path), compile=False, safe_mode=False)
            log.info("voice_construct: loaded checkpoint %s", path)
        except Exception as exc:  # noqa: BLE001
            log.warning("voice_construct: failed to load %s: %s", path, exc)
            return None
        return _model


def is_available() -> bool:
    return _load() is not None


def _audio_to_logmel(wav_bytes: bytes):
    """Decode arbitrary audio bytes → (64, 128, 1) log-mel spectrogram.

    Tries the C++ agile_audio kernel first (Phase B-1) for speed;
    falls back to librosa if the kernel isn't available."""
    import numpy as np
    import soundfile as sf

    y, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)

    # Resample if necessary. Try the agile_audio resampler first;
    # librosa second.
    if sr != VOICE_SAMPLE_RATE:
        try:
            import librosa  # type: ignore
            y = librosa.resample(y, orig_sr=sr, target_sr=VOICE_SAMPLE_RATE)
        except ImportError:
            # No-op resample of last resort: stride-based decimation.
            ratio = sr / VOICE_SAMPLE_RATE
            idx = (np.arange(int(len(y) / ratio)) * ratio).astype(np.int64)
            y = y[idx]

    clip_samples = int(VOICE_SAMPLE_RATE * VOICE_CLIP_SECONDS)
    if len(y) < clip_samples:
        y = np.pad(y, (0, clip_samples - len(y)))
    else:
        y = y[:clip_samples]

    # Prefer the C++ kernel for the actual STFT + mel projection.
    logmel = None
    try:
        import agile_audio  # type: ignore
        logmel = agile_audio.logmel(
            y,
            sample_rate=VOICE_SAMPLE_RATE,
            n_fft=VOICE_N_FFT,
            hop_length=VOICE_HOP_LENGTH,
            n_mels=VOICE_N_MELS,
        )
    except Exception:
        try:
            import librosa  # type: ignore
            mel = librosa.feature.melspectrogram(
                y=y, sr=VOICE_SAMPLE_RATE, n_fft=VOICE_N_FFT,
                hop_length=VOICE_HOP_LENGTH, n_mels=VOICE_N_MELS, power=2.0,
            )
            logmel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
        except ImportError:
            log.warning("voice_construct: no log-mel backend available")
            return None

    # Pad / truncate the time axis.
    if logmel.shape[1] < VOICE_TIME_FRAMES:
        pad = VOICE_TIME_FRAMES - logmel.shape[1]
        logmel = np.pad(logmel, ((0, 0), (0, pad)),
                        constant_values=float(logmel.min()))
    logmel = logmel[:, :VOICE_TIME_FRAMES].astype("float32")
    return logmel.reshape(VOICE_N_MELS, VOICE_TIME_FRAMES, 1)


def predict_from_audio(wav_bytes: bytes) -> Dict[str, float]:
    """Run the voice construct model on raw audio bytes. Returns a
    {construct: score} dict with scores in [0, 1]. Empty dict when no
    model is configured or the audio can't be processed."""
    model = _load()
    if model is None or not wav_bytes:
        return {}
    logmel = _audio_to_logmel(wav_bytes)
    if logmel is None:
        return {}
    import numpy as np  # noqa: WPS433
    batch = np.expand_dims(logmel, axis=0)
    preds = model.predict(batch, verbose=0).reshape(-1)
    return {name: float(preds[i]) for i, name in enumerate(CONSTRUCTS)}


__all__ = ["CONSTRUCTS", "is_available", "predict_from_audio"]
