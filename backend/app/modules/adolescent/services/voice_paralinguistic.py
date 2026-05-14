"""
Voice-paralinguistic model — Phase A stub.

Production architecture (Phase B):
  audio bytes ─► C++ log-mel spectrogram kernel (pybind11)
              ─► CNN over the spectrogram → time-distributed embeddings
              ─► LSTM over time → utterance-level hidden state
              ─► dense head → paralinguistic feature vector
                 (arousal, valence, vocal_tension, hesitancy_rate,
                  speech_rate, pause_rate, energy)

For Phase A we accept a raw audio blob, forward to faster-whisper for the
transcript (reused from Telehealth), and emit a coarse paralinguistic
vector derived from cheap acoustic proxies — duration, average word
length, hesitation tokens ("um", "uh"), punctuation, all-caps fragments.

These proxies are NOT the trained features. They exist so the screening
end-to-end produces a non-empty result and the recommender has something
to combine with face_temporal. The interface stays the same when the
trained model lands.
"""
from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ....services.transcriber import TranscriberError, transcribe_audio
from .audio_features import HAS_NATIVE, extract_log_mel

log = logging.getLogger(__name__)

_HESITATION_TOKENS = {"um", "uh", "uhh", "umm", "er", "erm", "hmm", "like"}


@dataclass
class VoiceParalinguisticOutput:
    duration_sec: float
    transcript: str
    features: Dict[str, float]
    construct_scores: Dict[str, float]
    # Phase B-1 additions — surface the audio-feature provenance so the
    # frontend can show "computed via C++ kernel" vs "NumPy fallback"
    # and a downstream CNN-LSTM head can swap in without re-uploading
    # the audio.
    feature_backend: str = "stub"
    log_mel_shape: tuple = field(default_factory=tuple)
    log_mel_summary: Dict[str, float] = field(default_factory=dict)


def _proxy_features(transcript: str, duration_sec: float) -> Dict[str, float]:
    """Cheap proxies for paralinguistic features.

    Replaced in Phase B by the CNN-LSTM output. We keep the same dict keys
    so downstream code doesn't care which path produced them.
    """
    words = re.findall(r"[A-Za-z']+", transcript.lower())
    n_words = len(words)
    if n_words == 0 or duration_sec <= 0:
        return {
            "speech_rate": 0.0,
            "hesitancy_rate": 0.0,
            "avg_word_length": 0.0,
            "energy": 0.0,
            "vocal_tension": 0.0,
            "pause_rate": 0.0,
        }
    speech_rate = min(1.0, n_words / max(duration_sec, 1.0) / 3.0)  # ~normalised
    hesitations = sum(1 for w in words if w in _HESITATION_TOKENS)
    hesitancy_rate = min(1.0, hesitations / max(n_words, 1) * 8.0)
    avg_word_length = min(1.0, (sum(len(w) for w in words) / n_words) / 6.0)
    # punctuation-density proxies for energy / tension. Transcripts from
    # faster-whisper include "!" and "?" — both correlate with high arousal.
    exclam = transcript.count("!")
    quest = transcript.count("?")
    energy = min(1.0, exclam / max(n_words, 1) * 10.0)
    vocal_tension = min(1.0, quest / max(n_words, 1) * 10.0 + hesitancy_rate * 0.5)
    pause_rate = 1.0 - speech_rate
    return {
        "speech_rate": speech_rate,
        "hesitancy_rate": hesitancy_rate,
        "avg_word_length": avg_word_length,
        "energy": energy,
        "vocal_tension": vocal_tension,
        "pause_rate": pause_rate,
    }


def _features_to_constructs(features: Dict[str, float]) -> Dict[str, float]:
    """Hand-tuned mapping from paralinguistic features to construct
    magnitudes. Replaced by a learned head in Phase B."""
    hes = features.get("hesitancy_rate", 0.0)
    rate = features.get("speech_rate", 0.0)
    tens = features.get("vocal_tension", 0.0)
    pause = features.get("pause_rate", 0.0)
    energy = features.get("energy", 0.0)
    return {
        "social_anxiety": min(1.0, 0.55 * hes + 0.30 * tens + 0.15 * (1.0 - rate)),
        "school_stress":  min(1.0, 0.40 * tens + 0.30 * energy + 0.30 * hes),
        "low_mood":       min(1.0, 0.55 * (1.0 - rate) + 0.30 * pause + 0.15 * (1.0 - energy)),
        "withdrawal":     min(1.0, 0.50 * pause + 0.40 * (1.0 - rate) + 0.10 * (1.0 - energy)),
        "irritability":   min(1.0, 0.55 * energy + 0.30 * tens + 0.15 * rate),
        "sleep_distress": min(1.0, 0.45 * pause + 0.35 * (1.0 - rate) + 0.20 * hes),
        "peer_conflict":  min(1.0, 0.40 * energy + 0.40 * tens + 0.20 * rate),
        "somatic":        min(1.0, 0.40 * pause + 0.30 * (1.0 - energy) + 0.30 * tens),
    }


def _decode_pcm(audio_bytes: bytes, target_sr: int = 16000) -> Optional[np.ndarray]:
    """Decode arbitrary audio bytes to a mono float32 PCM array at
    `target_sr`. Returns None when the decoder is unavailable or fails;
    voice_paralinguistic falls back to text-only proxies in that case.

    Uses `soundfile` (libsndfile) for WAV/FLAC/OGG and resamples to
    `target_sr` via linear interpolation. For webm/opus uploads from
    MediaRecorder, soundfile may not handle the container; in that case
    we silently skip the log-mel path and keep the text-based proxies.
    """
    try:
        import soundfile as sf  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    try:
        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception as exc:  # noqa: BLE001
        log.debug("soundfile decode failed: %s", exc)
        return None
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr and len(data) > 0:
        # cheap linear resample — accuracy is fine for paralinguistic
        # features at 16 kHz; the model handles minor pitch drift.
        new_n = int(round(len(data) * target_sr / sr))
        if new_n <= 1:
            return None
        old_x = np.linspace(0, 1, len(data), dtype=np.float32)
        new_x = np.linspace(0, 1, new_n, dtype=np.float32)
        data = np.interp(new_x, old_x, data).astype(np.float32)
    return np.asarray(data, dtype=np.float32)


def _log_mel_summary(log_mel: np.ndarray) -> Dict[str, float]:
    """Cheap scalar summaries of the spectrogram. The CNN-LSTM head
    (Phase B-3) will consume the full [n_mels, n_frames] tensor; these
    summaries are surfaced now so the counselor UI has something
    concrete to render and so unit tests can assert the pipeline ran."""
    if log_mel.size == 0:
        return {"mean": 0.0, "std": 0.0, "low_band_mean": 0.0, "high_band_mean": 0.0}
    mean = float(log_mel.mean())
    std = float(log_mel.std())
    n_mels = log_mel.shape[0]
    cut = max(1, n_mels // 3)
    low = float(log_mel[:cut].mean())
    high = float(log_mel[-cut:].mean())
    return {"mean": mean, "std": std, "low_band_mean": low, "high_band_mean": high}


def analyse_voice_clip(audio_bytes: bytes) -> Optional[VoiceParalinguisticOutput]:
    """Run the voice clip through STT + (when available) the native
    log-mel extractor + paralinguistic proxies.

    Phase B-1 wires in the agile_audio C++ kernel for spectrogram
    extraction; the trained CNN-LSTM that consumes the spectrogram
    arrives in Phase B-3. Until then, the text-based proxies remain the
    construct projector, but the spectrogram is computed + summarised so
    we can sanity-check the audio path end-to-end on production.

    Returns None if transcription is unavailable on this deployment.
    """
    try:
        result = transcribe_audio(audio_bytes)
    except TranscriberError:
        return None
    transcript = " ".join(s.text for s in result.segments).strip()
    features = _proxy_features(transcript, result.duration_sec)
    constructs = _features_to_constructs(features)

    feature_backend = "stub"
    log_mel_shape: tuple = ()
    log_mel_summary: Dict[str, float] = {}
    pcm = _decode_pcm(audio_bytes)
    if pcm is not None and len(pcm) > 0:
        try:
            log_mel = extract_log_mel(pcm, sample_rate=16000, n_mels=64)
            log_mel_shape = tuple(log_mel.shape)
            log_mel_summary = _log_mel_summary(log_mel)
            feature_backend = "agile_audio (C++)" if HAS_NATIVE else "numpy_fallback"
        except Exception as exc:  # noqa: BLE001
            log.warning("log-mel extraction failed: %s", exc)

    return VoiceParalinguisticOutput(
        duration_sec=result.duration_sec,
        transcript=transcript,
        features=features,
        construct_scores=constructs,
        feature_backend=feature_backend,
        log_mel_shape=log_mel_shape,
        log_mel_summary=log_mel_summary,
    )
