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

import re
from dataclasses import dataclass
from typing import Dict, Optional

from ....services.transcriber import TranscriberError, transcribe_audio

_HESITATION_TOKENS = {"um", "uh", "uhh", "umm", "er", "erm", "hmm", "like"}


@dataclass
class VoiceParalinguisticOutput:
    duration_sec: float
    transcript: str
    features: Dict[str, float]
    construct_scores: Dict[str, float]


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


def analyse_voice_clip(audio_bytes: bytes) -> Optional[VoiceParalinguisticOutput]:
    """Run the voice clip through STT + paralinguistic proxies.

    Returns None if transcription is unavailable on this deployment
    (typically because ENABLE_TRANSCRIPTION=false on a small instance).
    """
    try:
        result = transcribe_audio(audio_bytes)
    except TranscriberError:
        return None
    transcript = " ".join(s.text for s in result.segments).strip()
    features = _proxy_features(transcript, result.duration_sec)
    constructs = _features_to_constructs(features)
    return VoiceParalinguisticOutput(
        duration_sec=result.duration_sec,
        transcript=transcript,
        features=features,
        construct_scores=constructs,
    )
