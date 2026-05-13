"""
Local speech-to-text via faster-whisper.

Compliance posture:
* Model runs entirely on the backend container — no audio bytes leave the
  tenant. Self-hosted = the privacy story we need before any clinician
  will pilot this on real PHI.
* Models are downloaded once from HuggingFace at first use and cached in
  HF_HOME (or ~/.cache). Re-downloads only happen if the container's
  filesystem is wiped. No per-call network egress.
* Caller is responsible for deleting the raw audio bytes immediately
  after transcription. This module does not write audio to disk longer
  than the os.fdopen scope below.

Performance (Whisper `base`, int8, 1 vCPU):
* ~2 min processing for a 10-min session
* ~150 MB resident memory while a transcription is running
"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from typing import List, Optional

from ..config import get_settings

log = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    start: float       # seconds from session start
    end: float
    text: str          # leading/trailing whitespace stripped


@dataclass
class TranscriptionResult:
    language: str
    duration_sec: float
    segments: List[TranscriptSegment]
    model: str

    @property
    def full_text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()


class TranscriberError(RuntimeError):
    """Raised when transcription fails (config, audio decode, or model load)."""


class _ModelHolder:
    """Process-local singleton for the WhisperModel — loading is expensive
    (~1–3s) and the model itself uses ~150 MB. We pay that cost once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._loaded_for: Optional[str] = None

    def get(self, model_size: str, device: str, compute_type: str):
        if self._model is not None and self._loaded_for == model_size:
            return self._model
        with self._lock:
            if self._model is not None and self._loaded_for == model_size:
                return self._model
            from faster_whisper import WhisperModel  # noqa: WPS433

            log.info("Loading faster-whisper model %r (device=%s, compute=%s)",
                     model_size, device, compute_type)
            self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
            self._loaded_for = model_size
            return self._model


_holder = _ModelHolder()


def transcribe_audio(audio_bytes: bytes) -> TranscriptionResult:
    """Run STT on a single audio blob and return time-aligned segments.

    The raw bytes are written to an os-managed temp file (the only on-disk
    persistence path), passed to faster-whisper, then unlinked in a
    `finally` block — no audio survives this function.
    """
    settings = get_settings()
    if not audio_bytes:
        raise TranscriberError("empty audio payload")

    try:
        model = _holder.get(
            settings.whisper_model,
            settings.whisper_device,
            settings.whisper_compute_type,
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("failed to load whisper model")
        raise TranscriberError(f"transcriber unavailable: {exc}") from exc

    # write to disk just long enough for ffmpeg (called by Whisper) to read
    fd, path = tempfile.mkstemp(suffix=".bin", prefix="agileworld_audio_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(audio_bytes)
        try:
            segments_iter, info = model.transcribe(
                path,
                beam_size=1,           # greedy decoding — ~2x faster, minor accuracy hit
                vad_filter=True,       # skip silence — big speedup for therapy sessions
                vad_parameters={"min_silence_duration_ms": 500},
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("whisper transcription raised")
            raise TranscriberError(f"transcription failed: {exc}") from exc

        segs = [
            TranscriptSegment(
                start=float(s.start),
                end=float(s.end),
                text=s.text.strip(),
            )
            for s in segments_iter
            if s.text and s.text.strip()
        ]
    finally:
        # immediate deletion — no audio retained beyond this function
        try:
            os.unlink(path)
        except OSError:
            pass

    return TranscriptionResult(
        language=info.language,
        duration_sec=float(info.duration),
        segments=segs,
        model=settings.whisper_model,
    )
