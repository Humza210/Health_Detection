"""
Python wrapper around the agile_audio C++ kernel.

The native build (cpp_modules_audio/) compiles into a `agile_audio` Python
module that exposes:

  - agile_audio.Spectrogram(config)        — log-mel feature extractor
  - agile_audio.SpectrogramConfig          — config dataclass
  - agile_audio.RingBufferF32              — fixed-cap embedding buffer
  - agile_audio.TopKScores(k)              — top-K (score, idx) min-heap

If the extension can't be loaded (e.g. local dev without the build
toolchain, or a transient compile failure on a deploy), the module
auto-falls-back to a pure-NumPy log-mel implementation so the rest of
the pipeline keeps working. The fallback uses the same Slaney-style
mel filterbank conventions as the C++ kernel so model behaviour is
consistent across paths.

Public surface:

  extract_log_mel(samples, sample_rate, n_mels=64) -> np.ndarray
      Returns [n_mels, n_frames] log-mel spectrogram.

  HAS_NATIVE: bool
      True iff the C++ kernel loaded successfully.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

try:
    import agile_audio  # type: ignore
    HAS_NATIVE = True
    log.info("agile_audio C++ kernel loaded")
except Exception as _exc:  # noqa: BLE001
    agile_audio = None  # type: ignore
    HAS_NATIVE = False
    log.warning("agile_audio C++ kernel not available (%s); using NumPy fallback", _exc)


@dataclass
class AudioFeatureConfig:
    sample_rate: int = 16000
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 64
    fmin: float = 0.0
    fmax: float = 8000.0
    pre_emphasis: float = 0.97
    log_eps: float = 1e-10


def _slaney_hz_to_mel(hz: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    log_step = np.log(6.4) / 27.0
    mel = np.where(
        hz < min_log_hz,
        (hz - f_min) / f_sp,
        min_log_mel + np.log(np.maximum(hz, 1e-9) / min_log_hz) / log_step,
    )
    return mel


def _slaney_mel_to_hz(mel: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    log_step = np.log(6.4) / 27.0
    return np.where(
        mel < min_log_mel,
        f_min + f_sp * mel,
        min_log_hz * np.exp(log_step * (mel - min_log_mel)),
    )


def _numpy_log_mel(samples: np.ndarray, cfg: AudioFeatureConfig) -> np.ndarray:
    """Pure-NumPy reference path. Matches the C++ kernel's output shape,
    filterbank conventions, and log compression so model behaviour is
    independent of which backend ran."""
    if samples.ndim != 1:
        raise ValueError("samples must be 1D")
    samples = samples.astype(np.float32, copy=False)

    # Next power-of-two FFT size >= win_length.
    fft_size = 1
    while fft_size < cfg.win_length:
        fft_size <<= 1
    n_bins = fft_size // 2 + 1

    # Window (periodic Hann to match torchaudio).
    n = np.arange(cfg.win_length, dtype=np.float32)
    window = 0.5 * (1.0 - np.cos(2 * np.pi * n / cfg.win_length)).astype(np.float32)

    # Pre-emphasis on the full signal (cheap in NumPy).
    pre = np.empty_like(samples)
    pre[0] = samples[0]
    pre[1:] = samples[1:] - cfg.pre_emphasis * samples[:-1]

    # Framing.
    if len(pre) < cfg.win_length:
        return np.zeros((cfg.n_mels, 0), dtype=np.float32)
    n_frames = 1 + (len(pre) - cfg.win_length) // cfg.hop_length
    frames = np.lib.stride_tricks.as_strided(
        pre,
        shape=(n_frames, cfg.win_length),
        strides=(pre.strides[0] * cfg.hop_length, pre.strides[0]),
        writeable=False,
    )
    frames = frames * window  # broadcast over time axis

    # Zero-pad to fft_size and FFT.
    if fft_size > cfg.win_length:
        padded = np.zeros((n_frames, fft_size), dtype=np.float32)
        padded[:, : cfg.win_length] = frames
        frames = padded
    spec = np.fft.rfft(frames, n=fft_size, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # [n_frames, n_bins]

    # Mel filterbank — same Slaney convention as the C++ kernel.
    fmax = cfg.fmax if cfg.fmax > 0 else cfg.sample_rate * 0.5
    mel_min = _slaney_hz_to_mel(np.array([cfg.fmin], dtype=np.float64))[0]
    mel_max = _slaney_hz_to_mel(np.array([fmax], dtype=np.float64))[0]
    mel_points = _slaney_mel_to_hz(
        np.linspace(mel_min, mel_max, cfg.n_mels + 2, dtype=np.float64)
    )
    bin_freqs = (cfg.sample_rate * np.arange(n_bins, dtype=np.float64) / fft_size)

    fb = np.zeros((cfg.n_mels, n_bins), dtype=np.float32)
    for m in range(cfg.n_mels):
        lower, center, upper = mel_points[m], mel_points[m + 1], mel_points[m + 2]
        norm = 2.0 / max(upper - lower, 1e-6)
        for b in range(n_bins):
            f = bin_freqs[b]
            if f < lower or f > upper:
                continue
            if f <= center:
                w = (f - lower) / max(center - lower, 1e-6)
            else:
                w = (upper - f) / max(upper - center, 1e-6)
            fb[m, b] = w * norm

    mel = fb @ power.T  # [n_mels, n_frames]
    return np.log(np.maximum(mel, cfg.log_eps)).astype(np.float32)


def extract_log_mel(
    samples: np.ndarray,
    sample_rate: int = 16000,
    *,
    n_mels: int = 64,
    win_length: int = 400,
    hop_length: int = 160,
) -> np.ndarray:
    """Compute a log-mel spectrogram for a 1D mono float32 signal.

    Routes through the native kernel when available; otherwise falls back
    to the NumPy implementation. Both paths produce a [n_mels, n_frames]
    array under the same filterbank conventions.
    """
    cfg = AudioFeatureConfig(
        sample_rate=sample_rate,
        n_mels=n_mels,
        win_length=win_length,
        hop_length=hop_length,
        fmax=float(sample_rate) * 0.5,
    )
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("samples must be 1D")

    if HAS_NATIVE:
        native_cfg = agile_audio.SpectrogramConfig()
        native_cfg.sample_rate = cfg.sample_rate
        native_cfg.win_length = cfg.win_length
        native_cfg.hop_length = cfg.hop_length
        native_cfg.n_mels = cfg.n_mels
        native_cfg.fmin = cfg.fmin
        native_cfg.fmax = cfg.fmax
        native_cfg.pre_emphasis = cfg.pre_emphasis
        native_cfg.log_eps = cfg.log_eps
        sg = agile_audio.Spectrogram(native_cfg)
        return np.asarray(sg.compute(samples), dtype=np.float32)
    return _numpy_log_mel(samples, cfg)


def make_top_k(k: int):
    """Return a TopKScores instance — native if available, NumPy stand-in
    otherwise. The stand-in mimics the .push / .drain_sorted surface so
    callers don't branch."""
    if HAS_NATIVE:
        return agile_audio.TopKScores(k)
    return _PythonTopK(k)


class _PythonTopK:
    """Fallback TopK kept in lockstep with the C++ surface (push +
    drain_sorted). Uses heapq under the hood — O(log K) per push.
    Only used when the native kernel isn't loaded."""

    def __init__(self, k: int):
        import heapq  # local import — only when fallback active
        self._heapq = heapq
        self._k = k
        self._h: list = []

    def push(self, score: float, frame_idx: int) -> None:
        if len(self._h) < self._k:
            self._heapq.heappush(self._h, (score, frame_idx))
        elif score > self._h[0][0]:
            self._heapq.heapreplace(self._h, (score, frame_idx))

    def size(self) -> int: return len(self._h)
    def k(self) -> int: return self._k

    def drain_sorted(self) -> list:
        out = sorted(self._h, key=lambda x: -x[0])
        self._h = []
        return out
