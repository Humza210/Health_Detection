"""Sliding-window risk densitometer.

Mirrors the C++ `tessera_risk.RiskWindow` for environments where the
native module can't be built (e.g. CI, sandboxed test runners). Same
public surface as the binding in `cpp_modules_risk/src/bindings.cpp`.

Why it exists:
  The streaming Aho-Corasick scanner already surfaces individual hits +
  cumulative overall severity. Neither tells the clinician that the
  *rate* of high-severity language is increasing — the clinically
  meaningful "spiraling" pattern. RiskWindow keeps a fixed-time window
  of recent hits and exposes:
    * count_at_least(sev)   — O(1) tier-count read
    * escalation_slope()    — Δ hits-per-minute between window halves
  so a streaming consumer can emit an "escalating" event when the
  slope crosses a threshold.

Used by `app.routers.streaming_risk` to surface mid-session escalation
events on top of per-hit events.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple


_MAX_TIER = 5


class _PyRiskWindow:
    """Pure-Python implementation. Matches the C++ binding's surface."""

    def __init__(self, window_sec: float = 300.0) -> None:
        self._window_sec = float(window_sec)
        self._entries: Deque[Tuple[float, int]] = deque()
        self._tiers: List[int] = [0] * _MAX_TIER

    @property
    def window_sec(self) -> float:
        return self._window_sec

    def add(self, timestamp_sec: float, severity: int) -> None:
        if severity < 0:
            severity = 0
        if severity >= _MAX_TIER:
            severity = _MAX_TIER - 1
        self._expire_old(timestamp_sec)
        self._entries.append((float(timestamp_sec), severity))
        self._tiers[severity] += 1

    def expire(self, now_sec: float) -> None:
        self._expire_old(now_sec)

    def _expire_old(self, now_sec: float) -> None:
        cutoff = now_sec - self._window_sec
        while self._entries and self._entries[0][0] < cutoff:
            _, sev = self._entries.popleft()
            if 0 <= sev < _MAX_TIER and self._tiers[sev] > 0:
                self._tiers[sev] -= 1

    def count_at_least(self, min_severity: int) -> int:
        if min_severity < 0:
            min_severity = 0
        return sum(self._tiers[s] for s in range(min_severity, _MAX_TIER))

    def total(self) -> int:
        return sum(self._tiers)

    def escalation_slope(self, min_severity: int, now_sec: float) -> float:
        if not self._entries:
            return 0.0
        half = self._window_sec / 2.0
        if half <= 0.0:
            return 0.0
        mid = now_sec - half
        start = now_sec - self._window_sec
        first_half = 0
        second_half = 0
        for ts, sev in self._entries:
            if sev < min_severity or ts < start:
                continue
            if ts < mid:
                first_half += 1
            else:
                second_half += 1
        minutes_per_half = half / 60.0
        if minutes_per_half <= 0.0:
            return 0.0
        return (second_half - first_half) / minutes_per_half

    def snapshot(self) -> List[Tuple[float, int]]:
        return list(self._entries)


# Try the native module; fall back to the Python implementation otherwise.
try:  # pragma: no cover — depends on compiled extension
    from tessera_risk import RiskWindow as _NativeRiskWindow  # type: ignore

    RiskWindow = _NativeRiskWindow
    USING_NATIVE = True
except Exception:  # noqa: BLE001
    RiskWindow = _PyRiskWindow
    USING_NATIVE = False


__all__ = ["RiskWindow", "USING_NATIVE"]
