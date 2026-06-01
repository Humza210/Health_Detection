# `tessera_risk` — native sliding-window risk densitometer

Companion to the streaming Aho-Corasick scanner. Surfaces the
"risk language is *accelerating*" pattern that the per-hit
severity scan can't detect on its own.

## API

```python
from app.services.risk_window import RiskWindow

w = RiskWindow(window_sec=300.0)         # 5-minute window
w.add(timestamp_sec=12.5, severity=3)    # one hit in
w.add(timestamp_sec=18.0, severity=4)

w.count_at_least(3)        # → 2  (both hits are sev >= 3)
w.escalation_slope(min_severity=3, now_sec=20.0)
                           # → Δ (hits/min in 2nd half) - (hits/min in 1st half)
                           #   positive = accelerating
```

## Why C++

The window is read by `app.routers.streaming_risk` on every Whisper
segment (~one call per 5 s during an active session). Native code lets
us add a `add()` + slope read in O(1) amortized with no Python-loop
overhead even when the window is dense with hits. The pure-Python
fallback at `app.services.risk_window._PyRiskWindow` is functionally
identical, so `RiskWindow` works in environments where the native
extension can't be built (e.g. CI without a C++ toolchain).

## DSA

`std::deque<std::pair<double, int>>` ordered by arrival timestamp +
per-severity-tier counter array. Each `add()`:

1. Drops entries older than `now - window_sec` from the deque front
   (amortized O(1)).
2. Pushes the new entry to the back.
3. Increments `tiers_[severity]`.

Each `count_at_least(s)` is `O(kMaxTier - s)` — constant.

Each `escalation_slope(s, now)` is one linear pass over the deque
(cap-bounded by `window_sec * hit_rate`).

## Build

```
cd cpp_modules_risk
pip install pybind11
python setup.py build_ext --inplace
```

Or just `pip install -e .` from this directory. The top-level
`backend/requirements.txt` includes `./cpp_modules_risk` so a normal
`pip install -r requirements.txt` picks it up.
