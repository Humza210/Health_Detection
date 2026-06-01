"""Tests for the sliding-window risk densitometer.

These run against whatever backend is loaded — native C++ if built,
Python fallback otherwise. Same assertions either way.
"""
from app.services.risk_window import RiskWindow, USING_NATIVE


def test_empty_window_is_zero():
    w = RiskWindow(60.0)
    assert w.total() == 0
    assert w.count_at_least(1) == 0
    assert w.escalation_slope(1, 0.0) == 0.0


def test_count_at_least_respects_tier_threshold():
    w = RiskWindow(60.0)
    w.add(0.0, 1)
    w.add(0.0, 2)
    w.add(0.0, 3)
    w.add(0.0, 4)
    assert w.total() == 4
    assert w.count_at_least(0) == 4
    assert w.count_at_least(2) == 3
    assert w.count_at_least(3) == 2
    assert w.count_at_least(4) == 1


def test_entries_outside_window_are_evicted():
    w = RiskWindow(window_sec=10.0)
    w.add(0.0, 3)
    w.add(5.0, 3)
    assert w.count_at_least(1) == 2
    # Advance well past the window; both should age out.
    w.add(100.0, 3)
    assert w.count_at_least(1) == 1


def test_expire_without_new_add_drops_old_entries():
    w = RiskWindow(window_sec=10.0)
    w.add(0.0, 3)
    w.add(5.0, 3)
    w.expire(100.0)
    assert w.count_at_least(1) == 0


def test_escalation_slope_positive_when_rate_accelerating():
    """First half of window: 1 hit. Second half: 5 hits. Slope > 0."""
    w = RiskWindow(window_sec=60.0)
    now = 60.0  # window = [0, 60]; first half = [0,30), second half = [30,60]
    w.add(5.0, 3)
    for t in (35.0, 40.0, 45.0, 50.0, 55.0):
        w.add(t, 3)
    slope = w.escalation_slope(min_severity=3, now_sec=now)
    # (5 - 1) hits in second half minus first half, normalized to /min:
    # half=30s=0.5min, slope=(5-1)/0.5 = 8.0 hits/min.
    assert slope == 8.0


def test_escalation_slope_negative_when_de_escalating():
    """5 hits early, 1 hit later -> negative slope."""
    w = RiskWindow(window_sec=60.0)
    now = 60.0
    for t in (5.0, 10.0, 15.0, 20.0, 25.0):
        w.add(t, 3)
    w.add(55.0, 3)
    slope = w.escalation_slope(min_severity=3, now_sec=now)
    assert slope == -8.0


def test_escalation_slope_filters_by_min_severity():
    """Low-severity hits in the second half shouldn't drive the slope
    for a sev>=3 query."""
    w = RiskWindow(window_sec=60.0)
    now = 60.0
    w.add(35.0, 1)
    w.add(40.0, 1)
    w.add(45.0, 1)
    # No sev>=3 hits anywhere -> slope is 0.
    assert w.escalation_slope(min_severity=3, now_sec=now) == 0.0


def test_severity_clamping():
    """Out-of-range severities don't crash; they're clamped to tiers."""
    w = RiskWindow(30.0)
    w.add(0.0, -5)   # clamps to 0
    w.add(0.0, 99)   # clamps to MAX_TIER-1 (=4)
    assert w.total() == 2
    assert w.count_at_least(4) == 1


def test_snapshot_returns_entries_in_order():
    w = RiskWindow(60.0)
    w.add(1.0, 3)
    w.add(2.0, 4)
    w.add(3.0, 2)
    snap = w.snapshot()
    assert [s[0] for s in snap] == [1.0, 2.0, 3.0]
    assert [s[1] for s in snap] == [3, 4, 2]


def test_backend_advertises_itself():
    # Just a smoke check — value is informational, both implementations
    # are valid. Captures which one the test run actually exercised.
    assert isinstance(USING_NATIVE, bool)
