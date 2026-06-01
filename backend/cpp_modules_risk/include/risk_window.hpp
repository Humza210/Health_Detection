#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace tessera_risk {

// Sliding-window risk densitometer.
//
// Maintains the last `window_sec` of risk hits and exposes O(1) queries
// against them. Two clinically motivated outputs that the streaming
// scanner can't surface on its own:
//
//   * count_at_least(sev) — how many sev>=N hits in the current window.
//     Drives "third active-ideation hit in the last 5 minutes" alerts.
//
//   * escalation_slope()   — rate of hits in the second half of the
//     window minus rate in the first half (hits/min). A positive value
//     means the patient's risk language is accelerating. This is the
//     pattern clinicians describe as "spiraling" — currently invisible
//     to the batch scanner because severity peak is the same.
//
// All operations are O(1) amortized:
//   add()              one push_back, one tier counter bump
//   _expire_old()      one pop_front per expired entry (amortized 1)
//   count_at_least()   one counter read
//   escalation_slope() one linear pass over the deque (kept short by
//                      the window cap so still O(window_sec * hit_rate))
//
// Thread-safety: NOT thread-safe. The caller (StreamingRiskScan) is
// already single-threaded per WebSocket; if that changes, wrap in a mutex.
class RiskWindow {
public:
    explicit RiskWindow(double window_sec = 300.0);

    void add(double timestamp_sec, int severity);

    // Number of hits with severity >= `min_severity` currently in window.
    std::size_t count_at_least(int min_severity) const;

    // Total hit count currently in window.
    std::size_t total() const;

    // (hits/min in 2nd half) - (hits/min in 1st half) using
    // `min_severity` as the threshold. Positive => escalating.
    double escalation_slope(int min_severity, double now_sec) const;

    // Snapshot a copy of the current window's (timestamp, severity)
    // pairs — useful for tests and for the UI's tooltip.
    std::vector<std::pair<double, int>> snapshot() const;

    // Forcibly drop entries older than now_sec - window_sec without
    // adding a new entry — call this from a periodic timer if the
    // stream goes silent.
    void expire(double now_sec);

    double window_sec() const { return window_sec_; }

private:
    void _expire_old(double now_sec);

    double window_sec_;
    // Deque of (timestamp_sec, severity) in arrival order. Always
    // monotonically increasing in timestamp_sec.
    std::deque<std::pair<double, int>> entries_;
    // Counters per severity tier for O(1) count_at_least. tiers_[i]
    // is the count at exactly severity i in window. Severity is
    // 0..4 in the existing C-SSRS scheme; we cap at 5 tiers.
    static constexpr int kMaxTier = 5;
    std::size_t tiers_[kMaxTier] = {0};
};

}  // namespace tessera_risk
