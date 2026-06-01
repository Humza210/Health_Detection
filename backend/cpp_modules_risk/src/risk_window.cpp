#include "risk_window.hpp"

namespace tessera_risk {

RiskWindow::RiskWindow(double window_sec) : window_sec_(window_sec) {}

void RiskWindow::add(double timestamp_sec, int severity) {
    if (severity < 0) severity = 0;
    if (severity >= kMaxTier) severity = kMaxTier - 1;
    // Expire BEFORE inserting so the per-tier counters stay accurate
    // — otherwise an arriving event could push out older ones with
    // the same timestamp and leave the counters off-by-one.
    _expire_old(timestamp_sec);
    entries_.emplace_back(timestamp_sec, severity);
    tiers_[severity] += 1;
}

void RiskWindow::expire(double now_sec) { _expire_old(now_sec); }

void RiskWindow::_expire_old(double now_sec) {
    const double cutoff = now_sec - window_sec_;
    while (!entries_.empty() && entries_.front().first < cutoff) {
        const int sev = entries_.front().second;
        if (sev >= 0 && sev < kMaxTier && tiers_[sev] > 0) {
            tiers_[sev] -= 1;
        }
        entries_.pop_front();
    }
}

std::size_t RiskWindow::count_at_least(int min_severity) const {
    if (min_severity < 0) min_severity = 0;
    std::size_t out = 0;
    for (int s = min_severity; s < kMaxTier; ++s) {
        out += tiers_[s];
    }
    return out;
}

std::size_t RiskWindow::total() const {
    std::size_t out = 0;
    for (int s = 0; s < kMaxTier; ++s) out += tiers_[s];
    return out;
}

double RiskWindow::escalation_slope(int min_severity, double now_sec) const {
    if (entries_.empty()) return 0.0;
    const double half = window_sec_ / 2.0;
    const double mid = now_sec - half;
    const double start = now_sec - window_sec_;
    std::size_t first_half = 0, second_half = 0;
    for (const auto& [ts, sev] : entries_) {
        if (sev < min_severity) continue;
        if (ts < start) continue;
        if (ts < mid) ++first_half;
        else ++second_half;
    }
    // Rate per minute in each half.
    const double minutes_per_half = half / 60.0;
    if (minutes_per_half <= 0.0) return 0.0;
    return (static_cast<double>(second_half) - static_cast<double>(first_half))
           / minutes_per_half;
}

std::vector<std::pair<double, int>> RiskWindow::snapshot() const {
    return std::vector<std::pair<double, int>>(entries_.begin(), entries_.end());
}

}  // namespace tessera_risk
