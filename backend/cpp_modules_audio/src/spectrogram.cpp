// =====================================================================
// spectrogram.cpp — implementation.
// =====================================================================
#include "spectrogram.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tessera::audio {

namespace {

constexpr float kPi = 3.14159265358979323846f;

std::size_t next_pow2(std::size_t v) {
    std::size_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

// Mel-scale conversion (Slaney style — linear below 1 kHz, log above).
// This is the same convention librosa uses by default, so a model
// trained against librosa-extracted features stays compatible.
float hz_to_mel(float hz) {
    constexpr float f_min = 0.0f;
    constexpr float f_sp = 200.0f / 3.0f;
    constexpr float min_log_hz = 1000.0f;
    constexpr float min_log_mel = (min_log_hz - f_min) / f_sp;
    const float log_step = std::log(6.4f) / 27.0f;
    if (hz < min_log_hz) return (hz - f_min) / f_sp;
    return min_log_mel + std::log(hz / min_log_hz) / log_step;
}

float mel_to_hz(float mel) {
    constexpr float f_min = 0.0f;
    constexpr float f_sp = 200.0f / 3.0f;
    constexpr float min_log_hz = 1000.0f;
    constexpr float min_log_mel = (min_log_hz - f_min) / f_sp;
    const float log_step = std::log(6.4f) / 27.0f;
    if (mel < min_log_mel) return f_min + f_sp * mel;
    return min_log_hz * std::exp(log_step * (mel - min_log_mel));
}

}  // namespace

Spectrogram::Spectrogram(SpectrogramConfig cfg)
    : cfg_(cfg),
      fft_size_(next_pow2(static_cast<std::size_t>(cfg.win_length))),
      fft_(fft_size_) {
    if (cfg.win_length <= 0 || cfg.hop_length <= 0) {
        throw std::invalid_argument("Spectrogram: win/hop must be > 0");
    }
    if (cfg.n_mels <= 0) {
        throw std::invalid_argument("Spectrogram: n_mels must be > 0");
    }
    build_window();
    build_mel_filterbank();
}

void Spectrogram::build_window() {
    window_.resize(cfg_.win_length);
    const int W = cfg_.win_length;
    // Periodic Hann (matches torchaudio.functional.create_window).
    for (int n = 0; n < W; ++n) {
        const float v = 0.5f * (1.0f - std::cos(2.0f * kPi * n / W));
        window_[n] = v;
    }
}

void Spectrogram::build_mel_filterbank() {
    const std::size_t n_bins = fft_size_ / 2 + 1;
    mel_fb_.assign(cfg_.n_mels * n_bins, 0.0f);

    const float fmin = cfg_.fmin;
    const float fmax = (cfg_.fmax > 0.0f) ? cfg_.fmax
                                          : 0.5f * static_cast<float>(cfg_.sample_rate);
    const float mel_min = hz_to_mel(fmin);
    const float mel_max = hz_to_mel(fmax);

    // n_mels + 2 points: lower / center / upper for each band.
    std::vector<float> mel_points(cfg_.n_mels + 2);
    for (int i = 0; i < cfg_.n_mels + 2; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(cfg_.n_mels + 1);
        mel_points[i] = mel_to_hz(mel_min + t * (mel_max - mel_min));
    }

    // FFT bin center frequencies in Hz.
    std::vector<float> bin_freqs(n_bins);
    for (std::size_t b = 0; b < n_bins; ++b) {
        bin_freqs[b] = static_cast<float>(cfg_.sample_rate) * static_cast<float>(b)
                       / static_cast<float>(fft_size_);
    }

    // Triangular filters with Slaney-style normalisation (constant area).
    for (int m = 0; m < cfg_.n_mels; ++m) {
        const float lower = mel_points[m];
        const float center = mel_points[m + 1];
        const float upper = mel_points[m + 2];
        const float norm = 2.0f / std::max(upper - lower, 1e-6f);
        for (std::size_t b = 0; b < n_bins; ++b) {
            const float f = bin_freqs[b];
            float w = 0.0f;
            if (f >= lower && f <= upper) {
                if (f <= center) {
                    w = (f - lower) / std::max(center - lower, 1e-6f);
                } else {
                    w = (upper - f) / std::max(upper - center, 1e-6f);
                }
                w *= norm;
            }
            mel_fb_[m * n_bins + b] = w;
        }
    }
}

std::size_t Spectrogram::n_frames(std::size_t n_samples) const noexcept {
    if (static_cast<int>(n_samples) < cfg_.win_length) return 0;
    return 1 + (n_samples - cfg_.win_length) / cfg_.hop_length;
}

std::vector<float> Spectrogram::compute(const float* samples,
                                        std::size_t n_samples) const {
    const std::size_t n_bins = fft_size_ / 2 + 1;
    const std::size_t n_f = n_frames(n_samples);
    std::vector<float> out(static_cast<std::size_t>(cfg_.n_mels) * n_f, 0.0f);
    if (n_f == 0) return out;

    // Per-call scratch — small (a few KB), heap is fine.
    std::vector<float> frame(fft_size_, 0.0f);
    std::vector<float> mag(n_bins, 0.0f);

    // Pre-emphasis: y[n] = x[n] - α·x[n-1]. We apply it per-frame to avoid
    // re-allocating an N_samples-long buffer; the boundary effect at the
    // very start of the signal is negligible for screening-length clips.
    const float alpha = cfg_.pre_emphasis;

    for (std::size_t f = 0; f < n_f; ++f) {
        const std::size_t start = f * cfg_.hop_length;

        // Build the windowed, pre-emphasised frame.
        for (int w = 0; w < cfg_.win_length; ++w) {
            const std::size_t i = start + w;
            const float x_curr = samples[i];
            const float x_prev = (i > 0) ? samples[i - 1] : 0.0f;
            frame[w] = (x_curr - alpha * x_prev) * window_[w];
        }
        // Zero-pad to fft_size.
        for (std::size_t w = static_cast<std::size_t>(cfg_.win_length); w < fft_size_; ++w) {
            frame[w] = 0.0f;
        }

        fft_.compute_magnitude_spectrum(frame.data(), mag.data());

        // Squared magnitude is the power spectrum — mel filters apply on
        // power, not magnitude, to match librosa's default.
        for (std::size_t b = 0; b < n_bins; ++b) {
            mag[b] = mag[b] * mag[b];
        }

        // Project onto the mel filterbank, log-compress, store.
        const std::size_t out_col_stride = n_f;  // [n_mels, n_f] row-major
        (void)out_col_stride;  // kept for clarity below
        for (int m = 0; m < cfg_.n_mels; ++m) {
            float acc = 0.0f;
            const float* fb_row = &mel_fb_[m * n_bins];
            for (std::size_t b = 0; b < n_bins; ++b) {
                acc += fb_row[b] * mag[b];
            }
            // Row-major [n_mels, n_f]: out[m, f] = out[m * n_f + f]
            out[static_cast<std::size_t>(m) * n_f + f] =
                std::log(std::max(acc, cfg_.log_eps));
        }
    }

    return out;
}

}  // namespace tessera::audio
