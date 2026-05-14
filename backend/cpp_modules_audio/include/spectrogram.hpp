// =====================================================================
// spectrogram.hpp — log-mel spectrogram extractor.
// =====================================================================
//
// The standard input representation for the voice-paralinguistic
// CNN-LSTM. Given a mono PCM signal at sample_rate Hz, produce a
// [n_mels, n_frames] log-mel spectrogram with the usual config:
//
//   pre-emphasis filter   (high-pass, coefficient 0.97)
//   framing               (window length W, hop H, Hann window)
//   magnitude FFT         (size = next power-of-two >= W)
//   mel filterbank        (triangular, on the mel scale, n_mels bands)
//   log compression       (log10(M + eps))
//
// The Spectrogram class is constructed once per process (model load),
// holds the precomputed window + mel filterbank, and is reused for
// every screening. The compute() method is thread-safe (read-only
// against the precomputed tables; the per-call scratch buffers are
// stack-allocated or via a small thread_local cache).
// =====================================================================
#pragma once

#include <cstddef>
#include <vector>

#include "fft.hpp"

namespace tessera::audio {

struct SpectrogramConfig {
    int sample_rate = 16000;
    int win_length = 400;     // 25 ms at 16 kHz
    int hop_length = 160;     // 10 ms at 16 kHz
    int n_mels = 64;
    float fmin = 0.0f;
    float fmax = 8000.0f;     // Nyquist for 16 kHz
    float pre_emphasis = 0.97f;
    float log_eps = 1e-10f;
};

class Spectrogram {
  public:
    explicit Spectrogram(SpectrogramConfig cfg = {});

    const SpectrogramConfig& config() const noexcept { return cfg_; }

    // Number of frames produced for an input of `n_samples` PCM samples.
    std::size_t n_frames(std::size_t n_samples) const noexcept;

    // Compute the log-mel spectrogram of `samples` (mono, float32).
    //
    // Returns a row-major [n_mels, n_frames] vector. n_frames is whatever
    // `n_frames(n_samples)` reports for this input length.
    std::vector<float> compute(const float* samples, std::size_t n_samples) const;

  private:
    SpectrogramConfig cfg_;
    std::size_t fft_size_;
    FFT fft_;

    // Hann window of length `win_length`.
    std::vector<float> window_;
    // Mel filterbank, [n_mels, fft_size/2 + 1], row-major.
    std::vector<float> mel_fb_;

    void build_window();
    void build_mel_filterbank();
};

}  // namespace tessera::audio
