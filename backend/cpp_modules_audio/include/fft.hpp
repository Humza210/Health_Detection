// =====================================================================
// fft.hpp — iterative radix-2 Cooley-Tukey FFT.
// =====================================================================
//
// Self-contained, no FFTW dependency. We only need real-to-complex
// magnitude spectra for log-mel computation, so the public surface is
// a single `compute_magnitude_spectrum(real_in, mag_out)` call which
// fuses the real-in / complex-out FFT with the magnitude-of-complex
// step. This avoids the intermediate complex buffer the user would
// otherwise allocate.
//
// Size N must be a power of two and is fixed at construction (we
// precompute the bit-reversal permutation + twiddle factors once and
// reuse them across every frame in the screening — typical session
// has ~2000 frames at hop=160 over 60 s of 16-kHz audio).
//
// Algorithm: standard iterative radix-2 decimation-in-time. O(N log N).
// Twiddle factors are real / imag pairs of cosines at radians k·π/N.
// =====================================================================
#pragma once

#include <cstddef>
#include <vector>

namespace tessera::audio {

class FFT {
  public:
    // N must be a power of two and >= 2.
    explicit FFT(std::size_t n);

    std::size_t size() const noexcept { return n_; }
    std::size_t mag_size() const noexcept { return n_ / 2 + 1; }

    // Compute |FFT(real_in)| for k in [0, N/2]. mag_out must have
    // length >= mag_size().
    void compute_magnitude_spectrum(const float* real_in, float* mag_out) const;

  private:
    std::size_t n_;
    std::size_t log_n_;
    std::vector<std::size_t> bit_reverse_;   // permutation of [0, N)
    std::vector<float> twiddle_re_;          // cos(-2π·k/N), k in [0, N/2)
    std::vector<float> twiddle_im_;          // sin(-2π·k/N)
};

}  // namespace tessera::audio
