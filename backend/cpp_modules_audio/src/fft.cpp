// =====================================================================
// fft.cpp — implementation of the iterative radix-2 FFT.
// =====================================================================
#include "fft.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace tessera::audio {

namespace {

constexpr float kTau = 6.28318530717958647692f;  // 2π

std::size_t integer_log2(std::size_t n) {
    std::size_t log_n = 0;
    while ((std::size_t{1} << log_n) < n) ++log_n;
    if ((std::size_t{1} << log_n) != n) {
        throw std::invalid_argument("FFT: size must be a power of two");
    }
    return log_n;
}

std::size_t reverse_bits(std::size_t v, std::size_t log_n) {
    std::size_t r = 0;
    for (std::size_t i = 0; i < log_n; ++i) {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    return r;
}

}  // namespace

FFT::FFT(std::size_t n) : n_(n), log_n_(integer_log2(n)) {
    if (n_ < 2) throw std::invalid_argument("FFT: size must be >= 2");

    bit_reverse_.resize(n_);
    for (std::size_t i = 0; i < n_; ++i) {
        bit_reverse_[i] = reverse_bits(i, log_n_);
    }

    // Precompute exp(-j·2π·k/N) for k in [0, N/2).
    twiddle_re_.resize(n_ / 2);
    twiddle_im_.resize(n_ / 2);
    for (std::size_t k = 0; k < n_ / 2; ++k) {
        const float angle = -kTau * static_cast<float>(k) / static_cast<float>(n_);
        twiddle_re_[k] = std::cos(angle);
        twiddle_im_[k] = std::sin(angle);
    }
}

void FFT::compute_magnitude_spectrum(const float* real_in, float* mag_out) const {
    // In-place buffers for real + imag.
    std::vector<float> re(n_);
    std::vector<float> im(n_, 0.0f);

    // Bit-reverse copy.
    for (std::size_t i = 0; i < n_; ++i) {
        re[bit_reverse_[i]] = real_in[i];
    }

    // Iterative butterflies.
    for (std::size_t stage = 1; stage <= log_n_; ++stage) {
        const std::size_t m = std::size_t{1} << stage;       // block size
        const std::size_t half = m >> 1;
        const std::size_t step = n_ / m;                     // twiddle stride

        for (std::size_t k = 0; k < n_; k += m) {
            for (std::size_t j = 0; j < half; ++j) {
                const std::size_t tw_idx = j * step;
                const float w_re = twiddle_re_[tw_idx];
                const float w_im = twiddle_im_[tw_idx];

                const float t_re = w_re * re[k + j + half] - w_im * im[k + j + half];
                const float t_im = w_re * im[k + j + half] + w_im * re[k + j + half];

                const float u_re = re[k + j];
                const float u_im = im[k + j];

                re[k + j] = u_re + t_re;
                im[k + j] = u_im + t_im;
                re[k + j + half] = u_re - t_re;
                im[k + j + half] = u_im - t_im;
            }
        }
    }

    // Magnitudes for bins [0, N/2].
    for (std::size_t k = 0; k <= n_ / 2; ++k) {
        const float r = re[k];
        const float i = im[k];
        mag_out[k] = std::sqrt(r * r + i * i);
    }
}

}  // namespace tessera::audio
