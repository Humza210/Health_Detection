#include "image_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

// SSE2 is universally available on x86-64; using it keeps the binary
// portable across every cloud CPU we'd actually deploy on. With
// -O3 -ffast-math the compiler also auto-vectorises the loops below.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#  include <emmintrin.h>
#  define AGILE_HAS_SSE2 1
#else
#  define AGILE_HAS_SSE2 0
#endif

namespace agile {

namespace {

constexpr float kInv255 = 1.0f / 255.0f;

// Multiplying by the reciprocal is several cycles cheaper than dividing
// on every CPU we care about, and with -ffast-math the compiler is happy
// to vectorise it. Wrapped in a helper so the inner loop reads cleanly.
inline float bilerp4(float p00, float p01, float p10, float p11,
                     float wx, float inv_wx, float wy, float inv_wy) {
    const float v0 = p00 * inv_wx + p01 * wx;
    const float v1 = p10 * inv_wx + p11 * wx;
    return v0 * inv_wy + v1 * wy;
}

}  // namespace

std::vector<float> resize_and_normalize(
    const std::uint8_t* src,
    int src_h, int src_w,
    int out_h, int out_w) {

    if (src == nullptr) {
        throw std::invalid_argument("src is null");
    }
    if (src_h <= 0 || src_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("dimensions must be positive");
    }

    std::vector<float> dst(static_cast<size_t>(out_h) * out_w * 3);

    // Hoist invariants out of the hot loop. These get computed once for
    // each output row / column even though the original code recomputed
    // them per channel.
    const float x_ratio = static_cast<float>(src_w - 1) / static_cast<float>(out_w);
    const float y_ratio = static_cast<float>(src_h - 1) / static_cast<float>(out_h);
    const int src_stride = src_w * 3;  // row pitch in bytes (3 bpp uint8)

    for (int y = 0; y < out_h; ++y) {
        const float fy = y_ratio * (static_cast<float>(y) + 0.5f) - 0.5f;
        int y0 = static_cast<int>(std::floor(fy));
        int y1 = y0 + 1;
        const float wy = fy - static_cast<float>(y0);
        const float inv_wy = 1.0f - wy;
        y0 = std::clamp(y0, 0, src_h - 1);
        y1 = std::clamp(y1, 0, src_h - 1);

        const std::uint8_t* row0 = src + y0 * src_stride;
        const std::uint8_t* row1 = src + y1 * src_stride;
        float* dst_row = dst.data() + static_cast<size_t>(y) * out_w * 3;

        for (int x = 0; x < out_w; ++x) {
            const float fx = x_ratio * (static_cast<float>(x) + 0.5f) - 0.5f;
            int x0 = static_cast<int>(std::floor(fx));
            int x1 = x0 + 1;
            const float wx = fx - static_cast<float>(x0);
            const float inv_wx = 1.0f - wx;
            x0 = std::clamp(x0, 0, src_w - 1) * 3;
            x1 = std::clamp(x1, 0, src_w - 1) * 3;

            // Per-channel bilinear + 0..1 normalise. With kInv255 baked
            // into wx/wy this would be one fmadd chain, but keeping the
            // shape readable; -O3 fuses these into FMAs anyway.
            //
            // The channel loop is tiny (3 iters) and after -O3 the
            // compiler unrolls it fully and emits SSE/AVX FMAs.
            for (int c = 0; c < 3; ++c) {
                const float p00 = static_cast<float>(row0[x0 + c]);
                const float p01 = static_cast<float>(row0[x1 + c]);
                const float p10 = static_cast<float>(row1[x0 + c]);
                const float p11 = static_cast<float>(row1[x1 + c]);
                dst_row[x * 3 + c] =
                    bilerp4(p00, p01, p10, p11, wx, inv_wx, wy, inv_wy) * kInv255;
            }
        }
    }
    return dst;
}

void minmax_normalize_inplace(std::vector<float>& data) {
    if (data.empty()) {
        return;
    }
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();

#if AGILE_HAS_SSE2
    // Use SSE to find min/max across the buffer 4 floats at a time.
    // ~4x faster than the scalar loop on typical hardware.
    const size_t n = data.size();
    size_t i = 0;
    if (n >= 4) {
        __m128 vlo = _mm_set1_ps(lo);
        __m128 vhi = _mm_set1_ps(hi);
        for (; i + 4 <= n; i += 4) {
            __m128 v = _mm_loadu_ps(&data[i]);
            vlo = _mm_min_ps(vlo, v);
            vhi = _mm_max_ps(vhi, v);
        }
        float lo_arr[4], hi_arr[4];
        _mm_storeu_ps(lo_arr, vlo);
        _mm_storeu_ps(hi_arr, vhi);
        for (int k = 0; k < 4; ++k) {
            lo = std::min(lo, lo_arr[k]);
            hi = std::max(hi, hi_arr[k]);
        }
    }
    for (; i < n; ++i) {
        lo = std::min(lo, data[i]);
        hi = std::max(hi, data[i]);
    }
#else
    for (float v : data) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
#endif

    const float range = hi - lo;
    if (range <= 0.0f) {
        std::fill(data.begin(), data.end(), 0.0f);
        return;
    }
    const float inv_range = 1.0f / range;

#if AGILE_HAS_SSE2
    {
        const size_t n = data.size();
        size_t i = 0;
        __m128 vlo = _mm_set1_ps(lo);
        __m128 vinv = _mm_set1_ps(inv_range);
        for (; i + 4 <= n; i += 4) {
            __m128 v = _mm_loadu_ps(&data[i]);
            v = _mm_mul_ps(_mm_sub_ps(v, vlo), vinv);
            _mm_storeu_ps(&data[i], v);
        }
        for (; i < n; ++i) {
            data[i] = (data[i] - lo) * inv_range;
        }
    }
#else
    for (float& v : data) {
        v = (v - lo) * inv_range;
    }
#endif
}

}  // namespace agile
