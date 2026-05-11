#include "image_processor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace agile {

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

    const float x_ratio = static_cast<float>(src_w - 1) / static_cast<float>(out_w);
    const float y_ratio = static_cast<float>(src_h - 1) / static_cast<float>(out_h);

    for (int y = 0; y < out_h; ++y) {
        const float fy = y_ratio * (static_cast<float>(y) + 0.5f) - 0.5f;
        int y0 = static_cast<int>(std::floor(fy));
        int y1 = y0 + 1;
        const float wy = fy - static_cast<float>(y0);
        y0 = std::clamp(y0, 0, src_h - 1);
        y1 = std::clamp(y1, 0, src_h - 1);

        for (int x = 0; x < out_w; ++x) {
            const float fx = x_ratio * (static_cast<float>(x) + 0.5f) - 0.5f;
            int x0 = static_cast<int>(std::floor(fx));
            int x1 = x0 + 1;
            const float wx = fx - static_cast<float>(x0);
            x0 = std::clamp(x0, 0, src_w - 1);
            x1 = std::clamp(x1, 0, src_w - 1);

            for (int c = 0; c < 3; ++c) {
                const float p00 = src[(y0 * src_w + x0) * 3 + c];
                const float p01 = src[(y0 * src_w + x1) * 3 + c];
                const float p10 = src[(y1 * src_w + x0) * 3 + c];
                const float p11 = src[(y1 * src_w + x1) * 3 + c];
                const float v0 = p00 * (1.0f - wx) + p01 * wx;
                const float v1 = p10 * (1.0f - wx) + p11 * wx;
                const float v  = v0  * (1.0f - wy) + v1  * wy;
                dst[(y * out_w + x) * 3 + c] = v / 255.0f;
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
    for (float v : data) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    const float range = hi - lo;
    if (range <= 0.0f) {
        std::fill(data.begin(), data.end(), 0.0f);
        return;
    }
    for (float& v : data) {
        v = (v - lo) / range;
    }
}

}  // namespace agile
