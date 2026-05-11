#pragma once

#include <cstdint>
#include <vector>

namespace agile {

// Bilinear resize of an HxWx3 uint8 RGB image, then divide by 255.0f.
// The result has length out_h * out_w * 3.
std::vector<float> resize_and_normalize(
    const std::uint8_t* src,
    int src_h, int src_w,
    int out_h, int out_w);

// Min-max normalisation across all channels — useful when training with
// non-ImageNet preprocessing.
void minmax_normalize_inplace(std::vector<float>& data);

}  // namespace agile
