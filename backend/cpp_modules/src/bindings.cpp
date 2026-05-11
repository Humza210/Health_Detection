// pybind11 bridge: exposes the C++ image preprocessor to Python as the
// `agile_image` module. Returns a (H, W, 3) float32 numpy array.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "image_processor.hpp"

namespace py = pybind11;

static py::array_t<float> resize_and_normalize_py(
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> src,
    int out_h, int out_w) {

    if (src.ndim() != 3 || src.shape(2) != 3) {
        throw std::invalid_argument("expected (H, W, 3) uint8 RGB array");
    }
    const int src_h = static_cast<int>(src.shape(0));
    const int src_w = static_cast<int>(src.shape(1));

    auto out = agile::resize_and_normalize(
        src.data(), src_h, src_w, out_h, out_w);

    py::array_t<float> result({out_h, out_w, 3});
    std::memcpy(result.mutable_data(), out.data(), out.size() * sizeof(float));
    return result;
}

PYBIND11_MODULE(agile_image, m) {
    m.doc() = "AgileWorld — native image preprocessing (resize + normalize).";
    m.def("resize_and_normalize", &resize_and_normalize_py,
          py::arg("src"), py::arg("out_h"), py::arg("out_w"),
          "Bilinear resize to (out_h, out_w) and scale to [0, 1].");
}
