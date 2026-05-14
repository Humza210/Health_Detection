// =====================================================================
// bindings.cpp — pybind11 surface for the audio kernel.
// =====================================================================
//
// Exposes:
//   agile_audio.Spectrogram       — log-mel feature extractor
//   agile_audio.SpectrogramConfig — config dataclass
//   agile_audio.RingBufferF32     — 32-d float embedding ring buffer
//                                   (instantiated at a useful default;
//                                   we don't expose the template form)
//   agile_audio.TopKScores        — min-heap surfacing top-K (score, idx)
//                                   pairs, used for "moments of interest"
//
// The Spectrogram path is the heavy lifter — it accepts a numpy float32
// 1D array and returns a numpy float32 2D array of shape [n_mels, n_frames].
// =====================================================================
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include <cstddef>
#include <utility>

#include "dsa.hpp"
#include "spectrogram.hpp"

namespace py = pybind11;
using tessera::audio::FFT;
using tessera::audio::Spectrogram;
using tessera::audio::SpectrogramConfig;
using tessera::audio::dsa::RingBuffer;
using tessera::audio::dsa::TopKHeap;

namespace {

// Concrete RingBuffer instantiation for the embedding sequence — capacity
// 1024 frames is plenty for a 10-minute screening at hop=10ms (~60k frames
// would be the worst case, but we down-sample to 1 frame per 0.5 s of
// audio in the consumer, so 1024 is overkill for the bounded history).
constexpr std::size_t kEmbeddingHistory = 1024;
using EmbF32 = float;
using RingBufferF32 = RingBuffer<EmbF32, kEmbeddingHistory>;

// TopK over (score, frame_index) pairs, ordered by score descending.
using ScoredFrame = std::pair<float, int>;
struct ScoreLess {
    bool operator()(const ScoredFrame& a, const ScoredFrame& b) const {
        return a.first < b.first;
    }
};
using TopKScores = TopKHeap<ScoredFrame, ScoreLess>;

py::array_t<float> compute_spectrogram(const Spectrogram& self,
                                       py::array_t<float, py::array::c_style | py::array::forcecast> samples) {
    if (samples.ndim() != 1) {
        throw std::invalid_argument("samples must be a 1D float32 array");
    }
    const std::size_t n = static_cast<std::size_t>(samples.shape(0));
    std::vector<float> out = self.compute(samples.data(), n);

    const std::size_t n_mels = static_cast<std::size_t>(self.config().n_mels);
    const std::size_t n_f = (n_mels > 0) ? out.size() / n_mels : 0;

    py::array_t<float> result({n_mels, n_f});
    auto buf = result.mutable_unchecked<2>();
    for (std::size_t m = 0; m < n_mels; ++m) {
        for (std::size_t f = 0; f < n_f; ++f) {
            buf(m, f) = out[m * n_f + f];
        }
    }
    return result;
}

}  // namespace

PYBIND11_MODULE(agile_audio, m) {
    m.doc() =
        "Tessera audio kernel — native log-mel spectrogram extractor + DSA "
        "primitives (RingBuffer, TopKHeap). Pure C++17, no FFTW. Used by "
        "the Adolescent module's voice-paralinguistic pipeline.";

    py::class_<SpectrogramConfig>(m, "SpectrogramConfig")
        .def(py::init<>())
        .def_readwrite("sample_rate", &SpectrogramConfig::sample_rate)
        .def_readwrite("win_length", &SpectrogramConfig::win_length)
        .def_readwrite("hop_length", &SpectrogramConfig::hop_length)
        .def_readwrite("n_mels", &SpectrogramConfig::n_mels)
        .def_readwrite("fmin", &SpectrogramConfig::fmin)
        .def_readwrite("fmax", &SpectrogramConfig::fmax)
        .def_readwrite("pre_emphasis", &SpectrogramConfig::pre_emphasis)
        .def_readwrite("log_eps", &SpectrogramConfig::log_eps);

    py::class_<Spectrogram>(m, "Spectrogram")
        .def(py::init<SpectrogramConfig>(), py::arg("config") = SpectrogramConfig{})
        .def("n_frames", &Spectrogram::n_frames,
             "Number of frames produced for a signal of given length.")
        .def("compute", &compute_spectrogram,
             "Compute the log-mel spectrogram. samples: float32 numpy 1D.",
             py::arg("samples"));

    py::class_<RingBufferF32>(m, "RingBufferF32",
                              "Fixed-capacity float32 ring buffer (cap=1024).")
        .def(py::init<>())
        .def("push", [](RingBufferF32& self, float v) { self.push(v); })
        .def("pop",  [](RingBufferF32& self) { return self.pop(); })
        .def("peek", [](const RingBufferF32& self, std::size_t i) { return self.peek(i); })
        .def("size", &RingBufferF32::size)
        .def("capacity", &RingBufferF32::capacity)
        .def("empty", &RingBufferF32::empty)
        .def("full",  &RingBufferF32::full)
        .def("clear", &RingBufferF32::clear);

    py::class_<TopKScores>(m, "TopKScores",
                           "Min-heap of (score, frame_index) keeping the top K by score.")
        .def(py::init<std::size_t>(), py::arg("k"))
        .def("push", [](TopKScores& self, float score, int frame_idx) {
            self.push(std::make_pair(score, frame_idx));
        })
        .def("size", &TopKScores::size)
        .def("k", &TopKScores::k)
        .def("drain_sorted", [](TopKScores& self) {
            return self.drain_sorted();  // pybind11 converts to list of tuples
        });
}
