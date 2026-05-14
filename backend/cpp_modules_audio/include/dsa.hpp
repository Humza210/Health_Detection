// =====================================================================
// dsa.hpp — header-only DSA primitives for the Adolescent audio pipeline
// =====================================================================
//
// Two reusable data structures used by the spectrogram pipeline and the
// "moments of interest" scorer. Templated so the same code serves
// embedding vectors (float arrays) and scalar timestamps.
//
//   RingBuffer<T, N>    — fixed-capacity single-producer / single-consumer
//                         circular buffer. Constant-time push / pop /
//                         size, no heap allocation. Used to hold the
//                         most recent K frame embeddings during a
//                         screening so we can compute streaming
//                         statistics without keeping the full session
//                         in memory.
//
//   TopKHeap<T, Compare> — min-heap kept at exactly K elements, surfacing
//                         the top-K maxima by a custom comparator. Used
//                         by the "moments of interest" picker so the
//                         counselor can re-watch the K frames with the
//                         strongest construct evidence.
//
// Header-only + no external deps so the kernel stays a self-contained
// translation unit (the pybind11 build doesn't get any heavier from
// these primitives).
// =====================================================================
#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tessera::audio::dsa {

// ---------------------------------------------------------------------
// RingBuffer — fixed-capacity SPSC ring buffer.
//
// We deliberately keep this header-only with std::array storage (no
// heap allocation). N is fixed at compile time because the embedding
// dimension and history depth are both known at module-load.
//
// Memory model: single producer (the per-frame embedder) pushes; single
// consumer (the aggregator on /finalise) reads. No locking — the
// pipeline is sequential.
// ---------------------------------------------------------------------
template <typename T, std::size_t N>
class RingBuffer {
    static_assert(N > 0, "RingBuffer capacity must be > 0");

  public:
    RingBuffer() : head_(0), tail_(0), size_(0) {}

    // O(1) push. Overwrites the oldest element when full — useful for
    // streaming windows where we only care about the last N values.
    void push(const T& v) {
        data_[tail_] = v;
        tail_ = (tail_ + 1) % N;
        if (size_ < N) {
            ++size_;
        } else {
            // we just overwrote head_; advance it
            head_ = (head_ + 1) % N;
        }
    }
    void push(T&& v) {
        data_[tail_] = std::move(v);
        tail_ = (tail_ + 1) % N;
        if (size_ < N) ++size_; else head_ = (head_ + 1) % N;
    }

    // O(1) pop from the head. Throws if empty.
    T pop() {
        if (size_ == 0) throw std::out_of_range("RingBuffer::pop on empty");
        T v = std::move(data_[head_]);
        head_ = (head_ + 1) % N;
        --size_;
        return v;
    }

    // O(1) random read of the i-th most-recent element (i=0 is newest).
    const T& peek(std::size_t i) const {
        if (i >= size_) throw std::out_of_range("RingBuffer::peek out of range");
        std::size_t idx = (tail_ + N - 1 - i) % N;
        return data_[idx];
    }

    std::size_t size() const noexcept { return size_; }
    constexpr std::size_t capacity() const noexcept { return N; }
    bool empty() const noexcept { return size_ == 0; }
    bool full()  const noexcept { return size_ == N; }

    void clear() noexcept { head_ = tail_ = 0; size_ = 0; }

  private:
    std::array<T, N> data_{};
    std::size_t head_;   // index of the oldest live element
    std::size_t tail_;   // one past the newest live element
    std::size_t size_;
};


// ---------------------------------------------------------------------
// TopKHeap — keep the top K elements by score, in O(log K) per insert.
//
// Internally a min-heap of size <= K: the smallest of the current
// top-K is always at the root, so push() does a O(log K) replace when
// a new element beats the root and a O(log K) push otherwise.
//
// `Compare` is "less than" for the underlying min-heap. For "top K
// largest by score", use the default std::less. For "top K smallest",
// pass std::greater.
// ---------------------------------------------------------------------
template <typename T, typename Compare = std::less<T>>
class TopKHeap {
  public:
    explicit TopKHeap(std::size_t k, Compare cmp = Compare())
        : k_(k), cmp_(cmp), heap_(InvertedCompare{cmp}) {
        if (k_ == 0) throw std::invalid_argument("TopKHeap k must be > 0");
    }

    // O(log K) when the heap is full, O(log K) when not.
    void push(const T& v) {
        if (heap_.size() < k_) {
            heap_.push(v);
            return;
        }
        // root of the min-heap is the WORST of the current top-K.
        // If the incoming element is better than the worst, replace.
        if (cmp_(heap_.top(), v)) {
            heap_.pop();
            heap_.push(v);
        }
    }

    // Drain the heap into a sorted vector (best first). O(K log K).
    std::vector<T> drain_sorted() {
        std::vector<T> out;
        out.reserve(heap_.size());
        while (!heap_.empty()) {
            out.push_back(heap_.top());
            heap_.pop();
        }
        // We popped in worst-first order; reverse for best-first.
        for (std::size_t i = 0, j = out.size(); i + 1 < j; ++i, --j) {
            std::swap(out[i], out[j - 1]);
        }
        return out;
    }

    std::size_t size() const noexcept { return heap_.size(); }
    std::size_t k() const noexcept { return k_; }

  private:
    // The STL priority queue is a max-heap relative to its comparator.
    // We want a min-heap that uses `cmp_` to mean "less than", so invert.
    struct InvertedCompare {
        Compare cmp;
        bool operator()(const T& a, const T& b) const { return cmp(b, a); }
    };
    std::size_t k_;
    Compare cmp_;
    std::priority_queue<T, std::vector<T>, InvertedCompare> heap_;
};

}  // namespace tessera::audio::dsa
