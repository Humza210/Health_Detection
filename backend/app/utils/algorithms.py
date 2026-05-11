"""
Custom DSA utilities used in the inference pipeline.

We implement these by hand (rather than using `functools.lru_cache` /
`heapq.PriorityQueue`) because:

* Predictions are batched and we need a thread-safe, O(1) LRU keyed by the
  *content hash* of the uploaded image — repeated uploads of the same photo
  should hit the cache and skip the CNN.
* The model can serve multiple users; we use a min-heap priority queue to
  prefer interactive (camera) requests over offline batch jobs.
* A sliding-window counter rate-limits per-user predictions without an extra
  Redis dependency.
"""
from __future__ import annotations

import heapq
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Generic, Hashable, Iterator, Optional, Tuple, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class LRUCache(Generic[K, V]):
    """Thread-safe O(1) LRU cache backed by an OrderedDict."""

    __slots__ = ("_capacity", "_data", "_lock", "hits", "misses")

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._data: "OrderedDict[K, V]" = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: K) -> Optional[V]:
        with self._lock:
            if key not in self._data:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return self._data[key]

    def put(self, key: K, value: V) -> None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = value
            if len(self._data) > self._capacity:
                self._data.popitem(last=False)

    def __contains__(self, key: K) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"size": len(self._data), "capacity": self._capacity,
                    "hits": self.hits, "misses": self.misses}


@dataclass(order=True)
class _PQItem:
    priority: int
    sequence: int
    payload: Any = field(compare=False)


class PriorityQueue:
    """Min-heap priority queue. Lower priority value = higher priority."""

    def __init__(self) -> None:
        self._heap: list[_PQItem] = []
        self._seq = 0
        self._lock = threading.Lock()

    def push(self, priority: int, payload: Any) -> None:
        with self._lock:
            self._seq += 1
            heapq.heappush(self._heap, _PQItem(priority, self._seq, payload))

    def pop(self) -> Optional[Any]:
        with self._lock:
            if not self._heap:
                return None
            return heapq.heappop(self._heap).payload

    def __len__(self) -> int:
        with self._lock:
            return len(self._heap)


class SlidingWindowRateLimiter:
    """Per-key sliding-window counter. Allows `limit` events per `window_sec`."""

    def __init__(self, limit: int, window_sec: float) -> None:
        if limit <= 0 or window_sec <= 0:
            raise ValueError("limit and window_sec must be positive")
        self._limit = limit
        self._window = window_sec
        self._buckets: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            cutoff = ts - self._window
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self._limit:
                return False
            dq.append(ts)
            return True

    def reset(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)


def topk_labels(scores: Dict[str, float], k: int = 3) -> list[Tuple[str, float]]:
    """Return the top-k (label, score) pairs in descending order.

    Implemented with a min-heap of size k → O(n log k), preferable to sort
    when the label space is large (e.g. multi-task models).
    """
    if k <= 0:
        return []
    heap: list[Tuple[float, str]] = []
    for label, score in scores.items():
        if len(heap) < k:
            heapq.heappush(heap, (score, label))
        elif score > heap[0][0]:
            heapq.heapreplace(heap, (score, label))
    return sorted(((lbl, sc) for sc, lbl in heap), key=lambda x: -x[1])


def iter_window(seq: list, size: int) -> Iterator[list]:
    """Sliding window iterator used for temporal smoothing of webcam frames."""
    if size <= 0:
        raise ValueError("size must be positive")
    buf: Deque = deque(maxlen=size)
    for x in seq:
        buf.append(x)
        if len(buf) == size:
            yield list(buf)
