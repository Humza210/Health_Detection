import pytest

from app.utils.algorithms import (
    LRUCache,
    PriorityQueue,
    SlidingWindowRateLimiter,
    iter_window,
    topk_labels,
)


def test_lru_evicts_least_recent():
    c = LRUCache(2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")          # touch a
    c.put("c", 3)       # evicts b
    assert c.get("b") is None
    assert c.get("a") == 1
    assert c.get("c") == 3


def test_lru_stats_tracks_hits():
    c = LRUCache(2)
    c.put("k", 1)
    c.get("k")
    c.get("missing")
    s = c.stats()
    assert s["hits"] == 1
    assert s["misses"] == 1


def test_lru_rejects_bad_capacity():
    with pytest.raises(ValueError):
        LRUCache(0)


def test_priority_queue_order():
    q = PriorityQueue()
    q.push(5, "low")
    q.push(1, "high")
    q.push(3, "mid")
    assert q.pop() == "high"
    assert q.pop() == "mid"
    assert q.pop() == "low"
    assert q.pop() is None


def test_rate_limiter_blocks_after_limit():
    rl = SlidingWindowRateLimiter(limit=2, window_sec=10)
    assert rl.allow("u1", now=0)
    assert rl.allow("u1", now=1)
    assert not rl.allow("u1", now=2)


def test_rate_limiter_resets_after_window():
    rl = SlidingWindowRateLimiter(limit=1, window_sec=5)
    assert rl.allow("u1", now=0)
    assert not rl.allow("u1", now=1)
    assert rl.allow("u1", now=10)


def test_topk_labels():
    scores = {"a": 0.1, "b": 0.6, "c": 0.2, "d": 0.05}
    result = topk_labels(scores, k=2)
    assert result == [("b", 0.6), ("c", 0.2)]


def test_iter_window():
    assert list(iter_window([1, 2, 3, 4], 2)) == [[1, 2], [2, 3], [3, 4]]
