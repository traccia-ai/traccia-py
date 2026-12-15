from traccia.processors.rate_limiter import RateLimiter


def test_rate_below_one_admits_a_span_per_interval(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("traccia.processors.rate_limiter.time.time", lambda: now[0])
    limiter = RateLimiter(max_spans_per_second=0.5, max_block_ms=0)

    assert limiter.acquire()
    assert not limiter.acquire()
    now[0] += 1.0
    assert not limiter.acquire()
    now[0] += 1.0
    assert limiter.acquire()

    # Idle time does not build up a burst.
    now[0] += 100.0
    assert limiter.acquire()
    assert not limiter.acquire()
