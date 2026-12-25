from traccia.processors.rate_limiter import RateLimiter


def _fake_clock(monkeypatch, on_sleep=None):
    now = [1000.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds
        if on_sleep:
            on_sleep()

    monkeypatch.setattr("traccia.processors.rate_limiter.time.time", lambda: now[0])
    monkeypatch.setattr("traccia.processors.rate_limiter.time.sleep", sleep)
    return sleeps


def _empty_limiter(rate):
    limiter = RateLimiter(max_spans_per_second=rate, max_block_ms=100)
    for _ in range(rate):
        assert limiter.acquire()
    return limiter


def test_drops_without_waiting_when_next_token_is_past_max_block_ms(monkeypatch):
    sleeps = _fake_clock(monkeypatch)
    limiter = _empty_limiter(8)

    # The next token is 125 ms away.
    assert not limiter.acquire()
    assert sleeps == []
    assert limiter.get_stats()["dropped_spans"] == 1
    assert limiter.get_stats()["blocked_spans"] == 0


def test_sleeps_once_until_next_token_when_within_max_block_ms(monkeypatch):
    sleeps = _fake_clock(monkeypatch)
    limiter = _empty_limiter(16)

    # The next token is 62.5 ms away.
    assert limiter.acquire()
    assert sleeps == [0.0625]
    assert limiter.get_stats()["blocked_spans"] == 1
    assert limiter.get_stats()["dropped_spans"] == 0


def test_drops_when_another_span_takes_the_token_and_the_next_is_too_late(monkeypatch):
    other = []

    def another_span_ends():
        if not other:
            other.append(None)
            other[0] = limiter.acquire()

    sleeps = _fake_clock(monkeypatch, on_sleep=another_span_ends)
    limiter = _empty_limiter(16)

    # Another span takes the token due at 62.5 ms; the next one is due at 125 ms.
    assert not limiter.acquire()
    assert other == [True]
    assert sleeps == [0.0625]
    assert limiter.get_stats()["dropped_spans"] == 1
