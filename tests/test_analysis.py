"""Unit tests for the correlation core (no ffmpeg needed)."""

import numpy as np
import pytest

from audiosync.analysis import find_offset, raw_correlation


def _random_envelope(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.abs(rng.standard_normal(n)) * (rng.random(n) > 0.6)


def test_delayed_other_gives_negative_offset():
    # b is a delayed by 50 hops: to align, b must be advanced -> negative offset
    hop = 0.01
    a = _random_envelope(2000)
    d = 50
    b = np.concatenate([np.zeros(d), a[:-d]])
    res = find_offset(a, b, hop)
    assert res.offset == pytest.approx(-d * hop, abs=hop / 2)
    assert res.peak_ratio > 1.5


def test_advanced_other_gives_positive_offset():
    # b is a advanced by 30 hops: to align, b must be delayed -> positive offset
    hop = 0.01
    a = _random_envelope(2000, seed=11)
    d = 30
    b = np.concatenate([a[d:], np.zeros(d)])
    res = find_offset(a, b, hop)
    assert res.offset == pytest.approx(d * hop, abs=hop / 2)


def test_zero_offset():
    a = _random_envelope(1500, seed=3)
    res = find_offset(a, a.copy(), 0.01)
    assert res.offset == 0.0
    assert res.score > 0.9


def test_max_lag_constrains_search():
    hop = 0.01
    a = _random_envelope(2000, seed=5)
    d = 80
    b = np.concatenate([np.zeros(d), a[:-d]])
    res = find_offset(a, b, hop, max_lag_s=0.4)  # true lag (0.8 s) outside window
    assert abs(res.offset) <= 0.4 + 1e-9


def test_different_lengths():
    hop = 0.01
    a = _random_envelope(2400, seed=9)
    b = np.concatenate([np.zeros(100), a])[:1800]  # shorter and delayed
    res = find_offset(a, b, hop)
    assert res.offset == pytest.approx(-100 * hop, abs=hop / 2)


# ---------------------------------------------------------------------------
# raw_correlation (the fine-grained metric `compare` uses)


def test_raw_correlation_identical_signal_is_one():
    rng = np.random.default_rng(21)
    x = rng.standard_normal(4000).astype(np.float32)
    assert raw_correlation(x, x.copy(), max_lag=50) == pytest.approx(1.0, abs=1e-6)


def test_raw_correlation_independent_noise_is_near_zero():
    rng = np.random.default_rng(22)
    a = rng.standard_normal(8000).astype(np.float32)
    b = np.random.default_rng(23).standard_normal(8000).astype(np.float32)
    assert abs(raw_correlation(a, b, max_lag=50)) < 0.1


def test_raw_correlation_finds_the_peak_within_a_small_jitter_window():
    rng = np.random.default_rng(24)
    a = rng.standard_normal(4000).astype(np.float32)
    shifted = np.concatenate([np.zeros(5, dtype=np.float32), a[:-5]])
    assert raw_correlation(a, shifted, max_lag=10) == pytest.approx(1.0, abs=0.02)


def test_raw_correlation_is_bounded():
    rng = np.random.default_rng(25)
    a = rng.standard_normal(500).astype(np.float32)
    b = rng.uniform(-1, 1, 500).astype(np.float32)
    assert -1.0 <= raw_correlation(a, b, max_lag=20) <= 1.0


def test_raw_correlation_empty_window_is_zero():
    assert raw_correlation(np.array([], dtype=np.float32), np.array([1.0], dtype=np.float32), 5) == 0.0
