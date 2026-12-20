import hashlib

import numpy as np

from pyquivalent.generators.rng import Stream, quantize


def _h(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()


def test_uniform_open_interval_and_deterministic():
    u = Stream(7).uniform(100_000)
    assert u.dtype == np.float64
    assert u.min() > 0.0 and u.max() < 1.0
    assert np.array_equal(u, Stream(7).uniform(100_000))
    assert not np.array_equal(u, Stream(8).uniform(100_000))


def test_normal_moments():
    z = Stream(1).normal(200_000)
    assert abs(z.mean()) < 0.01
    assert abs(z.std() - 1.0) < 0.01


def test_streams_independent_of_numpy_distributions(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("numpy distribution used")

    # Generator is an immutable C type, so patch every public entry point.
    for name in ("default_rng", "normal", "standard_normal", "RandomState"):
        monkeypatch.setattr(np.random, name, boom)
    assert Stream(1).normal(5).shape == (5,)


def test_golden_hashes():
    assert _h(quantize(Stream(42).normal(1000))) == GOLDEN["normal"]
    assert _h(quantize(Stream(42).uniform(1000))) == GOLDEN["uniform"]
    assert _h(Stream(42).poisson(np.full(1000, 3.0))) == GOLDEN["poisson"]
    assert _h(Stream(42).categorical(1000, [0.2, 0.3, 0.5])) == GOLDEN["categorical"]


GOLDEN = {
    "normal": ("fa496f46532ed95bb3d11981f6c340adb320f6972e0a5c8b8cc113725fcbf27b"),
    "uniform": ("e9e2b7e9bfd604ff13d71460f2494c391383573ce24d0c4934d73b87288c66dc"),
    "poisson": ("638ee632f08fe5d213de5c2e6266b1d682b1811e4a9a625f7286cb98228cc4c9"),
    "categorical": ("58e98cc0a0895c882d1a18441bff282a0649c827572a1bbe76b15a546c0475d4"),
}


def test_quantize_platform_independent():
    x = np.array([1 / 3, 2.0000000000000004, -123456.78901234567, 0.0, np.inf])
    expected = np.array([0.3333333333, 2.0, -123456.789, 0.0, np.inf])
    out = quantize(x)
    assert out.dtype == np.float64
    assert np.array_equal(out, expected)


def test_quantize_passes_nan_and_zero():
    out = quantize(np.array([np.nan, -np.inf, -0.0]))
    assert np.isnan(out[0]) and out[1] == -np.inf and np.signbit(out[2])


def test_poisson_mean():
    k = Stream(3).poisson(np.full(100_000, 3.0))
    assert abs(k.mean() - 3.0) < 0.03


def test_poisson_large_lambda():
    s = Stream(5)
    k = s.poisson(np.full(5_000, 900.0))
    assert abs(k.mean() - 900.0) < 1.0
    k2 = Stream(5).poisson(np.full(5_000, 5000.0))
    assert abs(k2.mean() - 5000.0) < 3.0 and k2.min() >= 0


def test_other_methods_shapes_and_counts():
    s = Stream(2)
    assert s.student_t(1001, 5).shape == (1001,)
    assert s.skewed(1001, 3.0).shape == (1001,)
    assert s.bernoulli(0.3, 10).dtype == bool
    assert s.categorical(50, [0.5, 0.5]).dtype == np.int32
    # draw-count determinism: normal(n) uses 2*ceil(n/2) raw draws
    a, b = Stream(9), Stream(9)
    a.normal(7)
    b.uniform(8)
    assert np.array_equal(a.uniform(3), b.uniform(3))
