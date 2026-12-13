"""Tests for the crosstalk helpers (run: python -m pytest -q tests diana/tests)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crosstalk_tab import (  # noqa: E402
    average_complex, crosstalk_point, generator_level, interp_db,
)


def test_average_complex():
    m, se = average_complex([1 + 1j, 1 - 1j, 3 + 1j, 3 - 1j])
    assert m == pytest.approx(2 + 0j)
    assert se == pytest.approx(math.sqrt(8 / 3 / 4))
    assert average_complex([0.5j]) == (0.5j, 0.0)


def test_measured_point():
    rng = np.random.default_rng(1)
    h = 1e-4 * np.exp(0.7j)                        # -80 dB, well above the noise
    vals = h + 1e-6 * (rng.normal(size=8) + 1j * rng.normal(size=8))
    d, ph, ok = crosstalk_point(vals)
    assert ok and d == pytest.approx(-80, abs=0.2) and ph == pytest.approx(40.1, abs=1)


def test_point_in_the_noise_is_an_upper_limit():
    rng = np.random.default_rng(2)
    vals = 1e-5 * (rng.normal(size=8) + 1j * rng.normal(size=8))   # noise only
    d, ph, ok = crosstalk_point(vals)
    assert not ok and ph is None
    assert -100 < d < -80                           # 3 standard errors of ~1.4e-5 / sqrt(8)


def test_generator_level():
    v, p = generator_level(1.0, 8.0, 20.0, 12.0)    # 1 W into 8 ohm = 4 V pk at the output
    assert v == pytest.approx(0.2) and p == pytest.approx(1.0)
    v, p = generator_level(100.0, 8.0, 1.0, 12.0)   # generator limit reached
    assert v == 12.0 and p == pytest.approx(9.0)


def test_interp_db():
    pts = [dict(freq=100.0, db=-80.0, clip=False), dict(freq=10e3, db=-60.0, clip=False)]
    assert interp_db(pts, 1e3) == pytest.approx(-70.0)
    assert interp_db(pts, 20e3) is None
