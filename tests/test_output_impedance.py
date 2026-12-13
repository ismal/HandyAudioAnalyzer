"""Tests for the output-impedance maths (run: python -m pytest -q tests diana/tests)."""

import cmath
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from impedance_tab import interp_abs, node_impedance, output_impedance  # noqa: E402


def h_for(zout, rs, load):
    zn = zout if not load else zout * load / (zout + load)
    return zn / (rs + zn)


@pytest.mark.parametrize("zout", [0.5, 1.0, 2.0 + 0.6j, 0.8 - 0.3j, 4.0])
@pytest.mark.parametrize("load", [8.0, 0.0])
def test_round_trip(zout, load):
    rs = 22.0
    assert output_impedance(h_for(zout, rs, load), rs, load) == pytest.approx(zout, rel=1e-9)


def test_node_impedance_and_open():
    assert node_impedance(h_for(1.0, 22.0, 0), 22.0) == pytest.approx(1.0)
    assert node_impedance(1.0, 22.0) is None
    # amplifier disconnected: the node is the load alone -> Zout reads open, also with
    # a 1 % measurement error
    assert output_impedance(8.0 / 30.0, 22.0, 8.0) is None
    assert output_impedance(8.0 / 30.0 * 1.01, 22.0, 8.0) is None
    # CH2 straight on the generator (loop-back): H about 1 -> open, not a negative 8 ohm
    assert output_impedance(1.0004 * cmath.exp(0.0007j), 22.0, 8.0) is None
    assert output_impedance(1.0004, 22.0, 0.0) is None
    # a (rare) negative output impedance is still reported
    assert output_impedance(h_for(-1.0, 22.0, 8.0), 22.0, 8.0) == pytest.approx(-1.0)


def test_damping_factor_sensitivity():
    # a 1 % error in |H| gives about a 1 % error in Zout when Zout << Rs
    rs, load, z = 22.0, 8.0, 1.0
    h = h_for(z, rs, load) * 1.01
    assert abs(output_impedance(h, rs, load)) == pytest.approx(z, rel=0.02)


def test_interp_abs():
    pts = [dict(freq=100.0, zout=1.0, clip=False), dict(freq=10e3, zout=4.0, clip=False),
           dict(freq=20e3, zout=None, clip=False)]
    assert interp_abs(pts, 1e3) == pytest.approx(2.0)          # log-log midpoint
    assert interp_abs(pts, 50.0) is None
