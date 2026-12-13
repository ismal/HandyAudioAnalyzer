"""Tests for the probe factors and level units (F0), the two-load output impedance and the
speaker prediction (F5), and the small fixes that came with them
(run: python -m pytest -q tests diana/tests)."""

import cmath
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import hs3_common  # noqa: E402
import levels  # noqa: E402
import theme  # noqa: E402
import thd_analysis as ta  # noqa: E402
from impedance_tab import (SimTwoLoad, ZoutWorker, load_speaker, sim_zout,  # noqa: E402
                           speaker_at, speaker_model, speaker_response_db, two_load_impedance)


@pytest.fixture
def probes():
    yield hs3_common.set_probe_factors
    hs3_common.set_probe_factors(1, 1)


# --------------------------------------------------------------------------- levels
@pytest.mark.parametrize("text, watts", [
    ("2 W", 2.0), ("500 mW", 0.5), ("4 V", 2.0), ("4 V rms", 2.0), ("4Vrms", 2.0),
    ("0 dBV", 0.125), ("1,5 W", 1.5), ("2.828427", 2.828427)])
def test_parse_level_into_8_ohm(text, watts):
    assert levels.parse_level(text, "W", 8.0) == pytest.approx(watts, rel=1e-6)


def test_dbu_and_bare_numbers_in_the_unit_shown():
    p = levels.parse_level("0 dBu", "W", 8.0)
    assert math.sqrt(p * 8) == pytest.approx(0.7746, rel=1e-4)
    assert levels.parse_level("4", "V rms", 8.0) == pytest.approx(2.0)
    assert levels.parse_level("+6", "dBV", 4.0) == pytest.approx(10 ** 0.6 / 4, rel=1e-9)
    with pytest.raises(ValueError):
        levels.parse_level("4 A", "W", 8.0)


@pytest.mark.parametrize("unit", levels.UNITS)
def test_format_parse_round_trip(unit):
    for p in (0.01, 1.0, 37.5):
        text = levels.format_level(p, unit, 8.0)
        assert levels.parse_level(text, unit, 8.0) == pytest.approx(p, rel=2e-3)


def test_power_spin_keeps_watts():
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    try:
        b = levels.PowerSpin()
        b.setRange(0.001, 100)
        b.setDecimals(2)                       # ignored: the text carries the precision
        b.setValue(1.0)
        levels.configure(load=8.0, unit="V rms")
        assert b.text() == "2.828 V" and b.value() == pytest.approx(1.0)
        levels.configure(unit="dBV")
        b.stepBy(2)                            # +1 dB
        assert b.value() == pytest.approx(10 ** 0.1, rel=1e-6)
    finally:
        levels.configure(load=8.0, unit="W")


# --------------------------------------------------------------------------- probes
class _Ch:
    def __init__(self):
        self.ranges = [0.2, 0.8, 8.0, 80.0]
        self._r = 8.0

    @property
    def range(self):
        return self._r

    @range.setter
    def range(self, v):                        # like the HS3: the next range up
        self._r = min(r for r in self.ranges if r >= v * 0.9999)


def test_bode_driver_scales_ranges_and_data(probes):
    import bode_hs3
    probes(10, 1)
    dev = object.__new__(bode_hs3.HS3)
    dev.k = hs3_common.probe_factors()
    dev.scp = SimpleNamespace(channels=[_Ch(), _Ch()])
    assert dev.ranges(0) == [2.0, 8.0, 80.0, 800.0]
    assert dev.ranges(1) == [0.2, 0.8, 8.0, 80.0]
    assert dev.set_range(0, 50.0) == 80.0        # 8 V at the HS3
    assert dev.scp.channels[0].range == 8.0


def test_fft_driver_scales_ranges_per_channel(probes):
    import thd_tab
    probes(1, 10)
    dev = object.__new__(thd_tab.Hs3Backend)
    dev.k = hs3_common.probe_factors()
    dev.scp = SimpleNamespace(channels=[_Ch(), _Ch()])
    dev._hw_ranges = [0.2, 0.8, 8.0, 80.0]
    assert thd_tab.range_list(dev, 1) == [2.0, 8.0, 80.0, 800.0]
    assert thd_tab.range_list(dev, 0) == [0.2, 0.8, 8.0, 80.0]
    assert dev.set_range(30.0, 1) == 80.0
    sim = SimpleNamespace(ranges=[1, 2])                       # simulators: one list
    assert thd_tab.range_list(sim, 1) == [1, 2]


def test_probe_factor_must_be_positive(probes):
    probes(0, -3)
    assert hs3_common.probe_factors() == (1.0, 1.0)


# --------------------------------------------------------------------------- two loads
@pytest.mark.parametrize("zout", [0.5, 1.0, 2.0 + 0.6j, 0.8 - 0.3j])
@pytest.mark.parametrize("r1, r2", [(8, 16), (4, 8), (8, 0)])
def test_two_load_round_trip(zout, r1, r2):
    g = 20 * cmath.exp(0.3j)
    h = [g * (r / (r + zout) if r else 1) for r in (r1, r2)]
    assert two_load_impedance(h[0], h[1], r1, r2) == pytest.approx(zout, rel=1e-9)


def test_two_load_sweep_in_simulation():
    cfg = SimpleNamespace(method=1, r1=8.0, r2=16.0, rs=22.0, load=8.0, channel=0, run=1,
                          freqs=[50.0, 1e3, 10e3], amplitude=0.1, averages=1, resolution=14,
                          simulate=True, mode="transfer", mains=50.0, record_length=10000,
                          periods=20)
    w = ZoutWorker(cfg)
    pts, swaps = [], []
    w.point.connect(pts.append)
    w.swap.connect(lambda a, b: swaps.append((a, b)))
    w.failed.connect(lambda m: pytest.fail(m))
    w.proceed()                                 # the "OK" for the load change, in advance
    w.run()
    assert swaps == [(8.0, 16.0)]
    assert len(pts) == 3
    for p in pts:
        z = sim_zout(p["freq"], 0)
        assert abs(p["zout"] - z) < 0.01 * abs(z)


def test_two_load_simulator_follows_the_load():
    d = SimTwoLoad(8.0, 1)
    h8 = d.transfer_h(1e3)
    d.load = 16.0
    assert abs(d.transfer_h(1e3)) > abs(h8)


# --------------------------------------------------------------------------- speaker
def test_speaker_response_zero_for_ideal_amplifier_and_resistive_speaker():
    assert speaker_response_db(0j, 6 + 3j, 8.0) == pytest.approx(0.0, abs=1e-12)
    assert speaker_response_db(1.0, 8.0, 8.0) == pytest.approx(0.0, abs=1e-12)
    # a peak in the speaker's impedance plays louder than the 8 Ω resistor
    assert speaker_response_db(1.0, 40.0, 8.0) > 0.8


def test_speaker_model_shape():
    assert abs(speaker_model(45.0)) > 30            # bass resonance
    assert 5 < abs(speaker_model(400.0)) < 9


@pytest.mark.parametrize("body", [
    "* REW\nFreq(Hz) Mag(ohm) Phase(deg)\n20 6.5 10\n100 8 -20\n1000 7 5\n",
    "20;6,5;10\n100;8;-20\n1000;7;5\n",
    "20,6.5,10\n100,8,-20\n1000,7,5\n",
    "20\t6,5\t10\n100\t8\t-20\n1000\t7\t5\n"])
def test_load_speaker_formats(tmp_path, body):
    path = tmp_path / "spk.zma"
    path.write_text(body, encoding="utf-8")
    curve, has_phase = load_speaker(str(path))
    assert has_phase and len(curve) == 3
    assert abs(curve[0][1]) == pytest.approx(6.5)
    assert math.degrees(cmath.phase(curve[1][1])) == pytest.approx(-20)
    assert abs(speaker_at(curve, 1000.0)) == pytest.approx(7.0)
    assert speaker_at(curve, 5000.0) is None


def test_load_speaker_without_phase(tmp_path):
    path = tmp_path / "spk.txt"
    path.write_text("20 6.5\n1000 7\n", encoding="utf-8")
    curve, has_phase = load_speaker(str(path))
    assert not has_phase and abs(curve[1][1]) == pytest.approx(7)


# --------------------------------------------------------------------------- small fixes
def test_saved_path_can_wrap():
    t = theme.breakable(r"C:\Users\you\Documents\a.csv")
    assert t.replace("\u200b", "") == r"C:\Users\you\Documents\a.csv"
    assert t.count("\u200b") == 4


@pytest.mark.parametrize("d", [3, 5, 6])
def test_harmonic_near_nyquist_counts(d):
    """H5 a few bins below Nyquist: its lobe is cut, but counts in THD and THD+N."""
    fs, n = 97656.25, 16384
    t = np.arange(n) / fs
    f0 = (n // 2 - d) * fs / n / 5
    x = np.sin(2 * np.pi * f0 * t) + 1e-3 * np.sin(2 * np.pi * 5 * f0 * t + 1.0)
    r = ta.analyze(x, fs, f0, n_harmonics=5)
    h5 = r.harmonics[3]
    assert h5.available and h5.pct == pytest.approx(0.1, rel=0.02)
    assert r.thdn_pct == pytest.approx(0.1, rel=0.02)


def test_harmonic_at_nyquist_is_not_measured():
    fs, n = 97656.25, 16384
    f0 = (n // 2 - 1) * fs / n / 5
    x = np.sin(2 * np.pi * f0 * np.arange(n) / fs)
    h5 = ta.analyze(x, fs, f0, n_harmonics=5).harmonics[3]
    assert not h5.available and h5.note == "at Nyquist"


def test_few_false_harmonics_on_pure_noise():
    """Was ~1.8 % with a Gaussian 3-sigma test on the skewed lobe noise."""
    rng = np.random.default_rng(11)
    fs, n = 97656.25, 8192
    t = np.arange(n) / fs
    flagged = total = 0
    for _ in range(250):
        x = np.sin(2 * np.pi * 997 * t + rng.uniform(0, 6.3)) + rng.normal(0, 1e-4, n)
        for h in ta.analyze(x, fs, 997, n_harmonics=10).harmonics:
            if h.available:
                total += 1
                flagged += not h.upper_limit
    assert flagged / total < 0.009
