"""Tests for the Bode calibration (bode_cal.py) and the reference-trace CSV reader
(bode_refs.py)."""

import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bode_cal  # noqa: E402
import bode_refs  # noqa: E402

TAU = 40e-9                                    # a 40 ns delay: phase −360·f·τ


def point(f, rng=2.0):
    return dict(freq_hz=f, gain_db=-0.05 * (f / 1e6) ** 2, phase_deg=-360 * f * TAU + 0.3,
                range_ch1=rng, range_ch2=rng)


def test_delay_phase_interpolates_exactly_between_points():
    cal_f = np.geomspace(10, 2e6, 25)                 # coarse: ~2.2 points per octave
    cal = bode_cal.Calibration("transfer", [point(f) for f in cal_f], 1.0, 14)
    for f in (1.3e6, 1.77e6, 333e3, 55.5):
        out = cal.correct(point(f))
        assert out["calibrated"]
        assert out["phase_deg"] == pytest.approx(0.0, abs=0.01)     # was 1.3° at 1.5 MHz
        assert out["gain_db"] == pytest.approx(0.0, abs=0.02)
        assert not out["cal_range_differs"]


def test_outside_range_and_other_ranges_flagged():
    cal = bode_cal.Calibration("transfer", [point(f) for f in (100, 1e3, 1e4)], 1.0, 14)
    assert not cal.correct(point(10))["calibrated"]
    assert cal.correct(point(1e3, rng=40.0))["cal_range_differs"]


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_csv_decimal_comma_and_comment_lines(tmp_path):
    p = write(tmp_path, "eu.csv", "# Device;Amp\nFrequency (Hz);Gain (dB);Phase (deg)\n"
              "20;-0,52;12,5\n1000;0,00;-1,2\n")
    pts = bode_refs.load_bode_csv(p)
    assert [d["gain_db"] for d in pts] == [-0.52, 0.0]
    assert pts[0]["phase_deg"] == 12.5


def test_csv_gain_only_and_headerless_tabs(tmp_path):
    pts = bode_refs.load_bode_csv(write(tmp_path, "g.csv", "freq,gain\n20,-0.5\n1000,0\n"))
    assert pts[1] == {"freq_hz": 1000.0, "gain_db": 0.0, "phase_deg": None}
    pts = bode_refs.load_bode_csv(write(tmp_path, "t.csv", "2e3\t-0.2\t-6\n1e3\t-0.1\t-3\n"))
    assert [d["freq_hz"] for d in pts] == [1000.0, 2000.0]


def test_csv_round_trip_with_mixed_keys(tmp_path):
    pts = [dict(freq_hz=10.0, gain_db=0.0, phase_deg=1.0),
           dict(freq_hz=20.0, gain_db=0.1, phase_deg=2.0, calibrated=True)]
    p = str(tmp_path / "r.csv")
    bode_refs.save_bode_csv(pts, p)
    back = bode_refs.load_bode_csv(p)
    assert [d["phase_deg"] for d in back] == [1.0, 2.0]


def test_csv_without_rows_rejected(tmp_path):
    with pytest.raises(ValueError):
        bode_refs.load_bode_csv(write(tmp_path, "e.csv", "# only a comment\n"))
