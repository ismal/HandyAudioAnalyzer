"""Fixes from the second multi-agent review: reference CSV reading, scope period windows,
FFT limits and sigma, the load parser, the probe-gain check and the sequence status rules."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# ---- reference CSV ---------------------------------------------------------------------- #
@pytest.mark.parametrize("text, first", [
    ("10;-0,5;-2,1\n20;-0,6;-4,2\n50;-0,7;-8,4\n", (10.0, -0.5, -2.1)),     # no header
    ("Frequenz;Verstärkung;Phase\n10;-0,5;-2,1\n20;-0,6;-4,2\n", (10.0, -0.5, -2.1)),
    ("f;gain;phase\n1.000,5;-0,5;-2,1\n", (1000.5, -0.5, -2.1)),           # euro thousands
    ("freq_hz\tgain_db\tphase_deg\n1,000.5\t-0.5\t-2.1\n", (1000.5, -0.5, -2.1)),
    ("10;-0,5;-2,1;\n20;-0,6;-4,2;\n", (10.0, -0.5, -2.1)),                # trailing ';'
    ("Frequency (Hz),Magnitude (dB),Phase (deg)\n10,-0.5,-2.1\n", (10.0, -0.5, -2.1)),
    ("10;-0,5\n20;-0,6\n", (10.0, -0.5, None)),                            # gain only
])
def test_reference_csv_variants(tmp_path, text, first):
    from bode_refs import load_bode_csv
    p = tmp_path / "ref.csv"
    p.write_text(text, encoding="utf-8")
    r = load_bode_csv(str(p))[0]
    got = (r["freq_hz"], r["gain_db"], r.get("phase_deg"))
    assert got[0] == pytest.approx(first[0]) and got[1] == pytest.approx(first[1])
    assert (got[2] is None) == (first[2] is None)
    if first[2] is not None:
        assert got[2] == pytest.approx(first[2])


# ---- scope readout ---------------------------------------------------------------------- #
def test_two_periods_from_a_rising_edge_are_whole_periods():
    from scope_tab import measure
    fs, f = 100e3, 200.0
    t = np.arange(int(fs * 2 / f)) / fs                  # exactly 2 periods from 0
    r = measure(np.sin(2 * np.pi * f * t), fs, 2.0, 16)
    assert not r["partial"]
    assert r["vrms"] == pytest.approx(1 / math.sqrt(2), rel=2e-3)


def test_narrow_pulse_train_is_not_partial():
    from scope_tab import measure
    fs, f = 1e6, 1000.0
    t = np.arange(10000) / fs
    x = ((t * f) % 1 < 0.08).astype(float)               # 8 % duty, 10 periods
    r = measure(x, fs, 2.0, 16)
    assert not r["partial"] and r["freq"] == pytest.approx(f, rel=1e-3)
    assert r["mean"] == pytest.approx(0.08, abs=2e-3)


# ---- FFT analysis ----------------------------------------------------------------------- #
def test_lobe_sigma_includes_bin_correlation():
    import thd_analysis as ta
    # 17 bins of a BH7 spectrum: 0.449 from the window's own correlation (0.393 without)
    assert ta.lobe_rel_sigma("bh7", 65536, 17) == pytest.approx(0.449, abs=0.005)
    assert ta.lobe_rel_sigma("bh7", 65536, 17, 4) == pytest.approx(0.449 / 2, abs=0.003)


def test_no_harmonic_in_band_gives_no_thd():
    import thd_analysis as ta
    fs, n, f0 = 96000.0, 32768, 12000.0
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f0 * t) + 1e-5 * np.random.default_rng(1).standard_normal(n)
    res = ta.analyze(x, fs, f0_hint=f0, n_harmonics=10, bandwidth=20000)
    assert not res.harmonics_in_thd
    assert math.isnan(res.thd_pct) and math.isnan(res.thd_db)
    assert dict((k, v) for k, v, _ in res.summary())["THD reading"].startswith("none")


@pytest.mark.parametrize("x", [np.zeros(8192), np.full(8192, np.nan)])
def test_flat_or_invalid_record_gives_a_clear_error(x):
    import thd_analysis as ta
    with pytest.raises(ValueError, match="flat|invalid"):
        ta.analyze(x, 48000.0, f0_hint=1000.0)


def test_limit_tiles_escape_the_less_than_sign():
    from thd_tab import _limit
    assert "&lt;" in _limit("0.1 %", "<", True) and "<span" in _limit("0.1 %", "<", True)
    assert _limit("0.1 %", "<", False) == "0.1 %"


# ---- amplifier setup and sweeps --------------------------------------------------------- #
@pytest.mark.parametrize("text, ohm", [("4", 4.0), ("4 Ohm", 4.0), ("2 ohms", 2.0),
                                       ("4R7", 4.7), ("4,5", 4.5), ("16 Ω", 16.0),
                                       ("0", None), ("-4", None), ("abc", None)])
def test_load_parser(text, ohm):
    from amp_tab import parse_load
    assert parse_load(text) == (pytest.approx(ohm) if ohm else None)


def test_probe_gain_check_rejects_no_amplifier():
    from power_tab import check_probe_gain
    check_probe_gain(20.0)
    with pytest.raises(RuntimeError, match="Hardly any signal"):
        check_probe_gain(0.0008)


# ---- sequence status rules -------------------------------------------------------------- #
@pytest.mark.parametrize("status, ok, halts", [
    ("Done — 37 points", True, False),
    ("⚠ clipped", False, False),
    ("Done ⚠ 2 point(s) clipped … not valid", False, False),
    ("Not measured at 1 W (generator limit)", False, False),
    ("Stopped: output 12 W above the limit", False, True),
    ("Error: no instrument", False, True),
    ("1 kHz: output 3.9 W above the max. output power 3 W", False, True),
])
def test_sequence_step_status(status, ok, halts):
    from sequence_tab import step_halts, step_ok
    assert step_ok(status) == ok
    assert step_halts(status) == halts
