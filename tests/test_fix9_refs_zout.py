"""Ninth review: dot-decimal Bode reference / speaker impedance files read 1000x too large
(SH9-1), Two loads against Max. output power (BIC9-3) and a dead CH2 in sweep 1 (BIC9-5),
NaN rows in a reference's Export CSV (BOD9-5).

Simulation only: nothing here opens the HS3.
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bode_refs  # noqa: E402
import impedance_tab as it  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))


def _load(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    pts = bode_refs.load_bode_csv(str(p))
    return ([d["freq_hz"] for d in pts], [d["gain_db"] for d in pts],
            [d["phase_deg"] for d in pts])


# --------------------------------------------------------------------------- SH9-1
def test_sh9_1_tab_dot_decimal_bode_file_with_three_decimals(tmp_path):
    f, g, ph = _load(tmp_path, "tab.txt",
                     "Frequency (Hz)\tGain (dB)\tPhase (deg)\n20.000\t-0.512\t12.345\n"
                     "100.000\t-0.100\t2.500\n1000.000\t0.000\t0.000\n20000.000\t-1.250\t-15.000\n")
    assert f == [20.0, 100.0, 1000.0, 20000.0]
    assert g == [-0.512, -0.1, 0.0, -1.25]
    assert ph == [12.345, 2.5, 0.0, -15.0]


def test_sh9_1_tab_file_where_every_cell_looks_grouped(tmp_path):
    """No cell is unambiguous ('20.000', '-1.250', '12.345') and none has a decimal comma:
    still dot-decimal."""
    f, g, ph = _load(tmp_path, "tab2.txt", "20.000\t-1.250\t12.345\n100.000\t-2.500\t45.125\n")
    assert f == [20.0, 100.0]
    assert g == [-1.25, -2.5]
    assert ph == [12.345, 45.125]


def test_sh9_1_semicolon_dot_decimal_files(tmp_path):
    f, g, ph = _load(tmp_path, "semi.csv", "freq;gain;phase\n20.5;-0.512;12.3\n1000;0;0\n")
    assert f == [20.5, 1000.0] and g == [-0.512, 0.0] and ph == [12.3, 0.0]
    f, g, ph = _load(tmp_path, "semi3.csv",
                     "freq_hz;gain_db;phase_deg\n20.000;-1.250;12.345\n200.000;-0.125;1.500\n")
    assert f == [20.0, 200.0] and g == [-1.25, -0.125] and ph == [12.345, 1.5]


def test_sh9_1_space_separated_zma_with_three_decimals(tmp_path):
    p = tmp_path / "spk.zma"
    p.write_text("* REW style\n20.000 45.125 12.500\n100.000 7.250 -3.125\n"
                 "1000.000 6.500 10.000\n20000.000 12.000 45.000\n", encoding="utf-8")
    curve, has_phase = it.load_speaker(str(p))
    assert has_phase
    assert [c[0] for c in curve] == [20.0, 100.0, 1000.0, 20000.0]
    assert [round(abs(c[1]), 6) for c in curve] == [45.125, 7.25, 6.5, 12.0]
    assert math.degrees(np.angle(curve[0][1])) == pytest.approx(12.5)
    # tab separated, every cell 3 decimals, no unambiguous cell: still dot-decimal
    p.write_text("Freq\tImp\tPhase\n20.000\t45.125\t12.500\n100.000\t7.250\t-3.125\n",
                 encoding="utf-8")
    curve, _ = it.load_speaker(str(p))
    assert [c[0] for c in curve] == [20.0, 100.0]
    assert [round(abs(c[1]), 6) for c in curve] == [45.125, 7.25]


def test_sh9_1_decimal_comma_files_keep_thousands_grouping(tmp_path):
    f, g, _ = _load(tmp_path, "eu.csv", "Frequenz;Verstärkung;Phase\n100;-0,5;-2,1\n"
                                        "1.000;-0,52;-12,5\n20.000;-3,0;-45\n")
    assert f == [100.0, 1000.0, 20000.0] and g == [-0.5, -0.52, -3.0]
    f, g, _ = _load(tmp_path, "eu_tab.txt", "100\t-0,5\n1.000\t-0,52\n10.000\t-1,2\n")
    assert f == [100.0, 1000.0, 10000.0] and g == [-0.5, -0.52, -1.2]
    p = tmp_path / "eu.zma"
    p.write_text("20 45,125 12,5\n1.000 6,5 -3\n20.000 12 45\n", encoding="utf-8")
    curve, _ = it.load_speaker(str(p))
    assert [c[0] for c in curve] == [20.0, 1000.0, 20000.0]
    assert [round(abs(c[1]), 6) for c in curve] == [45.125, 6.5, 12.0]


def test_sh9_1_number_and_file_rules():
    from bode_refs import _number, uses_decimal_comma
    assert _number("-0.125", True) == -0.125        # a leading 0 is never a group
    assert _number("0.512", True) == 0.512
    assert _number("20.000", True, False) == 20.0
    assert _number("20.000", True, True) == 20000.0
    assert _number("0,5", True, False) == 0.5       # a lone comma in a ';' file: decimal
    assert not uses_decimal_comma(["20.000", "-0.512", "12.345"])
    assert not uses_decimal_comma(["20.000", "45.125"])        # no comma at all
    assert not uses_decimal_comma(["1,000.5", "0,5"])          # '1,000.5' is dot-decimal
    assert not uses_decimal_comma(["2.5e3", "-0,5"])
    assert uses_decimal_comma(["Freq", "1.000", "-0,5"])
    assert uses_decimal_comma(["1.000,5", "20.000"])


# --------------------------------------------------------------------------- BOD9-5
def test_bod9_5_reference_export_has_no_nan_and_keeps_the_gaps(app, tmp_path, monkeypatch):
    import pyqtgraph as pg
    import settings_store
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    nan = float("nan")
    cur = [
        dict(freq_hz=100.0, gain_db=-0.1, phase_deg=-2.0, vin_pk=1.0, vout_pk=0.99),
        dict(freq_hz=200.0, gain_db=nan, phase_deg=nan, vin_pk=1e-6, vout_pk=0.9,
             dead_ch1=True),
        dict(freq_hz=400.0, gain_db=nan, phase_deg=nan, vin_pk=1.0, vout_pk=nan,
             trigger_failed=True),
        dict(freq_hz=800.0, gain_db=-0.3, phase_deg=-8.0, vin_pk=1.0, vout_pk=0.97),
    ]
    g, ph = pg.PlotWidget(), pg.PlotWidget()
    slot = bode_refs.RefSlot(0, g.getPlotItem(), ph.getPlotItem(), lambda: list(cur))
    slot.store_current()
    assert len(slot.points) == 4                       # the stored curve keeps its gaps
    assert np.isnan(slot.curves[0][0].yData).any()
    out = tmp_path / "ref.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(out), "CSV (*.csv)")))
    slot.export_csv()
    text = out.read_text(encoding="utf-8")
    assert "nan" not in text.lower()
    pts = bode_refs.load_bode_csv(str(out))              # the gaps too (FL24-6)
    assert [d["freq_hz"] for d in pts] == [100.0, 200.0, 400.0, 800.0]
    assert [np.isnan(d["gain_db"]) for d in pts] == [False, True, True, False]


def test_bod9_5_save_bode_csv_blanks_other_nan_cells(tmp_path):
    out = tmp_path / "st.csv"
    bode_refs.save_bode_csv([dict(freq_hz=100.0, gain_db=-0.1, phase_deg=1.0,
                                  gain2_db=float("nan"), phase2_deg=2.0, mode="stereo")],
                            str(out))
    text = out.read_text(encoding="utf-8")
    assert "nan" not in text.lower()
    pts = bode_refs.load_bode_csv(str(out))
    assert pts[0]["gain_db"] == -0.1 and "gain2_db" not in pts[0]


# --------------------------------------------------------------------------- two loads
def _two_load_cfg(**kw):
    cfg = dict(method=it.TWO_LOADS, r1=8.0, r2=16.0, freqs=list(np.geomspace(20, 20e3, 4)),
               channel=0, rs=22.0, load=8.0, amplitude=0.1, max_power=15.0, gen_limit=12.0,
               averages=1, resolution=12, simulate=True, mode="transfer", mains=50.0,
               record_length=10000, periods=20, run=1)
    cfg.update(kw)
    return SimpleNamespace(**cfg)


def _run(cfg):
    w = it.ZoutWorker(cfg)
    pts, st, fail, swaps = [], [], [], []
    w.point.connect(pts.append)
    w.status.connect(st.append)
    w.failed.connect(fail.append)
    w.swap.connect(lambda r1, r2: (swaps.append((r1, r2)), w.proceed()))
    w.run()
    return pts, st, fail, swaps


def _gain_sim(factor):
    """SimTwoLoad with its ×20 gain scaled by factor(sim) (the sim has .f and .load)."""
    class Sim(it.SimTwoLoad):
        def transfer_h(self, f):
            return super().transfer_h(f) * factor(self)
    return Sim


def _power(v_pk, r):
    return v_pk ** 2 / (2 * r)


# --------------------------------------------------------------------------- BIC9-3
def test_bic9_3_high_gain_amplifier_is_kept_below_max_power(monkeypatch):
    maxp, r1, r2 = 15.0, 8.0, 16.0
    cap = it.two_load_max_amplitude(r1, maxp, r2)
    # a ×20 amplifier at the cap is untouched: "Done", same amplitude
    pts, st, fail, _ = _run(_two_load_cfg(amplitude=cap))
    assert not fail and st[-1] == "Done" and len(pts) == 4
    # a ×60 amplifier: ~106 W on R1 before; now lowered after the first point
    monkeypatch.setattr(it, "SimTwoLoad", _gain_sim(lambda s: 3.0))
    cfg = _two_load_cfg(amplitude=cap)
    pts, st, fail, _ = _run(cfg)
    assert not fail, fail
    assert len(pts) == 4
    for p in pts:
        assert _power(p["v2_r1"], r1) <= maxp, p
        assert _power(p["v2"], r2) <= maxp, p
    assert cfg.amplitude < 0.5 * cap
    assert st[-1].startswith("Done") and "Max. output power" in st[-1]
    assert "lowered" in st[-1]
    assert all(p["zout"] is not None for p in pts)


def test_bic9_3_gain_rising_with_frequency_is_caught_mid_sweep(monkeypatch):
    maxp, r1, r2 = 15.0, 8.0, 16.0
    cap = it.two_load_max_amplitude(r1, maxp, r2)
    monkeypatch.setattr(it, "SimTwoLoad", _gain_sim(lambda s: 3.0 if s.f > 1e3 else 1.0))
    cfg = _two_load_cfg(amplitude=cap)
    pts, st, fail, _ = _run(cfg)
    assert not fail, fail
    assert len(pts) == 4
    assert pts[0]["v2_r1"] > 0.6 * 20 * cap           # low frequencies at the full level
    for p in pts:
        assert _power(p["v2_r1"], r1) <= maxp, p
        assert _power(p["v2"], r2) <= maxp, p
    assert cfg.amplitude < cap


def test_bic9_3_sweep2_output_is_checked_too(monkeypatch):
    """×20 on R1 (sweep 1 fits), ×60 on R2: sweep 2 is lowered as well."""
    maxp, r1, r2 = 15.0, 8.0, 16.0
    cap = it.two_load_max_amplitude(r1, maxp, r2)
    monkeypatch.setattr(it, "SimTwoLoad", _gain_sim(lambda s: 3.0 if s.load == r2 else 1.0))
    cfg = _two_load_cfg(amplitude=cap)
    pts, st, fail, swaps = _run(cfg)
    assert not fail, fail
    assert swaps == [(r1, r2)] and len(pts) == 4
    for p in pts:
        assert _power(p["v2"], r2) <= maxp, p
    assert "R2 = 16 Ω" in st[-1]


def test_bic9_3_unfittable_gain_stops_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(it, "SimTwoLoad", _gain_sim(lambda s: 5000.0))
    cfg = _two_load_cfg(amplitude=it.two_load_max_amplitude(8.0, 15.0, 16.0))
    pts, st, fail, swaps = _run(cfg)
    assert pts == [] and swaps == []
    assert len(fail) == 1
    assert "Two loads stopped" in fail[0] and "Max. output power" in fail[0]


# --------------------------------------------------------------------------- BIC9-5
def _dead_ch2_sim(dead):
    class Sim(it.SimTwoLoad):
        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            if dead(self):                       # the CH2 probe not connected
                x2 = self.rng.normal(0, 0.3e-3, len(x2))
            return fs, x1, x2
    return Sim


def test_bic9_5_dead_ch2_in_sweep1_stops_before_the_swap(monkeypatch):
    monkeypatch.setattr(it, "SimTwoLoad", _dead_ch2_sim(lambda s: s.load == 8.0))
    pts, st, fail, swaps = _run(_two_load_cfg())
    assert pts == [] and swaps == []          # not Zout ≈ R2 (16 Ω, DF 0.5), "Done"
    assert len(fail) == 1 and "No signal at CH2" in fail[0]


def test_bic9_5_dead_ch2_at_some_sweep1_points_is_marked(monkeypatch):
    monkeypatch.setattr(it, "SimTwoLoad",
                        _dead_ch2_sim(lambda s: s.load == 8.0 and s.f > 1e3))
    pts, st, fail, _ = _run(_two_load_cfg())
    assert not fail and len(pts) == 4
    for p in pts:
        if p["freq"] > 1e3:
            assert p["no_ch2"] and p["zout"] is None
        else:
            assert not p["no_ch2"] and p["zout"] is not None
            assert abs(p["zout"]) < 4.0


def test_bic9_5_dead_ch2_in_sweep2_is_marked(monkeypatch):
    """At the two-load input level (0.1 V pk) a dead CH2's noise is ~1e-4 of CH1, above the
    injection threshold: sweep 2 needs the two-load one as well."""
    monkeypatch.setattr(it, "SimTwoLoad", _dead_ch2_sim(lambda s: s.load == 16.0))
    pts, st, fail, _ = _run(_two_load_cfg())
    assert not fail and len(pts) == 4
    assert all(p["no_ch2"] and p["zout"] is None for p in pts)


def test_bic9_5_gui_reports_no_signal_at_ch2(app, monkeypatch):
    monkeypatch.setattr(it, "SimTwoLoad",
                        _dead_ch2_sim(lambda s: s.load == 8.0 and s.f > 1e3))
    tab = it.ZoutTab()
    cfg = _two_load_cfg()
    tab.cfg = cfg
    tab._runs[0] = cfg.run
    tab.meta[0] = dict(method=it.TWO_LOADS, rs=22.0, load=8.0, r1=8.0, r2=16.0)
    pts, st, fail, _ = _run(cfg)
    for p in pts:
        tab._on_point(p)
    tab.status.setText(st[-1])
    tab._on_finished()
    assert "no signal at CH2" in tab.status.text()
    assert "no signal at CH2" in tab.summary.text()
    tab.close()
