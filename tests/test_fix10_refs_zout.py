"""Tenth review: comma thousands separators in Bode reference / speaker files (SH10-2), a
date or version row vetoing the '1.000' grouping (SH10-3), a multi-line '# Notes' cell in
an existing Bode CSV (SH10-4, parse side), Two loads with a dead CH2 in sweep 1 (BIC10-2)
and the Max.-power check per capture rather than per point (BIC10-4).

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

import bode_hs3  # noqa: E402
import bode_refs  # noqa: E402
import impedance_tab as it  # noqa: E402

SIM_TWO_LOAD = it.SimTwoLoad        # the original, for subclasses made inside one test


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


def _write(tmp_path, name, text, newline=None):
    p = tmp_path / name
    with open(p, "w", encoding="utf-8", newline=newline) as fh:
        fh.write(text)
    return str(p)


def _bode(tmp_path, name, text, newline=None):
    pts = bode_refs.load_bode_csv(_write(tmp_path, name, text, newline))
    return ([d["freq_hz"] for d in pts], [d["gain_db"] for d in pts],
            [d["phase_deg"] for d in pts])


def _speaker(tmp_path, name, text):
    curve, has_phase = it.load_speaker(_write(tmp_path, name, text))
    return [c[0] for c in curve], [round(abs(c[1]), 6) for c in curve], has_phase


FREQS = [100.0, 500.0, 1000.0, 10000.0, 20000.0]


# --------------------------------------------------------------------------- SH10-2
def test_sh10_2_tab_file_with_comma_grouped_integer_frequencies(tmp_path):
    """English Excel 'Text (tab delimited)', frequency format #,##0, decimal points."""
    f, g, ph = _bode(tmp_path, "tab.txt",
                     "Frequency (Hz)\tGain (dB)\tPhase (deg)\n100\t-0.10\t-2.5\n500\t-0.20\t-5.5\n"
                     "1,000\t-0.50\t-9.5\n10,000\t-1.50\t-30.5\n20,000\t-3.00\t-45.5\n")
    assert f == FREQS                                  # not 1, 10, 20 Hz
    assert g == [-0.1, -0.2, -0.5, -1.5, -3.0]
    assert ph == [-2.5, -5.5, -9.5, -30.5, -45.5]


def test_sh10_2_semicolon_dot_decimal_file(tmp_path):
    f, g, _ = _bode(tmp_path, "semi.csv", "freq;gain;phase\n100;-0.1;-2\n1,000;-0.5;-9\n"
                                          "20,000;-3.25;-45\n")
    assert f == [100.0, 1000.0, 20000.0] and g == [-0.1, -0.5, -3.25]


def test_sh10_2_comma_csv_with_quoted_grouped_cells(tmp_path):
    """English Excel 'CSV (comma delimited)' quotes the formatted cells: the rows from
    1 kHz up were skipped and the curve ended at 500 Hz."""
    f, g, ph = _bode(tmp_path, "en.csv",
                     "Frequency (Hz),Gain (dB),Phase (deg)\n100,-0.10,-2.5\n500,-0.20,-5.5\n"
                     "\"1,000\",-0.50,-9.5\n\"10,000\",-1.50,-30.5\n\"20,000\",-3.00,-45.5\n")
    assert f == FREQS and g == [-0.1, -0.2, -0.5, -1.5, -3.0]
    # integers only, no decimal point anywhere: still thousands in a comma-separated file
    f, g, _ = _bode(tmp_path, "en_int.csv", "Frequency,Gain\n100,-1\n\"1,000\",-2\n"
                                            "\"20,000\",-6\n")
    assert f == [100.0, 1000.0, 20000.0] and g == [-1.0, -2.0, -6.0]
    # the manual's examples with a decimal part keep working
    f, _, _ = _bode(tmp_path, "en_dec.csv", "Frequency,Gain,Phase\n100,-0.1,-2\n"
                                            "\"1,000.5\",-0.5,-9\n")
    assert f == [100.0, 1000.5]


def test_sh10_2_decimal_comma_files_are_unchanged(tmp_path):
    """A file that writes decimal commas keeps reading a lone comma as the decimal mark:
    '1,500' is 1.5 and '-1,250' is -1.25 there."""
    f, g, _ = _bode(tmp_path, "eu.csv", "Frequenz;Verstärkung\n1,500;-0,5\n100;-1,250\n"
                                        "1.000;-2,125\n")
    assert f == [1.5, 100.0, 1000.0] and g == [-0.5, -1.25, -2.125]
    f, g, _ = _bode(tmp_path, "eu_tab.txt", "100\t-0,5\n1.000\t-0,52\n10.000\t-1,2\n")
    assert f == [100.0, 1000.0, 10000.0] and g == [-0.5, -0.52, -1.2]
    # no evidence either way (integers, one comma cell): the order of the frequencies tells
    # (review OD21-6), and without that a decimal comma
    f, _, _ = _bode(tmp_path, "amb.csv", "100;-3\n1,000;-6\n")
    assert f == [100.0, 1000.0]
    f, _, _ = _bode(tmp_path, "amb2.csv", "1,000;-6\n100;-3\n")
    assert f == [1.0, 100.0]


def test_sh10_2_speaker_files_with_comma_grouped_frequencies(tmp_path):
    f, m, ph = _speaker(tmp_path, "spk.txt", "Freq Imp Phase\n100 7.2 -2\n500 6.5 1\n"
                                             "1,000 6.1 -3\n10,000 9.5 30\n")
    assert f == [100.0, 500.0, 1000.0, 10000.0] and m == [7.2, 6.5, 6.1, 9.5] and ph
    f, m, _ = _speaker(tmp_path, "spk.csv", "Frequency,Impedance,Phase\n100,7.2,-2\n"
                                            "\"1,000\",6.1,-3\n\"20,000\",12.5,40\n")
    assert f == [100.0, 1000.0, 20000.0] and m == [7.2, 6.1, 12.5]
    # decimal-comma speaker files as before (SH9-1)
    f, m, _ = _speaker(tmp_path, "eu.zma", "20 45,125 12,5\n1.000 6,5 -3\n20.000 12 45\n")
    assert f == [20.0, 1000.0, 20000.0] and m == [45.125, 6.5, 12.0]


def test_sh10_2_number_rules():
    from bode_refs import _number, number_format
    assert _number("1,000", True, False, True) == 1000.0
    assert _number("-20,000", True, False, True) == -20000.0
    assert _number("1,000", False, False, True) == 1000.0
    assert _number("1,000", True) == 1.0               # default: a decimal comma
    assert _number("0,125", True, False, True) == 0.125  # never a group: leading 0
    assert _number("1,5", True, False, True) == 1.5
    with pytest.raises(ValueError):
        _number("1,000", False)                        # comma file, grouping not decided
    assert number_format(["100", "-0.10", "1,000"], True) == (False, True, True)
    assert number_format(["100", "-0,10", "1,000"], True) == (True, False, False)
    assert number_format(["100", "-1", "1,000"], True) == (True, False, False)
    # a comma file: the frequency column is grouped, gain / phase only with decimal points
    assert number_format(["100", "-1", "1,000"], False) == (False, True, False)
    assert number_format(["100", "-0.5", "1,000"], False) == (False, True, True)
    assert number_format(["100", "-0,5", "1,000"], False) == (False, False, False)
    assert number_format(["1.000", "-0,5"], True) == (True, False, False)


def test_sh10_2_verify_quoted_decimal_commas_in_a_comma_csv_are_not_grouped(tmp_path):
    """Quoted decimal-comma gains that all have the grouped shape: refused as before, not
    read -1250 dB / -12500 deg (SH10-2 verification [0], case 1)."""
    with pytest.raises(ValueError):
        _bode(tmp_path, "eu_comma.csv", 'freq,gain,phase\n100,"-1,250","-12,500"\n'
                                       '1000,"-2,125","-45,250"\n')
    # a quoted grouped frequency in the same kind of file is still 1000 Hz
    f, g, ph = _bode(tmp_path, "en_comma.csv", 'freq,gain,phase\n100,-1.25,-12.5\n'
                                              '"1,000",-2.125,-45.25\n')
    assert f == [100.0, 1000.0] and g == [-1.25, -2.125] and ph == [-12.5, -45.25]
    # speaker files: '"6,125"' is not 6125 ohm
    with pytest.raises(ValueError):
        _speaker(tmp_path, "eu_spk.csv", '100,"7,250","-2,500"\n1000,"6,125","-3,500"\n'
                                         '10000,"9,500","30,250"\n')


def test_sh10_2_verify_an_unread_point_column_does_not_turn_the_grouping_on(tmp_path):
    """A decimal-comma ';' file with a time column '15.30': gains -1.25 dB, not -1250
    (SH10-2 verification [0], case 2)."""
    f, g, ph = _bode(tmp_path, "de_time.csv",
                     "Frequenz;Verstaerkung;Phase;Zeit\n100;-1,250;-12,500;15.30\n"
                     "1.000;-2,125;-45,250;15.31\n20.000;-3,500;-60,750;15.32\n")
    assert f == [100.0, 1000.0, 20000.0]
    assert g == [-1.25, -2.125, -3.5] and ph == [-12.5, -45.25, -60.75]
    f, m, _ = _speaker(tmp_path, "de_time.zma", "100 7,250 -2,500 15.30\n"
                                                "1.000 6,125 -3,500 15.31\n"
                                                "20.000 12,250 45,000 15.32\n")
    assert f == [100.0, 1000.0, 20000.0] and m == [7.25, 6.125, 12.25]


@pytest.mark.parametrize("freqs", [("20.5", "100"), ("100.0", "1000.0")])
def test_sh10_2_verify_a_point_in_the_frequency_column_does_not_group_the_values(
        tmp_path, freqs):
    """A ';' file with frequencies written with a point and gains / phases with 3-decimal
    decimal commas (as locale.format_string('%.3f') writes them): -1.25 dB, not -1250
    (SH10-2 second verification [0], mixed.csv)."""
    fa, fb = freqs
    f, g, ph = _bode(tmp_path, "mixed.csv",
                     f"f;g;p\n{fa};-1,250;-12,500\n{fb};-2,125;-45,250\n")
    assert f == [float(fa), float(fb)]
    assert g == [-1.25, -2.125] and ph == [-12.5, -45.25]
    f, g, ph = _bode(tmp_path, "mixed_tab.txt", f"{fa}\t-1,250\t-12,500\n{fb}\t-2,125\t-45,250\n")
    assert g == [-1.25, -2.125] and ph == [-12.5, -45.25]
    # stereo CH2 columns too
    pts = bode_refs.load_bode_csv(_write(
        tmp_path, "mixed_st.csv", "freq_hz;gain_db;phase_deg;gain2_db;phase2_deg;mode\n"
        f"{fa};-1,250;-12,500;-2,500;-13,250;stereo\n{fb};-2,125;-45,250;-3,125;-46,000;stereo\n"))
    assert [p["gain2_db"] for p in pts] == [-2.5, -3.125]
    assert [p["phase2_deg"] for p in pts] == [-13.25, -46.0]
    # speaker files: |Z| 6.125 ohm, not 6125
    f, m, _ = _speaker(tmp_path, "mixed.zma", f"{fa} 7,250 -12,500\n{fb} 6,125 -45,250\n")
    assert f == [float(fa), float(fb)] and m == [7.25, 6.125]
    # a point in the values still groups them, as the first SH10-2 fix does
    f, g, ph = _bode(tmp_path, "en_semi.csv", "f;g;p\n20.5;-0.5;-1,000\n1,000;-1.5;-2.5\n")
    assert f == [20.5, 1000.0] and ph == [-1000.0, -2.5]


def test_sh10_2_verify_number_format_value_cells():
    from bode_refs import number_format
    cells = ["20.5", "-1,250", "-12,500", "100", "-2,125", "-45,250"]
    assert number_format(cells, True)[2] is True          # all cells: a point somewhere
    assert number_format(cells, True, ["-1,250", "-12,500", "-2,125", "-45,250"]) == \
        (False, True, False)
    assert number_format(["20.5", "-0.5", "-1,000"], True, ["-0.5", "-1,000"]) == \
        (False, True, True)


# --------------------------------------------------------------------------- SH10-3
EU_BODY = ("Frequenz (Hz);Verstärkung (dB);Phase (°)\n100;-0,10;-2,5\n500;-0,20;-5,5\n"
           "1.000;-0,50;-9,5\n10.000;-1,50;-30,5\n20.000;-3,00;-45,5\n")


@pytest.mark.parametrize("head,tail", [
    ("Datum;16.12.2026\n", ""),
    ("", "Datum;16.12.2026\n"),
    ("Software;Messprogramm 2.1\nVersion;2.1\n", ""),
    ("", "Zeit;15.30\n"),
    ("Version;2.1.3\n", ""),
])
def test_sh10_3_metadata_rows_do_not_veto_the_grouping(tmp_path, head, tail):
    f, g, ph = _bode(tmp_path, "eu_meta.csv", head + EU_BODY + tail)
    assert f == FREQS                                  # not 1, 10, 20, 100, 500 Hz
    assert g == [-0.1, -0.2, -0.5, -1.5, -3.0]
    assert ph == [-2.5, -5.5, -9.5, -30.5, -45.5]


def test_sh10_3_date_column_in_the_data_rows(tmp_path):
    f, g, _ = _bode(tmp_path, "eu_date.csv",
                    "Frequenz;Verstärkung;Phase;Datum\n100;-0,5;-2;16.12.2026\n"
                    "1.000;-0,52;-9;16.12.2026\n20.000;-3,0;-45;16.12.2026\n")
    assert f == [100.0, 1000.0, 20000.0] and g == [-0.5, -0.52, -3.0]


def test_sh10_3_dot_decimal_files_still_read_dot_decimal(tmp_path):
    """The SH9-1 cases with a date row added: still 20 Hz, not 20 kHz."""
    f, g, _ = _bode(tmp_path, "tab_date.txt",
                    "Datum\t16.12.2026\nFrequency (Hz)\tGain (dB)\tPhase (deg)\n"
                    "20.000\t-0.512\t12.345\n1000.000\t0.000\t0.000\n")
    assert f == [20.0, 1000.0] and g == [-0.512, 0.0]
    assert not bode_refs.uses_decimal_comma(["16.12.2026", "20.000", "-0.512"])
    assert bode_refs.uses_decimal_comma(["16.12.2026", "1.000", "-0,5"])
    assert bode_refs.uses_decimal_comma(["2.1.3", "1.000", "-0,5"])


def test_sh10_3_speaker_file_with_a_date_line(tmp_path):
    f, m, _ = _speaker(tmp_path, "eu_date.zma", "16.12.2026 15:30\n100 7,2 -2\n1.000 6,1 -3\n"
                                                "20.000 12,5 40\n")
    assert f == [100.0, 1000.0, 20000.0] and m == [7.2, 6.1, 12.5]
    f, m, _ = _speaker(tmp_path, "eu_ver.zma", "Version 2.1\n100;7,2;-2\n1.000;6,1;-3\n"
                                               "20.000;12,5;40\n")
    assert f == [100.0, 1000.0, 20000.0] and m == [7.2, 6.1, 12.5]


# --------------------------------------------------------------------------- SH10-4
def _stereo_results():
    out = []
    for f, g, p, g2, p2 in ((100, -0.1, -2.0, -0.2, -3.0), (1000, -0.5, -9.0, -0.6, -10.0),
                            (10000, -1.5, -30.0, -1.7, -31.0)):
        out.append(dict(freq_hz=f, gain_db=g, phase_deg=p, vin_pk=1.0, vout_pk=10.0, fs=1e6,
                        range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
                        clip_ch2=False, gain2_db=g2, phase2_deg=p2, vout2_pk=9.0,
                        mode="stereo"))
    return out


@pytest.mark.parametrize("notes", ["new caps\nbias 32 mA, 450 V", "new caps\r\nbias",
                                   "freq 1\nx", "a\nb\nc, d", "a\x0bb", "a\x0cb\x1cc"])
def test_sh10_4_existing_stereo_csv_with_multiline_notes(app, tmp_path, notes):
    """A file written before the Notes were cleaned (the rows passed as they are)."""
    import pyqtgraph as pg
    path = str(tmp_path / "b.csv")
    bode_hs3.save_csv(_stereo_results(), path, [["# Device", "EL84\nPP"], ["# Notes", notes]])
    pts = bode_refs.load_bode_csv(path)
    assert [q["freq_hz"] for q in pts] == [100, 1000, 10000]
    assert [q.get("gain2_db") for q in pts] == pytest.approx([-0.2, -0.6, -1.7])
    assert [q.get("phase2_deg") for q in pts] == pytest.approx([-3.0, -10.0, -31.0])
    assert {q.get("mode") for q in pts} == {"stereo"}
    g, ph = pg.PlotWidget(), pg.PlotWidget()
    try:
        slot = bode_refs.RefSlot(0, g.getPlotItem(), ph.getPlotItem(), lambda: [])
        slot.set_points(pts, "old file")
        assert slot.mode == "stereo"                    # not a 'transfer' reference
    finally:
        g.close()
        ph.close()


def test_sh10_4_semicolon_file_with_multiline_comment(tmp_path):
    """The comment's second line was the header: the named columns (phase before gain)
    were lost and gain and phase swapped."""
    f, g, ph = _bode(tmp_path, "eu_notes.csv",
                     "# Device;EL84\n# Notes;\"neue Elkos\nBias 32 mA; 450 V\"\n"
                     "Frequency;Phase (deg);Gain (dB)\n100;-2;-0,5\n1.000;-9;-0,52\n"
                     "20.000;-45;-3\n")
    assert f == [100.0, 1000.0, 20000.0]
    assert g == [-0.5, -0.52, -3.0] and ph == [-2.0, -9.0, -45.0]


def test_sh10_4_comment_handling_kept(tmp_path):
    # a comment line with an unclosed quote does not swallow the data after it
    f, g, ph = _bode(tmp_path, "q.csv", "# Note,\"see below\nfreq,gain,phase\n100,-1,2\n"
                                        "1000,-2,3\n")
    assert f == [100.0, 1000.0] and g == [-1.0, -2.0] and ph == [2.0, 3.0]
    # comments anywhere, indented, with quotes inside; CRLF line ends
    f, g, _ = _bode(tmp_path, "c.csv", "  # first\nfreq,gain\n# 12\" woofer\n100,-1\n"
                                       "# \"quoted\" note\n200,-2\n", newline="\r\n")
    assert f == [100.0, 200.0] and g == [-1.0, -2.0]
    with pytest.raises(ValueError):
        bode_refs.load_bode_csv(_write(tmp_path, "e.csv", "# only a comment\n"))
    with pytest.raises(ValueError):
        bode_refs.load_bode_csv(_write(tmp_path, "e2.csv", "# Notes,\"a\nb\"\n"))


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


def _sim(gain=1.0, dead_ch2=lambda s: False, dead_ch1=lambda s: False):
    """SimTwoLoad with its ×20 gain scaled by `gain` and the CH1 / CH2 probe off where
    dead_ch1(sim) / dead_ch2(sim) (the amplifier is still driven and drives the load)."""
    class Sim(SIM_TWO_LOAD):
        def transfer_h(self, f):
            return super().transfer_h(f) * gain

        def acquire(self, fs, n):
            fs, x1, x2 = super().acquire(fs, n)
            if dead_ch1(self):
                x1 = self.rng.normal(0, 0.3e-3, len(x1))
            if dead_ch2(self):
                x2 = self.rng.normal(0, 0.3e-3, len(x2))
            return fs, x1, x2
    return Sim


@pytest.fixture
def captures(monkeypatch):
    """Every measure_point of the worker: (frequency, load, true output V pk)."""
    log = []
    orig = bode_hs3.measure_point

    def mp(dev, f, args, rng):
        r = orig(dev, f, args, rng)
        log.append((f, dev.load, dev.amp * abs(dev.transfer_h(f))))
        return r
    monkeypatch.setattr(it.bode_hs3, "measure_point", mp)
    return log


def _power(v_pk, r):
    return v_pk ** 2 / (2 * r)


# --------------------------------------------------------------------------- BIC10-2
def test_bic10_2_dead_ch2_stops_at_the_first_capture(monkeypatch, captures):
    """×60 amplifier at the ×20-based cap, Max. 2 W, CH2 off the output: all of sweep 1
    (75 captures, up to 7× Max. output power) ran before the BIC9-5 stop."""
    maxp, r1, r2 = 2.0, 8.0, 16.0
    monkeypatch.setattr(it, "SimTwoLoad", _sim(3.0, dead_ch2=lambda s: True))
    cfg = _two_load_cfg(max_power=maxp, amplitude=it.two_load_max_amplitude(r1, maxp, r2),
                        averages=2, freqs=list(np.geomspace(20, 100e3, 23)))
    pts, st, fail, swaps = _run(cfg)
    assert pts == [] and swaps == []
    assert len(fail) == 1 and "No signal at CH2 in sweep 1" in fail[0]
    assert "Max. output power" in fail[0]
    assert len(captures) == 1                         # one measurement, not the sweep
    over = [c for c in captures if _power(c[2], r1) > maxp]
    assert len(over) <= 1


def test_bic10_2_dead_ch1_and_ch2_stop_too(monkeypatch, captures):
    """With CH1 dead as well CH2 is compared with the generator level: a run that could
    check nothing used to go through both sweeps."""
    monkeypatch.setattr(it, "SimTwoLoad", _sim(3.0, dead_ch2=lambda s: True,
                                               dead_ch1=lambda s: True))
    pts, st, fail, swaps = _run(_two_load_cfg(max_power=2.0, amplitude=0.28))
    assert pts == [] and swaps == []
    assert len(fail) == 1 and "No signal at CH2" in fail[0]
    assert len(captures) == 1


def test_bic10_2_valid_runs_are_not_refused(monkeypatch):
    # low gain (×0.5), and a quiet but alive output (×0.01 overall: 1 mV pk at 0.1 V pk)
    for gain in (0.025, 0.0005):
        monkeypatch.setattr(it, "SimTwoLoad", _sim(gain))
        pts, st, fail, swaps = _run(_two_load_cfg())
        assert not fail, (gain, fail)
        assert swaps == [(8.0, 16.0)] and len(pts) == 4
        assert st[-1] == "Done" and not any(p["no_ch2"] for p in pts)
    # R2 below R1
    monkeypatch.setattr(it, "SimTwoLoad", _sim())
    pts, st, fail, swaps = _run(_two_load_cfg(r2=4.0))
    assert not fail and swaps == [(8.0, 4.0)] and len(pts) == 4 and st[-1] == "Done"
    assert all(p["zout"] is not None and abs(p["zout"]) < 4.0 for p in pts)
    # CH1 dead at the first point only, CH2 alive: goes on (that point marked)
    monkeypatch.setattr(it, "SimTwoLoad", _sim(dead_ch1=lambda s: s.f < 30))
    pts, st, fail, swaps = _run(_two_load_cfg())
    assert not fail and len(pts) == 4
    assert pts[0]["no_ch1"] and all(not p["no_ch1"] for p in pts[1:])
    # CH2 lost later in sweep 1 (after it showed the output): marked per point (BIC9-5)
    monkeypatch.setattr(it, "SimTwoLoad",
                        _sim(dead_ch2=lambda s: s.load == 8.0 and s.f > 1e3))
    pts, st, fail, swaps = _run(_two_load_cfg())
    assert not fail and len(pts) == 4
    assert [p["no_ch2"] for p in pts] == [p["freq"] > 1e3 for p in pts]


# --------------------------------------------------------------------------- BIC10-4
@pytest.mark.parametrize("averages", [16, 2])
def test_bic10_4_max_power_is_checked_per_capture(monkeypatch, captures, averages):
    """×60 amplifier at the cap, Max. 15 W: with Averages 16 the 16 captures of the first
    point ran at 6× Max. output power before the check after the point."""
    maxp, r1, r2 = 15.0, 8.0, 16.0
    monkeypatch.setattr(it, "SimTwoLoad", _sim(3.0))
    cfg = _two_load_cfg(amplitude=it.two_load_max_amplitude(r1, maxp, r2), averages=averages)
    pts, st, fail, swaps = _run(cfg)
    assert not fail, fail
    assert swaps == [(r1, r2)] and len(pts) == 4
    over = [c for c in captures if c[2] ** 2 / (2 * c[1]) > 1.05 * maxp]
    assert len(over) == 1                              # the first capture only
    for p in pts:
        assert _power(p["v2_r1"], r1) <= maxp and _power(p["v2"], r2) <= maxp
    assert st[-1].startswith("Done") and "lowered" in st[-1]
    assert all(p["zout"] is not None and abs(p["zout"]) < 4.0 for p in pts)


def test_bic10_4_gain_rising_later_is_caught_at_its_first_capture(monkeypatch, captures):
    maxp, r1, r2 = 15.0, 8.0, 16.0
    cap = it.two_load_max_amplitude(r1, maxp, r2)

    class Rising(SIM_TWO_LOAD):
        def transfer_h(self, f):
            return super().transfer_h(f) * (3.0 if f > 1e3 else 1.0)
    monkeypatch.setattr(it, "SimTwoLoad", Rising)
    cfg = _two_load_cfg(amplitude=cap, averages=8)
    pts, st, fail, _ = _run(cfg)
    assert not fail and len(pts) == 4
    over = [c for c in captures if c[2] ** 2 / (2 * c[1]) > 1.05 * maxp]
    assert len(over) == 1 and over[0][0] > 1e3
    assert pts[0]["v2_r1"] > 0.6 * 20 * cap             # low frequencies at the full level


def test_bic10_4_x20_amplifier_at_the_cap_is_untouched(monkeypatch, captures):
    """No false lowering from single captures: a ×20 amplifier at the cap with Averages 16
    runs at the set level."""
    maxp, r1, r2 = 15.0, 8.0, 16.0
    monkeypatch.setattr(it, "SimTwoLoad", _sim())
    cap = it.two_load_max_amplitude(r1, maxp, r2)
    cfg = _two_load_cfg(amplitude=cap, averages=16)
    pts, st, fail, swaps = _run(cfg)
    assert not fail and st[-1] == "Done" and len(pts) == 4
    assert cfg.amplitude == pytest.approx(cap)
    assert len(captures) == 2 * 4 * 16
    assert all(math.isfinite(abs(p["zout"])) for p in pts)
