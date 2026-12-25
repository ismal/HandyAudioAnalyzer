"""FFT tab: a channel's stored reference spectrum exported to a CSV file and loaded again, and
files of other programs (spectrum_csv.py, ref_slot.py's menu).

Simulation only: nothing here opens the HS3; files go to pytest's tmp_path.
"""
import csv
import io
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import amp_tab  # noqa: E402
import bode_refs  # noqa: E402
import settings_store  # noqa: E402
import spectrum_csv  # noqa: E402
import thd_tab  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def files(monkeypatch, tmp_path):
    """Dialogs answer with files["path"]; message boxes are recorded in files["msgs"]."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    d = {"path": str(tmp_path / "before.csv"), "msgs": [], "asked": []}

    def ask(_parent, title, start="", _filter=""):
        d["asked"].append((title, start))
        return d["path"], ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(ask))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(ask))
    for box in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, box, staticmethod(lambda *a, **k: d["msgs"].append(a[2])))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    return d


def _measure(app, tab, **boxes):
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    for name, text in boxes.items():
        getattr(tab, name).setCurrentText(text)
    old, t0 = tab.last, time.time()
    tab.start(False)
    while (tab.last is None or tab.last is old or tab._running()) and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert tab.last is not None and not tab._running()


@pytest.fixture
def tab(app, files):
    t = thd_tab.ThdTab()
    t.setup = amp_tab.AmpTab()
    t.setup.dut.setText("EL34 amp, no. 2")
    t.setup.notes.setText("before the new tubes; left first")
    yield t
    t.shutdown()
    t.setup.deleteLater()
    t.deleteLater()


def _shown(tab, ch):
    x, y = tab._item("ref", ch).getOriginalDataset()
    return (np.array([]), np.array([])) if x is None else (np.asarray(x), np.asarray(y))


def test_menu_like_the_bode_tab(tab):
    s = tab.ref_slots[0]
    assert [a.text() for a in s.menu_btn.menu().actions()] == \
        ["Load CSV…", "Export CSV…", "Clear"]
    assert s.act_load.isEnabled()                             # also before any measurement
    assert not s.act_export.isEnabled() and not s.act_clear.isEnabled()


def test_export_and_load_give_the_same_reference(app, tab, files):
    _measure(app, tab, channel="CH1 + CH2")
    a, b = tab.ref_slots
    a.store_btn.click()
    x0, y0 = _shown(tab, 0)
    tab.setup.dut.setText("another amp")                          # changed before the export
    a.act_export.trigger()
    assert files["msgs"] == [] and "before.csv" in tab.status.toolTip()
    assert os.path.basename(files["asked"][0][1]) == "fft_reference_ch1.csv"
    stored = a.data
    a.act_clear.trigger()
    assert a.data is None and len(_shown(tab, 0)[0]) == 0
    for slot in (a, b):                                       # CH1's file also fits CH2's slot
        slot.act_load.trigger()
        d = slot.data
        assert files["msgs"] == []
        np.testing.assert_allclose(d["f"], stored["f"], rtol=1e-9)
        np.testing.assert_allclose(d["dbv"], stored["dbv"], atol=6e-5)
        for k in ("f0", "v1_dbv", "fs", "n", "window", "df", "enbw", "ch", "simulate", "stored"):
            assert d[k] == stored[k], k
        assert slot.show_box.text().endswith("· (simulated) before")      # same settings: no ⚠
        tip = slot.show_box.toolTip()
        assert "From before.csv, CH1, fundamental" in tip and "simulated" in tip
        assert "Device: EL34 amp, no. 2" in tip and "Notes: before the new tubes; left first" in tip
        assert slot.act_export.isEnabled() and slot.act_clear.isEnabled()
    for ch in (0, 1):
        np.testing.assert_allclose(_shown(tab, ch)[0], x0, rtol=1e-9)
        np.testing.assert_allclose(_shown(tab, ch)[1], y0, atol=2e-4)
    # a loaded reference can be exported again without loss
    first = open(files["path"], encoding="utf-8").read()
    files["path"] = files["path"].replace("before", "again")
    b.act_export.trigger()
    assert open(files["path"], encoding="utf-8").read() == first


def test_floor_warning_and_dbc_follow_the_file(app, tab, files, tmp_path):
    _measure(app, tab, channel="CH1")
    s = tab.ref_slots[0]
    s.store_btn.click()
    files["path"] = str(tmp_path / "before.csv")
    s.act_export.trigger()
    s.act_load.trigger()
    assert "⚠" not in s.show_box.text()
    s.data["df"] *= 2                                         # as if measured with other bins
    tab._redraw_refs()
    # before the name: a long name is cut at its end
    assert s.show_box.text() == "Ref CH1 · ⚠ floor +3.0 dB · (simulated) before"
    assert "From before.csv" in s.show_box.toolTip() and "+3.0 dB off" in s.show_box.toolTip()
    tab.units.setCurrentText("dBc")
    f, y = _shown(tab, 0)
    assert np.max(y[f > 100]) == pytest.approx(0.0, abs=1.5)  # re the file's own fundamental


@pytest.mark.parametrize("logx", [False, True])
def test_loaded_before_any_measurement_is_in_view(app, tab, files, tmp_path, logx):
    tab.logx.setChecked(logx)
    f = np.arange(1, 4001) * 5.0
    y = np.where(f == 1000, -3.0, -110.0)
    (tmp_path / "before.csv").write_text(
        "Freq (Hz);Level (dB)\n" + "".join(f"{a:.1f};{b:.2f}\n".replace(".", ",")
                                           for a, b in zip(f, y)), encoding="utf-8")
    tab.ref_slots[1].act_load.trigger()
    app.processEvents()
    d = tab.ref_slots[1].data
    assert files["msgs"] == [] and len(d["f"]) == 4000 and d["f"][1] == 10.0
    assert (d["f0"], d["v1_dbv"]) == (1000.0, -3.0) and "df" not in d
    assert "not known" in tab.ref_slots[1].show_box.toolTip()
    tab.resize(1200, 800)
    tab.grab()                                                # the level axis fits on painting
    (x0, x1), (y0, y1) = tab.spec_vb.viewRange()
    lo, hi = (np.log10(5), np.log10(2e4)) if logx else (5, 2e4)
    assert x0 <= lo and x1 >= hi and y0 <= -110 and y1 >= -3
    assert x1 - x0 < 1.3 * (hi - lo)
    _measure(app, tab, channel="CH1 + CH2")                   # and it stays through a run
    assert tab.ref_slots[1].visible() and len(_shown(tab, 1)[0]) == 4000
    # with a result on screen the frequency axis stays, the level axis fits the reference
    tab.spec_plot.setXRange(1, 2)
    tab.spec_vb2.setYRange(-20, -10)
    tab.ref_slots[1].act_load.trigger()
    tab.grab()
    assert tab.spec_vb.viewRange()[0] == pytest.approx([1, 2], abs=0.1)
    assert tab.spec_vb2.viewRange()[1][0] < -100
    # after a failed or stopped run: nothing measured, the axes as they were left
    tab._clear_results()
    tab.spec_plot.setXRange(1, 2)
    tab.last = None
    tab.ref_slots[1].act_load.trigger()
    x0, x1 = tab.spec_vb.viewRange()[0]
    assert x0 <= lo and x1 >= hi


def _own(tmp_path):
    """A reference's data and the rows of its file: 1500 Hz at 96 kSa/s, 8192 points."""
    n, fs = 8192, 96000.0
    f = np.arange(1, n // 2 + 1) * fs / n
    dbv = -110.0 - 0.125 * (np.arange(len(f)) % 7)
    dbv[127] = -3.25
    d = dict(f=f, dbv=dbv, f0=1500.0, v1_dbv=-3.25, fs=fs, n=n, df=fs / n, enbw=2.632,
             window="bh7", ch=1, simulate=True, stored="2026-12-24 10:00:00",
             dut=[["# Device", "Röhre EL34, 'no. 2'"]])
    spectrum_csv.save(d, str(tmp_path / "own.csv"))
    with open(tmp_path / "own.csv", newline="", encoding="utf-8") as fh:
        return d, list(csv.reader(fh))


def _number_style(fmt, group, point):
    def cell(c):
        try:
            v = float(c)
        except ValueError:
            return c
        return format(v, fmt).replace(",", "G").replace(".", point).replace("G", group)
    return cell


@pytest.mark.parametrize("delim,style,enc", [
    (";", None, "utf-8-sig"), ("\t", None, "utf-16"), (",", None, "cp1252"),
    (";", (".10g", "", ","), "utf-8-sig"),                    # decimal commas (Dutch)
    (",", (".10g", "", ","), "utf-8"),                        # the same, each cell quoted
    (";", (",.4f", ".", ","), "utf-8"),                       # 1.500,0000
    (",", (",.2f", ",", "."), "utf-8"),                       # "1,500.00" (English)
    (";", (",.4f", "\u202f", ","), "utf-8"),                  # French
    (";", (",.4f", "'", "."), "utf-8")])                      # Swiss
def test_saved_again_by_a_spreadsheet(tmp_path, delim, style, enc):
    want, rows = _own(tmp_path)
    cell = _number_style(*style) if style else str
    text = io.StringIO(newline="")
    w = csv.writer(text, delimiter=delim)
    w.writerow(["", "", ""])                                  # a row put in above the title
    for r in rows:
        w.writerow([c if r[0][0] == "#" else cell(c) for c in r + [""] * (3 - len(r))])
    p = tmp_path / "again.csv"
    p.write_bytes(text.getvalue().encode(enc))
    d = spectrum_csv.load(str(p))
    for k in ("n", "window", "ch", "simulate", "stored", "dut"):
        assert d[k] == want[k], k
    for k in ("f0", "v1_dbv", "fs", "df", "enbw"):
        assert d[k] == pytest.approx(want[k], rel=2e-3), k
    np.testing.assert_allclose(d["f"], want["f"], atol=6e-3)
    np.testing.assert_allclose(d["dbv"], want["dbv"], atol=6e-3)


def test_thousands_told_from_decimals_by_the_order(tmp_path):
    want, rows = _own(tmp_path)
    head = next(i for i, r in enumerate(rows) if r[0] == "frequency_hz")
    for delim, sign, level in ((";", ".", ".0f"), (";", ",", ".0f"), ("\t", ",", ".0f"),
                               (",", ",", ".0f"), (";", ",", ".3f")):
        with open(tmp_path / "x.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter=delim)
            for r in rows[:head + 1]:                         # '96.000' Sa/s, '1.500' Hz
                w.writerow([f"{float(c):,.0f}".replace(",", sign)
                            if r[0] in ("Sample rate", "Record length", "Fundamental frequency")
                            and i == 1 else c for i, c in enumerate(r)])
            w.writerows([f"{float(a):,.0f}".replace(",", sign), format(float(b), level)]
                        for a, b in rows[head + 1:])          # '1.500;-3': 1.5 or 1500 Hz?
        d = spectrum_csv.load(str(tmp_path / "x.csv"))
        np.testing.assert_allclose(d["f"], want["f"], atol=0.51)
        np.testing.assert_allclose(d["dbv"], want["dbv"], atol=0.51)
        assert (d["fs"], d["n"], d["f0"]) == (96000.0, 8192, 1500.0)


def test_changed_numbers_are_refused(tmp_path):
    _want, rows = _own(tmp_path)
    head = next(i for i, r in enumerate(rows) if r[0] == "frequency_hz")

    def load(change):
        with open(tmp_path / "x.csv", "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh, delimiter=";").writerows(change(i, list(r)) for i, r in enumerate(rows))
        return spectrum_csv.load(str(tmp_path / "x.csv"))
    # a Dutch spreadsheet takes the point in 46.875 for a thousands sign
    with pytest.raises(ValueError, match="another program has changed the numbers"):
        load(lambda i, r: [r[0].replace(".", ""), r[1]] if i > head else r)
    with pytest.raises(ValueError, match="another program has changed the numbers"):
        load(lambda i, r: ["####", r[1]] if i > head and i % 40 == 0 else r)
    with pytest.raises(ValueError, match="fundamental"):
        load(lambda i, r: ["Fundamental", "####", "dBV"] if r[0] == "Fundamental" else r)
    d = load(lambda i, r: ["Bin width", "?", "Hz"] if r[0] == "Bin width" else r)
    assert "df" not in d and len(d["f"]) == 4096              # only the floor is not known


F, Y = [100.0, 1000.0, 2000.5], [-90.5, -3.0, -80.0]


@pytest.mark.parametrize("text", [
    "Frequency (Hz)\tLevel (dB)\n100.0\t-90.5\n1000.0\t-3.0\n2000.5\t-80.0\n",      # Audacity
    "100,-90.5\n1000,-3\n2000.5,-80\n",
    "Channel,Frequency (Hz),Level (dBV)\n1,100,-90.5\n1,1000,-3\n1,2000.5,-80\n",
    "No.;Frequenz;Pegel\n1;100;-90,5\n2;1.000;-3\n3;2.000,5;-80\n",
    "Frequency (kHz),Level (dBV)\n0.1,-90.5\n1,-3\n2.0005,-80\n",
    "Frequency,Channel A\n(MHz),(dBu)\n\n0.0001,-88.2815125\n0.001,-0.7815125\n"           # PicoScope
    "0.0020005,-77.7815125\n",                          # (dBu: 2.218 dB above dBV, R24-14)
    "* RTA\n* Freq(Hz) SPL(dB) Phase(degrees)\n100 -90.5 0\n1000 -3 0\n2000.5 -80 0\n",  # REW
    "Frequency (Hz) Level (dB)\n100,0 -90,5\n1000,0 -3,0\n2000,5 -80,0\n",
    "Range,20,20000\nFrequency;x,y\nFreq (Hz),Phase,Magnitude (dB)\n2000.5,0,-80\n1000,0,-3\n"
    "100,0,-90.5\n"])
def test_files_of_other_programs(tmp_path, text):
    p = tmp_path / "other.txt"
    p.write_text(text, encoding="utf-8")
    d = spectrum_csv.load(str(p))
    assert list(d["f"]) == pytest.approx(F) and list(d["dbv"]) == pytest.approx(Y)
    assert (d["f0"], d["v1_dbv"]) == pytest.approx((1000.0, -3.0)) and "df" not in d


def test_ampersand_in_a_file_name(app):
    from ref_slot import ElidedCheckBox
    from PySide6.QtWidgets import QCheckBox
    b = ElidedCheckBox("Ref 1 · EL34 & KT88")
    b.resize(400, 24)
    assert b.text() == "Ref 1 · EL34 & KT88"
    assert QCheckBox.text(b) == "Ref 1 · EL34 && KT88" and b.shortcut().isEmpty()


def test_files_without_a_spectrum_are_refused(app, tab, files, tmp_path):
    _measure(app, tab, channel="CH1")
    s = tab.ref_slots[0]
    s.store_btn.click()
    kept = s.data
    head = ",2026-12-24 10:00:00\n"
    texts = {"text.csv": "a letter, not a spectrum\n", "empty.csv": "",
             "cut.csv": spectrum_csv.TITLE + ",\nparameter,value,unit\n",
             "hum.csv": "# Hum and noise" + head + "line,freq_hz,vrms\n1,50,0.001\n2,100,0.002\n",
             "power.csv": "# THD vs power" + head + "freq_hz,channel,power_w\n997,1,1\n997,1,2\n",
             "loop.csv": "# Load,8\nfreq_hz,t_db,t_deg\n10,20,0\n20,19,-5\n",
             "scope.csv": "Time (s),CH1 (V)\n0.001,1\n0.002,2\n",
             "volt.csv": "Frequency (Hz),CH1 (V)\n100,0.001\n1000,2\n"}
    for name, text in texts.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    result, bode = tmp_path / "result.csv", tmp_path / "bode.csv"
    tab.write_csv(str(result))
    bode_refs.save_bode_csv([{"freq_hz": 10.0 * k, "gain_db": 20.0, "phase_deg": 0.0}
                             for k in range(1, 9)], str(bode))
    for name, why in (("result.csv", "'FFT analysis' results, not a spectrum"),
                      ("bode.csv", "on the Bode"), ("loop.csv", "Feedback loop tab"),
                      ("hum.csv", "'Hum and noise' results"), ("power.csv", "'THD vs power'"),
                      ("scope.csv", "time column"), ("volt.csv", "in volts"),
                      ("text.csv", "No spectrum"), ("cut.csv", "No spectrum"),
                      ("empty.csv", "empty"), ("missing.csv", "")):
        files["path"], files["msgs"][:] = str(tmp_path / name), []
        s.act_load.trigger()
        assert len(files["msgs"]) == 1 and name in files["msgs"][0] and why in files["msgs"][0]
        assert s.data is kept                                 # the slot keeps what it had


def test_cancel_and_unwritable_file(app, tab, files, tmp_path):
    _measure(app, tab, channel="CH1")
    s = tab.ref_slots[0]
    s.store_btn.click()
    kept, files["path"] = s.data, ""
    s.act_load.trigger()
    s.act_export.trigger()
    assert s.data is kept and files["msgs"] == []
    files["path"] = str(tmp_path)                             # a folder: cannot be written
    s.act_export.trigger()
    assert len(files["msgs"]) == 1 and "Could not write" in files["msgs"][0]


def test_unusable_rows_of_another_program_are_left_out(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("freq,level\n30,-80\n10,-90\nbad,-1\n20,-5\n0,-2\n40,nan\n60,-inf\n50\n",
                 encoding="utf-8")
    d = spectrum_csv.load(str(p))
    assert list(d["f"]) == [10, 20, 30] and list(d["dbv"]) == [-90, -5, -80]
    assert (d["f0"], d["v1_dbv"]) == (20.0, -5.0)
