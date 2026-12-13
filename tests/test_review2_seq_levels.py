"""Fixes from the second multi-agent review: level fields (bare numbers, steps), the test
sequence (settings saved during a step, the gain the Bode step uses), crosstalk (generator
limit warning, significance) and the speaker choice of the Output impedance tab.
All in simulation; settings and reports go to a temporary folder."""

import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import levels  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def win(app, tmp_path_factory):
    """The main window, with settings, reports and QSettings in a temporary folder and no
    message box ever shown."""
    import settings_store
    import tiepie_gui
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
    tmp = tmp_path_factory.mktemp("win")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))
    for name in ("warning", "critical", "information"):
        mp.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    yield w
    w.stop_all()
    pump(app, 20, lambda: not w._busy())
    mp.undo()


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


# --------------------------------------------------------------------------- LVL-1 / LVL-2
@pytest.fixture
def box(app):
    from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget
    w = QWidget()
    lay = QVBoxLayout(w)
    b = levels.PowerSpin()
    b.setRange(0.01, 100)
    b.setValue(1.0)
    other = QLineEdit()
    lay.addWidget(b)
    lay.addWidget(other)
    w.show()
    app.processEvents()
    yield b, other
    levels._boxes.discard(b)        # a failed test's traceback may keep it after Qt deletes it
    levels.configure(load=8.0, unit="W")
    w.close()


def type_into(app, b, other, text, enter):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    b.setFocus()
    app.processEvents()
    b.lineEdit().selectAll()
    QTest.keyClicks(b.lineEdit(), text)
    if enter:
        QTest.keyClick(b.lineEdit(), Qt.Key_Return)
    else:
        other.setFocus()
    app.processEvents()
    return b.value()


@pytest.mark.parametrize("enter", [True, False])
@pytest.mark.parametrize("unit, text, watts", [
    ("W", "5", 5.0), ("W", "10", 10.0), ("W", "+6", 6.0),
    ("V rms", "2", 0.5), ("V rms", "10", 12.5),
    ("dBV", "-6", 10 ** (-6 / 10) / 8), ("dBV", "+6", 10 ** 0.6 / 8), ("dBu", "0", 0.6 / 8)])
def test_bare_whole_number_is_taken_in_the_unit_shown(app, box, enter, unit, text, watts):
    """LVL-1: '5' or '-6' was refused as half-typed and the old level kept."""
    b, other = box
    levels.configure(load=8.0, unit=unit)
    assert type_into(app, b, other, text, enter) == pytest.approx(watts, rel=1e-5)


@pytest.mark.parametrize("unit, text", [("W", "-6"), ("V rms", "-6"), ("W", "1000")])
def test_impossible_or_out_of_range_level_keeps_the_old_one(app, box, unit, text):
    b, other = box
    levels.configure(load=8.0, unit=unit)
    assert type_into(app, b, other, text, True) == 1.0           # -6 V is not 4.5 W


def test_negative_voltage_is_not_a_level():
    with pytest.raises(ValueError):
        levels.parse_level("-6", "V rms", 8.0)
    with pytest.raises(ValueError):
        levels.parse_level("-2 V", "W", 8.0)
    assert levels.parse_level("-6 dBV", "W", 8.0) == pytest.approx(10 ** -0.6 / 8)


@pytest.mark.parametrize("unit", ["V rms", "dBV", "dBu"])
def test_shown_text_does_not_move_the_value(app, box, unit):
    """LVL-1: a unit change and a focus pass re-read the rounded text: 1 W became 0.9998 W."""
    b, other = box
    levels.configure(load=8.0, unit=unit)
    b.setFocus()
    app.processEvents()
    other.setFocus()
    app.processEvents()
    assert b.value() == 1.0


@pytest.mark.parametrize("start, up, down", [(0.05, 0.051, 0.049), (0.3, 0.31, 0.29),
                                             (1.0, 1.1, 0.9), (20.0, 21.0, 19.0)])
def test_power_step_in_watts_is_a_tenth_of_the_decade(app, box, start, up, down):
    """LVL-2: in W a step was a fixed 1 W: 0.05 W -> 1.05 W in one wheel notch."""
    b, _ = box
    levels.configure(load=8.0, unit="W")
    b.setValue(start)
    b.stepBy(1)
    assert b.value() == pytest.approx(up, rel=1e-6)
    b.setValue(start)
    b.stepBy(-1)
    assert b.value() == pytest.approx(down, rel=1e-6)


# --------------------------------------------------------------------------- SEQ-1
def test_save_during_zout_step_keeps_the_users_method_and_amplitude(win, tmp_path):
    """SEQ-1: the Zout step sets Injection; the tab swaps in the injection amplitude as a side
    effect. Saving during the step stored 'Two loads' with 2 V pk (20x the input level)."""
    import settings_store
    import impedance_tab as it
    z, s = win.zout, win.seq
    z.method.setCurrentIndex(it.TWO_LOADS)
    z.amplitude.setValue(0.1)
    s._sim, s._test_power = True, 1.0
    s._configure_step("zout_l", z)
    try:
        assert z.method.currentIndex() == it.INJECTION and z.amplitude.value() == 2.0
        snap = settings_store.snapshot(win)["Output impedance"]
        assert (snap["method"], snap["amplitude"]) == (it.METHODS[it.TWO_LOADS], 0.1)
        path = str(tmp_path / "during.xml")
        settings_store.save(win, path)
    finally:
        s._restore_settings()
    assert z.method.currentIndex() == it.TWO_LOADS and z.amplitude.value() == 0.1
    assert z._amp_by_method[it.INJECTION] == 2.0        # the injection level is not lost
    z.method.setCurrentIndex(it.INJECTION)              # load the file into a changed tab
    settings_store.load(win, path)
    assert z.method.currentIndex() == it.TWO_LOADS and z.amplitude.value() == 0.1


# --------------------------------------------------------------------------- SEQ-2
def run_sequence(app, win, keys):
    import sequence_tab
    s = win.seq
    for cb, step in zip(s.steps, sequence_tab.STEPS):
        cb.setChecked(step[0] in keys)
    s.simulate.setChecked(True)
    s._ask_wiring = lambda *a: "continue"
    s.power.setValue(1.0)
    s.start()
    assert pump(app, 120, lambda: not s.is_running())
    return s._records


def test_bode_step_ignores_a_gain_not_measured_in_this_run(app, win):
    """SEQ-2: an older gain result (here a fake x5) set the Bode level of a Bode-only run."""
    win.amp.results = [dict(gain=[5.0, 5.0])]
    win.bode.amplitude.setValue(0.3)
    recs = run_sequence(app, win, {"bode"})
    assert "as set on the Bode tab" in recs[0]["note"] and "0.3 V pk" in recs[0]["note"]


def test_bode_step_uses_the_gain_measured_in_this_run(app, win):
    recs = run_sequence(app, win, {"gain", "bode"})
    assert [r["state"] for r in recs] == ["done", "done"]
    assert win.seq._gain == pytest.approx(20, rel=0.05)      # the simulated amplifier
    assert recs[1]["note"] == "generator 0.2 V pk for 1 W"   # 4 V pk out of x20
    win.amp.results = [dict(gain=[5.0, 5.0])]               # a later run starts without it
    recs = run_sequence(app, win, {"bode"})
    assert "as set on the Bode tab" in recs[0]["note"]


# --------------------------------------------------------------------------- XT-1
def test_crosstalk_at_the_generator_limit_ends_with_a_warning(app, win):
    """XT-1: 1 W at x20 needs 0.2 V pk; with a 0.1 V pk limit the sweep ran at 0.25 W and
    still ended 'Done', so the sequence marked the step done."""
    import sequence_tab
    x = win.xtalk
    lim = win.amp.gen_limit.value()
    win.amp.gen_limit.setValue(0.1)
    try:
        x.simulate.setChecked(True)
        x.direction.setCurrentIndex(0)
        x.power.setValue(1.0)
        x.ppd.setValue(2)
        x.averages.setValue(2)
        x.start()
        assert pump(app, 60, lambda: not x.is_running())
        pump(app, 0.3, lambda: False)
    finally:
        win.amp.gen_limit.setValue(lim)
    assert x.levels[0][2] == pytest.approx(0.25, rel=0.02)
    st = x.status.text()
    assert "generator limit: 0.25 W instead of 1 W" in st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)


def test_crosstalk_low_points_compare_with_the_requested_power(app, win):
    x = win.xtalk
    x.cfg = SimpleNamespace(direction=0, power=1.0)
    x.levels = {0: (0.2, 20.0, 1.0)}                       # the start level was reached
    x.data[0] = [dict(clip=False, power=1.0), dict(clip=False, power=0.5)]
    x.status.setText("Done")
    x._on_finished()
    assert "1 point(s) more than 1 dB below" in x.status.text()
    x.clear()


# --------------------------------------------------------------------------- XT-2
@pytest.mark.parametrize("n", [2, 3, 4, 8, 32])
def test_crosstalk_significance_is_the_f_quantile(n):
    from crosstalk_tab import FALSE_MEASURED, significance
    k2 = significance(n) ** 2
    assert (1 + k2 / (n - 1)) ** -(n - 1) == pytest.approx(FALSE_MEASURED, rel=1e-9)


@pytest.mark.parametrize("n", [2, 4, 8])
def test_noise_is_rarely_called_measured(n):
    """XT-2: with 3 standard errors 10 % (2 averages) / 1.6 % (4) of noise points counted."""
    from crosstalk_tab import crosstalk_point
    rng = np.random.default_rng(7)
    trials = 6000
    hits = sum(crosstalk_point(rng.normal(size=n) + 1j * rng.normal(size=n))[2]
               for _ in range(trials))
    assert hits / trials < 0.006                      # design 0.135 %; was 10 % / 1.6 % / 0.3 %


def test_single_reading_still_counts_as_measured():
    from crosstalk_tab import crosstalk_point
    d, ph, ok = crosstalk_point([1e-4j])
    assert ok and d == pytest.approx(-80) and ph == pytest.approx(90)


# --------------------------------------------------------------------------- ZO-1
def test_speaker_model_choice_restores_its_curve(win, tmp_path):
    """ZO-1: the combo was restored but the curve was not: no prediction shown."""
    import settings_store
    import impedance_tab as it
    z = win.zout
    z.speaker.setCurrentIndex(1)
    z.speaker.activated.emit(1)
    path = str(tmp_path / "model.xml")
    settings_store.save(win, path)
    z.speaker.setCurrentIndex(0)
    assert z._speaker is None
    assert settings_store.load(win, path) == []
    assert z.speaker.currentIndex() == 1 and z._speaker is it.speaker_model


def test_speaker_file_choice_restores_from_its_path(win, tmp_path, monkeypatch):
    """ZO-1: a file choice was saved as 'File: name' only, which no new window offers."""
    import settings_store
    from PySide6.QtWidgets import QFileDialog
    z = win.zout
    spk = tmp_path / "spk.txt"
    spk.write_text("20 6.5 0\n1000 8 10\n20000 7 -20\n")
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(spk), "")))
    z.speaker.setCurrentIndex(2)
    z.speaker.activated.emit(2)
    assert z.speaker.currentText() == "File: spk.txt" and isinstance(z._speaker, list)
    path = str(tmp_path / "file.xml")
    settings_store.save(win, path)
    z.speaker.setCurrentIndex(0)                       # as a fresh window
    z.speaker.setItemText(2, "From file…")
    assert z._speaker is None and z.speaker_file.text() == ""
    assert settings_store.load(win, path) == []
    assert z.speaker.currentText() == "File: spk.txt" and isinstance(z._speaker, list)
    assert len(z._speaker) == 3
    # the file gone: the load says so and the speaker stays off
    z.speaker.setCurrentIndex(0)
    z.speaker.setItemText(2, "From file…")
    spk.unlink()
    probs = settings_store.load(win, path)
    assert len(probs) == 1 and "File: spk.txt" in probs[0]
    assert z._speaker is None and "not read" in z.status.text()
