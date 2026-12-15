"""Fixes from the third multi-agent review: the gain test's resolution and frequency limit
(AMP-1), the Bode step at the generator limit (SEQ-3), the test report's colours in the dark
theme (SEQ-4) and the power-up thump traces after a theme switch (SEQ-5).
All in simulation; settings and reports go to a temporary folder."""

import math
import os
import re
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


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


@pytest.fixture
def dark(app):
    import theme
    theme.apply("dark")
    yield theme
    theme.apply("light")


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


def run_sequence(app, win, keys, power=1.0):
    import sequence_tab
    s = win.seq
    for cb, step in zip(s.steps, sequence_tab.STEPS):
        cb.setChecked(step[0] in keys)
    s.simulate.setChecked(True)
    s._ask_wiring = lambda *a: "continue"
    s.power.setValue(power)
    s.start()
    assert pump(app, 120, lambda: not s.is_running())
    return s._records


# --------------------------------------------------------------------------- AMP-1
def test_gain_test_frequency_stays_far_below_nyquist():
    """AMP-1: at 16 bit the HS3 samples at 195.3 kSa/s, so 97.7 kHz was Nyquist."""
    import amp_tab
    from hs3_common import HS3_FS_MAX
    for f in list(np.geomspace(amp_tab.F_MIN, amp_tab.F_MAX, 41)) + [5e3, 5001, 97656.25]:
        res = amp_tab.gain_resolution(f)
        assert f <= HS3_FS_MAX[res] / 20, f
        assert 360 * f / HS3_FS_MAX[res] < 12, f    # one sample of jitter: under 0.02 dB


@pytest.mark.parametrize("text,res", [("1k", 16), ("5k", 16), ("20k", 14), ("97.65625k", 14)])
def test_gain_test_simulates_at_the_resolution_of_the_hs3_path(app, monkeypatch, text, res):
    """AMP-1: Simulate ran at 12 bit (10 MSa/s) while the HS3 ran at 16 bit, which hid the
    errors near Nyquist. Now both take gain_resolution(f); at 97.66 kHz the gain is exact."""
    import amp_tab
    import bode_hs3
    from PySide6.QtWidgets import QMessageBox
    for name in ("warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: QMessageBox.Ok))
    made = []

    class Sim(bode_hs3.Simulated):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(bode_hs3, "Simulated", Sim)
    tab = amp_tab.AmpTab()
    tab.simulate.setChecked(True)
    tab.at_1w.setChecked(False)
    tab.freq.setText(text)
    tab.start()
    # also wait for the result: is_running() can be False before the new thread has started
    assert pump(app, 30, lambda: not tab.is_running() and tab.results), tab.status.text()
    assert len(made) == 1 and made[0].sample_rate_max == bode_hs3.HS3_FS_MAX[res]
    f = tab.results[-1]["freq"]
    h = made[0].transfer_h(f)
    s = 1j * f
    expect = 20 * math.log10(abs(h * (s / 8) / (1 + s / 8)))     # the simulator's own model
    assert tab.results[-1]["gain_db"][0] == pytest.approx(expect, abs=0.02)


# --------------------------------------------------------------------------- SEQ-3
def test_bode_step_at_the_generator_limit_is_marked_check(app, win):
    """SEQ-3: x20 into 8 Ω, 5 W needs 0.447 V pk; with a 0.3 V pk limit the sweep ran at
    2.25 W, but the note said '0.3 V pk for 5 W' and the step was 'done'."""
    import sequence_tab
    a, b = win.amp, win.bode
    old = (a.gen_limit.value(), a.max_power.value(), b.fstop.text(), b.points.value())
    a.gen_limit.setValue(0.3)
    a.max_power.setValue(10)
    b.fstop.setText("20k")
    b.points.setValue(3)
    try:
        recs = run_sequence(app, win, {"gain", "bode"}, power=5.0)
    finally:
        a.gen_limit.setValue(old[0])
        a.max_power.setValue(old[1])
        b.fstop.setText(old[2])
        b.points.setValue(old[3])
    gain, bode = recs
    assert gain["state"] == "done"
    assert bode["state"] == "check"
    assert bode["note"].startswith("⚠ generator 0.3 V pk (generator limit)")
    assert "about 2.25 W instead of 5 W" in bode["note"]
    assert "⚠" in bode["status"] and not sequence_tab.step_ok(bode["status"])
    assert not sequence_tab.step_halts(bode["status"])     # a warning, not a stop


# --------------------------------------------------------------------------- SEQ-4
def test_label_html_gives_light_colours_in_the_dark_theme(app, dark):
    """SEQ-4: label_html copied QLabel.text(), which the theme had mapped: yellow and cyan
    channel headings on the white report page. Text built with map_color() is mapped back
    too."""
    import sequence_tab
    from PySide6.QtWidgets import QLabel
    lbl = QLabel()
    lbl.setText("<b style='color:#1f77b4'>CH1</b> -0.04 dB")         # mapped by the theme
    assert "#f2c94c" in lbl.text()
    assert sequence_tab.label_html(lbl) == "<b style='color:#1f77b4'>CH1</b> -0.04 dB"
    lbl.setText(f"<b style='color:{dark.map_color('#d62728')}'>Left → Right</b>")
    assert sequence_tab.label_html(lbl) == "<b style='color:#d62728'>Left → Right</b>"
    lbl.setText("plain #1 text")
    assert sequence_tab.label_html(lbl) == "plain #1 text"


def test_report_written_in_the_dark_theme_has_no_dark_colours(app, win, dark):
    import theme
    recs = run_sequence(app, win, {"bode", "xt_lr"})
    assert [r["state"] for r in recs] == ["done", "done"]
    with open(win.seq.report_path, encoding="utf-8") as fh:
        found = {c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}", fh.read())}
    assert {"#1f77b4", "#d62728"} <= found
    assert not found & {v.lower() for v in theme.DARK_MAP.values()}


# --------------------------------------------------------------------------- SEQ-5
def test_thump_traces_follow_a_theme_switch(app, win, dark):
    """SEQ-5: the traces got an already mapped pen, which the theme kept as the original:
    recorded in dark, they stayed yellow / cyan in the light theme."""
    s = win.seq
    s.simulate.setChecked(True)
    s.record_thump()
    assert pump(app, 30, lambda: not s.is_running() and s.thump is not None)
    pens = lambda: [it.opts["pen"].color().name()                       # noqa: E731
                    for it in s.plot.getPlotItem().listDataItems()]
    assert pens() == ["#f2c94c", "#56ccf2"]
    dark.apply("light")
    assert pens() == ["#1f77b4", "#d62728"]
