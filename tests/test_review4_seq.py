"""Fixes from the fourth multi-agent review, XY / Sequence / Square & stability / Amplifier
/ Distortion: a clipped input or a user stop halts the sequence (SEQ4-1), the overload
burst is checked before it is driven (SEQ4-2), the benign "Not measured at 1 W" does not
halt it (SEQ4-3), warnings kept in a summary/note make the step "check" (SEQ4-4), the XY
generator limit is reported (SEQ4-5), the gain test's first level steps up under the power
check (SEQ4-6), the oscillation check and _stop_gen ramp the tone down (SEQ4-7), the
Distortion tab clears a stale run on a Channel/Reference change (SEQ4-8), a cleared
reference rebuilds the key (SEQ4-9), and an XY reference shows its mode, frequency and
power (SEQ4-10). All in simulation; the HS3 is never opened."""

import math
import os
import sys
import time
from types import SimpleNamespace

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


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


def wait_tab(app, tab, seconds=60):
    assert pump(app, seconds, lambda: not tab.is_running())
    pump(app, 0.2, lambda: False)


class FakeSetup:
    """What a tab reads from the Amplifier tab."""
    def __init__(self, gen=12.0, load=8.0, maxp=15.0):
        self._gen, self._load, self._maxp = gen, load, maxp

    def load_ohm(self):
        return self._load

    def max_power_w(self):
        return self._maxp

    def gen_limit_vpk(self):
        return self._gen


# --------------------------------------------------------------------------- SEQ4-1/4-3
@pytest.mark.parametrize("status, ok, halts", [
    # SEQ4-1: a clipped input or a user stop ends the sequence
    ("Stopped: an input clipped (output above ±80 V?).", False, True),
    ("Stopped", False, True),
    ("Stopped: output 12 W is above the limit of 15 W.", False, True),
    # SEQ4-3: the benign skip of the 1 W gain point keeps the valid small-signal gain
    ("Not measured at 1 W: needs 4 V pk from the generator, above the limit of 2 V pk.",
     False, False),
    # benign warnings stay "check", not a halt
    ("Done — 37 points", True, False),
    ("⚠ clipped", False, False),
    ("Done ⚠ 2 point(s) clipped … not valid", False, False),
    ("Error: no instrument", False, True),
    ("1 kHz: output 3.9 W above the max. output power 3 W", False, True),
])
def test_sequence_step_status(status, ok, halts):
    from sequence_tab import step_halts, step_ok
    assert step_ok(status) == ok
    assert step_halts(status) == halts


# --------------------------------------------------------------------------- SEQ4-2
def test_overload_burst_starts_at_6_db(app):
    """SEQ4-2: +20 dB predicts 100x the power limit from the small-signal gain; a
    non-clipping amplifier was driven at that level for a 100 ms burst before the
    post-capture abort. SQ21-4: the first burst is +6 dB whatever the setting, and with an
    amplifier that does not clip there it is the last."""
    import step_tab as st
    cfg = SimpleNamespace(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0],
                          level=2.0, burst_ms=100, rec_freq=1000.0, max_power=15.0, load=8.0,
                          overdrive=20, averages=1, load_note="")
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.CH = [dict(p, vmax=1e4) for p in st.SimStep.CH]      # never clips: 100x is real
    dev.should_stop = lambda: False
    drives = []
    orig = dev.arbitrary
    dev.arbitrary = lambda buf, fa, a: (drives.append(a), orig(buf, fa, a))[1]
    with pytest.raises(RuntimeError, match="more than twice the power limit"):
        w._recovery(dev)
    # the gain probe, the steps up to the power limit and one burst of +6 dB
    vin_lim = math.sqrt(2 * cfg.max_power * cfg.load) / 20.0
    assert drives[0] == st.PROBE_VPK
    assert drives[-1] == pytest.approx(2 * vin_lim, rel=0.03)
    assert all(a <= vin_lim * 1.03 for a in drives[:-1])
    assert cfg.gen_limit * 1.0 >= vin_lim * 10 ** (cfg.overdrive / 20)   # the generator allows it


# --------------------------------------------------------------------------- SEQ4-4
def test_sequence_marks_a_warning_in_the_summary_check(app, win):
    """SEQ4-4: the square-wave summary says '⚠ still ringing at the next edge' while the
    status says 'Done'; the step must be 'check', not 'done'."""
    import sequence_tab
    s = win.seq
    got = []
    old = (s._queue, s._i, s._stopping, s._active, s._t_step, win.step.summary.text())
    try:
        s._queue = [sequence_tab.STEPS[5]]                 # square wave
        s._i = 0
        s._stopping = False
        s._active = False
        s._t_step = time.monotonic()
        s._record = lambda step, state, *a, **k: got.append(state)
        win.step.status.setText("Done")
        win.step.summary.setText(
            "CH1 &nbsp;1 V pk<br>&nbsp;&nbsp;<span style='color:#d62728'>⚠ still ringing at "
            "the next edge (40 % of the step)</span>")
        assert sequence_tab.result_warning(win.step, ("summary",))
        s._poll_step()
        assert got == ["check"]

        # a clean summary stays 'done'
        win.step.summary.setText("CH1 &nbsp;1 V pk<br>&nbsp;&nbsp;no ringing")
        assert not sequence_tab.result_warning(win.step, ("summary",))
        s._i = 0
        s._record = lambda step, state, *a, **k: got.append(state)
        s._poll_step()
        assert got == ["check", "done"]
    finally:
        s._queue, s._i, s._stopping, s._active, s._t_step, summary = old
        s.__dict__.pop("_record", None)                 # restore the class method
        win.step.summary.setText(summary)


def test_result_warning_reads_the_gain_note(app, win):
    """The gain test keeps 'opposite polarity' and '> 1 dB' in its note label."""
    import sequence_tab
    win.amp.note.setText("At 1 kHz into 8 Ω. Gain is output over input.\n"
                         "⚠ The channels have opposite polarity: check the wiring.")
    assert sequence_tab.result_warning(win.amp, ("note",))
    win.amp.note.setText("At 1 kHz into 8 Ω. Gain is output over input.")
    assert not sequence_tab.result_warning(win.amp, ("note",))


# --------------------------------------------------------------------------- SEQ4-5
def test_xy_reports_the_generator_limited_power(app):
    """SEQ4-5: 1 W requested, the generator limit gave 0.06 W: the status, key and summary
    said only 'Done' / '1 W' and the sequence counted the step done."""
    import sequence_tab
    import xy_tab
    tab = xy_tab.XYTab()
    tab.setup = FakeSetup(gen=0.05)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.averages.setValue(1)
    tab.mode.setCurrentIndex(0)
    tab.freq.setText("1k")
    tab.power.setValue(1.0)
    tab.start()
    wait_tab(app, tab)
    st = tab.status.text()
    assert "⚠ generator limit" in st
    assert "instead of 1 W" in st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)
    assert tab.result["power_achieved"] < 0.1
    assert "⚠ generator limit" in tab.summary.text()
    assert "instead of 1 W" in tab.summary.text()
    assert "of 1 W" in tab.key.text()


# --------------------------------------------------------------------------- SEQ4-6
def test_gain_test_first_level_steps_up_under_the_power_check(app):
    """SEQ4-6: a 5 V rms First level was applied at once; x20 into 8 Ω gave 578 W and
    clipped inputs before the stop. It now starts at 10 mV and checks the next step."""
    import amp_tab
    import sequence_tab
    tab = amp_tab.AmpTab()
    tab.simulate.setChecked(True)
    tab.freq.setText("1k")
    tab.level.setValue(5.0)
    tab.at_1w.setChecked(False)
    tab.start()
    wait_tab(app, tab)
    st = tab.status.text()
    assert st.startswith("Stopped") and "above the limit" in st
    assert sequence_tab.step_halts(st)
    assert tab.results
    assert all(max(r["power"]) <= tab.max_power_w() * 1.05 for r in tab.results)
    assert max(max(r["power"]) for r in tab.results) < 10.0      # far from 578 W
    assert tab.results[-1]["vin"] < 1.0                          # 5 V was never applied


# --------------------------------------------------------------------------- SEQ4-7
def test_tone_off_and_stop_gen_ramp_the_generator_down(app, monkeypatch):
    """SEQ4-7: the oscillation check's set_amplitude(0) and _stop_gen stepped the tone off
    at once, bypassing the Amplifier tab's ramp-down."""
    import step_tab as st
    calls = []
    monkeypatch.setattr(st, "ramp_down", lambda gen: calls.append(gen))

    class Gen:
        is_running = True

        def stop(self):
            self.is_running = False         # read back since R27-02

    class Dev:
        def __init__(self):
            self.gen = Gen()
            self.amp = 1.0

        def set_amplitude(self, a):
            self.amp = a

    w = st.StepWorker(SimpleNamespace(simulate=True, channels=[0]))
    dev = Dev()
    w._tone_off(dev)
    assert calls == [dev.gen] and dev.amp == 0.0

    drv = st.StepHS3.__new__(st.StepHS3)         # no instrument is opened
    drv.gen = Gen()
    drv._stop_gen()
    assert calls[-1] is drv.gen


# --------------------------------------------------------------------------- SEQ4-8
def test_distortion_channel_change_while_stopped_clears_the_display(app):
    """SEQ4-8: after a run, switching CH1 -> CH2 left the CH1 tiles on screen and no
    channel was named anywhere."""
    import diana.distortion_tab as dt
    tab = dt.DistortionTab()
    tab.simulate.setChecked(True)
    tab.N.setCurrentText("4096")
    tab.K.setValue(3)
    tab.captures.setValue(2)
    tab.start()
    wait_tab(app, tab)
    assert tab.latest is not None
    assert "CH1" in tab.details.text()
    tab.channel.setCurrentIndex(1)
    app.processEvents()
    assert tab.details.text().startswith("previous run: CH1")
    assert tab.tiles["thd"][0].text() == "–"                 # the old run is cleared

    # the reference mode is part of the run too
    tab.reference.setChecked(True)
    app.processEvents()
    assert tab.details.text().startswith("previous run: CH1")


# --------------------------------------------------------------------------- SEQ4-9
def test_clearing_a_reference_rebuilds_the_key(app):
    """SEQ4-9: with a result of another mode on screen, clearing the shown reference left
    its legend entry in the key."""
    import step_tab
    tab = step_tab.StepTab()
    tab.result = {"mode": 2, "f": 1000.0}          # recovery result, another mode shown
    tab.mode.setCurrentIndex(1)
    tab.ref_slots[0].set_data({"name": "Osc 1k", "result": {"mode": 1, "chans": {}}})
    assert "Ref 1" in tab.key.text()
    tab.ref_slots[0].clear()
    assert tab.key.text().strip() == ""


# --------------------------------------------------------------------------- SEQ4-10
def test_xy_reference_shows_its_settings_and_other_wiring_is_not_drawn(app):
    """SEQ4-10: a kept reference from the other wiring mode was drawn and labelled only
    'reference'."""
    import pyqtgraph as pg
    from PySide6.QtCore import Qt
    import xy_tab

    def dashed_ref_curves(tab):
        n = 0
        for _plot, item in tab.items:
            if isinstance(item, pg.PlotDataItem):
                pen = item.opts.get("pen")
                if pen is not None and pen.style() == Qt.DashLine \
                        and len(item.getData()[0]) > 2:      # not the identity line
                    n += 1
        return n

    tab = xy_tab.XYTab()
    tab.setup = FakeSetup()
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.averages.setValue(1)
    tab.freq.setText("1k")
    tab.mode.setCurrentIndex(0)
    tab.power.setValue(1.0)
    tab.start()
    wait_tab(app, tab)
    tab._toggle_reference()
    assert tab.reference is not None and tab.reference["mode"] == 0

    # same mode at another power: the reference is drawn and the key names it
    tab.power.setValue(2.0)
    tab.start()
    wait_tab(app, tab)
    assert dashed_ref_curves(tab) >= 2
    key = tab.key.text()
    assert "reference:" in key and "Input (CH1) and output (CH2)" in key and "1 kHz" in key

    # other wiring mode: not drawn, and the key says so
    tab.mode.setCurrentIndex(1)
    tab.start()
    wait_tab(app, tab)
    assert dashed_ref_curves(tab) == 0
    key = tab.key.text()
    assert "reference: Input (CH1) and output (CH2)" in key
    assert "other wiring: not shown" in key
