"""Fifth review (2026-12), XY finding XY5-1: "Both outputs" with one dead channel passed
the gain check through the live channel, then the self-referenced transfer of the dead
channel was zero and metrics() raised ZeroDivisionError, losing the whole run.

Simulation only: nothing here opens the HS3. Each test fails on the code before the fix."""
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class FakeSetup:
    def __init__(self, gen=12.0, load=8.0, maxp=15.0):
        self._gen, self._load, self._maxp = gen, load, maxp

    def load_ohm(self):
        return self._load

    def max_power_w(self):
        return self._maxp

    def gen_limit_vpk(self):
        return self._gen


def _tab(app, mode):
    import xy_tab
    tab = xy_tab.XYTab()
    tab.setup = FakeSetup()
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.averages.setValue(1)
    tab.mode.setCurrentIndex(mode)
    tab.freq.setText("1k")
    tab.power.setValue(1.0)
    return tab


def _wait(app, cond, timeout=60):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


def test_xy5_1_zero_transfer_is_a_value_error():
    import xy_analysis as xa
    tr = xa.transfer(None, np.zeros(256), self_ref=True)
    with pytest.raises(ValueError, match="no signal"):
        xa.metrics(tr)


def test_xy5_1_both_outputs_one_dead_channel_keeps_the_other(app, monkeypatch):
    import sequence_tab
    import xy_tab
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: shown.append(a[2])))
    orig = xy_tab.SimXY.amplifier.__func__

    def amplifier(cls, x, ch):
        return np.zeros_like(x) if ch == 1 else orig(cls, x, ch)   # CH2: no output at all

    monkeypatch.setattr(xy_tab.SimXY, "amplifier", classmethod(amplifier))
    tab = _tab(app, 1)
    tab.start()
    _wait(app, lambda: not tab.is_running())
    assert not shown, shown
    r = tab.result
    assert r is not None
    assert sorted(r["chans"]) == [0] and r["dead"] == [1]        # CH1 still measured
    st = tab.status.text()
    assert "⚠ Hardly any signal at CH2" in st
    # as the amplifier gain test: a missing output is a fault the sequence stops on
    assert not sequence_tab.step_ok(st) and sequence_tab.step_halts(st)
    summ = tab.summary.text()
    assert "CH2" in summ and "hardly any signal" in summ and "not measured" in summ
    assert "CH1" in summ and "peak" in summ
    tab.close()


def test_xy5_1_input_mode_dead_ch1_is_refused_by_name(app, monkeypatch):
    import xy_tab
    from PySide6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: shown.append(a[2])))
    orig = xy_tab.SimXY._channel

    def channel(self, ch, fs, n, t0):
        if self.cfg.mode == 0 and ch == 0:
            return np.zeros(n)                    # generator unplugged from CH1
        return orig(self, ch, fs, n, t0)

    monkeypatch.setattr(xy_tab.SimXY, "_channel", channel)
    tab = _tab(app, 0)
    tab.start()
    _wait(app, lambda: not tab.is_running())
    assert tab.result is None
    assert "Hardly any signal at CH1" in tab.status.text()
    assert shown and "Hardly any signal at CH1" in shown[0]
    tab.close()
