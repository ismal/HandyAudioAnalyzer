"""THD vs frequency: the empty plot shows the sweep's frequencies, and every measurement of
the levelling reports in the status line (at 20 Hz one takes 10-20 s on the HS3)."""
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                        # noqa: E402
from PySide6.QtWidgets import QApplication                           # noqa: E402

import freq_tab                                                      # noqa: E402
import power_tab                                                     # noqa: E402
from si_units import fmt_freq                                        # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time."""
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(power_tab.time, "sleep", lambda s: None)


def _xrange(tab):
    return [10 ** v for v in tab.plot.getViewBox().viewRange()[0]]


def test_empty_plot_shows_start_to_stop(app):
    tab = freq_tab.FreqTab()
    x0, x1 = _xrange(tab)
    assert 15 < x0 < 20 and 20e3 < x1 < 27e3            # 20 Hz ... 20 kHz, not 1 ... 10 Hz
    tab.fstart.setText("100")
    tab.fstop.setText("5k")
    tab.fstart.editingFinished.emit()
    x0, x1 = _xrange(tab)
    assert 85 < x0 < 100 and 5e3 < x1 < 6e3
    assert tab.plot.getAxis("left").labelText == "Distortion"


def test_status_reports_each_levelling_step(app):
    tab = freq_tab.FreqTab()
    tab.fstart.setText("20")
    tab.fstop.setText("100")
    tab.simulate.setChecked(True)
    msgs = []
    tab.start()
    tab.worker.status.connect(msgs.append)
    t0 = time.time()
    while tab.is_running() and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    # the first point is no longer at 20.4 Hz: its H5 took in the 100 Hz hum (review DS19-2)
    first = [m for m in msgs if m.startswith(f"{fmt_freq(tab.cfg.freqs[0])} (1 of ")]
    assert any("gain at a small level: measuring" in m for m in first), msgs[:6]
    assert any("levelling to 1 W, step 1: measuring" in m for m in first)
    assert any("levelling to 1 W, step 1: CH1 " in m for m in first)
    assert tab.progress.text().endswith("frequencies")
    x0, x1 = _xrange(tab)                               # the sweep keeps its frequency range
    assert x0 < 20.4 and x1 > tab.points[-1]["freq"]
    assert math.isfinite(tab.points[0]["thd"][0])
