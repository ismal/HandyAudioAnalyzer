"""Fourth review (2026-12), FFT and THD vs power findings FFT4-1 … FFT4-7.

Simulation only: nothing here opens the HS3. Each test fails on the code before its fix.
Run: python -m pytest -q tests/test_review4_fft.py
"""
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import power_tab  # noqa: E402
import thd_tab  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def msgs(monkeypatch):
    """No modal box in an offscreen run: record the texts instead."""
    from PySide6.QtWidgets import QMessageBox
    out = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: out.append(a[2])))
    return out


def _wait(app, cond, timeout=90):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


def _first_run(app, tab, n_avg=2):
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(n_avg)
    tab.start(False)
    _wait(app, lambda: tab.last is not None and not tab._running())
    return tab.last


# --------------------------------------------------------------------------- FFT4-1
def test_fft4_1_refused_start_keeps_the_previous_result(app, msgs):
    """The previous result is dropped only after the busy check, not before it."""
    tab = thd_tab.ThdTab()
    old = _first_run(app, tab)

    class Busy:
        owner = "Bode"

        def try_acquire(self, owner):
            return False

        def release(self, owner):
            pass

    tab.simulate.setChecked(False)
    tab.busy = Busy()
    tab.start(False)
    assert tab.last is old
    assert tab.export_btn.isEnabled()
    assert tab.table.rowCount() > 0


def test_fft4_1_failed_run_leaves_nothing_old(app, msgs):
    """A failed run (THD+N band below the external fundamental) used to leave the previous
    tiles, table, spectrum and an enabled Export CSV on screen."""
    tab = thd_tab.ThdTab()
    tab.channel.setCurrentText("CH1")
    _first_run(app, tab)
    assert tab.export_btn.isEnabled() and tab.table.rowCount() > 0

    # external signal at 997 Hz with a 500 Hz band: check_band() rejects the result
    tab.source.setCurrentIndex(1)
    tab.hint.setText("")
    tab.bandwidth.setText("500")
    tab.band_low.setText("")
    tab.start(False)
    _wait(app, lambda: not tab._running())

    assert tab.last is None
    assert not tab.export_btn.isEnabled()
    assert tab.table.rowCount() == 0
    assert tab.tiles["thd"][0].text() == "–"
    assert not tab.ref_slots[0].store_btn.isEnabled()
    assert "Used:" not in tab.acq_label.text()
    assert msgs and "Error" in tab.status.text()


def test_fft4_1_stop_before_the_first_result_leaves_nothing_old(app, msgs):
    tab = thd_tab.ThdTab()
    _first_run(app, tab, n_avg=1)
    assert tab.last is not None

    tab.n_avg.setValue(2)                       # a new run that is stopped at once
    tab.start(False)
    tab.stop()
    _wait(app, lambda: not tab._running())
    assert tab.last is None
    assert not tab.export_btn.isEnabled()
    assert tab.table.rowCount() == 0
    assert tab.tiles["thd"][0].text() == "–"


# --------------------------------------------------------------------------- FFT4-2
class SineAtRange:
    """HS3-like ranges, truncated at 60 V so a 60 V pk sine sits at full scale. The device
    clips a capture at the range that is set when it is taken."""
    ranges = [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 60]

    def __init__(self, amp, f=997.0):
        self.amp, self.f = amp, f
        self.range, self.fs, self.n = 0.8, 100e3, 16384
        self.cap_ranges = []

    def set_range(self, v, ch):
        self.range = min(r for r in self.ranges if r >= v * 0.9999)
        return self.range

    def capture(self, should_stop=None):
        self.cap_ranges.append(self.range)
        t = np.arange(self.n) / self.fs
        x = self.amp * np.sin(2 * np.pi * self.f * t + 0.3)
        return [np.clip(x, -self.range, self.range) for _ in range(2)]


def test_fft4_2_result_is_taken_at_the_final_range(app):
    """The sixth auto-range pass raised 40 V to 60 V; its capture (taken at 40 V) was used
    and read 38.06 V rms / 181 W for a 60 V pk sine, with clip = False."""
    cfg = SimpleNamespace(channels=[0, 1], n_avg=1, n_harm=10, bandwidth=20e3, load=8.0)
    dev = SineAtRange(60.0)
    w = power_tab.PowerSweepWorker(cfg)
    p = w._measure(dev, 997.0, dev.fs, [0.8, 0.8], 0.1)

    assert dev.cap_ranges[-1] == 60.0           # the analysed capture is at the final range
    assert p["range"] == [60.0, 60.0]
    assert p["v1"][0] == pytest.approx(60 / math.sqrt(2), rel=1e-3)
    assert p["power"][0] == pytest.approx(225.0, rel=3e-3)
    assert p["clip"] == [True, True]            # 60 V pk at the 60 V (top) range


# --------------------------------------------------------------------------- FFT4-3
def test_fft4_3_stop_during_open_retry_reads_stopped(app, monkeypatch):
    """Stop during the instrument-open retry was reported as 'Could not open a TiePie …'."""
    class DeviceList:
        def update(self):
            pass

        def __iter__(self):
            return iter(())

    fake = SimpleNamespace(device_list=DeviceList(), DEVICETYPE_OSCILLOSCOPE=1,
                           DEVICETYPE_GENERATOR=2)
    monkeypatch.setitem(sys.modules, "libtiepie", fake)
    cfg = SimpleNamespace(simulate=False, channels=[0], coupling_ac=False, open_timeout=10.0)
    w = thd_tab.ThdWorker(cfg)
    status, failed = [], []
    w.status.connect(status.append)
    w.failed.connect(failed.append)
    w.stop()                                    # the user pressed Stop during the retry
    w.run()
    assert failed == []
    assert status and status[-1] == "Stopped"


# --------------------------------------------------------------------------- FFT4-4
def test_fft4_4_zero_manual_sample_rate_is_refused(app):
    tab = thd_tab.ThdTab()
    tab.auto_acq.setChecked(False)
    tab.fs_edit.setText("0")
    tab._update_preview()                       # used to divide by zero
    assert tab.acq_label.text() == "Invalid sample rate"
    with pytest.raises(ValueError, match="sample rate"):
        tab._read_settings(False)


def test_fft4_4_zero_fundamental_hint_is_empty(app):
    tab = thd_tab.ThdTab()
    tab.source.setCurrentIndex(1)
    tab.hint.setText("0")
    tab.auto_acq.setChecked(True)
    tab._update_preview()
    assert tab._preview_f0() is None            # 0 Hz used to give fs = 0
    assert tab._read_settings(False).hint is None


# --------------------------------------------------------------------------- FFT4-5
def test_fft4_5_late_result_keeps_the_stopped_status(app, msgs):
    tab = thd_tab.ThdTab()
    d = _first_run(app, tab, n_avg=1)
    tab._stopping = True                        # Stop pressed; a result is still queued
    tab.status.setText("Stopping…")
    tab._on_result(d)
    assert tab.status.text() == "Stopping…"


# --------------------------------------------------------------------------- FFT4-6
def test_fft4_6_manual_preview_uses_the_instrument_max_rate(app):
    tab = thd_tab.ThdTab()
    tab.auto_acq.setChecked(False)
    tab.resolution.setCurrentText("16")
    tab.freq.setText("1k")
    tab.fs_edit.setText("1M")                   # 16 bit reaches 195.3125 kSa/s only
    tab._update_preview()
    text = tab.acq_label.text()
    assert "up to H97" in text and "H500" not in text


# --------------------------------------------------------------------------- FFT4-7
def test_fft4_7_cursor_buttons_follow_the_channel_combo(app):
    tab = thd_tab.ThdTab()
    assert tab.channel.currentText() == "CH1"
    assert tab.ycur_btns[0].isEnabled() and not tab.ycur_btns[1].isEnabled()

    tab.channel.setCurrentText("CH2")
    app.processEvents()
    assert not tab.ycur_btns[0].isEnabled() and tab.ycur_btns[1].isEnabled()
