"""Fixes from the ninth review, Sequence / Distortion / DiAna engine: a gain test that saw
almost no output never lets the Bode step run at the generator limit (AMP9-1), a failed
thump recording says so in the status line (AMP9-4), a previous Distortion worker's late
signals do not touch a new run (AMP9-7), and band_rms weights the Nyquist bin once (DSP9-5).

Fake tabs and workers, or Simulate: the HS3 is never opened; Documents goes to a temporary
folder."""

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


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """Documents in a temporary folder, no message box ever shown (critical ones counted)."""
    import settings_store
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path / "docs"))
    shown = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, _n=name, **k: shown.append((_n, a[2] if len(a) > 2 else ""))
            or QMessageBox.Ok))
    return shown


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return False


class _Setup:
    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return 15.0

    def dut_name(self):
        return "Test amp"

    def dut_notes(self):
        return ""

    def rated_w(self):
        return 10.0

    def mains_hz(self):
        return 50.0

    def gen_limit_vpk(self):
        return 12.0


class _FakeTabs:
    def setCurrentWidget(self, w):
        pass


class _FakeSB:
    def showMessage(self, *a):
        pass


def _main(**tabs):
    return SimpleNamespace(tabs=_FakeTabs(), statusBar=lambda: _FakeSB(),
                           _measuring_tabs=lambda: [], **tabs)


# --------------------------------------------------------------------------- AMP9-1
def _gain_tab(status, gain):
    from PySide6.QtWidgets import QCheckBox, QLabel, QTableWidget, QTableWidgetItem, QWidget

    class GainTab(QWidget):
        """The Amplifier tab's gain test: ends with `status` and a measured gain `gain`."""

        def __init__(self):
            super().__init__()
            self.simulate = QCheckBox(self)
            self.at_1w = QCheckBox(self)
            self.status = QLabel("Ready", self)
            self.note = QLabel("", self)
            self.table = QTableWidget(1, 1, self)
            self.results = []
            self.started = 0
            self._left = 0

        def start(self):
            self.started += 1
            self.results = [dict(gain=[gain, gain])]
            self.table.setItem(0, 0, QTableWidgetItem(f"{gain:g}"))
            self.status.setText(status)
            self._left = 1                       # running once, for _next's check

        def is_running(self):
            if self._left:
                self._left -= 1
                return True
            return False
    return GainTab()


class _BodeTab:
    def __init__(self):
        from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QLabel
        self.simulate = QCheckBox()
        self.mode = QComboBox()
        self.mode.addItems(["Transfer", "Stereo: CH1 and CH2 vs generator"])
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setDecimals(3)
        self.amplitude.setRange(0.01, 12.0)              # the generator limit
        self.amplitude.setValue(1.0)
        self.status = QLabel("Ready")
        self.levels = []                                 # every amplitude the step set
        self.amplitude.valueChanged.connect(self.levels.append)
        self.started = 0
        self.swept_at = []                               # the amplitude of each sweep
        self._left = 0

    def start_sweep(self):
        self.started += 1
        self.swept_at.append(self.amplitude.value())
        self.status.setText("Done")
        self._left = 1

    def is_running(self):
        if self._left:
            self._left -= 1
            return True
        return False


def _run_gain_then_bode(app, tmp_path, status, gain):
    import sequence_tab as st
    amp, bode = _gain_tab(status, gain), _BodeTab()
    s = st.SequenceTab(_main(amp=amp, bode=bode))
    s._write_report = lambda: None
    s.setup = _Setup()
    s.folder = str(tmp_path)
    s._sim, s._test_power, s._gain = False, 1.0, None
    s._active, s._stopping, s._group = True, False, "stereo"
    s._queue, s._i, s._records, s._restore = [st.STEPS[0], st.STEPS[1]], 0, [], []
    s._next()
    assert pump(app, 10, lambda: not s._active), "the sequence did not end"
    return s, amp, bode


def test_amp9_1_hardly_any_signal_halts_the_sequence(app):
    """The gain test's new stop for a dead output halts the sequence (not just 'check')."""
    from sequence_tab import step_halts, step_ok
    st_text = ("Hardly any signal at the output (gain 0.02 at the probe level): is the "
               "amplifier on (not on standby), with the volume up? Check the wiring.")
    assert step_halts(st_text) and not step_ok(st_text)


def test_amp9_1_sequence_stops_after_a_dead_gain_test(app, tmp_path):
    s, amp, bode = _run_gain_then_bode(
        app, tmp_path, "Hardly any signal at the output (gain 0.02 at the probe level): is "
        "the amplifier on (not on standby), with the volume up? Check the wiring.", 0.02)
    try:
        assert amp.started == 1
        assert [r["state"] for r in s._records] == ["check"]
        assert bode.started == 0 and bode.levels == [] and bode.swept_at == []
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


def test_amp9_1_bode_refuses_a_gain_below_min_gain(app, tmp_path):
    """The old benign gain status ('Not measured at 1 W', a 'check') with a noise gain of
    0.02: the Bode step was configured at min(200, 12) = 12 V pk and started. Now it fails,
    the sequence stops, and the Bode amplitude is never set."""
    s, amp, bode = _run_gain_then_bode(
        app, tmp_path, "Not measured at 1 W: needs 200 V pk from the generator, above the "
        "limit of 12 V pk.", 0.02)
    try:
        assert bode.swept_at == [] and 12.0 not in bode.levels      # never at the limit
        assert bode.started == 0
        assert bode.levels == [] and bode.amplitude.value() == pytest.approx(1.0)
        assert [r["state"] for r in s._records] == ["check", "failed"]
        msg = s._records[-1]["status"].lower()
        assert "hardly any signal" in msg and "0.02" in msg
        assert s._restore == [] and not bode.simulate.isChecked()
        assert s.status.text().startswith("Stopped")
    finally:
        s._poll.stop()
        s.deleteLater()


@pytest.mark.parametrize("gain, refused", [(0.02, True), (0.0999, True), (float("nan"), True),
                                           (0.1, False), (20.0, False)])
def test_amp9_1_configure_bode_gain_bound(app, gain, refused):
    import power_tab
    import sequence_tab as st
    bode = _BodeTab()
    s = st.SequenceTab(_main(bode=bode))
    try:
        s.setup = _Setup()
        s._sim, s._test_power, s._gain = False, 1.0, gain
        assert power_tab.MIN_GAIN == 0.1
        if refused:
            with pytest.raises(RuntimeError, match="hardly any signal"):
                s._configure("bode", bode)
            assert bode.levels == []
        else:
            note = s._configure("bode", bode)
            assert bode.levels and "generator" in note
        s._restore_settings()
    finally:
        s.deleteLater()


# --------------------------------------------------------------------------- AMP9-4
def test_amp9_4_failed_thump_recording_says_so(app, monkeypatch, _isolated):
    import sequence_tab as st

    def bad_acquire(self, fs, n):
        time.sleep(0.05)
        raise RuntimeError("USB transfer failed")

    monkeypatch.setattr(st.SimThump, "acquire", bad_acquire)
    s = st.SequenceTab(_main())
    try:
        s.simulate.setChecked(True)
        s.record_thump()
        assert s.thump_worker is not None
        s.thump_worker.wait(5000)
        assert pump(app, 5, lambda: s.start_btn.isEnabled())
        pump(app, 0.1, lambda: False)
        text = s.status.text()
        assert text.startswith("Thump recording failed:"), text
        assert "USB transfer failed" in text
        assert "switch the amplifier on" not in text and "Simulating" not in text
        assert [n for n, _ in _isolated] == ["critical"]
        # the buttons are back
        assert not s.is_running()
        assert s.start_btn.isEnabled() and s.thump_btn.isEnabled()
        assert not s.stop_btn.isEnabled()
        assert s.thump is None
    finally:
        s.deleteLater()


# --------------------------------------------------------------------------- AMP9-7
def test_amp9_7_old_distortion_worker_signals_are_ignored(app, monkeypatch, _isolated):
    from PySide6.QtCore import QObject, Signal
    from diana import distortion_tab as dt
    from scope_tab import DeviceGuard

    class FakeWorker(QObject):
        update = Signal(object)
        status = Signal(str)
        failed = Signal(str)
        finished = Signal()

        def __init__(self, settings, simulate, sim_device=None):
            super().__init__()
            self.running = False

        def start(self):
            self.running = True

        def isRunning(self):
            return self.running

        def stop(self):
            self.running = False

        def wait(self, ms=0):
            return True

        def set_settings(self, s):
            pass

        def request_reset(self):
            pass

    monkeypatch.setattr(dt, "DianaWorker", FakeWorker)
    guard = DeviceGuard()
    tab = dt.DistortionTab(busy=guard)
    try:
        tab.simulate.setChecked(False)              # hardware mode: takes the guard
        tab.start()
        a = tab.worker
        assert a.running and guard.owner == dt.OWNER
        a.running = False                           # run() returned; `finished` still queued
        tab.start()                                 # a new Start in that event-loop turn
        b = tab.worker
        assert b is not a and b.running and guard.owner == dt.OWNER
        tab.status.setText("new run: measuring")

        # the old worker's late signals
        a.status.emit("Stopped")
        a.update.emit("old result")
        a.failed.emit("old error")
        a.finished.emit()
        assert guard.owner == dt.OWNER and tab._holding    # the new run keeps the HS3
        assert tab.stop_btn.isEnabled() and not tab.start_btn.isEnabled()
        assert tab.status.text() == "new run: measuring"
        assert tab.latest is None
        assert _isolated == []                     # no error box for the old run

        # the current worker's signals still count
        b.status.emit("dev: measuring")
        assert tab.status.text() == "dev: measuring"
        b.running = False
        b.finished.emit()
        assert guard.owner is None and not tab._holding
        assert tab.start_btn.isEnabled() and not tab.stop_btn.isEnabled()
    finally:
        tab.timer.stop()
        tab.deleteLater()


# --------------------------------------------------------------------------- DSP9-5
@pytest.mark.parametrize("N", [4096, 4095])
def test_dsp9_5_coherent_band_rms_weights_nyquist_once(N):
    """Band at (or above) Nyquist = the whole band: thdn_band must equal the plain rms.
    With a Nyquist tone the even-N record read sqrt(2) too high."""
    from diana import engine as E
    fs, M, B = 48828.125, 101, 0.01
    n = np.arange(N)
    x = np.cos(2 * np.pi * M * n / N) + B * (-1.0) ** n \
        + 1e-4 * np.random.default_rng(1).standard_normal(N)
    for band in (0.5 * fs, fs):
        cap = E.analyse_coherent(x, M, K=3, fs=fs, band=band)
        assert cap.thdn_band == pytest.approx(cap.thdn, rel=1e-9)
        assert cap.noise_band == pytest.approx(cap.noise, rel=1e-9)
    if N % 2 == 0:
        assert cap.thdn == pytest.approx(math.sqrt(2) * math.hypot(B, 1e-4), rel=0.05)


@pytest.mark.parametrize("N", [4096, 4095])
def test_dsp9_5_windowed_band_rms_weights_nyquist_once(N):
    """Path B (window): a full band equals the window-weighted rms (Parseval)."""
    from diana import engine as E
    fs, B = 48828.125, 0.01
    w = 2 * math.pi * 101.37 / N
    n = np.arange(N)
    x = np.cos(w * n) + 1e-3 * np.cos(2 * w * n) + B * (-1.0) ** n \
        + 1e-4 * np.random.default_rng(2).standard_normal(N)
    cap = E.analyse(x, w=w, K=3, fs=fs, band=fs)
    assert cap.thdn_band == pytest.approx(cap.thdn, rel=1e-9)
    assert cap.noise_band == pytest.approx(cap.noise, rel=1e-9)
