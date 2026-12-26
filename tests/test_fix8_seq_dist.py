"""Fixes from the eighth review, Sequence and Distortion (AMP8-4 ... AMP8-8): a single IMD
step keeps its report content, the Bode level raised by the amplitude box is reported, the
wiring dialog re-checks a stop, typed Distortion capture counts reach a running worker only
when finished, and a lowered generator limit reaches it while a text field is invalid.

Fake tabs and workers only: no thread is started and the HS3 is never opened.
"""

import math
import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _seq():
    import sequence_tab as st
    return st, st.SequenceTab(SimpleNamespace(statusBar=lambda: SimpleNamespace(
        showMessage=lambda *a: None)))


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

    def gen_limit_vpk(self):
        return 12.0

    def mains_hz(self):
        return 50.0


class _FakeWorker:
    def __init__(self):
        self.sent = []

    def set_settings(self, s):
        self.sent.append(s)


# --------------------------------------------------------------------------- AMP8-4
def test_amp8_4_single_imd_step_keeps_its_report_content(app, tmp_path):
    st, seq = _seq()
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QWidget
    seq.folder = str(tmp_path)
    seq.setup = _Setup()
    step = next(s for s in st.STEPS if s[0] == "imd")
    try:
        class ImdLike(QWidget):
            def __init__(self, last):
                super().__init__()
                self.table = QTableWidget(1, 1, self)
                self.table.setItem(0, 0, QTableWidgetItem("IMD 0.01 %"))
                self.last = last
                self.points = []              # no sweep: a single measurement

        tab = ImdLike({"imd": 1e-4})
        seq._record(step, "done", "Done", 1.0, tab)
        rec = seq._records[-1]
        assert "IMD 0.01 %" in rec["html"]
        assert rec["image"] and (tmp_path / rec["image"]).is_file()
        assert rec["csv"] and (tmp_path / rec["csv"]).is_file()
        tab.deleteLater()

        # no result at all: still nothing from the old table (AMP7-10)
        tab = ImdLike(None)
        seq._record(step, "done", "Done", 1.0, tab)
        rec = seq._records[-1]
        assert rec["html"] == "" and rec["image"] is None and rec["csv"] is None
        tab.deleteLater()
    finally:
        seq.deleteLater()


# --------------------------------------------------------------------------- AMP8-7
def _fake_bode():
    from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox

    class FakeBode:
        def __init__(self):
            self.simulate = QCheckBox()
            self.mode = QComboBox()
            self.mode.addItems(["Transfer", "Stereo"])
            self.amplitude = QDoubleSpinBox()
            self.amplitude.setDecimals(3)
            self.amplitude.setRange(0.01, 12.0)
            self.amplitude.setValue(1.0)
    return FakeBode()


@pytest.mark.parametrize("P,gain", [(0.005, 40.0), (1.0, 1000.0)])    # 6 W of 15 W
def test_amp8_7_bode_level_raised_by_the_amplitude_box_is_noted(app, P, gain):
    st, seq = _seq()
    try:
        seq.setup = _Setup()
        seq._sim, seq._test_power, seq._gain = True, P, gain
        b = _fake_bode()
        vin = math.sqrt(2 * P * 8.0) / gain
        assert vin < 0.01
        note = seq._configure("bode", b)
        assert b.amplitude.value() == pytest.approx(0.01)
        assert note.startswith("⚠") and "0.01 V pk" in note
        p_real = (0.01 * gain) ** 2 / 16.0
        assert st.fmt_w(p_real) in note
        seq._restore_settings()
    finally:
        seq.deleteLater()


def test_amp8_7_bode_level_set_exactly_has_no_warning(app):
    st, seq = _seq()
    try:
        seq.setup = _Setup()
        seq._sim, seq._test_power, seq._gain = True, 1.0, 20.0
        b = _fake_bode()
        note = seq._configure("bode", b)          # 0.2 V pk, settable
        assert not note.startswith("⚠") and note.startswith("generator 0.2 V pk")
        seq._restore_settings()
    finally:
        seq.deleteLater()


# --------------------------------------------------------------------------- AMP8-8
@pytest.mark.parametrize("finished", [False, True])
def test_amp8_8_stop_while_wiring_dialog_open_starts_nothing(app, finished):
    st, seq = _seq()
    started, finished_calls = [], []

    class FakeTab:
        status = SimpleNamespace(text=lambda: "")

        def start(self):
            started.append(1)

        def is_running(self):
            return False

    seq.main = SimpleNamespace(
        statusBar=lambda: SimpleNamespace(showMessage=lambda *a: None),
        _measuring_tabs=lambda: [],
        tabs=SimpleNamespace(setCurrentWidget=lambda w: None), square=FakeTab())
    seq._finish = lambda: finished_calls.append(1)
    seq._configure_step = lambda key, tab: ""
    step = next(s for s in st.STEPS if s[0] == "square")
    seq._queue, seq._i, seq._group = [step], 0, None
    seq._records = []
    seq._active, seq._stopping = True, False

    def ask(*a):
        seq._stopping = True                       # Stop (F12 / button) while the box is open
        if finished:
            seq._active = False                    # ... and the queued _next already finished
        return "continue"

    seq._ask_wiring = ask
    try:
        seq._next()
        assert started == []
        assert finished_calls == ([] if finished else [1])
    finally:
        seq.deleteLater()


# --------------------------------------------------------------------------- AMP8-5
def test_amp8_5_typed_capture_count_reaches_worker_only_when_finished(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from diana import distortion_tab as dt
    tab = dt.DistortionTab()
    try:
        for w in (tab.amp, tab.K, tab.captures):
            assert not w.keyboardTracking()
        fw = _FakeWorker()
        tab.worker = fw
        tab.is_running = lambda: True
        tab.captures.lineEdit().selectAll()
        QTest.keyClicks(tab.captures, "500")
        app.processEvents()
        assert all(s.captures not in (5, 50) for s in fw.sent)
        QTest.keyClick(tab.captures, Qt.Key_Return)
        app.processEvents()
        assert fw.sent and fw.sent[-1].captures == 500
        tab.captures.setValue(7)                  # arrows / programmatic changes: at once
        assert fw.sent[-1].captures == 7
    finally:
        tab.worker = None
        tab.timer.stop()
        tab.deleteLater()


# --------------------------------------------------------------------------- AMP8-6
def test_amp8_6_lowered_limit_reaches_worker_with_invalid_band_text(app):
    from diana import distortion_tab as dt
    tab = dt.DistortionTab()
    try:
        tab.amp.setMaximum(10.0)
        tab.amp.setValue(4.0)
        tab.gen_on.setChecked(True)
        tab.band.setText("20k")
        good = tab.read_settings()
        fw = _FakeWorker()
        tab.worker = fw
        tab._sent = good
        tab.is_running = lambda: True
        tab.band.setText("20 kHz?")                 # typo while running
        tab.band.editingFinished.emit()
        assert fw.sent == []                        # nothing to push yet
        assert "THD+N band" in tab.status.text()
        tab.amp.setMaximum(0.1)                     # generator limit lowered
        assert fw.sent, "the lowered limit did not reach the worker"
        s = fw.sent[-1]
        assert s.gen_amp == pytest.approx(0.1) and s.gen_on is True
        assert s.band == good.band and s.gen_freq == good.gen_freq
        tab.gen_on.setChecked(False)                # generator switched off: also passed on
        assert fw.sent[-1].gen_on is False and fw.sent[-1].gen_amp == pytest.approx(0.1)
    finally:
        tab.worker = None
        tab.timer.stop()
        tab.deleteLater()
