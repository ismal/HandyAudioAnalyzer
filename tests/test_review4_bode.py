"""Regression tests for the fourth-review Bode / Oscilloscope findings (BOD4-1 … BOD4-7)
and the calibration probe factors (DSP4-8). Simulation only; the HS3 is never opened."""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402
from PySide6.QtCore import QObject, Signal                        # noqa: E402
from PySide6.QtWidgets import QApplication                        # noqa: E402

import bode_cal                                                    # noqa: E402
import scope_tab                                                   # noqa: E402
import tiepie_gui                                                  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# ---- BOD4-1: Stop Generator with another invalid field --------------------------------------- #
class _FakeScopeWorker:
    def __init__(self):
        self.settings = []
        self.running = True

    def isRunning(self):
        return self.running

    def update_settings(self, s):
        self.settings.append(s)


def test_stop_generator_reaches_the_worker_with_an_invalid_span(app):
    tab = scope_tab.ScopeTab()
    fake = _FakeScopeWorker()
    tab.worker = fake
    tab._last_settings = scope_tab.ScopeSettings(gen_on=True, gen_amp=3.0, span=5e-3)
    tab.span.setCurrentText("abc")
    tab._on_gen_toggled(False)
    assert fake.settings, "Stop Generator never reached the worker"
    assert fake.settings[-1].gen_on is False
    assert fake.settings[-1].gen_amp == pytest.approx(3.0)   # last valid settings kept
    assert tab.span.currentText() == "abc"                   # the invalid field stays visible
    tab.close()


# ---- BOD4-2: lowering the generator limit during a sweep ------------------------------------ #
class _FakeSweepWorker:
    def __init__(self):
        self.amps = []
        self.running = True

    def isRunning(self):
        return self.running

    def set_amplitude(self, a):
        self.amps.append(a)


def test_bode_amplitude_limit_reaches_the_running_worker(app):
    tab = tiepie_gui.BodeTab()
    tab.amplitude.setValue(5.0)
    fake = _FakeSweepWorker()
    tab.worker = fake
    tab.amplitude.setMaximum(0.5)           # what _apply_setup does when the limit drops
    assert fake.amps == [pytest.approx(0.5)]
    tab.close()


def _bode_cfg(amplitude=5.0):
    freqs = np.array([997.0, 1000.0, 1003.0])
    return SimpleNamespace(freqs=freqs, fstart=freqs[0], fstop=freqs[-1],
                           amplitude=amplitude, resolution=12, simulate=True, mode="stereo",
                           record_length=10000, periods=20, mains=50.0,
                           settle=0.0, settle_periods=0)


def test_running_sweep_applies_the_new_amplitude(app):
    w = tiepie_gui.SweepWorker(_bode_cfg(5.0))
    pts = []
    w.point.connect(pts.append)
    w.point.connect(lambda r: w.set_amplitude(0.5) if len(pts) == 1 else None)
    w.run()
    assert pts[0]["vin_pk"] == pytest.approx(5.0)
    assert all(p["vin_pk"] == pytest.approx(0.5) for p in pts[1:])


# ---- BOD4-3: a frame from a stopped worker after a new start -------------------------------- #
class _FrameWorker(QObject):
    frame = Signal(object)
    single = False

    def __init__(self):
        super().__init__()
        self.acks = 0

    def ack(self):
        self.acks += 1

    def isRunning(self):
        return True


def test_frame_from_a_stopped_worker_is_ignored(app):
    tab = scope_tab.ScopeTab()
    current, stale = _FrameWorker(), _FrameWorker()
    tab.worker = current
    stale.frame.connect(tab._on_frame)
    current.frame.connect(tab._on_frame)
    fr = dict(fs=1e6, trig_idx=5, mode="free",
              ys=[np.zeros(100), None], meas=[None, None])
    tab._set_status("Stopped")
    stale.frame.emit(fr)
    app.processEvents()
    assert stale.acks == current.acks == 0      # not drawn, and the new worker not acked
    assert tab.last_frame is None
    assert tab.status.text() == "Stopped"
    current.frame.emit(fr)                      # the current worker still works
    app.processEvents()
    assert current.acks == 1 and tab.last_frame is not None
    tab.close()


# ---- BOD4-4 / BOD4-5: results and references keep their measurement mode --------------------- #
def _bode_points(mode, n=6):
    pts = []
    for i, f in enumerate(np.geomspace(20.0, 20000.0, n)):
        p = dict(freq_hz=float(f), gain_db=-0.2 * i, phase_deg=-2.0 * i,
                 range_ch1=2.0, range_ch2=2.0, calibrated=False, mode=mode,
                 vin_pk=1.0, vout_pk=0.9, captures=1)
        if mode == "stereo":
            p.update(gain2_db=-0.2 * i - 0.5, phase2_deg=-2.0 * i + 3.0, vout2_pk=0.8)
        pts.append(p)
    return pts


def _feed(tab, points):
    tab.raw_results.clear()
    tab.results.clear()
    tab._cfg = SimpleNamespace(simulate=True, mode=points[0]["mode"])
    for p in points:
        tab._on_point(dict(p))


def test_mode_change_keeps_the_results_own_labels(app):
    tab = tiepie_gui.BodeTab()
    _feed(tab, _bode_points("transfer"))
    assert tab.results[0]["mode"] == "transfer"          # the result carries its mode
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)
    app.processEvents()
    left = tab.gain_plot.getPlotItem().getAxis("left")
    assert "CH1" not in left.labelText                   # still the transfer trace
    assert not tab.view.model().item(tiepie_gui.VIEW_DIFF).isEnabled()
    assert "transfer" in tab.summary.text() and "run a sweep" in tab.summary.text()

    _feed(tab, _bode_points("stereo"))
    tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
    app.processEvents()
    assert "CH1" in tab.gain_plot.getPlotItem().getAxis("left").labelText
    assert tab.view.model().item(tiepie_gui.VIEW_DIFF).isEnabled()
    assert "stereo" in tab.summary.text()
    tab.close()


def test_reference_from_another_mode_is_hidden(app):
    tab = tiepie_gui.BodeTab()
    slot = tab.refs.slots[0]
    slot.set_points(_bode_points("transfer"), "Ref 1 test")
    assert any(c.isVisible() for c, _, _ in slot.curves)
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)      # plots now show stereo
    app.processEvents()
    assert not any(c.isVisible() for c, _, _ in slot.curves)
    assert "transfer" in slot.show_box.toolTip()
    tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
    app.processEvents()
    assert any(c.isVisible() for c, _, _ in slot.curves)
    tab.close()


# ---- BOD4-6: the point signal must not sort the dict -------------------------------------- #
def test_point_signal_keeps_the_key_order(app, tmp_path):
    w = tiepie_gui.SweepWorker(SimpleNamespace())
    got = []
    w.point.connect(got.append)
    # the order bode_hs3.measure_point inserts; the manual's CSV order starts like this
    d = {"freq_hz": 1.0, "gain_db": 2.0, "phase_deg": 3.0, "fstart": 4.0}
    w.point.emit(d)
    assert list(got[0]) == list(d)
    path = str(tmp_path / "bode.csv")
    tiepie_gui.bode_hs3.save_csv([got[0]], path)
    with open(path, encoding="utf-8") as fh:
        assert fh.readline().strip().split(",") == list(d)   # the CSV header keeps it


# ---- BOD4-7: uncalibrated marks cleared at the start of a sweep ----------------------------- #
class _NoopSweepWorker(QObject):
    point = Signal(object)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def start(self):
        pass

    def isRunning(self):
        return False

    def stop(self):
        pass


def test_start_sweep_clears_uncal_marks(app, monkeypatch):
    tab = tiepie_gui.BodeTab()
    tab.simulate.setChecked(True)
    for m in tab.uncal_marks.values():
        m.setData([1.0], [2.0])
    monkeypatch.setattr(tiepie_gui, "SweepWorker", _NoopSweepWorker)
    tab.start_sweep()
    app.processEvents()
    assert all(len(m.getData()[0]) == 0 for m in tab.uncal_marks.values())
    tab.close()


# ---- DSP4-8: probe factors with the calibration ------------------------------------------- #
def _cal_points():
    return [dict(freq_hz=f, gain_db=-0.05 * (f / 1e6) ** 2, phase_deg=0.2,
                 range_ch1=2.0, range_ch2=2.0) for f in (100.0, 1e3, 1e4)]


def test_calibration_stores_probes_and_refuses_on_a_change(tmp_path):
    cal = bode_cal.Calibration("transfer", _cal_points(), 1.0, 14, probes=(1.0, 10.0))
    path = str(tmp_path / "cal.csv")
    cal.save(path)
    back = bode_cal.Calibration.load(path)
    assert back.probes == (1.0, 10.0)
    assert back.probes_differ((1.0, 1.0)) and not back.probes_differ((1.0, 10.0))
    r = dict(freq_hz=1e3, gain_db=0.0, phase_deg=0.0, range_ch1=2.0, range_ch2=2.0)
    other = back.correct(r, probes=(1.0, 1.0))
    assert other["cal_probe_differs"] and not other["calibrated"]
    same = back.correct(r, probes=(1.0, 10.0))
    assert same["calibrated"] and not same.get("cal_probe_differs")


def test_old_calibration_file_without_probes_still_loads(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text(
        "# HandyAudioAnalyzer Bode loop-back calibration; mode=transfer; amplitude=1; "
        "resolution=14; created=2026-12-01T10:00:00\n"
        "freq_hz,gain_db,phase_deg,range_ch1,range_ch2\n"
        "100,0.1,0.2,2.0,2.0\n1000,0.05,0.1,2.0,2.0\n", encoding="utf-8")
    cal = bode_cal.Calibration.load(str(path))
    assert cal.probes is None
    out = cal.correct(dict(freq_hz=1e3, gain_db=0.0, phase_deg=0.0,
                           range_ch1=2.0, range_ch2=2.0), probes=(10.0, 10.0))
    assert out["calibrated"] and not out.get("cal_probe_differs")


def test_probe_mismatch_is_visible_in_the_label(app, monkeypatch):
    monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: (1.0, 1.0))
    tab = tiepie_gui.BodeTab()
    tab.simulate.setChecked(False)
    tab.cal = {"transfer": bode_cal.Calibration(
        "transfer", _cal_points(), tab.amplitude.value(), 12, probes=(1.0, 10.0))}
    tab._update_cal_label()
    text = tab.cal_label.text()
    assert "probes" in text and "not applied" in text
    # the mismatching points carry the flag and are shown uncorrected
    tab.raw_results[:] = [dict(p, mode="transfer") for p in _cal_points()]
    tab._cfg = SimpleNamespace(simulate=False, mode="transfer")
    tab._derive()
    assert tab.results and all(r.get("cal_probe_differs") for r in tab.results)
    assert all(not r.get("calibrated") for r in tab.results)
    tab.close()
