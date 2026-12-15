"""Sixth review findings for the Crosstalk, IMD and Hum & noise tabs
(LIM6-9, LIM6-10, FHI6-1, FHI6-3, FHI6-4, FHI6-5, FHI6-7, FHI6-8, BIC6-7, BIC6-8).

Simulation only: nothing here opens the HS3. Run: python -m pytest -q tests
"""
import os
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

import crosstalk_tab  # noqa: E402
import hum_analysis as ha  # noqa: E402
import hum_tab  # noqa: E402
import imd_tab  # noqa: E402
import sequence_tab  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _no_dialogs(monkeypatch):
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=15.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


def fast_time(monkeypatch, module):
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)
    monkeypatch.setattr(module, "time", clock)


class FakeSetup:
    def __init__(self, limit=12.0, max_power=100.0, mains=50.0):
        self.limit = limit
        self.max_power = max_power
        self.mains = mains

    def gen_limit_vpk(self):
        return self.limit

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return self.max_power

    def mains_hz(self):
        return self.mains


# --------------------------------------------------------------------------- LIM6-9
def test_lim6_9_crosstalk_restarts_partial_average_on_amplitude_change(monkeypatch):
    """Lowering the generator limit after 2 of 4 averages must discard the old-amplitude
    part: the point's gen_vpk and power describe the captures actually averaged."""
    fast_time(monkeypatch, crosstalk_tab)
    holder = {}
    amps = []
    orig = crosstalk_tab.SimCrosstalk.acquire

    class HookSim(crosstalk_tab.SimCrosstalk):
        def __init__(self, direction, resolution=12):
            super().__init__(direction, resolution)
            self.high = 0

        def acquire(self, fs, n):
            amps.append(self._a)
            if self._a > 0.35:
                self.high += 1
                if self.high == 2:
                    holder["w"].set_gen_limit(0.3)
            return orig(self, fs, n)

    monkeypatch.setattr(crosstalk_tab, "SimCrosstalk", HookSim)
    cfg = SimpleNamespace(freqs=[123.0], direction=0, power=4.0, max_power=100.0, load=8.0,
                          gen_limit=12.0, averages=4, resolution=12, simulate=True,
                          mode="transfer", mains=50.0, record_length=10000, periods=20,
                          run=1)
    w = crosstalk_tab.CrosstalkWorker(cfg)
    holder["w"] = w
    pts, failed = [], []
    w.point.connect(pts.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert len(pts) == 1
    p = pts[0]
    assert cfg.gen_limit == pytest.approx(0.3)
    assert max(amps) > 0.35
    assert p["gen_vpk"] == pytest.approx(0.3, rel=1e-6)
    # at 123 Hz the simulated gain is ~20: 0.3 V pk into x20 is ~2.25 W, not the mixed
    # ~3 W an average of old and new captures would give
    assert 1.9 < p["power"] < 2.5, p


def test_lim6_9_imd_restarts_partial_average_on_amplitude_change(app, monkeypatch):
    """IMD: lowering the limit after 2 of 4 captures restarts the average; p_eq and labels
    match a run that had been at the limit from the start."""
    fast_time(monkeypatch, imd_tab)

    def run(limit_from_start):
        holder = {}
        orig = imd_tab.SimImd.acquire

        class HookSim(imd_tab.SimImd):
            def __init__(self, cfg):
                super().__init__(cfg)
                self.high = 0

            def acquire(self, fs, n):
                if not limit_from_start and self.amp > 0.35:
                    self.high += 1
                    if self.high == 2:
                        holder["w"].set_gen_limit(0.3)
                return orig(self, fs, n)

        monkeypatch.setattr(imd_tab, "SimImd", HookSim)
        cfg = SimpleNamespace(run=1, method="smpte", reference=False, power=4.0, load=8.0,
                              gen_limit=0.3 if limit_from_start else 12.0, averages=4,
                              repeat=False, sweep=False, levels=[4.0], mains=50.0,
                              simulate=True)
        w = imd_tab.ImdWorker(cfg)
        holder["w"] = w
        out, failed = [], []
        w.result.connect(out.append)
        w.failed.connect(failed.append)
        w.run()
        assert not failed, failed
        assert out
        return out[0]

    ref = run(True)
    got = run(False)
    pt_ref, pt = ref["point"], got["point"]
    assert pt["vpk"] == pytest.approx(0.3, rel=1e-6)
    assert pt_ref["vpk"] == pytest.approx(0.3, rel=1e-6)
    assert pt["at_limit"] and pt_ref["at_limit"]
    for ch in (0, 1):
        # all 4 captures were at 0.3 V pk: same equivalent power as the reference run, not
        # the mixture of 2 at 0.4 and 2 at 0.3 (~25 % higher)
        assert pt["p"][ch] == pytest.approx(pt_ref["p"][ch], rel=0.06), (
            pt["p"][ch], pt_ref["p"][ch])


# --------------------------------------------------------------------------- LIM6-10
def test_lim6_10_crosstalk_follows_lowered_max_power(app, monkeypatch):
    """Lowering Max. output power mid-sweep clamps the box AND retargets the running worker:
    the remaining points are at the new 2 W, not the old 4 W, and the run ends clean."""
    fast_time(monkeypatch, crosstalk_tab)
    tab = crosstalk_tab.CrosstalkTab()
    setup = FakeSetup(max_power=100.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.direction.setCurrentIndex(0)
    tab.power.setValue(4.0)
    tab.fstart.setText("20")
    tab.fstop.setText("20k")
    tab.ppd.setValue(10)
    tab.averages.setValue(1)
    tab.start()
    assert wait_until(app, lambda: tab.is_running() and len(tab.data[0]) >= 1, 15)
    n0 = len(tab.data[0])
    setup.max_power = 2.0
    tab.update_from_setup()
    assert tab.power.value() == pytest.approx(2.0)       # box clamped
    assert wait_until(app, lambda: not tab.is_running(), 20)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)
    assert tab.cfg.power == pytest.approx(2.0)
    after = tab.data[0][n0:]
    assert after, "no points measured after the power change"
    # a point already measured and queued just before the change can still be delivered;
    # every point after it must be at the new 2 W target (a measurement in progress when
    # the change arrives is discarded and measured again)
    assert all(p["power"] <= 2.2 for p in after[1:]), [p["power"] for p in after]
    assert all(p["power"] > 1.5 for p in after[1:]), [p["power"] for p in after]
    assert after[-1]["power"] <= 2.2
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "generator limit" not in st, st
    tab.close()


# --------------------------------------------------------------------------- FHI6-1
def test_fhi6_1_hum_simulator_follows_mains_setting(monkeypatch):
    fast_time(monkeypatch, hum_tab)
    cfg = SimpleNamespace(channels=[0], floor=False, mains=60.0)
    dev = hum_tab.SimBackend(cfg)
    dev.set_range(0.2, 0)
    x = dev.capture()[0]
    res = ha.analyze(x, dev.fs, mains=60.0, n_harmonics=10)
    assert res.mains_found
    assert res.mains == pytest.approx(60.0 * 1.0006, abs=0.15), res.mains
    assert res.hum_rms > 0


# --------------------------------------------------------------------------- FHI6-3
def test_fhi6_3_imd_limit_lowered_while_opening_applies_to_probe(monkeypatch):
    fast_time(monkeypatch, imd_tab)
    holder = {}
    started = []

    class OpeningSim(imd_tab.SimImd):
        def __init__(self, cfg):
            super().__init__(cfg)
            holder["w"].set_gen_limit(0.01)

        def start(self, amplitude):
            started.append(amplitude)
            return super().start(amplitude)

    monkeypatch.setattr(imd_tab, "SimImd", OpeningSim)
    cfg = SimpleNamespace(run=1, method="smpte", reference=False, power=0.001, load=8.0,
                          gen_limit=12.0, averages=1, repeat=False, sweep=False,
                          levels=[0.001], mains=50.0, simulate=True)
    w = imd_tab.ImdWorker(cfg)
    holder["w"] = w
    out, failed = [], []
    w.result.connect(out.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed, failed
    assert cfg.gen_limit == pytest.approx(0.01)
    assert started and started[0] == pytest.approx(0.01), started
    assert all(a <= 0.01 + 1e-12 for a in started)


def test_fhi6_3_imd_stop_while_opening_does_not_start_generator(monkeypatch):
    fast_time(monkeypatch, imd_tab)
    holder = {}
    started = []
    statuses = []

    class StopOnOpen(imd_tab.SimImd):
        def __init__(self, cfg):
            super().__init__(cfg)
            holder["w"].stop()

        def start(self, amplitude):
            started.append(amplitude)
            return super().start(amplitude)

    monkeypatch.setattr(imd_tab, "SimImd", StopOnOpen)
    cfg = SimpleNamespace(run=1, method="smpte", reference=False, power=1.0, load=8.0,
                          gen_limit=12.0, averages=1, repeat=False, sweep=False,
                          levels=[1.0], mains=50.0, simulate=True)
    w = imd_tab.ImdWorker(cfg)
    holder["w"] = w
    out = []
    w.result.connect(out.append)
    w.status.connect(statuses.append)
    w.run()
    assert started == [], started
    assert out == []
    assert statuses and statuses[-1] == "Stopped", statuses


# --------------------------------------------------------------------------- FHI6-4
@pytest.mark.parametrize("continuous", [False, True])
def test_fhi6_4_hum_stop_during_analysis_stays_stopped(app, continuous):
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.start(continuous)
    assert wait_until(app, lambda: tab._running() and tab.status.text().startswith(
        "Measuring"), 10), tab.status.text()
    tab.stop()
    assert wait_until(app, lambda: not tab._running(), 10)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)
    assert tab.status.text() == "Stopped", tab.status.text()
    assert tab._stopping is False
    tab.close()


# --------------------------------------------------------------------------- FHI6-5
def test_fhi6_5_imd_detail_line_survives_final_done(app, monkeypatch):
    fast_time(monkeypatch, imd_tab)
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.power.setValue(0.5)
    tab.averages.setValue(1)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running() and tab.last is not None, 15)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "equivalent sine" in st and "captures)" in st, st
    tab.close()


# --------------------------------------------------------------------------- FHI6-7
def test_fhi6_7_imd_sweep_at_generator_limit_has_warning_marker(app, monkeypatch):
    fast_time(monkeypatch, imd_tab)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup(limit=0.1)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.sweep.setChecked(True)
    tab.power.setValue(0.1)
    tab.sweep_to.setValue(1.0)
    tab.per_decade.setValue(2)
    tab.averages.setValue(1)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running() and tab.last is not None, 15)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert "generator limit reached" in st, st
    assert "⚠" in st and "⚠ generator limit" in st, st
    assert not sequence_tab.step_ok(st), st
    tab.close()


# --------------------------------------------------------------------------- FHI6-8
def test_fhi6_8_imd_start_clears_old_sweep_curves(app, monkeypatch):
    fast_time(monkeypatch, imd_tab)
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.averages.setValue(1)
    tab.sweep.setChecked(True)
    tab.scurves[0].setData([1.0, 2.0], [10.0, 20.0])
    tab.scurves[1].setData([1.0, 2.0], [11.0, 21.0])
    tab.slimits[0].setData([dict(pos=(0.0, 0.0))])
    tab.slimits[1].setData([dict(pos=(0.0, 0.0))])
    tab.sweep.setChecked(False)
    tab.start()
    for ch in (0, 1):
        xs = tab.scurves[ch].getData()[0]
        assert xs is None or len(xs) == 0, xs
        assert len(tab.slimits[ch].data) == 0
    tab.stop()
    assert wait_until(app, lambda: not tab.is_running(), 10)
    tab.sweep.setChecked(True)
    for ch in (0, 1):
        xs = tab.scurves[ch].getData()[0]
        assert xs is None or len(xs) == 0, xs
        assert len(tab.slimits[ch].data) == 0
    tab.close()


# --------------------------------------------------------------------------- BIC6-7
def test_bic6_7_crosstalk_summary_limit_flag_from_bracketing_points(app):
    tab = crosstalk_tab.CrosstalkTab()
    # an interpolated value is an upper limit if either bracketing non-clipped point is,
    # even when the nearest point is the measured one
    pts = [dict(freq=100.0, db=-80.0, clip=False, measured=True),
           dict(freq=10e3, db=-60.0, clip=False, measured=False)]
    s = tab._fmt_db(pts, 1e3)
    assert s is not None and s.startswith("&lt; ") and "-70.0 dB" in s, s
    # a clipped point at the query frequency is ignored in the flag lookup and interpolation
    pts = [dict(freq=100.0, db=-80.0, clip=False, measured=True),
           dict(freq=1e3, db=-70.0, clip=True, measured=False),
           dict(freq=10e3, db=-60.0, clip=False, measured=True)]
    s = tab._fmt_db(pts, 1e3)
    assert s is not None and not s.startswith("&lt; ") and "-70.0 dB" in s, s
    # the other bracket being a limit marks it too
    pts = [dict(freq=100.0, db=-80.0, clip=False, measured=False),
           dict(freq=10e3, db=-60.0, clip=False, measured=True)]
    s = tab._fmt_db(pts, 1e3)
    assert s is not None and s.startswith("&lt; ") and "-70.0 dB" in s, s
    tab.close()


# --------------------------------------------------------------------------- BIC6-8
def test_bic6_8_crosstalk_noise_upper_limit_adds_mean():
    values = [1e-5 + 0j, 3e-5 + 0j]
    d, ph, ok = crosstalk_tab.crosstalk_point(values)
    assert not ok and ph is None
    m, se = crosstalk_tab.average_complex(values)
    k = crosstalk_tab.significance(2)
    expected = crosstalk_tab.db(abs(m) + k * se)
    assert d == pytest.approx(expected)
    old = crosstalk_tab.db(k * se)
    assert d > old + 0.5                 # |mean| is not negligible at n = 2
