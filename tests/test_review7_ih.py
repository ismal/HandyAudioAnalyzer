"""Seventh review findings: IMD (HIS7-3), Hum & noise (HIS7-5), hum analysis (DSP7-6)
and THD analysis (DSP7-7). Simulation / synthetic data only: nothing here opens the HS3.
"""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

import hum_analysis as ha  # noqa: E402
import hum_tab  # noqa: E402
import imd_tab  # noqa: E402
import sequence_tab  # noqa: E402
import thd_analysis as ta  # noqa: E402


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
    def __init__(self, limit=12.0, max_power=100.0, load=8.0, mains=50.0):
        self.limit = limit
        self.max_power = max_power
        self.load = load
        self.mains = mains

    def gen_limit_vpk(self):
        return self.limit

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.max_power

    def mains_hz(self):
        return self.mains


# --------------------------------------------------------------------------- HIS7-3
def test_his7_3_imd_repeat_follows_lowered_max_power(app, monkeypatch):
    """Lowering Max. output power mid-run clamps the box and retargets the running
    repeat measurement: the generator is lowered to the new power and the result reports
    it, without a stale 'instead of 4 W' warning."""
    fast_time(monkeypatch, imd_tab)
    amps = []
    orig = imd_tab.SimImd.acquire

    def acquire(self, fs, n):
        amps.append(self.amp)
        return orig(self, fs, n)

    monkeypatch.setattr(imd_tab.SimImd, "acquire", acquire)
    tab = imd_tab.ImdTab()
    setup = FakeSetup(max_power=100.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.power.setValue(4.0)
    tab.averages.setValue(1)
    tab.repeat.setChecked(True)
    tab.start()
    assert wait_until(app, lambda: tab.is_running() and tab.last is not None, 15)
    assert tab.last["point"]["p"][0] > 2.5               # first result at about 4 W

    setup.max_power = 1.0
    tab.update_from_setup()
    assert tab.power.value() == pytest.approx(1.0)       # box clamped
    marker = len(amps)
    assert wait_until(
        app, lambda: tab.last is not None and tab.last["point"]["p"][0] <= 1.25, 10)
    pt = tab.last["point"]
    assert 0.7 < pt["p"][0] <= 1.25, pt
    assert pt["power"] == pytest.approx(1.0)             # clamped target in the point
    assert pt["vpk"] <= 0.28, pt                         # ~sqrt(2*1*8)/20 V pk
    assert tab.cfg.max_power == pytest.approx(1.0)
    assert tab.cfg.power == pytest.approx(1.0)
    # every capture after the update was at the new level (an in-flight one may precede)
    later = amps[marker:]
    assert later and all(a <= 0.3 for a in later[1:] if a > 0), later[-3:]
    tab.stop()
    assert wait_until(app, lambda: not tab.is_running(), 10)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert "instead of 4 W" not in st, st
    tab.close()


def test_his7_3_imd_worker_set_limits_restarts_average_and_labels_new_power():
    """Worker level: lowering Max. output power to 1 W during the averaging restarts the
    partial average; the result's equivalent power and target match a run at 1 W from the
    start."""
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)
    old_time = imd_tab.time
    imd_tab.time = clock
    try:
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
                            holder["w"].set_limits(max_power=1.0, power=1.0, load=8.0)
                    return orig(self, fs, n)

            old_sim = imd_tab.SimImd
            imd_tab.SimImd = HookSim
            try:
                cfg = SimpleNamespace(
                    run=1, method="smpte", reference=False, power=4.0, max_power=1.0
                    if limit_from_start else 100.0, load=8.0, gen_limit=12.0,
                    averages=4, repeat=False, sweep=False, levels=[4.0], mains=50.0,
                    simulate=True)
                w = imd_tab.ImdWorker(cfg)
                holder["w"] = w
                out, failed = [], []
                w.result.connect(out.append)
                w.failed.connect(failed.append)
                w.run()
                assert not failed, failed
                assert out
                return cfg, out[0]
            finally:
                imd_tab.SimImd = old_sim

        cfg_ref, ref = run(True)
        cfg, got = run(False)
        pt_ref, pt = ref["point"], got["point"]
        assert cfg.max_power == pytest.approx(1.0)
        assert cfg.power == pytest.approx(1.0)
        assert pt["power"] == pytest.approx(1.0)
        assert pt["vpk"] == pytest.approx(pt_ref["vpk"], rel=0.02)
        for ch in (0, 1):
            assert pt["p"][ch] == pytest.approx(pt_ref["p"][ch], rel=0.06), (
                pt["p"][ch], pt_ref["p"][ch])
            assert pt["p"][ch] < 1.5
    finally:
        imd_tab.time = old_time


def test_his7_3_imd_sweep_remaining_levels_clamped_to_max_power(app, monkeypatch):
    """A sweep lowered mid-run never drives above the new Max. output power: remaining
    levels are clamped to it and the sweep ends at the limit instead of measuring 3 W+."""
    fast_time(monkeypatch, imd_tab)
    tab = imd_tab.ImdTab()
    setup = FakeSetup(max_power=100.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.sweep.setChecked(True)
    tab.power.setValue(0.1)
    tab.sweep_to.setValue(10.0)
    tab.per_decade.setValue(2)
    tab.averages.setValue(1)
    tab.start()
    assert wait_until(
        app, lambda: tab.is_running() and len(tab.points) >= 1, 15)
    n0 = len(tab.points)
    setup.max_power = 1.0
    tab.update_from_setup()
    assert tab.sweep_to.value() == pytest.approx(1.0)
    assert wait_until(app, lambda: not tab.is_running(), 20)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)
    after = tab.points[n0:]
    assert after, "no sweep levels after the Max. output power change"
    assert all(p["power"] <= 1.0 + 1e-9 for p in after), [p["power"] for p in after]
    for p in after:
        for ch in (0, 1):
            assert p["p"][ch] <= 1.15, p
    assert max(p["p"][0] for p in after) > 0.7    # the 1 W limit was actually measured
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "power limit" in st, st
    tab.close()


def test_his7_3_imd_load_change_stops_with_message(app, monkeypatch):
    """Changing Load on the Amplifier tab during a run stops it with a clear status
    instead of driving the old voltage into the new load and mislabelling the power."""
    fast_time(monkeypatch, imd_tab)
    tab = imd_tab.ImdTab()
    setup = FakeSetup(load=8.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.power.setValue(1.0)
    tab.averages.setValue(1)
    tab.repeat.setChecked(True)
    tab.start()
    assert wait_until(app, lambda: tab.is_running() and tab.last is not None, 15)
    setup.load = 4.0
    tab.update_from_setup()
    assert wait_until(app, lambda: not tab.is_running(), 10)
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)
    st = tab.status.text()
    assert st.startswith("Stopped") and "load changed" in st, st
    assert "8 Ω" in st and "4 Ω" in st, st
    assert not sequence_tab.step_ok(st)
    assert tab.worker.cfg.load == pytest.approx(8.0)   # old result stays tied to its load
    tab.close()


def test_his7_3_imd_worker_load_change_mid_capture_discards_result():
    """Worker level: a Load change during a capture stops the worker; no point measured
    under the changed load is emitted."""
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)
    old_time = imd_tab.time
    imd_tab.time = clock
    try:
        holder = {}
        orig = imd_tab.SimImd.acquire

        class HookSim(imd_tab.SimImd):
            def __init__(self, cfg):
                super().__init__(cfg)
                self.triggered = False

            def acquire(self, fs, n):
                if not self.triggered and self.amp > 0.15:
                    self.triggered = True
                    holder["w"].set_limits(load=4.0)
                return orig(self, fs, n)

        old_sim = imd_tab.SimImd
        imd_tab.SimImd = HookSim
        try:
            cfg = SimpleNamespace(
                run=1, method="smpte", reference=False, power=1.0, max_power=100.0,
                load=8.0, gen_limit=12.0, averages=1, repeat=False, sweep=False,
                levels=[1.0], mains=50.0, simulate=True)
            w = imd_tab.ImdWorker(cfg)
            holder["w"] = w
            results, failed, statuses = [], [], []
            w.result.connect(results.append)
            w.failed.connect(failed.append)
            w.status.connect(statuses.append)
            w.run()
            assert not failed, failed
            assert results == []
            assert statuses and statuses[-1].startswith("Stopped: load changed"), statuses
            assert cfg.load == pytest.approx(8.0)
        finally:
            imd_tab.SimImd = old_sim
    finally:
        imd_tab.time = old_time


# --------------------------------------------------------------------------- HIS7-5
def test_his7_5_hum_palette_change_does_not_overwrite_status(app, monkeypatch):
    """A theme/palette redraw after Stop leaves 'Stopped' (and the floor status) alone."""
    fast_time(monkeypatch, hum_tab)
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.start(True)
    assert wait_until(app, lambda: tab._running() and tab.last is not None, 10)
    tab.stop()
    assert wait_until(app, lambda: not tab._running(), 10)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)
    assert tab.status.text() == "Stopped", tab.status.text()
    assert tab.last is not None

    ev = QtCore.QEvent(QtCore.QEvent.Type.PaletteChange)
    QtWidgets.QApplication.sendEvent(tab, ev)
    app.processEvents()
    assert tab.status.text() == "Stopped", tab.status.text()

    # the instrument-floor status is not replaced by the cached result either
    tab.start(False, floor=True)
    assert wait_until(app, lambda: not tab._running(), 30)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.005)
    assert tab.status.text() == "Instrument floor stored", tab.status.text()
    QtWidgets.QApplication.sendEvent(tab, QtCore.QEvent(QtCore.QEvent.Type.PaletteChange))
    app.processEvents()
    assert tab.status.text() == "Instrument floor stored", tab.status.text()
    tab.close()


# --------------------------------------------------------------------------- DSP7-6
def test_dsp7_6_hum_negative_excess_does_not_inflate_noise():
    """A present hum line whose lobe is mostly outside the band gave a negative in-band
    excess: subtracted as 'removed', it made the computed noise exceed hum + noise. The
    clipped excess leaves noise equal to the total when no hum is in the band."""
    fs, n = 195312.5, 131072
    x = ha.synth(fs, n, mains=50.03, hum={1: 2e-5}, noise_rms=100e-6,
                 rng=np.random.default_rng(9))
    r = ha.analyze(x, fs, mains=50, f_low=62.0, f_high=70.0)
    assert r.lines[0].present
    assert r.noise_rms <= r.total_rms * (1 + 1e-12)
    assert r.a_noise_rms <= r.a_rms * (1 + 1e-12)
    assert r.noise_rms == pytest.approx(r.total_rms, rel=1e-9)
    assert r.a_noise_rms == pytest.approx(r.a_rms, rel=1e-9)


# --------------------------------------------------------------------------- DSP7-7
def test_dsp7_7_harmonic_upper_limit_is_the_threshold(monkeypatch):
    """A harmonic below the detection threshold reports sqrt(thr), not sqrt(max(pc,0)+thr):
    the latter added a positive measured excess a second time and jumped by sqrt(2) at
    the detection boundary."""
    monkeypatch.setattr(ta, "lobe_quantile", lambda *a, **k: 3.0)
    fs, n = 195312.5, 65536
    rng = np.random.default_rng(0)
    caps = [ta.synth("sine", 997, 1.0, fs, n, noise_rms=1e-3, rng=rng)
            for _ in range(4)]
    r = ta.analyze(caps, fs, f0_hint=997, n_harmonics=10, f_low=20)
    q = 3.0
    positive_excess_seen = False
    for h in r.harmonics:
        if not h.available:
            continue
        pc = h.vrms_raw ** 2 - h.noise_vrms ** 2
        thr = h.noise_vrms ** 2 * (q - 1)
        if h.upper_limit:
            positive_excess_seen = positive_excess_seen or pc > 0
            assert h.vrms ** 2 == pytest.approx(thr, rel=1e-9)
        else:
            assert pc > thr
            assert h.vrms ** 2 == pytest.approx(pc, rel=1e-9)
    assert positive_excess_seen, "test signal did not exercise a positive excess below thr"
