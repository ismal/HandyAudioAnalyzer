"""Review 2026-12, second round (DPF-1, 6, 7, 8): Distortion tab ranges with probe factors,
the auto-range record's generator frequency, the clip raise with a capture in flight, the
HS3 fetch deadline and the generator ramp-down. Simulators and mock objects only: no HS3
is opened."""
import math
import os
import time
from dataclasses import replace

import numpy as np
import pytest

from diana import config, runner as R, scope as S
from diana.scope import FakeScope, HwSettings


class QuickFake(FakeScope):
    """No simulated capture time; counts configure() calls made with a capture in flight."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.in_flight_configs = 0
        self.log = []

    def configure(self, s):
        if self._pending:
            self.in_flight_configs += 1
        c = super().configure(s)
        self.log.append((s, dict(c)))
        return c

    def start(self):
        self._pending = True
        self._t_ready = 0.0


class ProbeFake(QuickFake):
    """A scope behind probes of factor k per channel, as HS3Scope does it: range list and
    ranges in V at the tip, the HS3 itself on range / k (the simulator works at k = 1)."""
    def __init__(self, k, *a, **kw):
        super().__init__(*a, **kw)
        self.k = tuple(k)

    def range_list(self, ch):
        return [r * self.k[ch] for r in config.RANGES_V]

    def configure(self, s):
        c = super().configure(replace(s, ranges=tuple(r / k for r, k in zip(s.ranges, self.k))))
        c["ranges"] = tuple(r * k for r, k in zip(c["ranges"], self.k))
        return c


def _capture(run, n):
    added = 0
    for _ in range(n):
        run.scope.start()
        added += run.process(run.scope.fetch())
    return added


# --------------------------------------------------------------------------- #
# DPF-1: ranges in V at the tip (× probe factor)
# --------------------------------------------------------------------------- #
def test_dpf1_autorange_goes_above_80_v_with_a_x10_probe():
    """150 V pk at the tip with ×10 probes: auto range stopped at 80 V (the HS3's 8 V range)
    and every capture clipped. Now 400 V at the tip (HS3 40 V range)."""
    sc = ProbeFake((10, 10), device=dict(G=150.0), seed=1)
    run = R.Runner(sc)
    run.begin(R.AnaSettings(channel=1, K=7, N=4096, gen_amp=1.0))
    assert run.cur["ranges"] == pytest.approx((2.0, 400.0))   # 1 V and 150 V pk at the tips
    assert _capture(run, 6) >= 4 and run.clipped == 0


def test_dpf1_fixed_range_and_clip_raise_use_the_tip_list():
    sc = ProbeFake((1, 10), device=dict(G=150.0), seed=2)
    run = R.Runner(sc)
    # fixed range: the HS3's 2 V range on both inputs = 2 V / 20 V at the tips
    run.begin(R.AnaSettings(channel=1, K=7, N=4096, auto_range=False, range_v=2.0))
    assert run.cur["ranges"] == pytest.approx((2.0, 20.0))
    # auto range, forced onto a clipping range: raised past 80 V at the tip
    run.begin(R.AnaSettings(channel=1, K=7, N=4096))
    run.hw = replace(run.hw, ranges=(2.0, 80.0))
    run.cur = sc.configure(run.hw)
    _capture(run, 3)
    assert run.cur["ranges"][1] == pytest.approx(200.0) and "200 V" in run.restart_reason


def test_dpf1_attenuator_hint_uses_the_hs3_range():
    """The HS3's attenuated path starts at its 2 V range: 20 V at a ×10 tip. 1 V pk on the
    tip's 20 V range fits the 8 V one (the HS3's 0.8 V)."""
    sc = ProbeFake((10, 10), seed=3)
    run = R.Runner(sc)
    run.begin(R.AnaSettings(K=7, N=4096, auto_range=False, range_v=2.0, gen_amp=1.0))
    _capture(run, 4)
    hints = " ".join(run.results()["hints"])
    assert "fits the 8 V range" in hints and "ranges of 20 V and up" in hints
    # on the tip's 8 V range (the HS3's 0.8 V, not attenuated) there is no such hint
    run.begin(R.AnaSettings(K=7, N=4096, auto_range=False, range_v=0.8, gen_amp=1.0))
    _capture(run, 4)
    assert not any("attenuated" in h for h in run.results()["hints"])


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_dpf1_range_combo_in_volts_at_the_tip(app):
    from diana import distortion_tab as dt
    tab = dt.DistortionTab()
    try:
        tab.set_probe_factors((10.0, 10.0))
        items = [tab.range.itemText(i) for i in range(tab.range.count())]
        assert items[0] == "Auto" and items[1] == "±2 V" and items[-1] == "±800 V"
        tab.range.setCurrentIndex(items.index("±200 V"))
        s = tab.read_settings()
        assert not s.auto_range and s.range_v == 20.0        # the HS3 range behind it
        tab.set_probe_factors((1.0, 10.0))                    # the choice is kept
        assert tab.range.currentText() == "±20 / 200 V" and tab.read_settings().range_v == 20.0
        tab.simulate.setChecked(True)                          # the simulator has no probes
        assert tab.range.currentText() == "±20 V"
        tab.range.setCurrentIndex(0)
        assert tab.read_settings().auto_range
    finally:
        tab.timer.stop()
        tab.deleteLater()


# --------------------------------------------------------------------------- #
# DPF-6: the short auto-range record keeps the generator at the test frequency
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("f", [3.0, 13.0, 25.0])
def test_dpf6_autorange_generator_stays_on_the_main_frequency(f):
    """The coherent search on the 2.5-5 period record played 3.73 / 14.9 / 29.8 Hz."""
    sc = QuickFake(seed=1)
    run = R.Runner(sc)
    run.begin(R.AnaSettings(gen_freq=f, gen_amp=1.0, K=23))
    main_N, gf = run.hw.N, run.cur["gf"]
    short = [(s, c) for s, c in sc.log if s.N != main_N]
    assert short                                          # a short auto-range record was used
    for s, c in short:
        assert abs(c["gf"] - gf) <= 1e-9 * gf and c["M"] is None
    assert run.hw.coherent and run.cur["M"]               # the main record is coherent again


# --------------------------------------------------------------------------- #
# DPF-7: clip raise only with nothing in flight; fetch deadline
# --------------------------------------------------------------------------- #
def test_dpf7_runner_defers_the_range_raise_while_a_capture_runs():
    sc = QuickFake(device=dict(G=1.0), seed=4)
    run = R.Runner(sc)
    run.overlap = True
    run.begin(R.AnaSettings(channel=1, K=7, N=4096))
    run.hw = replace(run.hw, ranges=(2.0, 0.4))
    run.cur = sc.configure(run.hw)
    n_cfg = len(sc.log)
    for _ in range(3):                    # as the worker: next capture in flight, then process
        fr = sc.fetch()
        sc.start()
        run.process(fr)
    assert run.setup_pending() and run.pending_range == (1, 0.8)
    assert len(sc.log) == n_cfg and sc.in_flight_configs == 0
    sc.fetch()                            # the capture in flight comes in; then idle
    msg = run.pending_setup()
    assert run.cur["ranges"][1] == 0.8 and "raised to 0.8 V" in msg and not run.setup_pending()
    assert run.drop == config.DROP_AFTER_CHANGE


def test_dpf7_worker_never_reconfigures_under_a_capture(app, monkeypatch):
    """The output jumps 4× during the run: the clip raise must wait for the capture in
    flight (it reconfigured the HS3 under it)."""
    from diana import distortion_tab as dt

    class Jump(QuickFake):
        def fetch(self, stop_flag=lambda: False):
            self.n = getattr(self, "n", 0) + 1
            if self.n == 8:
                self.device["G"] = 4.0
            if self.n >= 40:
                worker.stop()
            return super().fetch(stop_flag)

    made = []
    monkeypatch.setattr(dt, "FakeScope", lambda device=None, **kw:
                        made.append(Jump(device=dict(G=1.0), seed=5)) or made[-1])
    worker = dt.DianaWorker(R.AnaSettings(channel=1, K=7, N=4096, gen_amp=1.0), True)
    out, fails = [], []
    worker.update.connect(out.append)
    worker.failed.connect(fails.append)
    worker.run()                                          # in this thread
    sc = made[0]
    assert not fails and sc.in_flight_configs == 0
    assert out[-1]["hw"]["ranges"][1] >= 8.0 and out[-1]["n"] > 0
    assert any("raised" in h for h in out[-1]["hints"])


class _MockCh:
    ranges = [0.2, 0.4, 0.8, 2.0, 4.0, 8.0, 20.0, 40.0, 80.0]

    def __init__(self):
        self.range = 8.0


class _MockScp:
    """Enough of a libtiepie oscilloscope for HS3Scope.configure / fetch (no device)."""
    def __init__(self, ready=True):
        self.channels = [_MockCh(), _MockCh()]
        self.resolution, self.sample_rate, self.record_length = 16, 97656.25, 4096
        self.sample_rate_max, self.is_running, self._ready = 195312.5, False, ready

    @property
    def is_data_ready(self):
        return self._ready

    def start(self):
        pass

    def get_data(self):
        return [np.zeros(self.record_length), np.zeros(self.record_length)]


class _MockGen:
    def __init__(self):
        self.frequency, self.amplitude, self.output_enable, self.is_running = 1e3, 1.0, False, False
        self.stops = 0

    def start(self):
        self.is_running = True

    def stop(self):
        self.stops += 1
        self.is_running = False


def _hs3(ready=True):
    sc = S.HS3Scope.__new__(S.HS3Scope)              # no libtiepie, no device
    sc.scp, sc.gen = _MockScp(ready), _MockGen()
    return sc


def test_dpf7_hs3_fetch_gives_up_after_the_deadline(monkeypatch):
    monkeypatch.setattr(config, "FETCH_TIMEOUT_S", 0.05)
    sc = _hs3(ready=False)
    sc.configure(HwSettings(N=4096, fs=97656.25, gen_on=False, coherent=False))
    sc.start()
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="no data"):
        sc.fetch()
    assert time.monotonic() - t0 < 2.0
    sc.start()                                       # Stop still wins before the deadline
    assert sc.fetch(lambda: True) is None
    sc.scp._ready = True                             # a capture that comes in is returned
    sc.start()
    assert sc.fetch().N == 4096


# --------------------------------------------------------------------------- #
# DPF-8: generator off during a run ramps down
# --------------------------------------------------------------------------- #
def test_dpf8_generator_off_in_configure_ramps_down(monkeypatch):
    calls = []
    monkeypatch.setattr(S, "generator_off", lambda gen: calls.append(gen) or True)
    sc = _hs3()
    sc.configure(HwSettings(N=4096, gen_on=True, coherent=False, gen_amp=2.0))
    assert sc.gen.is_running and sc._amp_on == 2.0
    sc.configure(HwSettings(N=4096, gen_on=False, coherent=False))
    assert calls == [sc.gen] and sc.gen.stops == 0 and sc._amp_on is None


def test_dpf8_generator_off_ramps_before_stopping(monkeypatch):
    """hs3_common.generator_off lowers the amplitude before stop() (no libtiepie needed:
    ramp_down only reads the signal type from it)."""
    hs3_common = pytest.importorskip("hs3_common")
    import sys
    import types
    monkeypatch.setitem(sys.modules, "libtiepie", types.SimpleNamespace(ST_DC=99))
    monkeypatch.setattr(hs3_common, "RAMP_SECONDS", 0.015)
    events = []

    class Gen(_MockGen):
        has_amplitude, signal_type, amplitude_min = True, 1, 0.0

        def __setattr__(self, k, v):
            if k == "amplitude" and "amplitude" in self.__dict__:
                events.append(("amp", v))
            object.__setattr__(self, k, v)

        def stop(self):
            events.append(("stop", None))
            super().stop()

    sc = _hs3()
    sc.gen = Gen()
    sc.configure(HwSettings(N=4096, gen_on=True, coherent=False, gen_amp=2.0))
    events.clear()
    sc.configure(HwSettings(N=4096, gen_on=False, coherent=False))
    amps = [v for e, v in events if e == "amp"]
    assert amps and amps[-1] < 0.05 and events[-1][0] == "stop" and not sc.gen.output_enable
