"""Tenth review (2026-12) fixes for XY transfer and Hum & noise:

HIS10-5  XY: a level raised mid-run (a generator limit raised during a sequence step, which
         force=True follows at a round start) is captured on ranges autoranged for it, not
         on those of the old level: the captures clipped on the 2 V range, read as the
         amplifier's clipping and judged by the power check. Ranges also follow a lowered
         level. A run whose level does not change takes no extra capture.
HIS10-6  XY Both outputs: a channel below 5 % of the louder one (pickup on an open input, a
         dead channel's crosstalk) is "hardly any signal" as in Square & stability, not a
         transfer curve copied from the other channel. Quieter but live channels are kept.
HIS10-9  XY and Hum & noise: a previous worker's queued signals (finished, failed, status,
         progress / info, result, floor) do not touch a new run (the AMP9-7 pattern).

Simulation and fake workers only: nothing here opens the HS3, writes settings or files.
"""
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QMessageBox           # noqa: E402

import hum_tab                                                    # noqa: E402
import xy_tab                                                     # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    import settings_store
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))


def pump(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    app.processEvents()
    return until()


def _xy_cfg(**kw):
    c = dict(run=1, mode=1, freq=1000.0, power=1.0, averages=4, repeat=False,
             channels=[0, 1], load=8.0, max_power=15.0, gen_limit=12.0, simulate=True)
    c.update(kw)
    if c["mode"] == 0 and "channels" not in kw:
        c["channels"] = [1]
    return SimpleNamespace(**c)


def _xy_worker(cfg, devcls=xy_tab.SimXY):
    w = xy_tab.XYWorker(cfg)
    dev = devcls(cfg)
    dev.should_stop = lambda: False
    w._p_actual, w._dead = None, []
    res = []
    w.result.connect(res.append)
    return w, dev, res


def _count_captures(w):
    """Record the autorange flag of every capture the worker takes."""
    flags = []
    orig = w._capture

    def cap(*a, **k):
        flags.append(k.get("autorange", True))
        return orig(*a, **k)
    w._capture = cap
    return flags


# --------------------------------------------------------------------------- HIS10-5
@pytest.mark.parametrize("mode", [0, 1])
def test_his10_5_xy_limit_raised_mid_average_is_captured_on_fitting_ranges(mode):
    """The reviewer's reproduction: 1 W into 8 ohm, generator limit 0.05 V pk raised to
    12 V pk after the first averaged capture. The average restarts at 0.216 V pk (4 V pk
    out); both channels stayed on the 2 V range, clipped at 2.0 V, and the result said
    1 W reached."""
    cfg = _xy_cfg(mode=mode, gen_limit=0.05)
    w, dev, res = _xy_worker(cfg)
    w.progress.connect(lambda i, n: w.set_gen_limit(12.0) if i == 1 else None)
    w._measure(dev)
    r = res[-1]
    assert r["amp"] == pytest.approx(math.sqrt(16.0) / r["gain"], rel=0.02)
    assert r["chans"]
    for ch, d in r["chans"].items():
        assert not d["clip"], (ch, d["range"])
        assert d["range"] >= 4.0
        peak = max(d["m"]["peak_pos"], -d["m"]["peak_neg"])
        assert peak > 3.0                          # not cut at the 2 V range
    # (Input and output: the result's clip flag includes the CH1 input as well)


def test_his10_5_xy_repeat_limit_raised_between_rounds():
    """Repeat: the limit raised after round 1; every later round clipped on the old
    ranges."""
    cfg = _xy_cfg(averages=2, repeat=True, gen_limit=0.02)
    w, dev, res = _xy_worker(cfg)

    def on_res(r):
        if len(res) == 1:
            w.set_gen_limit(12.0)
        elif len(res) == 3:
            w.stop()
    w.result.connect(on_res)
    w._measure(dev)
    assert len(res) == 3
    assert all(not d["clip"] for d in res[0]["chans"].values())
    for r in res[1:]:
        assert r["amp"] > 0.2
        for d in r["chans"].values():
            assert not d["clip"] and d["range"] >= 4.0


def test_his10_5_xy_lowered_level_ranges_down():
    """A level lowered mid-average (12 -> 0.02 V pk) is captured on a range that fits it,
    not on the 8 V range of the old level."""
    cfg = _xy_cfg(averages=3)
    w, dev, res = _xy_worker(cfg)
    w.progress.connect(lambda i, n: w.set_gen_limit(0.02) if i == 1 else None)
    w._measure(dev)
    r = res[-1]
    assert r["amp"] == pytest.approx(0.02)
    for d in r["chans"].values():
        assert not d["clip"] and d["range"] <= 0.8


@pytest.mark.parametrize("mode, repeat", [(0, False), (1, False), (1, True)])
def test_his10_5_xy_unchanged_level_takes_no_extra_capture(mode, repeat):
    """Without a level change the run is as before: the probe, the steps up to the level
    (review SQ21-1) and the full-level capture autorange, every averaged capture is at fixed
    ranges, no capture is added."""
    cfg = _xy_cfg(mode=mode, averages=3, repeat=repeat)
    w, dev, res = _xy_worker(cfg)
    flags = _count_captures(w)
    if repeat:
        w.result.connect(lambda r: w.stop() if len(res) == 2 else None)
    w._measure(dev)
    rounds = len(res)
    assert rounds == (2 if repeat else 1)
    ranging = flags.index(False)
    assert 2 <= ranging <= 6
    assert flags == [True] * ranging + [False] * (3 * rounds)
    for d in res[-1]["chans"].values():
        assert not d["clip"]


def test_his10_5_xy_ranging_capture_is_power_checked():
    """The capture that ranges at a raised level is an output at that level: it is
    judged against Max. output power like every other full-level capture."""
    cfg = _xy_cfg(averages=2, gen_limit=0.05, max_power=1.0)
    w, dev, res = _xy_worker(cfg)
    seen = []
    orig = w._check_xy_power
    w._check_xy_power = lambda *a: (seen.append(a[3]), orig(*a))[1]
    w.progress.connect(lambda i, n: w.set_gen_limit(12.0) if i == 1 else None)
    w._measure(dev)
    # full-level, 1st average capture, ranging at the raised level, 2 averaged captures
    assert len(seen) == 5
    assert res and all(not d["clip"] for d in res[-1]["chans"].values())


def test_his10_5_xy_power_lowered_during_ranging_capture_ranges_again():
    """Max. output power and power lowered to 0.4 W on the Amplifier tab while the ranging
    capture at the raised level (4 V pk, 1 W) runs: that capture is not judged against the
    new limit (a limit lowered during a capture must not stop the run, HIS8-1); the ranges
    are set again at the new level and the run ends at 0.4 W (review HIS10-5, fix
    verification)."""
    cfg = _xy_cfg(averages=2, gen_limit=0.05)
    w, dev, res = _xy_worker(cfg)
    flags = _count_captures(w)
    w.progress.connect(lambda i, n: w.set_gen_limit(12.0) if i == 1 and len(flags) == 3
                       else None)
    acq = dev.acquire
    pushed = []

    def acquire(*a, **k):
        # the first acquire of the ranging capture: an autoranged one after an averaged one
        if not pushed and flags and flags[-1] is True and False in flags:
            pushed.append(True)
            w.set_setup(load=8.0, max_power=0.4, power=0.4)
        return acq(*a, **k)
    dev.acquire = acquire
    w._measure(dev)                                # no "above the power limit" stop
    assert pushed
    # probe, full level, 1st averaged, then the climb to the raised level (the setup changes in
    # its first capture; it ends where the output is the one wanted, SQ24-1), ranging, 2 averaged
    assert flags[:3] == [True, True, False] and flags[-2:] == [False, False]
    assert 2 <= len(flags[3:-2]) <= 5 and all(flags[3:-2])
    r = res[-1]
    assert r["power_achieved"] == pytest.approx(0.4, rel=0.02)
    assert r["amp"] == pytest.approx(math.sqrt(2 * 0.4 * 8.0) / r["gain"], rel=0.02)
    for d in r["chans"].values():
        assert not d["clip"] and d["range"] <= 4.0


# --------------------------------------------------------------------------- HIS10-6
class PickupCH1(xy_tab.SimXY):
    """CH1's input open, picking up 3 % of CH2's output (test_fix9_step_xy's PickupCH1)."""
    def _channel(self, ch, fs, n, t0):
        if ch == 0 and self.kind == "Sine":
            return 0.03 * super()._channel(1, fs, n, t0)
        return super()._channel(ch, fs, n, t0)


class PickupCH2(xy_tab.SimXY):
    """CH2's lead off, picking up 2 % of the left output (the second reviewer's case)."""
    def _channel(self, ch, fs, n, t0):
        y = super()._channel(0, fs, n, t0)
        return y if ch == 0 else 0.02 * y


class QuietCH2(xy_tab.SimXY):
    """Both channels alive, CH2 at 30 % of CH1 (a much quieter but working channel)."""
    def _channel(self, ch, fs, n, t0):
        y = super()._channel(ch, fs, n, t0)
        return 0.3 * y if ch == 1 and self.kind == "Sine" else y


@pytest.mark.parametrize("devcls, dead, live", [(PickupCH1, 0, 1), (PickupCH2, 1, 0)])
def test_his10_6_xy_pickup_on_open_input_is_no_signal(app, monkeypatch, devcls, dead, live):
    """3 % / 2 % of the other output passed the absolute 2 mV / gain 0.05 test and was
    analysed as a transfer curve (a copy of the other channel's), "Done" without a
    warning."""
    monkeypatch.setattr(xy_tab, "SimXY", devcls)
    w = xy_tab.XYWorker(_xy_cfg(averages=2))
    res, statuses, failed = [], [], []
    w.result.connect(res.append)
    w.status.connect(statuses.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed
    r = res[-1]
    assert r["dead"] == [dead]
    assert sorted(r["chans"]) == [live]
    assert statuses[-1].startswith(f"Done · ⚠ Hardly any signal at CH{dead + 1}")


@pytest.mark.parametrize("devcls", [xy_tab.SimXY, QuietCH2])
def test_his10_6_xy_live_channels_are_kept(app, monkeypatch, devcls):
    """No false refusal: both outputs of the simulated amplifier, and a channel at 30 % of
    the other, are both measured."""
    monkeypatch.setattr(xy_tab, "SimXY", devcls)
    w = xy_tab.XYWorker(_xy_cfg(averages=1))
    res, statuses = [], []
    w.result.connect(res.append)
    w.status.connect(statuses.append)
    w.run()
    r = res[-1]
    assert r["dead"] == [] and sorted(r["chans"]) == [0, 1]
    assert statuses[-1] == "Done"


def test_his10_6_xy_input_mode_unchanged(app):
    """Input and output: CH1 is the generator, a few % of CH2 there is not 'no signal'
    (only CH2 is an output)."""
    w, dev, res = _xy_worker(_xy_cfg(mode=0, averages=1, power=0.01))
    w._measure(dev)
    assert res[-1]["dead"] == [] and sorted(res[-1]["chans"]) == [1]


def test_his10_6_xy_summary_names_the_pickup_channel(app, monkeypatch):
    monkeypatch.setattr(xy_tab, "SimXY", PickupCH1)
    w = xy_tab.XYWorker(_xy_cfg(averages=1))
    res = []
    w.result.connect(res.append)
    w.run()
    tab = xy_tab.XYTab()
    try:
        tab._on_result(res[-1])
        text = tab.summary.text()
        assert "CH1: hardly any signal" in text and "not measured" in text
        assert "CH2" in text
    finally:
        tab.close()


# --------------------------------------------------------------------------- HIS10-9
def _fake_worker_class(signals, first_run, later_run):
    """A QThread with the given signals; the first instance runs first_run(self), the
    others later_run(self). Nothing is opened."""
    from PySide6.QtCore import QThread
    ns = dict(signals)
    made = []
    gate = threading.Event()

    def __init__(self, cfg):
        QThread.__init__(self)
        self.cfg = cfg
        self.first = not made
        made.append(self)

    def run(self):
        (first_run if self.first else later_run)(self)

    ns.update(__init__=__init__, run=run, stop=lambda self: gate.set(),
              set_gen_limit=lambda self, *a: None, set_setup=lambda self, **k: None)
    cls = type("FakeWorker", (QThread,), ns)
    cls.made, cls.gate = made, gate
    return cls


def test_his10_9_xy_previous_workers_signals_do_not_touch_a_new_run(app, monkeypatch):
    """The previous run's `finished` (and its last status, progress and error), still
    queued when Start made a new worker, released the new run's HS3 guard, enabled its
    controls and overwrote its status. They must be dropped."""
    from PySide6.QtCore import Signal
    from scope_tab import DeviceGuard
    errors = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: errors.append(a[2])))

    def old(w):
        w.status.emit("old run done")
        w.progress.emit(7, 9)
        w.failed.emit("old run failed")

    def new(w):
        w.gate.wait(10)
        w.status.emit("new run done")

    Fake = _fake_worker_class(dict(status=Signal(str), progress=Signal(int, int),
                                   level=Signal(float, float), result=Signal(dict),
                                   failed=Signal(str)), old, new)
    monkeypatch.setattr(xy_tab, "XYWorker", Fake)
    guard = DeviceGuard()
    tab = xy_tab.XYTab(busy=guard)
    try:
        tab.simulate.setChecked(False)          # takes the guard (fake worker: no HS3)
        tab.start()
        w1 = tab.worker
        assert w1.wait(5000)
        assert not tab.is_running()             # its signals are still queued
        tab.start()
        w2 = tab.worker
        assert w2 is not w1 and w2.isRunning()
        pump(app, 0.3)                          # deliver the old run's signals
        assert guard.owner == xy_tab.OWNER, "the new run's HS3 guard was released"
        assert not tab.start_btn.isEnabled() and tab.stop_btn.isEnabled()
        assert tab.status.text() not in ("old run done", "Error: old run failed")
        assert errors == []
        assert tab.progress.value() != 7
        Fake.gate.set()
        assert w2.wait(5000)
        assert pump(app, 2.0, lambda: guard.owner is None)
        assert tab.start_btn.isEnabled()
        assert tab.status.text() == "new run done"   # the current worker's signals pass
    finally:
        Fake.gate.set()
        for w in Fake.made:
            w.wait(5000)
        tab.close()


def test_his10_9_xy_simulated_run_still_reports(app):
    """The current worker's status, progress and finished reach the tab."""
    tab = xy_tab.XYTab()
    try:
        tab.simulate.setChecked(True)
        tab.averages.setValue(2)
        tab.start()
        assert pump(app, 60, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.status.text() == "Done"
        assert tab.progress.value() == 2 and tab.progress.maximum() == 2
        assert tab.result is not None and tab.start_btn.isEnabled()
        tab.start()                              # a second run on the same tab
        assert pump(app, 60, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.status.text() == "Done" and tab.start_btn.isEnabled()
    finally:
        tab.close()


def _floor_rec():
    return {(0, 0.2): dict(noise=1e-5, a_noise=1e-5, hum=0.0, f_low=13.0, f_high=20e3,
                           fs=195312.5, n=131072, probe=1.0, hw=0.2, simulate=False)}


def test_his10_9_hum_previous_workers_signals_do_not_touch_a_new_run(app, monkeypatch):
    """As for XY: the old run's finished, failed, status, info, result and floor."""
    from PySide6.QtCore import Signal
    from scope_tab import DeviceGuard
    errors = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: errors.append(a[2])))
    old_result, new_result = object(), object()

    def old(w):
        w.status.emit("old run done")
        w.info.emit("old info")
        w.result.emit(old_result)
        w.floor.emit(_floor_rec())
        w.failed.emit("old run failed")

    def new(w):
        w.gate.wait(10)
        w.info.emit("new info")
        w.result.emit(new_result)
        w.status.emit("new run done")

    Fake = _fake_worker_class(dict(result=Signal(object), floor=Signal(object),
                                   status=Signal(str), info=Signal(str),
                                   failed=Signal(str)), old, new)
    monkeypatch.setattr(hum_tab, "HumWorker", Fake)
    guard = DeviceGuard()
    tab = hum_tab.HumTab(busy=guard)
    seen = []
    tab._on_result = lambda d, *a, **k: seen.append(d)
    try:
        tab.simulate.setChecked(False)
        tab.start()
        w1 = tab.worker
        assert w1.wait(5000)
        assert not tab.is_running()
        tab.start()
        w2 = tab.worker
        assert w2 is not w1 and w2.isRunning()
        pump(app, 0.3)
        assert guard.owner == hum_tab.OWNER, "the new run's HS3 guard was released"
        assert not tab.measure_btn.isEnabled() and not tab.cont_btn.isEnabled()
        assert tab.stop_btn.isEnabled()
        assert tab.status.text() not in ("old run done", "Error: old run failed")
        assert tab.acq_label.text() != "old info"
        assert seen == [] and tab.floor_data == {} and errors == []
        Fake.gate.set()
        assert w2.wait(5000)
        assert pump(app, 2.0, lambda: guard.owner is None)
        assert tab.measure_btn.isEnabled()
        assert seen == [new_result]
        assert tab.acq_label.text() == "new info"
        assert tab.status.text() == "new run done"
    finally:
        Fake.gate.set()
        for w in Fake.made:
            w.wait(5000)
        tab.close()


def test_his10_9_hum_simulated_run_and_recolour_still_work(app, monkeypatch):
    """The current worker's result, info and status reach the tab, and a palette change
    (a direct _on_result call, no sender) still redraws."""
    monkeypatch.setattr(hum_tab, "time", SimpleNamespace(sleep=lambda s: None,
                                                         strftime=time.strftime,
                                                         monotonic=time.monotonic))
    tab = hum_tab.HumTab()
    try:
        tab.simulate.setChecked(True)
        tab.n_avg.setValue(1)
        tab.range.setCurrentIndex(tab.range.findData(0.8))
        tab.start(False)
        assert pump(app, 60, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.last is not None
        assert tab.status.text().startswith("Done")
        assert "kSa/s" in tab.acq_label.text()
        assert tab.measure_btn.isEnabled()
        calls = []
        orig = tab._on_result
        tab._on_result = lambda d, *a, **k: (calls.append(k), orig(d, *a, **k))
        from PySide6.QtCore import QEvent
        tab.changeEvent(QEvent(QEvent.PaletteChange))
        assert calls == [dict(rezoom=False, update_status=False)]
    finally:
        tab.close()


@pytest.mark.parametrize("cls", ["xy", "hum"])
def test_his10_9_direct_calls_are_not_stale(app, cls):
    """A slot called directly (no sender) is not dropped."""
    from scope_tab import DeviceGuard
    guard = DeviceGuard()
    mod = xy_tab if cls == "xy" else hum_tab
    tab = (xy_tab.XYTab if cls == "xy" else hum_tab.HumTab)(busy=guard)
    try:
        assert not tab._stale_sender()
        guard.acquire(mod.OWNER)
        tab._holding = True
        tab._on_status("x")
        assert tab.status.text() == "x"
        tab._on_finished()
        assert guard.owner is None
    finally:
        tab.close()
