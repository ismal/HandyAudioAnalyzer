"""Sixth review (2026-12) fixes for Square & stability and XY transfer:

LIM6-3  lowering the generator limit mid-burst rebuilds the buffer at the new burst
        level so the quiet tail stays at the reference level (no false gain dip)
LIM6-8  limits and setup (load / max power / target power) are adopted during settle and
        capture and reach the results; XY recomputes its target from the fresh values
XS6-7   _current_amp() returns the measured amplitude from the device fallback
XS6-8   update_from_setup uses a callable getattr guard for set_gen_limit
XS6-6   XY CSV includes the achieved power and a "not measured" row for dead channels
DSP6-4  the driven oscillation call passes clipped=clip[ch]; the clipped verdict is shown
        in the summary and survives CSV export

Simulation only: nothing here opens the HS3.
"""
import math
import os
import re
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                             # noqa: E402
import pytest                                                  # noqa: E402
from PySide6.QtWidgets import QApplication                     # noqa: E402

import step_tab as st                                          # noqa: E402
import xy_tab                                                  # noqa: E402


@pytest.fixture(scope="module")
def app():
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


def _wait(app, cond, timeout=30):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert cond(), "condition not reached in time"


def _rec_cfg(**kw):
    c = dict(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0], level=2.0,
             burst_ms=50, rec_freq=1000.0, max_power=15.0, load=8.0, overdrive=6,
             averages=1, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _recovery_with_trigger(trigger, **cfg_kw):
    """Run _recovery(SimStep); trigger(worker) is called after the burst buffer is sent;
    records every (amplitude, buffer) sent with dev.arbitrary and returns the result."""
    cfg = _rec_cfg(**cfg_kw)
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(1)
    drives = []
    orig = dev.arbitrary

    def arbitrary(buf, fa, amplitude):
        arr = np.asarray(buf, float)
        drives.append((float(amplitude), arr.copy()))
        out = orig(buf, fa, amplitude)
        if len(drives) == 3 and trigger is not None:
            trigger(w)
        return out

    dev.arbitrary = arbitrary
    out = []
    w.result.connect(out.append)
    w._recovery(dev)
    return w, dev, drives, out[-1] if out else None


def _tail_peak(buf):
    """Peak of the quiet part (second half) of the generator buffer."""
    return float(np.max(np.abs(np.asarray(buf, float)[len(buf) // 2:])))


# --------------------------------------------------------------------------- LIM6-3
def test_lim6_3_lowered_limit_rebuilds_buffer_and_keeps_quiet_tail():
    """Lowering the limit after the burst buffer was built must rebuild it at the new
    burst level with quiet_rel = quiet_ref / new_burst: the quiet tail stays at the
    reference level, so there is no false gain dip."""
    w, dev, drives, r = _recovery_with_trigger(lambda w: w.set_gen_limit(0.2))
    quiet_in = drives[1][0]                       # flat quiet reference drive
    assert len(drives) >= 4, "the arbitrary buffer was not rebuilt"
    burst_amp, buf = drives[-1]
    assert burst_amp == pytest.approx(0.2)
    # tail relative to peak times the amplitude == the quiet reference level
    assert burst_amp * _tail_peak(buf) == pytest.approx(quiet_in, rel=0.02)
    m = r["chans"][0]["metrics"]
    assert m["dip_db"] > -0.5, m
    assert m["t_1db"] == 0.0
    assert r["amp"] == pytest.approx(0.2)
    assert dev.amp == pytest.approx(0.2)


def test_lim6_3_lowered_limit_below_plus_6_db_is_refused():
    """A limit lowered so far that the burst is less than +6 dB above the quiet tone is
    refused cleanly before another burst buffer is driven."""
    cfg = _rec_cfg()
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    drives = []
    orig = dev.arbitrary

    def arbitrary(buf, fa, amplitude):
        drives.append(float(amplitude))
        out = orig(buf, fa, amplitude)
        if len(drives) == 3:
            w.set_gen_limit(0.1)                  # quiet_in ~0.078: below +6 dB
        return out

    dev.arbitrary = arbitrary
    with pytest.raises(RuntimeError, match="puts the burst at"):
        w._recovery(dev)
    assert len(drives) == 3                       # refused before driving a new burst


# --------------------------------------------------------------------------- XS6-7
def test_xs6_7_current_amp_device_fallback_returns_amplitude():
    w = st.StepWorker(SimpleNamespace())
    assert w._current_amp(SimpleNamespace(amp=1.25)) == pytest.approx(1.25)

    class Gen:
        amplitude = 0.7

    assert w._current_amp(SimpleNamespace(gen=Gen())) == pytest.approx(0.7)
    assert w._current_amp(SimpleNamespace()) is None


# --------------------------------------------------------------------------- LIM6-8
def test_lim6_8_settle_adopts_limit_and_lowers_at_once(monkeypatch):
    """_settle() polls the stop callback; the limit pushed during a long settle must be
    adopted and the generator lowered to it at once."""
    cfg = SimpleNamespace(simulate=False, gen_limit=12.0, channels=[0])
    w = st.StepWorker(cfg)
    w._driven = 1.0

    class Dev:
        amp = 1.0

        def set_amplitude(self, a):
            self.amp = a

    dev = Dev()
    seen = []

    def fake_wait(seconds, should_stop=None):
        seen.append(seconds)
        w.set_gen_limit(0.3)
        should_stop()
        assert dev.amp <= 0.3 + 1e-9
        assert w._driven <= 0.3 + 1e-9

    monkeypatch.setattr(st, "wait", fake_wait)
    w._settle(1.3, dev)
    assert seen == [pytest.approx(1.3)]
    assert cfg.gen_limit == pytest.approx(0.3)


def test_lim6_8_capture_hidden_lowering_is_synced_to_amp_and_level(app):
    """A limit lowered inside _capture() lowers the drive there; _sync_after_capture
    reports it back (amplitude and level signal) for the result/status."""
    cfg = SimpleNamespace(run=1, mode=0, simulate=True, gen_limit=12.0, level=2.0,
                          channels=[0], freq=1000.0, averages=1, repeat=False, load=8.0,
                          max_power=15.0, load_note="8")
    w = st.StepWorker(cfg)
    w._driven = 1.0
    levels = []
    w.level.connect(lambda a, g: levels.append((a, g)))

    class Dev:
        amp = 1.0
        acqs = 0

        def set_amplitude(self, a):
            self.amp = a

        def acquire(self, fs, n):
            self.acqs += 1
            if self.acqs == 1:
                w.set_gen_limit(0.3)
            return fs, np.zeros(n), np.zeros(n)

        def ranges(self, ch):
            return [1.0, 2.0, 4.0, 8.0]

        def set_range(self, ch, r):
            return r

    dev = Dev()
    fs, xs, clip = w._capture(dev, 1.0, 8, [8.0, 8.0])
    assert w._driven == pytest.approx(0.3) and dev.amp == pytest.approx(0.3)
    amp = w._sync_after_capture(dev, 1.0, gain=20.0)
    assert amp == pytest.approx(0.3)
    assert levels and levels[-1] == pytest.approx((0.3, 20.0))


def test_lim6_8_square_result_and_status_use_lowered_capture_amplitude():
    """The limit lowered before the last capture of a square-wave run: the hidden
    lowering in _capture must reach the result amplitude and the level signal (not the
    stale pre-lowering amplitude)."""
    cfg = SimpleNamespace(run=1, mode=0, simulate=True, gen_limit=12.0, level=2.0,
                          channels=[0, 1], freq=1000.0, averages=1, repeat=False,
                          load=8.0, max_power=15.0, load_note="8")
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    levels, results = [], []
    w.level.connect(lambda a, g: levels.append(a))
    w.result.connect(results.append)
    orig_target = w._target_amp
    calls = {"n": 0}

    def target_amp(gain, amp, dev_, force=False):
        out = orig_target(gain, amp, dev_, force=force)
        calls["n"] += 1
        if calls["n"] == 3:                       # the averages-loop decision
            w.set_gen_limit(0.06)
        return out

    w._target_amp = target_amp
    w._square(dev)
    assert results
    r = results[-1]
    assert r["amp"] == pytest.approx(0.06)
    assert levels and levels[-1] == pytest.approx(0.06)
    assert dev.amp == pytest.approx(0.06)


def test_lim6_8_setup_pending_values_adopted_thread_safely():
    cfg = SimpleNamespace(gen_limit=12.0, level=2.0, load=8.0, max_power=15.0, power=1.0)
    w = st.StepWorker(cfg)
    w.set_gen_limit(0.4)
    w.set_level(1.5)
    w.set_setup(load=4.0, max_power=2.0, power=0.5)
    assert w._adopt_limit() is True
    assert cfg.gen_limit == pytest.approx(0.4)
    assert cfg.level == pytest.approx(1.5)
    assert cfg.load == pytest.approx(4.0)
    assert cfg.max_power == pytest.approx(2.0)
    assert cfg.power == pytest.approx(0.5)
    assert w._adopt_limit() is False


def test_lim6_8_check_power_uses_fresh_load_and_power_limit():
    cfg = _rec_cfg(gen_limit=12.0, load=8.0, max_power=15.0)
    w = st.StepWorker(cfg)
    w.set_setup(load=4.0, max_power=1.0)
    xs = [np.full(8, 3.0), np.zeros(8)]           # 3 V pk into 4 Ω = 1.125 W > 1 W
    with pytest.raises(RuntimeError, match=r"4 Ω.*1 W"):
        w._check_power(xs=xs)


def test_lim6_8_recovery_uses_fresh_load_and_keeps_tail_at_reference():
    """A load change mid-recovery recomputes vin_lim/burst from the fresh load, rebuilds
    the buffer keeping the quiet tail at the reference level, and reports the power into
    the new load."""
    w, dev, drives, r = _recovery_with_trigger(lambda w: w.set_setup(load=4.0))
    quiet_ref = drives[1][0]
    assert len(drives) >= 4
    old_burst = drives[2][0]
    new_amp, buf = drives[-1]
    assert new_amp < old_burst
    assert new_amp == pytest.approx(old_burst / np.sqrt(2.0), rel=0.02)
    assert new_amp * _tail_peak(buf) == pytest.approx(quiet_ref, rel=0.02)
    expect_q = (r["gain"] * quiet_ref) ** 2 / (2 * 4.0)
    assert r["chans"][0]["quiet_w"] == pytest.approx(expect_q, rel=0.03)


def test_lim6_8_recovery_refuses_burst_invalid_after_max_power_lowered():
    """Lowering Max. output power so that the new power limit no longer allows a +6 dB
    burst re-checks the planned burst and refuses it before driving another one."""
    cfg = _rec_cfg()
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    drives = []
    orig = dev.arbitrary

    def arbitrary(buf, fa, amplitude):
        drives.append(float(amplitude))
        out = orig(buf, fa, amplitude)
        if len(drives) == 3:
            w.set_setup(max_power=0.1)
        return out

    dev.arbitrary = arbitrary
    with pytest.raises(RuntimeError, match="puts the burst at"):
        w._recovery(dev)
    assert len(drives) == 3


def test_lim6_8_xy_worker_recomputes_target_from_fresh_setup(app):
    """4 W into 8 Ω lowered mid-run to max 2 W into 4 Ω: the XY worker must lower its
    drive to the fresh target and report the fresh power and load."""
    cfg = SimpleNamespace(run=1, mode=0, freq=1000.0, power=4.0, averages=2,
                          repeat=False, channels=[1], load=8.0, max_power=15.0,
                          gen_limit=12.0, simulate=True)
    w = xy_tab.XYWorker(cfg)
    dev = xy_tab.SimXY(cfg)
    dev.should_stop = lambda: False
    results, levels = [], []
    w.result.connect(results.append)
    w.level.connect(lambda a, g: levels.append(a))
    state = {"triggered": False}
    amps = []
    orig_acq = dev.acquire

    def acquire(fs, n):
        if state["triggered"]:
            amps.append(dev.amp)
        return orig_acq(fs, n)

    dev.acquire = acquire
    orig_cap = w._capture

    def capture(dev_, *a, **k):
        out = orig_cap(dev_, *a, **k)
        if not state["triggered"]:
            state["triggered"] = True
            w.set_setup(max_power=2.0, load=4.0, power=2.0)
        return out

    w._capture = capture
    w._measure(dev)
    assert results
    r = results[-1]
    assert r["power"] == pytest.approx(2.0)
    assert r["load"] == pytest.approx(4.0)
    fresh = math.sqrt(2 * 2.0 * 4.0) / r["gain"]
    old = math.sqrt(2 * 4.0 * 8.0) / r["gain"]
    assert r["amp"] == pytest.approx(fresh, rel=0.02)
    assert r["amp"] < 0.75 * old
    assert r["power_achieved"] == pytest.approx(2.0, rel=0.05)
    assert amps and max(amps) <= fresh * 1.02
    assert max(levels) <= fresh * 1.02


# --------------------------------------------------------------------------- XS6-8
@pytest.mark.parametrize("cls", [st.StepTab, xy_tab.XYTab])
def test_xs6_8_update_from_setup_pushes_to_running_worker_and_guards(app, cls):
    tab = cls()
    setup = FakeSetup(gen=12.0, load=8.0, maxp=15.0)
    tab.setup = setup
    tab.update_from_setup()
    tab.power.setValue(4.0) if hasattr(tab, "power") else None

    class FakeWorker:
        def __init__(self):
            self.limits, self.setups = [], []

        def isRunning(self):
            return True

        def set_gen_limit(self, lim):
            self.limits.append(lim)

        def set_setup(self, **kw):
            self.setups.append(kw)

    fake = FakeWorker()
    tab.worker = fake
    setup._gen, setup._load, setup._maxp = 0.5, 4.0, 2.0
    tab.update_from_setup()
    assert fake.limits == [pytest.approx(0.5)]
    assert fake.setups and fake.setups[-1]["load"] == pytest.approx(4.0)
    assert fake.setups[-1]["max_power"] == pytest.approx(2.0)
    if hasattr(tab, "power"):
        assert fake.setups[-1]["power"] == pytest.approx(2.0)

    class OtherWorker:                           # no setters at all: must not raise
        def isRunning(self):
            return True

    tab.worker = OtherWorker()
    tab.update_from_setup()
    tab.worker = None
    tab.setup = None
    tab.update_from_setup()
    tab.close()


# --------------------------------------------------------------------------- XS6-6
def test_xs6_6_xy_csv_has_achieved_power_and_dead_channel(app, monkeypatch, tmp_path):
    import settings_store
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(xy_tab.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "xy.csv"), "CSV")))
    orig = xy_tab.SimXY.amplifier.__func__

    def amplifier(cls, x, ch):
        return np.zeros_like(x) if ch == 1 else orig(cls, x, ch)

    monkeypatch.setattr(xy_tab.SimXY, "amplifier", classmethod(amplifier))
    tab = xy_tab.XYTab()
    tab.setup = FakeSetup(gen=0.3, load=8.0, maxp=15.0)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.averages.setValue(1)
    tab.mode.setCurrentIndex(1)                   # both outputs
    tab.freq.setText("1k")
    tab.power.setValue(4.0)
    tab.start()
    try:
        _wait(app, lambda: not tab.is_running())
    finally:
        tab.close()
    r = tab.result
    assert r is not None and r["dead"] == [1]
    assert r["power_achieved"] < 0.999 * r["power"]
    tab.export_csv()
    path = tmp_path / "xy.csv"
    text = path.read_text(encoding="utf-8")
    assert "4 W requested" in text
    assert f"{r['power_achieved']:.6g} W" in text
    assert "achieved" in text
    assert "not measured" in text and "# CH2" in text


# --------------------------------------------------------------------------- DSP6-4
def test_dsp6_4_clipped_driven_capture_is_passed_and_shown(app, monkeypatch, tmp_path):
    """A clipped driven capture passes clipped=True to sa.oscillation; its 'clipped'
    verdict is written to the summary as 'no verdict' and kept in the CSV export."""
    import settings_store
    cfg = SimpleNamespace(run=1, mode=1, osc_freq=1000.0, level=2.0, channels=[0, 1],
                          repeat=False, load_note="8", load=8.0, max_power=15.0,
                          gen_limit=12.0, simulate=True)
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(1)
    orig_sr = dev.set_range
    dev.set_range = lambda ch, r: orig_sr(ch, 2.0)     # force the driven output to clip
    calls = []
    orig_osc = st.sa.oscillation

    def osc(x, fs, f0=None, band=st.sa.OSC_BAND, clipped=False):
        calls.append((f0, bool(clipped)))
        return orig_osc(x, fs, f0=f0, band=band, clipped=clipped)

    monkeypatch.setattr(st.sa, "oscillation", osc)
    out = []
    w.result.connect(out.append)
    w._oscillation(dev)
    assert out
    r = out[-1]
    assert any(f0 is not None and cl for f0, cl in calls), calls
    assert r["chans"][0]["clip"] is True
    assert r["chans"][0]["driven"]["verdict"] == "clipped"

    tab = st.StepTab()
    tab._draw_osc(r)
    text = re.sub("<[^>]+>", "", tab.summary.text())
    assert "no verdict" in text and "output clipped" in text

    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(st.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "osc.csv"), "CSV")))
    tab.result = r
    tab.export_csv()
    csv_text = (tmp_path / "osc.csv").read_text(encoding="utf-8")
    assert ",driven,clipped," in csv_text
    tab.close()
