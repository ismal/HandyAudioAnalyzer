"""Ninth review (2026-12) fixes for Square & stability and XY transfer:

HIS9-1  Oscillation check, CH1 + CH2: a channel with hardly any signal at the gain capture
        (lead off, pickup on an open input) gets the verdict "no signal" (idle and driven)
        instead of "none", shown in the summary, and the final status warns. Square part:
        such a channel's noise is not reported as a step response (no metrics; "no signal"
        in the summary, result and CSV), the level comes from the live channel
HIS9-3  Oscillation check: the per-record power check comes after the setup-restart check,
        against the limit the record was taken at, with POWER_MARGIN: lowering Max. output
        power mid-run re-levels instead of failing. Overload recovery: a burst captured
        while the power limit / load changed is redone at the new level (not judged against
        the new limit), and a lowered power limit lowers the drive at once in a settle
HIS9-4  Overload recovery: a burst rebuilt mid-average settles before it is captured
HIS9-7  XY: the power check uses the output's fundamental; a parasitic burst on the peaks no
        longer stops the run, a raw peak far above the limit still does

Simulation only: nothing here opens the HS3, writes settings or files.
"""
import math
import os
import sys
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


def _osc_cfg(**kw):
    c = dict(run=1, mode=1, simulate=True, gen_limit=12.0, level=2.0, channels=[0, 1],
             osc_freq=1000.0, freq=1000.0, averages=1, repeat=False, load=8.0,
             max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _sq_cfg(**kw):
    c = dict(run=1, mode=0, simulate=True, gen_limit=12.0, level=2.0, channels=[0, 1],
             freq=1000.0, averages=2, repeat=False, load=8.0, max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _rec_cfg(**kw):
    c = dict(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0], level=2.0,
             burst_ms=50, rec_freq=1000.0, max_power=15.0, load=8.0, overdrive=6,
             averages=1, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _xy_cfg(**kw):
    c = dict(run=1, mode=1, freq=1000.0, power=1.0, averages=2, repeat=False,
             channels=[0, 1], load=8.0, max_power=1.0, gen_limit=12.0, simulate=True)
    c.update(kw)
    return SimpleNamespace(**c)


def _worker(cls, devcls, cfg):
    """A worker, its simulated device (devcls(cfg)) and the list its results go to."""
    w = cls(cfg)
    dev = devcls(cfg)
    dev.should_stop = lambda: False
    res = []
    w.result.connect(res.append)
    if cls is xy_tab.XYWorker:
        w._p_actual, w._dead = None, []
    return w, dev, res


class DeadCH1(st.SimStep):
    """CH1's lead is off: nothing but the scope's noise."""
    def _channel(self, ch, fs, n, t0):
        if ch == 0:
            return np.zeros(n)
        return super()._channel(ch, fs, n, t0)


class PickupCH1(st.SimStep):
    """CH1's input is open and picks up 3 % of CH2's output."""
    def _channel(self, ch, fs, n, t0):
        if ch == 0:
            return 0.03 * super()._channel(1, fs, n, t0)
        return super()._channel(ch, fs, n, t0)


# --------------------------------------------------------------------------- HIS9-1
def test_his9_1_dead_channel_gets_no_signal_verdict():
    """The reviewer's reproduction: CH1 lead off read "ok"/"none" idle and driven."""
    w, dev, res = _worker(st.StepWorker, DeadCH1, _osc_cfg())
    w._oscillation(dev)
    r = res[-1]
    assert r["dead"] == [0]
    d0, d1 = r["chans"][0], r["chans"][1]
    assert d0["idle"]["verdict"] == "no signal" and d0["driven"]["verdict"] == "no signal"
    assert d0["no_signal"] and not d1["no_signal"]
    # the live channel keeps its own verdict (the simulated CH2 oscillates on its peaks)
    assert d1["driven"]["verdict"] == "oscillation"
    # the level comes from the live channel
    assert r["gain"] == pytest.approx(st.SimStep.CH[1]["gain"], rel=0.05)


def test_his9_1_pickup_on_open_input_is_no_signal():
    """3 % of the other channel (pickup on an open input) passes the absolute 2 mV / gain
    0.05 test but is still flagged: below 5 % of the louder channel."""
    w, dev, res = _worker(st.StepWorker, PickupCH1, _osc_cfg())
    w._oscillation(dev)
    r = res[-1]
    assert r["dead"] == [0]
    assert r["chans"][0]["driven"]["verdict"] == "no signal"


def test_his9_1_both_channels_live_keep_their_verdicts():
    w, dev, res = _worker(st.StepWorker, st.SimStep, _osc_cfg())
    w._oscillation(dev)
    r = res[-1]
    assert r["dead"] == []
    for d in r["chans"].values():
        assert not d["no_signal"]
        assert d["idle"]["verdict"] != "no signal" and d["driven"]["verdict"] != "no signal"


def test_his9_1_no_signal_flags_per_channel_criterion():
    """_check_gain's criterion per channel (as XY5-1) and 5 % of the louder channel."""
    w = st.StepWorker(_osc_cfg())
    assert w._no_signal([1.0, 0.9], 0.05) == []
    assert w._no_signal([1.0, 1.5e-3], 0.05) == [1]           # below 2 mV
    assert w._no_signal([0.04, 1.0], 0.05) == [0]             # below 5 % of CH2
    assert w._no_signal([0.2, 0.3], 0.05) == []               # gain 4 and 6: both live


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("gen_limit, extra", [(12.0, False), (0.05, True)])
def test_his9_1_final_status_warns(app, monkeypatch, mode, gen_limit, extra):
    """Oscillation check and (square part) square wave."""
    monkeypatch.setattr(st, "SimStep", DeadCH1)
    cfg = (_sq_cfg if mode == 0 else _osc_cfg)(gen_limit=gen_limit, averages=1)
    w = st.StepWorker(cfg)
    statuses, failed = [], []
    w.status.connect(statuses.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed
    assert statuses[-1].startswith("Done · ⚠ Hardly any signal at CH1 (check the wiring)")
    assert ("generator limit" in statuses[-1]) == extra


@pytest.mark.parametrize("mode", [0, 1])
def test_his9_1_plain_done_without_dead_channel(app, mode):
    w = st.StepWorker((_sq_cfg if mode == 0 else _osc_cfg)(averages=1))
    statuses = []
    w.status.connect(statuses.append)
    w.run()
    assert statuses[-1] == "Done"


def test_his9_1_summary_shows_no_signal(app):
    w, dev, res = _worker(st.StepWorker, DeadCH1, _osc_cfg())
    w._oscillation(dev)
    tab = st.StepTab()
    tab.mode.setCurrentIndex(1)
    tab._on_result(res[-1])
    text = tab.summary.text()
    ch1 = text.split("CH2")[0]
    assert ch1.count("no signal") == 2                # idle and driven
    assert "none (largest line" not in ch1
    tab.close()


def test_his9_1_square_dead_channel_reports_no_metrics():
    """The reviewer's t2.py: CH1 lead off in Square wave mode read pp 3 uV and an
    overshoot of 130-750 % as a result."""
    w, dev, res = _worker(st.StepWorker, DeadCH1, _sq_cfg())
    w._square(dev)
    r = res[-1]
    assert r["dead"] == [0]
    d0, d1 = r["chans"][0], r["chans"][1]
    assert d0["no_signal"] and d0["metrics"] is None
    assert len(d0["y"]) == len(d1["y"])                # the trace / CSV column is kept
    assert not d1["no_signal"] and d1["metrics"] is not None
    # the level from the live channel: 2 V pk on CH2
    assert r["gain"] == pytest.approx(st.SimStep.CH[1]["gain"], rel=0.05)
    assert d1["metrics"]["pp"] / 2 == pytest.approx(2.0, rel=0.05)


def test_his9_1_square_pickup_on_open_input_reports_no_metrics():
    w, dev, res = _worker(st.StepWorker, PickupCH1, _sq_cfg())
    w._square(dev)
    r = res[-1]
    assert r["dead"] == [0] and r["chans"][0]["metrics"] is None


def test_his9_1_square_live_channels_unchanged():
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg())
    w._square(dev)
    r = res[-1]
    assert r["dead"] == []
    for d in r["chans"].values():
        assert not d["no_signal"] and d["metrics"] is not None


def test_his9_1_square_amp_is_finite_on_noise(monkeypatch):
    """Plateaus found in a dead channel's noise can be NaN; max() then made the gain NaN
    and the averaging restarted for ever (amp != a0 with NaN)."""
    monkeypatch.setattr(st.sa, "square_metrics", lambda y, period: {"pp": float("nan")})
    x = np.where(np.arange(4096) % 1000 < 500, 1.0, -1.0)
    v = st.StepWorker._square_amp(x, 1e6)
    assert np.isfinite(v) and v == pytest.approx(1.0)


def test_his9_1_square_summary_and_csv_say_no_signal(app, monkeypatch, tmp_path):
    import settings_store
    w, dev, res = _worker(st.StepWorker, DeadCH1, _sq_cfg(averages=1))
    w._square(dev)
    tab = st.StepTab()
    tab._on_result(res[-1])
    text = tab.summary.text()
    ch1, ch2 = text.split("CH2")
    assert "no signal" in ch1 and "overshoot" not in ch1
    assert "overshoot" in ch2 and "no signal" not in ch2
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(st.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "sq.csv"), "CSV")))
    tab.export_csv()
    rows = (tmp_path / "sq.csv").read_text(encoding="utf-8").splitlines()
    assert "# CH1,no signal" in rows
    assert any(row.startswith("# CH2,pp=") for row in rows)
    tab.close()


# --------------------------------------------------------------------------- HIS9-3
def test_his9_3_oscillation_max_power_lowered_mid_record_relevels():
    """The reviewer's reproduction: 8 V pk (7 V after the simulated clipping, 3.06 W),
    Max. output power lowered 15 -> 3 W and the level clamped to 4.9 V pk during a driven
    record. The record taken at the old level used to fail the run."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _osc_cfg(level=8.0, channels=[0]))
    orig = w._capture
    n = {"i": 0}

    def cap(*a, **k):
        n["i"] += 1
        out = orig(*a, **k)
        if n["i"] == 4:                                # a driven record
            w.set_setup(load=8.0, max_power=3.0)
            w.set_level(4.9)
        return out
    w._capture = cap
    w._oscillation(dev)
    assert n["i"] >= 5                                 # the records were taken again
    r = res[-1]
    assert r["amp"] * r["gain"] == pytest.approx(4.9, rel=1e-6)


def test_his9_3_oscillation_record_check_has_power_margin():
    """Captured records are judged with POWER_MARGIN, as in Square and XY."""
    w = st.StepWorker(_osc_cfg(channels=[0], max_power=1.0))
    vpk = math.sqrt(1.05 * 2 * 8.0)                   # 1.05 W into 8 ohm
    w._check_power(xs=[np.full(8, vpk), np.zeros(8)])
    vpk = math.sqrt(1.2 * 2 * 8.0)
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._check_power(xs=[np.full(8, vpk), np.zeros(8)])
    # against the limit the record was taken at, not one adopted afterwards
    w.set_setup(max_power=0.5)
    w._check_power(xs=[np.full(8, math.sqrt(2 * 8.0))], max_power=1.0)
    assert w.cfg.max_power == 1.0


def _linear_sim(cfg):
    dev = st.SimStep(cfg)
    dev.CH = [dict(p, vmax=1e4) for p in st.SimStep.CH]      # never clips
    dev.should_stop = lambda: False
    dev.rng = np.random.default_rng(3)
    return dev


def test_his9_3_recovery_power_limit_lowered_during_burst_capture_relevels():
    """0 dB burst of a non-clipping amplifier: 15 W. Max. output power lowered to 6 W
    while it is captured: the 15 W capture used to be judged against 2 x 6 W and fail;
    now it is redone at the 6 W burst level."""
    cfg = _rec_cfg(overdrive=0)
    w = st.StepWorker(cfg)
    dev = _linear_sim(cfg)
    res = []
    w.result.connect(res.append)
    orig = dev.acquire
    n = {"burst": 0}

    def acquire(fs, n_):
        out = orig(fs, n_)
        if n_ == st.N_REC:
            n["burst"] += 1
            if n["burst"] == 1:
                w.set_setup(max_power=6.0)
        return out
    dev.acquire = acquire
    w._recovery(dev)
    r = res[-1]
    assert r["amp"] == pytest.approx(math.sqrt(2 * 6.0 * 8.0) / r["gain"], rel=1e-9)
    assert r["chans"][0]["burst_w"] == pytest.approx(6.0, rel=0.15)
    assert r["overdrive"] == pytest.approx(0.0, abs=1e-6)


def test_his9_3_recovery_lowered_power_limit_lowers_drive_at_once():
    """Lowered while the first burst settles: the drive drops to the new burst level in
    that settle (as for a lowered generator limit), before the buffer is rebuilt."""
    cfg = _rec_cfg()
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    events = []
    orig_arb, orig_amp, orig_acq = dev.arbitrary, dev.set_amplitude, dev.acquire

    def arbitrary(buf, fa, a):
        events.append(("arb", float(a)))
        out = orig_arb(buf, fa, a)
        if sum(e[0] == "arb" for e in events) == 3:   # the first burst
            w.set_setup(max_power=6.0)
        return out
    dev.arbitrary = arbitrary
    dev.set_amplitude = lambda a: (events.append(("amp", float(a))), orig_amp(a))[1]
    dev.acquire = lambda fs, n_: (events.append(("acq", n_)), orig_acq(fs, n_))[1]
    res = []
    w.result.connect(res.append)
    w._recovery(dev)
    i = [k for k, e in enumerate(events) if e[0] == "arb"][2]
    new_burst = 10 ** (6 / 20) * math.sqrt(2 * 6.0 * 8.0) / res[-1]["gain"]  # +6 dB, 6 W
    assert events[i + 1][0] == "amp"
    assert events[i + 1][1] == pytest.approx(new_burst, rel=1e-9)
    assert events[i + 1][1] < events[i][1]
    # then rebuilt at that level (the quiet tail at the reference) and measured there
    assert events[i + 2] == ("arb", pytest.approx(new_burst, rel=1e-9))
    assert res[-1]["amp"] == pytest.approx(new_burst, rel=1e-9)


def test_his9_3_drive_cap_is_the_generator_limit_outside_the_bursts():
    w = st.StepWorker(_osc_cfg(gen_limit=3.0))
    assert w._drive_cap() == 3.0


# --------------------------------------------------------------------------- HIS9-4
def test_his9_4_burst_rebuilt_mid_average_settles_before_capture():
    cfg = _rec_cfg(averages=2)
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    events = []
    orig_arb, orig_acq, orig_settle = dev.arbitrary, dev.acquire, w._settle
    dev.arbitrary = lambda buf, fa, a: (events.append("arb"), orig_arb(buf, fa, a))[1]
    dev.acquire = lambda fs, n_: (events.append("acq"), orig_acq(fs, n_))[1]
    w._settle = lambda s, d=None: (events.append(("settle", s)), orig_settle(s, d))[1]
    pushed = []

    def progress(i, n_):
        if i == 1 and not pushed:                     # after the first burst capture
            pushed.append(1)
            w.set_gen_limit(0.5)                       # the burst was 1.55 V pk
    w.progress.connect(progress)
    res = []
    w.result.connect(res.append)
    w._recovery(dev)
    assert pushed and res and res[-1]["amp"] == pytest.approx(0.5)
    last_arb = max(k for k, e in enumerate(events) if e == "arb")
    assert last_arb >= 3                               # rebuilt mid-average
    nxt = events[last_arb + 1:]
    assert nxt[0] == ("settle", 0.7), events[last_arb:]
    assert "acq" in nxt[1:]


# --------------------------------------------------------------------------- HIS9-7
class BurstXY(xy_tab.SimXY):
    """A parasitic oscillation (1.23 MHz) on the positive peaks of both outputs."""
    OSC = 0.6

    def _channel(self, ch, fs, n, t0):
        y = super()._channel(ch, fs, n, t0)
        if self.kind != "Sine" or (self.cfg.mode == 0 and ch == 0):
            return y
        top = np.max(y)
        env = np.clip((y - 0.8 * top) / (0.1 * top), 0, 1) if top > 0 else 0 * y
        t = t0 + np.arange(n) / fs
        return y + self.OSC * env * np.sin(2 * np.pi * 1.23e6 * t + 1.0)


@pytest.mark.parametrize("mode, chans", [(0, [1]), (1, [0, 1])])
def test_his9_7_xy_parasitic_burst_on_peaks_does_not_stop(mode, chans):
    """1 W (4 V pk) at Max. output power 1 W with 0.6 V of oscillation riding on the peaks:
    the raw peak reads 1.3 W, above the 10 % margin, and used to stop the run."""
    cfg = _xy_cfg(mode=mode, channels=list(chans))
    w, dev, res = _worker(xy_tab.XYWorker, BurstXY, cfg)
    raw = []
    orig = w._capture

    def cap(*a, **k):
        out = orig(*a, **k)
        raw.append(max(float(np.max(np.abs(out[1][ch]))) for ch in w.cfg.channels))
        return out
    w._capture = cap
    w._measure(dev)
    assert res and res[-1]["chans"]
    assert max(raw[1:]) ** 2 / 16 > st.POWER_MARGIN * cfg.max_power   # the old stop


def test_his9_7_xy_raw_peak_far_above_the_limit_still_stops():
    w, dev, res = _worker(xy_tab.XYWorker, BurstXY, _xy_cfg(mode=0, channels=[1]))
    dev.OSC = 3.0                                      # 7 V pk on a 4 V pk sine: 3 W
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._measure(dev)
    assert not res


def test_his9_7_xy_wrong_gain_still_stops_on_the_fundamental():
    """A halved gain drives twice the amplitude: the fundamental check stops it."""
    w, dev, res = _worker(xy_tab.XYWorker, xy_tab.SimXY,
                          _xy_cfg(mode=0, channels=[1], power=0.25, max_power=0.5))
    orig = w._check_gain
    w._check_gain = lambda amps, probe=None: orig(amps, probe) / 2
    w._climb = lambda dev, gain, *a, **k: gain          # (which reads it again: SQ21-1)
    seen = []
    orig_out = w._check_output_power
    w._check_output_power = lambda v, mp, square, margin=st.POWER_MARGIN: (
        seen.append(margin), orig_out(v, mp, square, margin))[1]
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._measure(dev)
    assert seen == [st.POWER_MARGIN]                   # stopped by the fundamental
    assert not res


# --------------------------------------------------------------------------- DSP9-2 (display)
def test_dsp9_2_unmeasurable_overshoot_shows_a_dash(app):
    """step_analysis gives NaN overshoot when the plateau decays too fast to extrapolate
    (review DSP9-2); the summary shows a dash and why, not 'nan %'."""
    w, dev, res = _worker(st.StepWorker, st.SimStep, _sq_cfg(averages=1, channels=[1]))
    w._square(dev)
    r = res[-1]
    m = r["chans"][1]["metrics"]
    m["overshoot"] = m["undershoot"] = float("nan")
    tab = st.StepTab()
    tab._on_result(r)
    text = tab.summary.text()
    assert "nan" not in text
    assert "overshoot –" in text and "too fast" in text
    tab.close()
