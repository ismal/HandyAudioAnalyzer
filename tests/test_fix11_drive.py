"""Eleventh review, group D: Bias & balance "Output stage under drive" (drive_mode.py,
drive_analysis.py) and the Square & stability tab's motorboating check (step_tab.py).

- OS11-1: Live trim's first drive is never above the Live-trim power or Max. output power,
  and the trim settles at the Live-trim power also when the start power is above it;
- OS11-3: a Max. output power lowered on the Amplifier tab lowers the drive at once, inside
  a settle or after the record it came in during, not a whole step later;
- OS11-4: the AC-balance finding gives the weaker tube's shortfall against the stronger
  one, the same whichever channel holds it;
- OS11-5: a channel with no signal has no motorboating verdict (Result box and CSV).

Qt offscreen, Simulate only; settings, QSettings and CSV files in a temporary folder; no HS3.
"""
import csv
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import drive_analysis as da                                           # noqa: E402
import drive_mode as dm                                               # noqa: E402
import settings_store                                                 # noqa: E402
import step_tab as st                                                 # noqa: E402

MODEL = da.PushPullModel(load=8.0, **dm.SIM)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a[2] if len(a) > 2 else "")))
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: warnings.append(a[2] if len(a) > 2 else "")))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    monkeypatch.setattr(dm, "SETTLE_S", 0.0)
    return warnings


def _cfg(**kw):
    c = dict(run=1, mode=4, f=1000.0, f_shown="1 kHz", probes=[1, 1],
             r_ohm=[10.0, 10.0], load=8.0, max_power=30.0, gen_limit=2.0, gain=0.0,
             turns=25.0, p_start=0.1, ppd=4, mains=50.0, simulate=True, live_w=0.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _levels(monkeypatch):
    """Every generator level the worker sets (the tone's start and each change)."""
    log = []
    orig_amp, orig_std = dm.SimPushPull.set_amplitude, dm.SimPushPull.standard

    def set_amplitude(self, a):
        log.append(a)
        return orig_amp(self, a)

    def standard(self, kind, f, amp):
        log.append(amp)
        return orig_std(self, kind, f, amp)
    monkeypatch.setattr(dm.SimPushPull, "set_amplitude", set_amplitude)
    monkeypatch.setattr(dm.SimPushPull, "standard", standard)
    return log


def _live(cfg, n_live=4, on_point=None):
    w = dm.DriveWorker(cfg)
    pts, live = [], []

    def point(p):
        pts.append(p)
        if p.get("live"):
            live.append(p)
            if len(live) >= n_live:
                w.stop()
        if on_point is not None:
            on_point(w, p)
    w.point.connect(point)
    status = []
    w.status.connect(status.append)
    w.run()
    return pts, live, status


def _vpk_for(p):
    """Generator level the simulated pair's small-signal gain gives for p watts."""
    return math.sqrt(2 * p * 8.0) / MODEL.gain()


# ----------------------------------------------------------------------- OS11-1
def test_OS11_1_live_first_drive_not_at_a_higher_start_power(monkeypatch):
    # Max. output power 5 W, start power 20 W left from a larger amplifier, Live trim at 1 W
    log = _levels(monkeypatch)
    pts, live, status = _live(_cfg(gain=MODEL.gain(), max_power=5.0, p_start=20.0,
                                   live_w=1.0))
    assert live
    assert log[0] <= _vpk_for(1.0) * 1.0001             # was 604.5 mV pk (20 W shown)
    assert max(log) <= _vpk_for(1.0) * 1.0001
    assert max(p["power_limit"] for p in pts) <= 1.0 * dm.LIVE_HIGH
    for p in live:
        assert dm.LIVE_LOW * 1.0 <= p["power"] <= dm.LIVE_HIGH * 1.0
    assert any(s.startswith("Live trim at 975 mW") for s in status)


def test_OS11_1_live_settles_at_the_live_power_below_the_start_power(monkeypatch):
    # Max. output power 30 W, start power 3 W, Live trim at 0.5 W: was 3 W on every reading
    for gain in (MODEL.gain(), 0.0):                     # gain and turns, turns only
        pts, live, status = _live(_cfg(gain=gain, max_power=30.0, p_start=3.0, live_w=0.5))
        for p in live:
            assert dm.LIVE_LOW * 0.5 <= p["power_limit"] <= dm.LIVE_HIGH * 0.5
        assert max(p["power_limit"] for p in pts) <= 0.5 * dm.LIVE_HIGH


def test_OS11_1_live_overshoot_is_lowered_to_the_live_power(monkeypatch):
    # a gain entered too low makes the first drive overshoot: lowered to the Live-trim power
    # before the trim (it was kept as "reached")
    pts, live, _ = _live(_cfg(gain=MODEL.gain() / 2, turns=25.0, max_power=30.0, p_start=1.0,
                              live_w=1.0))
    assert pts[0]["power_limit"] > 1.0 * dm.LIVE_HIGH        # the overshoot itself
    assert not pts[0].get("live")
    for p in live:
        assert p["power_limit"] <= 1.0 * dm.LIVE_HIGH


def test_OS11_1_live_from_a_lower_start_power_still_rises():
    pts, live, _ = _live(_cfg(gain=MODEL.gain(), max_power=30.0, p_start=0.1, live_w=2.0))
    assert pts[0]["power_limit"] == pytest.approx(0.1, rel=0.1)
    for p in live:
        assert dm.LIVE_LOW * 2.0 <= p["power_limit"] <= dm.LIVE_HIGH * 2.0


def test_OS11_1_first_drive_never_above_max_power():
    c = _cfg(gain=20.0, max_power=5.0, p_start=20.0)
    assert dm.first_drive(c) == pytest.approx(math.sqrt(2 * 5.0 * dm.LIMIT_AIM * 8.0) / 20.0)
    assert dm.first_drive(c, 1.0) == pytest.approx(math.sqrt(2 * 1.0 * 8.0) / 20.0)
    assert dm.first_drive(_cfg(gain=0.0), 1.0) == dm.START_VPK


# ----------------------------------------------------------------------- OS11-3
def test_OS11_3_lowered_max_power_lowers_the_drive_inside_the_settle():
    c = _cfg(live_w=5.0)
    w = dm.DriveWorker(c)
    dev = dm.SimPushPull(c)
    w._drive(dev, 1000.0, 0.308)
    w._p_per_v2 = 4.53 / 0.308 ** 2                         # the last step: 4.53 W at 308 mV
    w.set_setup(load=8.0, max_power=1.0)                    # BalanceTab.update_from_setup
    w._settle(1.0, dev)
    want = 0.308 * math.sqrt(1.0 / 4.53)
    assert w._driven == pytest.approx(want)                 # was 308 mV until the next step
    assert dev.amp == pytest.approx(want)


def test_OS11_3_gain_cap_and_no_cap_without_a_change():
    c = _cfg(gain=20.0, max_power=10.0, gen_limit=2.0)
    w = dm.DriveWorker(c)
    assert w._drive_cap() == pytest.approx(math.sqrt(2 * 10.0 * 8.0) / 20.0)
    c.gain = 0.0
    assert w._drive_cap() == 2.0                            # nothing known: the generator limit


def test_OS11_3_live_trim_follows_a_lowered_max_power_on_the_next_reading():
    lowered = []

    def lower(w, p):
        if p.get("live") and not lowered:
            lowered.append(len(w_pts))
            w.set_setup(load=8.0, max_power=1.0)
    w_pts = []

    def on_point(w, p):
        w_pts.append(p)
        lower(w, p)
    pts, live, _ = _live(_cfg(live_w=4.5), n_live=4, on_point=on_point)
    assert lowered
    after = pts[lowered[0]:]
    assert after
    # the reading right after the change is already at the lowered level (was 4.53 W)
    assert after[0]["power_limit"] <= 1.0 * 1.15
    assert all(p["power_limit"] <= 1.0 * 1.15 for p in after)


def test_OS11_3_limit_lowered_during_the_record_lowers_the_drive_after_it(monkeypatch):
    c = _cfg(live_w=5.0)
    w = dm.DriveWorker(c)
    dev = dm.SimPushPull(c)
    w._drive(dev, 1000.0, 0.3)
    orig = dm.SimPushPull.acquire
    pushed = []

    def acquire(self, fs, n):
        out = orig(self, fs, n)
        if not pushed:
            pushed.append(1)
            w.set_setup(max_power=0.5)                      # during the (last) record
        return out
    monkeypatch.setattr(dm.SimPushPull, "acquire", acquire)
    idle = dict(i_a=0.0352, i_b=0.0360)
    rng = [dev.set_range(ch, 8) for ch in (0, 1)]
    m, amp = w._step(dev, c, 1000.0, dm.FS_LOW, rng, idle, 0.3)
    assert m["vgen"] == pytest.approx(0.3)                  # the reading keeps its drive
    assert m["power_limit"] > 0.5
    assert w._driven < 0.3 and dev.amp == pytest.approx(w._driven)
    assert w._driven == pytest.approx(0.3 * math.sqrt(0.5 / m["power_limit"]))


def test_OS11_3_normal_steps_are_not_capped(monkeypatch):
    # with a fixed limit the cap never bites: every step is driven at the level asked for
    calls = []
    orig = dm.DriveWorker._set_amp

    def set_amp(self, dev, amp):
        calls.append(amp)
        return orig(self, dev, amp)
    monkeypatch.setattr(dm.DriveWorker, "_set_amp", set_amp)
    w = dm.DriveWorker(_cfg())
    pts = []
    w.point.connect(pts.append)
    w.run()
    assert len(pts) >= 8
    assert [p["vgen"] for p in pts[1:]] == pytest.approx(calls[:len(pts) - 1])


# ----------------------------------------------------------------------- OS11-4
def _top(a, b):
    return dict(power=10.0, ac_balance_pct=(b / a - 1) * 100, phase_err_deg=0.0,
                h2_pct=float("nan"), dc_diff=0.0, shift_a=0.0, shift_b=0.0, cond_a=360.0,
                cond_b=360.0)


def test_OS11_4_mirrored_pairs_get_the_same_finding():
    idle = dict(i_a=0.05, i_b=0.05)
    for weak, level in ((0.905, "info"), (0.8, "warn"), (0.97, "ok")):
        va = da.verdict([_top(weak, 1.0)], idle)[0]
        vb = da.verdict([_top(1.0, weak)], idle)[0]
        assert va[0] == vb[0] == level                  # A 9.5 % weaker was a warn
        assert va[1].replace("A (CH1)", "X") == vb[1].replace("B (CH2)", "X")
    text = da.verdict([_top(0.8, 1.0)], idle)[0][1]
    assert "Tube A (CH1) gives 20 % less" in text       # was 25 %
    assert da.less_ac(0.25) == pytest.approx(0.2)
    assert da.less_ac(-0.2) == pytest.approx(0.2)
    assert math.isnan(da.less_ac(float("nan")))


def test_OS11_4_model_pair_with_tube_a_weak():
    model = da.PushPullModel(idle=(0.035, 0.035), k_ratio_b=1.25)
    f = da.coherent_freq(1000.0, dm.FS_LOW, dm.N_REC)
    t = np.arange(dm.N_REC) / dm.FS_LOW
    ia, ib = model.currents(0.0, f, t)
    idle = da.idle_reading(ia * 10.0, ib * 10.0, 10.0, 10.0)
    va, vb = model.currents(0.2, f, t)
    m = da.step_metrics(va * 10.0, vb * 10.0, dm.FS_LOW, f, 10.0, 10.0, idle)
    m["power"] = 1.0
    short = 1 - min(m["ac_a"], m["ac_b"]) / max(m["ac_a"], m["ac_b"])
    text = da.verdict([m], idle)[0][1]
    assert f"Tube A (CH1) gives {short * 100:.0f} % less" in text


# ----------------------------------------------------------------------- OS11-5
def _dead_ch2(monkeypatch):
    monkeypatch.setattr(st.SimStep, "CH", [st.SimStep.CH[0],
                                           dict(st.SimStep.CH[1], gain=0.0, osc=0.0,
                                                vmax=11.0)])
    monkeypatch.setattr(st.SimStep, "MOTORBOAT", [st.SimStep.MOTORBOAT[0],
                                                  dict(v=0.0, f=2.7, hum=0.0, pump=0.0)])


def test_OS11_5_dead_channel_has_no_motorboating_verdict(monkeypatch):
    _dead_ch2(monkeypatch)
    cfg = SimpleNamespace(run=1, mode=1, simulate=True, gen_limit=12.0, channels=[0, 1],
                          level=2.0, osc_freq=1000.0, max_power=7.5, load=8.0, averages=1,
                          load_note="8", repeat=False, grid=False, probes=(1.0, 1.0),
                          motorboat=True, freq=1000.0, rec_freq=1000.0, burst_ms=50,
                          overdrive=6)
    w = st.StepWorker(cfg)
    res, fail = [], []
    w.result.connect(res.append)
    w.failed.connect(fail.append)
    w.run()
    assert not fail
    r = res[-1]
    assert r["dead"] == [1]
    assert r["motorboat"][1]["verdict"] == "no signal"        # was "ok"
    assert r["motorboat"][0]["verdict"] == "ok"
    text = st.motorboat_text(r["motorboat"][1])
    assert "no signal" in text and "none" not in text
    # an idle output beyond the range stays motorboating
    assert "⚠ motorboating" in st.motorboat_text(dict(r["motorboat"][1], clip=True))


def test_OS11_5_result_box_and_csv(app, monkeypatch, tmp_path):
    _dead_ch2(monkeypatch)
    tab = st.StepTab()
    try:
        tab.simulate.setChecked(True)
        tab.mode.setCurrentIndex(1)
        tab.motorboat.setChecked(True)
        tab.start()
        end = time.monotonic() + 120
        while tab.is_running() and time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)
        app.processEvents()
        assert not tab.is_running()
        text = tab.summary.text()
        assert "motorboating: <b style='color:#d62728'>no signal</b>" in text
        assert "motorboating: none" in text                    # CH1 still judged
        path = str(tmp_path / "osc.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.export_csv()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        i = next(k for k, r in enumerate(rows) if r[:2] == ["channel", "motorboating_verdict"])
        assert rows[i + 1][:2] == ["CH1", "ok"]
        assert rows[i + 2][:2] == ["CH2", "no signal"]
    finally:
        tab.close()
