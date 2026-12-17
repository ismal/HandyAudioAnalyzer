"""Bias & balance, "Output stage under drive" (drive_mode.py in balance_tab.py): the worker's
steps, stops and refusals (cathode-bias resistor, no idle current, in-phase currents, a
bypassed cathode resistor), limits lowered mid-run, Live trim, and the tab: the mode's
controls, the power source (gain from the Amplifier tab, turns from the Output transformer
sweep, neither → refused), the plots, Result box, CSV and the settings round trip.

Qt offscreen, Simulate only; settings, QSettings and CSV files in a temporary folder; no HS3.
"""
import csv
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import (QApplication, QFileDialog, QMessageBox,  # noqa: E402
                               QTabWidget, QVBoxLayout, QWidget)

import balance_tab as bt                                              # noqa: E402
import drive_analysis as da                                           # noqa: E402
import drive_mode as dm                                               # noqa: E402
import settings_store                                                 # noqa: E402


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


def pump(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            app.processEvents()
            return True
        time.sleep(0.005)
    app.processEvents()
    return until()


def _cfg(**kw):
    c = dict(run=1, mode=bt.DRIVE, f=1000.0, f_shown="1 kHz", probes=[1, 1],
             r_ohm=[10.0, 10.0], load=8.0, max_power=30.0, gen_limit=2.0, gain=0.0,
             turns=25.0, p_start=0.1, ppd=4, mains=50.0, simulate=True, live_w=0.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _run(cfg, on_point=None):
    w = dm.DriveWorker(cfg)
    out = dict(points=[], idle=None, status=[], failed=[])

    def point(p):
        out["points"].append(p)
        if on_point is not None:
            on_point(w, p)

    w.point.connect(point)
    w.idle.connect(lambda d: out.__setitem__("idle", d))
    w.status.connect(out["status"].append)
    w.failed.connect(out["failed"].append)
    w.run()
    return out


# ----------------------------------------------------------------------- worker
def test_steps_up_to_the_limit_with_the_simulated_pair():
    o = _run(_cfg())
    assert not o["failed"]
    assert o["idle"]["i_a"] == pytest.approx(dm.SIM["idle"][0], rel=0.02)
    assert o["idle"]["i_b"] == pytest.approx(dm.SIM["idle"][1], rel=0.02)
    pts = o["points"]
    assert len(pts) >= 8
    p = [x["power"] for x in pts]
    assert all(b > a for a, b in zip(p, p[1:]))                 # rising
    assert max(x["power_limit"] for x in pts) <= 30.0 * 1.02
    assert pts[0]["vgen"] == pytest.approx(dm.START_VPK)       # no gain: from 5 mV pk
    v = [x["vgen"] for x in pts]
    assert all(b <= a * dm.MAX_STEP_LOW + 1e-12 for a, b in zip(v, v[1:]))
    assert o["status"][-1].startswith("Done")
    # the weaker tube B shows under drive; the class-A limit is found
    assert pts[-1]["ac_balance_pct"] < -10
    assert da.class_a_limit(pts)[1] == "limit"
    assert all(x["vgen"] <= 2.0 for x in pts)


def test_gain_only_steps_from_the_start_power_and_stop_at_max_power():
    model = da.PushPullModel(load=8.0, **dm.SIM)
    o = _run(_cfg(turns=0.0, gain=model.gain(), max_power=10.0))
    pts = o["points"]
    assert pts[0]["power"] == pytest.approx(0.1, rel=0.01)
    assert all(x["p_ct"] is None for x in pts)
    assert "Max. output power" in o["status"][-1]
    assert pts[-1]["power"] >= dm.LIMIT_NEAR * 10.0
    assert max(x["power"] for x in pts) <= 10.0


def test_generator_limit_ends_the_steps():
    o = _run(_cfg(gen_limit=0.1))
    assert "generator limit" in o["status"][-1]
    assert max(x["vgen"] for x in o["points"]) <= 0.1 + 1e-12


def test_lowered_max_power_mid_run_is_followed():
    def lower(w, p):
        if p["step"] == 6:
            w.set_setup(max_power=1.0)
    o = _run(_cfg(), on_point=lower)
    assert "Max. output power (1 W)" in o["status"][-1]
    assert max(x["power_limit"] for x in o["points"]) <= 1.0 * 1.1


def test_lowered_generator_limit_mid_run_is_followed():
    def lower(w, p):
        if p["step"] == 4:
            w.set_gen_limit(0.06)
    o = _run(_cfg(), on_point=lower)
    assert all(x["vgen"] <= 0.06 + 1e-12 for x in o["points"][5:])


def test_cathode_bias_resistor_refused():
    o = _run(_cfg(r_ohm=[470.0, 470.0]))
    assert o["failed"] and "not across a 1–10 Ω sense resistor" in o["failed"][0]
    assert not o["points"]


def test_no_idle_current_refused(monkeypatch):
    monkeypatch.setitem(dm.SIM, "idle", (0.035, 0.00001))
    o = _run(_cfg())
    assert o["failed"] and "CH2: hardly any idle current" in o["failed"][0]


def test_in_phase_currents_refused(monkeypatch):
    orig = dm.SimPushPull._channel

    def same(self, ch, fs, n, t0):
        return orig(self, 0, fs, n, t0)                       # both probes on tube A
    monkeypatch.setattr(dm.SimPushPull, "_channel", same)
    o = _run(_cfg())
    assert o["failed"] and "in phase" in o["failed"][0]


def test_bypassed_cathode_resistor_stops_on_no_follow(monkeypatch):
    def flat(self, vgen, f, t):
        t = np.asarray(t, float)
        return np.full(len(t), 0.035), np.full(len(t), 0.036)   # no AC: bypassed
    monkeypatch.setattr(da.PushPullModel, "currents", flat)
    o = _run(_cfg(gen_limit=4.0))
    assert "no longer rises" in o["status"][-1]
    assert len(o["points"]) <= 4
    assert max(x["vgen"] for x in o["points"]) < 4.0


def test_live_trim_repeats_at_the_power():
    seen = []

    def stop_later(w, p):
        if p.get("live"):
            seen.append(p)
            if len(seen) >= 3:
                w.stop()
    o = _run(_cfg(live_w=5.0), on_point=stop_later)
    assert len(seen) == 3
    for p in seen:
        assert p["power_limit"] == pytest.approx(5.0, rel=0.25)
    assert o["status"][-1] == "Stopped"
    approach = [p for p in o["points"] if not p.get("live")]
    assert approach and approach[-1]["power"] < 5.0 * 1.25


def test_live_trim_capped_by_max_power():
    seen = []

    def stop_later(w, p):
        if p.get("live"):
            seen.append(p)
            w.stop()
    _run(_cfg(live_w=50.0, max_power=3.0), on_point=stop_later)
    assert seen and seen[0]["power_limit"] <= 3.0 * 1.05


def test_targets_and_first_drive():
    t = dm.targets(0.1, 10.0, 4)
    assert t[0] == pytest.approx(0.1) and t[4] == pytest.approx(1.0)
    assert max(t) <= 10.0 * dm.LIMIT_NEAR
    assert dm.first_drive(_cfg(gain=20.0, p_start=1.0, load=8.0)) == pytest.approx(0.2)
    assert dm.first_drive(_cfg(gain=20.0, p_start=1.0, gen_limit=0.1)) == 0.1
    assert dm.first_drive(_cfg(gain=0.0)) == dm.START_VPK


# ----------------------------------------------------------------------- tab
class FakeSetup:
    def __init__(self, gain=None, max_power=30.0, gen_limit=2.0):
        self.gain, self.max_p, self.gen_lim = gain, max_power, gen_limit

    def load_ohm(self):
        return 8.0

    def mains_hz(self):
        return 50.0

    def max_power_w(self):
        return self.max_p

    def gen_limit_vpk(self):
        return self.gen_lim

    def small_signal_gain(self):
        return self.gain


def _tab(setup=None):
    tab = bt.BalanceTab()
    tab.setup = setup or FakeSetup()
    tab.mode.setCurrentIndex(bt.DRIVE)
    tab.simulate.setChecked(True)
    return tab


def test_mode_shows_its_controls(app):
    tab = _tab()
    try:
        assert bt.MODES[bt.DRIVE] == "Output stage under drive"
        for w in (tab.drive_freq, tab.drive_gain, tab.drive_turns, tab.drive_pstart,
                  tab.drive_ppd, tab.drive_live, tab.r1, tab.r2, tab.live_btn):
            assert not w.isHidden()
        for w in (tab.fstart, tab.amplitude, tab.ua, tab.channel, tab.ref_btn, tab.zero_btn,
                  tab.cal_btn):
            assert w.isHidden()
        assert tab.pages.currentWidget() is tab.drive_page
        assert tab.start_btn.text() == "Start steps"
        assert "unbypassed sense resistor" in tab.wiring.text()
        tab.mode.setCurrentIndex(0)
        assert tab.live_btn.isHidden() and not tab.ua.isHidden()
        assert tab.pages.currentIndex() == 0
    finally:
        tab.close()


def test_refused_without_gain_or_turns(app, _sandbox):
    tab = _tab()
    try:
        tab.start()
        assert not tab.is_running()
        assert any("turns" in w and "gain" in w for w in _sandbox)
    finally:
        tab.close()


def test_run_in_the_tab_with_the_amplifier_tab_gain(app, tmp_path, monkeypatch):
    model = da.PushPullModel(load=8.0, **dm.SIM)
    tab = _tab(FakeSetup(gain=model.gain(), max_power=10.0))
    try:
        tab.start()
        assert tab.is_running()
        assert tab.drive_freq.isEnabled() is False
        assert pump(app, 60, lambda: not tab.is_running())
        assert tab.drive_idle is not None and len(tab.drive_points) >= 5
        assert tab.drive_cfg.gain == pytest.approx(model.gain())
        s = tab.summary.text()
        assert "Idle: A (CH1)" in s and "from the Amplifier tab" in s
        assert "power from the gain" in s
        assert tab.export_btn.isEnabled() and tab.drive_freq.isEnabled()
        for i in range(len(dm.DRIVE_PLOT)):
            tab.drive_page.choice.setCurrentIndex(i)
            app.processEvents()
        assert len(tab.drive_page.mean.listDataItems()) == 2
        assert len(tab.drive_page.period.listDataItems()) >= 2
        # CSV
        path = str(tmp_path / "drive.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.export_csv()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        head = rows.index(dm.CSV_COLUMNS)
        assert any(r[:1] == ["# Output stage under drive"] for r in rows[:head])
        assert any(r[:1] == ["# idle"] for r in rows[:head])
        body = rows[head + 1:]
        assert len(body) == len(tab.drive_points)
        assert float(body[-1][2]) == pytest.approx(tab.drive_points[-1]["power"])
        assert body[0][5] == ""                                 # no turns: no current power
    finally:
        tab.close()


def test_turns_from_the_output_transformer_sweep(app):
    tab = _tab()
    try:
        tab.points[3] = [dict(freq=f, H=25.0 + 0j, calibrating=False, clip=False, v1=0.5,
                              v2=12.5) for f in (100.0, 1e3, 10e3)]
        assert tab._opt_turns() == pytest.approx(25.0)
        tab.drive_pstart.setValue(1.0)
        tab.start()
        assert pump(app, 60, lambda: not tab.is_running())
        assert tab.drive_cfg.turns == pytest.approx(25.0)
        assert "from the Output transformer sweep" in tab.summary.text()
        assert all(p["p_ct"] is not None for p in tab.drive_points)
    finally:
        tab.close()


def test_live_trim_in_the_tab_and_min_hold(app):
    tab = _tab()
    try:
        tab.drive_turns.setValue(25.0)
        tab.drive_live.setValue(2.0)
        tab.live_btn.click()
        assert tab.is_running()
        assert pump(app, 60, lambda: sum(1 for p in tab.drive_points if p.get("live")) >= 1
                    and tab.drive_h2_min is not None and not tab.drive_page.big.isHidden())
        pump(app, 1.0)
        live = [p for p in tab.drive_points if p.get("live")]
        assert len(live) == 1                                  # the newest replaces the last
        assert "lowest" in tab.drive_page.big.text()
        assert tab.drive_h2_min <= live[0]["h2_pct"] + 1e-12
        tab.stop()
        assert pump(app, 20, lambda: not tab.is_running())
        assert tab.status.text() == "Stopped"
    finally:
        tab.close()


def test_amplifier_tab_limit_reaches_the_running_steps(app):
    setup = FakeSetup(max_power=30.0)
    tab = _tab(setup)
    try:
        tab.drive_turns.setValue(25.0)
        tab.start()
        assert pump(app, 30, lambda: len(tab.drive_points) >= 3)
        setup.max_p = 0.5
        tab.update_from_setup()
        assert pump(app, 60, lambda: not tab.is_running())
        assert "Max. output power (0.5 W)" in tab.status.text()
        assert max(p["power_limit"] for p in tab.drive_points) <= 0.5 * 1.15
    finally:
        tab.close()


def test_start_power_at_the_limit_refused(app, _sandbox):
    tab = _tab(FakeSetup(max_power=1.0))
    try:
        tab.drive_turns.setValue(25.0)
        tab.drive_pstart.setValue(5.0)
        tab.start()
        assert not tab.is_running()
        assert any("start power" in w for w in _sandbox)
    finally:
        tab.close()


class FakeWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        self.balance = bt.BalanceTab()
        self.tabs.addTab(self.balance, bt.OWNER)


def test_settings_round_trip(app, tmp_path):
    w, w2 = FakeWindow(), FakeWindow()
    try:
        names = {n for n, _, _ in settings_store._widgets(w.balance)}
        assert {"drive_freq", "drive_gain", "drive_turns", "drive_pstart", "drive_ppd",
                "drive_live"} <= names
        b = w.balance
        b.mode.setCurrentIndex(bt.DRIVE)
        b.drive_freq.setCurrentIndex(0)
        b.drive_gain.setValue(22.5)
        b.drive_turns.setValue(18.2)
        b.drive_pstart.setValue(0.5)
        b.drive_ppd.setValue(6)
        b.drive_live.setValue(7.0)
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        assert settings_store.load(w2, path) == []
        c = w2.balance
        assert c.mode.currentIndex() == bt.DRIVE
        assert c.drive_freq.currentData() == 40.0
        assert (c.drive_gain.value(), c.drive_turns.value()) == (22.5, 18.2)
        assert (c.drive_pstart.value(), c.drive_ppd.value(), c.drive_live.value()) == \
            (0.5, 6, 7.0)
        assert not c.drive_freq.isHidden()
    finally:
        w.balance.close()
        w2.balance.close()

