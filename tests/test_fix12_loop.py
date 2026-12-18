"""Twelfth review findings for the Feedback loop tab (FL12-1, FL12-2, FL12-3, XC12-1).

Simulation only: nothing here opens the HS3 (an 'HS3' sweep is a Simulate sweep whose points
are re-tagged simulate=False). Qt offscreen; CSV files go to tmp_path; no settings are read or
written.
"""
import csv
import gc
import math
import os
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QMessageBox              # noqa: E402

import loop_tab                                                      # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No settling wait in Simulate; message boxes recorded, not shown."""
    monkeypatch.setattr(loop_tab, "SIM_SETTLE", 0.0)
    shown = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, _n=name, **k: shown.append((_n, a[1:]))))
    return shown


class FakeSetup:
    """The Amplifier tab's getters the loop tab uses."""
    def __init__(self):
        self.lim, self.pmax = 12.0, 15.0

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return self.pmax

    def gen_limit_vpk(self):
        return self.lim

    def mains_hz(self):
        return 50.0

    def dut_name(self):
        return "Test amp"

    def dut_notes(self):
        return ""


def make_tab(ppd=6, wiring=loop_tab.OPEN_W, **sim):
    t = loop_tab.LoopTab()
    t.setup = FakeSetup()
    t.update_from_setup()
    t.simulate.setChecked(True)
    t.ppd.setValue(ppd)
    t.wiring_sel.setCurrentIndex(wiring)
    t._sim_kw = dict(sim)
    return t


def wait_done(app, t, timeout=120.0):
    t0 = time.monotonic()
    while t.is_running():
        app.processEvents()
        time.sleep(0.003)
        assert time.monotonic() - t0 < timeout, "the run did not finish"
    app.processEvents()


def run(app, t, timeout=120.0):
    t.start()
    wait_done(app, t, timeout)
    gc.collect()                       # here, in the GUI thread, never in the worker


def csv_rows(path):
    return list(csv.reader(open(path, encoding="utf-8")))


# an output transformer resonating at 300 kHz, a driver pole at 150 kHz and one more pole at
# 400 kHz: |T| −95 / −105 / −111 dB at 1.47 / 1.78 / 2 MHz, below CH2's floor at Vx max
STEEP = dict(f_hf=150e3, f_res=300e3, extra=((1e9, 400e3),))


# --------------------------------------------------------------------------- FL12-1
def test_fl12_1_band_end_below_the_noise_does_not_stop_the_run(app):
    """The top points (driven at Vx max, |T| below CH2's floor) are left out as before
    FL11-1: the run goes on down to 1 Hz and has its LF margins (was: 'No signal at CH2 at
    3 points in a row (last 2 MHz)' after the up sweep, lowest point 1 kHz, no LF fc)."""
    t = make_tab(ppd=12, **STEEP)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert "without a valid T" in st
    dead = [p for p in t.points if p["dead_ch2"]]
    assert len(dead) >= loop_tab.DEAD_IN_ROW
    assert all(p["freq_hz"] > 1e6 for p in dead)
    assert min(p["freq_hz"] for p in t.points) == 1.0
    m = t.margins
    assert m["lf"]["fc_hz"] == pytest.approx(4.61, abs=0.1)
    assert m["lf"]["pm_deg"] == pytest.approx(50.7, abs=1.0)
    assert m["hf"]["pm_deg"] == pytest.approx(39.8, abs=1.0)


def test_fl12_1_ch2_lost_near_the_top_still_stops_below_the_cap(app, monkeypatch):
    """The FL11-1 safety with the band-end exemption: CH2's lead comes off at 1.47 MHz, the
    first point below the floor anyway. The top points are left out, but the down sweep
    (where CH2 should see the target) stops after DEAD_IN_ROW points, and the true output
    never goes past the Vy target × VY_HIGH, let alone the cap."""
    log = []
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        if self.running and self.f >= 1.4e6:
            self.dead_ch2 = True                 # the lead stays off from here on
        out = orig(self, fs, n)
        if self.running and self.amp > 0:
            c2 = self.response(self.f)[1]
            log.append((self.f, min(self.amp * self.kdiv() * abs(c2), self.model.vy_clip),
                        self.dead_ch2))
        return out
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    t = make_tab(ppd=12, **STEEP)
    run(app, t)
    st = t.status.text()
    assert "No signal at CH2 at 3 points in a row" in st, st
    top = [p for p in t.points if p["freq_hz"] > 1.4e6]
    assert len(top) == 3 and all(p["dead_ch2"] for p in top)
    below = [p for p in t.points if p["freq_hz"] < 1e3]
    assert 0 < len(below) < loop_tab.DEAD_IN_ROW         # the third one raised
    assert all(p["dead_ch2"] for p in below)
    dead = [vy for _, vy, d in log if d]
    assert dead and max(dead) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk
    assert max(dead) <= t.cfg.vy_cap_pk
    assert t.worker.dev.amp == 0.0                               # generator ramped down


@pytest.mark.parametrize("wiring", [loop_tab.OPEN_W, loop_tab.SERIES_W, loop_tab.FOOT_W])
def test_fl12_1_ch2_lost_mid_band_counts_at_once(app, wiring):
    """Mid-band (the drive chosen for the target) a dead CH2 counts: the expected output is
    far above the floor."""
    w = loop_tab.LoopWorker(type("C", (), dict(wiring=wiring, rk=220.0, rfb=4.7e3, cfb=0.0,
                                                vx_max=1.0, vy_target_pk=0.42))())
    w.kdiv = 0.48
    floor = 10 * max(loop_tab.CH2_FLOOR_V, loop_tab.CH2_MIN * 1.0)
    # 1 kHz, |T| 10, generator for 10 mV at X: about 50 mV (or more) expected at CH2
    assert w._expected_vy(10.0, 1e3, 0.02) > 10 * floor
    # 2 MHz, |T| −111 dB at Vx max: a few µV expected, below the floor: not counted
    assert w._expected_vy(10 ** (-111 / 20), 2e6, 1.0 / 0.48) < floor
    # unknown T: always counted
    assert w._expected_vy(None, 1e3, 0.02) == math.inf


# --------------------------------------------------------------------------- FL12-2
def test_fl12_2_foot_rk_corrected_drops_prediction_and_suggest(app, tmp_path):
    """Rk corrected after Predict and Suggest Cfb on a divider-foot sweep: the T shown is
    recomputed (PM_HF 67.85° → 60.53°), so the what-if (made on the old T) and the Suggest
    Cfb proposal are dropped, off the plots and out of Save results (was: kept, saved as
    'what-if PM_HF 68.80' next to 'PM_HF 60.53')."""
    t = make_tab(wiring=loop_tab.FOOT_W)
    run(app, t)
    pm0 = t.margins["hf"]["pm_deg"]
    t.cfb_new.setValue(470)
    t.predict()
    t.suggest_cfb()
    assert t.pred is not None and t.search is not None and t.use_cfb_btn.isEnabled()
    t.rk.setValue(t.rk.value())                                # unchanged: both kept
    assert t.pred is not None and t.search is not None
    t.rk.setValue(242.0)
    assert t.margins["hf"]["pm_deg"] < pm0 - 3
    assert t.pred is None and t.search is None
    assert not t.use_cfb_btn.isEnabled() and t.cfb_table.rowCount() == 0
    assert "Click Predict again" in t.whatif_text.text()
    assert "Click Suggest Cfb again" in t.cfb_reason.text()
    assert t.pred_mag.getData()[0] is None or not len(t.pred_mag.getData()[0])
    p = tmp_path / "res.csv"
    assert t.save_results(str(p))
    rows = csv_rows(p)
    assert not any(r and (r[0].startswith("what-if") or r[0].startswith("Cfb")) for r in rows)
    # a new Predict on the corrected T is kept
    t.predict()
    assert t.pred is not None
    assert t.pred["compare"]["before"]["hf"]["pm_deg"] == pytest.approx(
        t.margins["hf"]["pm_deg"], abs=0.5)


def test_fl12_2_loading_correction_or_zs_change_drops_them(app):
    """Opened loop: the loading correction switched on (T shown changes) drops both; a typed
    Zs changed with the correction off drops a what-if that took it (a load change)."""
    t = make_tab()
    run(app, t)
    t.zs_ohm.setValue(1.5)
    t.cfb_new.setValue(470)
    t.predict()
    t.suggest_cfb()
    assert t.pred is not None and t.search is not None
    t.correct.setChecked(True)
    assert "Corrected for the opened loop" in t.result.text()
    assert t.pred is None and t.search is None
    t.correct.setChecked(False)
    # a load change uses the typed Zs: changing it drops that what-if
    t.cfb_new.setValue(-1)
    t.load_to.setCurrentIndex(loop_tab.LK_OPEN)
    t.predict()
    assert t.pred is not None and "load" in t.pred["label"]
    t.suggest_cfb()                    # Zs from 'None': Suggest Cfb takes no typed Zs …
    t.zs_ohm.setValue(2.0)
    assert t.pred is None
    assert t.search is not None        # … so it stays


# --------------------------------------------------------------------------- FL12-3
def test_fl12_3_sweep_above_the_hf_crossover_runs(app):
    """600 kHz - 2 MHz (|T(600 kHz)| −29 dB, past fc_HF 83 kHz): no false 'Hardly any loop
    gain … check that CH2 is on the secondary tap'; the run ends Done."""
    t = make_tab(ppd=12)
    t.fstart.setText("600k")
    t.fstop.setText("2M")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert t.points[0]["freq_hz"] == 600e3
    assert t.points[0]["gain_db"] < loop_tab.MIN_T_FIRST_DB
    # the first point is re-levelled up like the others (it was driven for |T| = 10)
    assert t.points[0]["relevels"] >= 1


def test_fl12_3_first_point_away_from_1k_still_needs_ch2(app):
    t = make_tab(dead_ch2=True)
    t.fstart.setText("600k")
    t.fstop.setText("2M")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: No signal at CH2 at 600 kHz"), st
    assert "Check that CH2 is on the secondary tap" in st


def test_fl12_3_the_minus_26_db_check_stays_at_1k(app):
    """At 1 kHz the 'no loop gain' check still applies (|T(1 kHz)| about −33 dB here)."""
    t = make_tab(feedback_db=0.2)
    run(app, t)
    assert t.status.text().startswith("Error: Hardly any loop gain at CH2: |T| at 1 kHz")


# --------------------------------------------------------------------------- XC12-1
def test_xc12_1_zs_from_two_runs_refuses_simulate_with_hs3(app):
    """'Zs from' two runs never mixes a Simulate sweep with one on the HS3 (was: Zs computed
    and applied to the HS3 sweep with no mark at all)."""
    t = make_tab()
    t.load_r.setValue(8.0)
    run(app, t)
    t.ref_slots[0].store_btn.click()
    t.load_r.setValue(16.0)
    run(app, t)
    t.ref_slots[1].store_btn.click()
    app.processEvents()
    assert {p["simulate"] for p in t.ref_slots[0].points} == {True}
    # both of the same kind: applied
    t.zs_src.setCurrentIndex(1)
    t.correct.setChecked(True)
    assert "Corrected for the opened loop (Zs from this sweep" in t.result.text()
    # the shown sweep stands for one measured on the HS3
    for p in t.points:
        p["simulate"] = False
    t._analyse()
    zs, why = t._zs([1e3])
    assert zs is None
    assert why.startswith(t.ref_slots[0].name + " was measured in Simulate, this sweep on "
                          "the HS3: Zs needs runs of the same kind")
    assert "Loading correction not applied" in t.result.text()
    assert "measured in Simulate" in t.result.text()
    # Ref 1 + Ref 2 (both Simulate) applied to an HS3 sweep: refused as well
    t.zs_src.setCurrentIndex(3)
    zs, why = t._zs([1e3])
    assert zs is None and "were measured in Simulate, the sweep shown on the HS3" in why
    assert "Loading correction not applied" in t.result.text()
    # Predict with a load change takes the same Zs: refused with the reason
    t.correct.setChecked(False)
    t.load_to.setCurrentIndex(loop_tab.LK_OPEN)
    t.predict()
    assert t.pred is None and "same kind" in t.whatif_text.text()
