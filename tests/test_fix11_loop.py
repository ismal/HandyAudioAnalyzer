"""Eleventh review findings for the Feedback loop tab (FL11-1 … FL11-7, XC11-3, XC11-6,
XC11-8, XC11-9).

Simulation only: nothing here opens the HS3 (a live trim on the 'HS3' runs a dummy worker).
Qt offscreen; CSV files go to tmp_path; no settings are read or written.
"""
import csv
import math
import os
import sys
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtCore import QThread, Signal                            # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox              # noqa: E402

import loop_gain as lg                                               # noqa: E402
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


def wait_done(app, t, timeout=90.0, until=None):
    t0 = time.monotonic()
    while t.is_running() and not (until is not None and until()):
        app.processEvents()
        time.sleep(0.003)
        assert time.monotonic() - t0 < timeout, "the run did not finish"
    app.processEvents()


def run(app, t, timeout=90.0):
    t.start()
    wait_done(app, t, timeout)


def true_output_log(monkeypatch, dead_after=None):
    """Log (f, true Vy pk, CH2 dead) of every capture with the generator on; with dead_after,
    CH2's lead comes off after that many captures."""
    log, state = [], dict(n=0)
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        state["n"] += 1
        if dead_after is not None and state["n"] > dead_after:
            self.dead_ch2 = True
        out = orig(self, fs, n)
        if self.running and self.amp > 0:
            c2 = self.response(self.f)[1]
            vy = min(self.amp * self.kdiv() * abs(c2), self.model.vy_clip)
            log.append((self.f, vy, self.dead_ch2))
        return out
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    return log


def csv_rows(path):
    return list(csv.reader(open(path, encoding="utf-8")))


def comments(path):
    return {r[0]: r[1] for r in csv_rows(path) if r and r[0].startswith("#") and len(r) > 1}


# --------------------------------------------------------------------------- FL11-1, XC11-3
@pytest.mark.parametrize("wiring", [loop_tab.OPEN_W, loop_tab.SERIES_W, loop_tab.FOOT_W])
def test_fl11_1_ch2_lost_mid_run_stops_without_driving_up(app, monkeypatch, wiring):
    """CH2's lead comes off after 25 captures: the drive is never raised on a dead CH2 and
    the run stops after DEAD_IN_ROW such points (was: every later point at Vx max or the
    generator limit, true output 9-15 V pk against a 2.83 V pk cap, 'Done')."""
    log = true_output_log(monkeypatch, dead_after=25)
    t = make_tab(wiring=wiring)
    run(app, t)
    assert "No signal at CH2 at 3 points in a row" in t.status.text()
    assert not t.status.text().startswith("Done")
    dead = [vy for _, vy, d in log if d]
    target = t.cfg.vy_target_pk
    assert dead and max(dead) <= loop_tab.VY_HIGH * target       # was up to 9-15 V pk
    assert max(dead) <= t.cfg.vy_cap_pk
    assert len(dead) <= 2 * loop_tab.DEAD_IN_ROW
    assert t.worker.dev.amp == 0.0                               # generator ramped down


def test_xc11_3_opened_loop_ch2_lost_after_four_points(app, monkeypatch):
    """XC11-3's case: CH2 lost after 4 points of a default run; no later point is driven at
    Vx max and the true output stays below Vy max (was 46 points at 1 V pk, 9.06 V pk out)."""
    log = true_output_log(monkeypatch)
    orig = loop_tab.LoopWorker._emit
    sent = []

    def emit(self, p, done, total):                 # the lead comes off in the worker thread
        orig(self, p, done, total)                   # right after its 4th point, not whenever
        sent.append(p)                               # the GUI thread gets to it (that raced:
        if len(sent) == 4:                           # a late lead-off fell at the band end)
            self.dev.dead_ch2 = True
    monkeypatch.setattr(loop_tab.LoopWorker, "_emit", emit)
    t = make_tab(ppd=8)
    run(app, t)
    n0 = 4
    later = t.points[n0:]
    assert len(later) < loop_tab.DEAD_IN_ROW + 1
    assert all(p["vx_pk"] < 0.7 * t.vx_max.value() for p in later)
    dead = [vy for _, vy, d in log if d]
    assert max(dead) / math.sqrt(2) < t.vy_max.value()
    assert "No signal at CH2" in t.status.text()


def test_fl11_1_noise_level_ch2_is_no_signal(app, monkeypatch):
    """A dead CH2 whose noise fit lies just above CH2_FLOOR_V is still no signal (the fit's
    standard error): series-injection live trim with CH2 off never raises the generator."""
    t = make_tab(wiring=loop_tab.SERIES_W)
    run(app, t)
    assert t.status.text().startswith("Done")
    log = true_output_log(monkeypatch)
    t._sim_kw = dict(dead_ch2=True)
    t.mode.setCurrentIndex(1)
    t.start()
    wait_done(app, t, until=lambda: t.trim is not None and t.trim["n"] >= 3)
    t.stop()
    wait_done(app, t)
    assert "No signal at CH2" in t.status.text()
    assert max(vy for _, vy, _ in log) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk
    # the large readout no longer says it waits for a pass that never comes
    assert t.big.isHidden() and "waiting" not in t.big.text()


def test_fl11_1_live_trim_stops_on_a_pass_without_valid_points(app, monkeypatch):
    """Live trim stops when a whole pass has no valid T (here with the in-a-row stop out of
    the way), and the readout says so."""
    t = make_tab()
    run(app, t)
    monkeypatch.setattr(loop_tab, "DEAD_IN_ROW", 10 ** 6)
    t._sim_kw = dict(dead_ch2=True)
    t.mode.setCurrentIndex(1)
    t.start()
    wait_done(app, t, until=lambda: t.trim is not None and t.trim["n"] >= 3)
    if t.is_running():
        t.stop()
    wait_done(app, t)
    assert "no point of pass 1 gave a valid T" in t.status.text()
    assert t.trim["n"] == 1 and "too few valid points" in t.big.text()


# --------------------------------------------------------------------------- FL11-2
FOOT_KW = dict(cp=10e-9, step=None, lf_poles=(1.0, 0.2, 0.15), f_hf=2e6, f_res=1.5e6,
               feedback_db=30.0)


def test_fl11_2_foot_rk_error_does_not_say_swap_the_leads(app):
    """A 2 % error in Rk at 30 dB of feedback (∠T(1 kHz) −71°) read 'POSITIVE feedback: swap
    the feedback leads' on a correctly wired amplifier; now the polarity is 'uncertain', the
    verdict comes from the margins and the feedback is given as a range around the truth."""
    t = make_tab(wiring=loop_tab.FOOT_W, **FOOT_KW)
    run(app, t)
    true_fb = 20 * math.log10(abs(1 + lg.LoopModel(**FOOT_KW).T([1e3])[0]))
    for rk in (224.4, 226.6):                                  # +2 %, +3 %
        t.rk.setValue(rk)
        m = t.margins
        assert m["polarity"] == "uncertain"
        assert m["verdict"] != "poor" and m["swapped"] is None
        assert "swap the feedback leads" not in t.result.text()
        assert "cannot be told reliably" in t.result.text()
        assert "for ±2 % in Rk/Rfb" in t.result.text()
        assert abs(m["hf"]["pm_deg"] - 83.3) < 3.0               # the margins stay right
    for rk in (215.6, 224.4):                                  # ±2 %: the range holds it
        t.rk.setValue(rk)
        lo, hi = t.margins["feedback_range_db"]
        assert lo - 0.2 <= true_fb <= hi + 0.2


def test_fl11_2_foot_reference_keeps_a_clear_polarity():
    """20 dB of feedback with ∠T(1 kHz) −6° (the default model): ±2 % cannot flip it, so
    the polarity stays negative with a narrow feedback range; the opened loop is unchanged."""
    f = np.geomspace(1, 2e6, 400)
    T = lg.LoopModel().T(f)
    m = loop_tab.foot_reference(lg.margins(f, T, polarity_check=False))
    assert m["polarity"] == "negative"
    lo, hi = m["feedback_range_db"]
    assert lo < m["feedback_db"] < hi and hi - lo < 3.5         # about ±0.9 dB per 1 %
    # real positive feedback with the loop opened still says swap
    mp = lg.margins(f, -T)
    assert mp["polarity"] == "positive" and mp["verdict"] == "poor"
    # with the polarity check off a positive reading is reported but not acted on
    mq = lg.margins(f, -T, polarity_check=False)
    assert mq["polarity"] == "positive" and mq["swapped"] is None
    assert not any("swap" in r for r in mq["reasons"])
    assert loop_tab.foot_reference(mq)["polarity"] == "uncertain"


def test_fl11_2_results_csv_has_the_feedback_range(app, tmp_path):
    t = make_tab(wiring=loop_tab.FOOT_W)
    run(app, t)
    p = tmp_path / "res.csv"
    assert t.save_results(str(p))
    res = {r[0]: r[1] for r in csv_rows(p) if len(r) >= 2}
    lo, hi = float(res["feedback min (Rk/Rfb ±2 %)"]), float(res["feedback max (Rk/Rfb ±2 %)"])
    assert lo < float(res["feedback"]) < hi


# --------------------------------------------------------------------------- FL11-3
def test_fl11_3_foot_correction_reaches_csv_reference_and_zs(app, tmp_path):
    """After a foot sweep Rk is corrected 220 → 242: Save CSV, Store (Ref 1) and the points
    behind Zs from now hold the T shown (were the run-time T: 19.03 dB against 37.83 dB)."""
    t = make_tab(wiring=loop_tab.FOOT_W)
    run(app, t)
    t.rk.setValue(242.0)
    m = t.margins
    i = int(np.argmin(np.abs(m["f"] - 1e3)))
    shown = m["mag_db"][i]
    p = tmp_path / "sweep.csv"
    assert t.save_csv(str(p))
    rows = csv_rows(p)
    head = next(r for r in rows if r and r[0] == "freq_hz")
    data = rows[rows.index(head) + 1:]
    r1k = next(r for r in data if abs(float(r[0]) - 1e3) < 1e-6)
    assert float(r1k[head.index("t_db")]) == pytest.approx(shown, abs=0.01)
    assert "Rk 242 ohm" in comments(p)["# Feedback network"]
    t.ref_slots[0].store_current()
    ref = next(q for q in t.ref_slots[0].points if abs(q["freq_hz"] - 1e3) < 1e-6)
    assert ref["gain_db"] == pytest.approx(shown, abs=0.01)
    mr = lg.margins(*loop_tab.points_t(t.ref_slots[0].points))
    assert mr["hf"]["pm_deg"] == pytest.approx(m["hf"]["pm_deg"], abs=0.05)
    f, T = loop_tab.points_t(t.points)                         # what Zs from reads
    assert np.allclose(np.abs(T[np.isfinite(T)]), np.abs(t._base[1][np.isfinite(t._base[1])]))
    assert all(q["rk"] == 242.0 for q in t.points)
    t.rk.setValue(220.0)                                       # and back
    assert t.margins["mag_db"][i] == pytest.approx(
        next(q["gain_db"] for q in t.points if abs(q["freq_hz"] - 1e3) < 1e-6), abs=0.01)


# --------------------------------------------------------------------------- FL11-4
def test_fl11_4_new_sweep_clears_suggest_cfb(app, tmp_path):
    """Suggest Cfb of sweep A no longer stays shown, usable and saved with sweep B."""
    t = make_tab()
    run(app, t)
    t.suggest_cfb()
    assert t.search["proposed"] is not None and t.use_cfb_btn.isEnabled()
    t.load_c.setValue(1.0)                                     # sweep B: 8 Ω ∥ 1 µF
    run(app, t)
    assert t.search is None and not t.use_cfb_btn.isEnabled()
    assert t.cfb_table.rowCount() == 0 and "Proposed" not in t.cfb_reason.text()
    p = tmp_path / "res.csv"
    assert t.save_results(str(p))
    assert not any(r and r[0].startswith("Cfb") for r in csv_rows(p))


def test_fl11_4_refused_predict_drops_the_old_prediction(app, tmp_path):
    t = make_tab()
    run(app, t)
    t.cfb_new.setValue(470)
    t.predict()
    assert t.pred is not None and len(t.pred_mag.getData()[0])
    t.cfb_new.setValue(-1)
    t.load_to.setCurrentIndex(loop_tab.LK_RC)                  # no Zs: refused
    t.predict()
    assert "needs Zs" in t.whatif_text.text()
    assert t.pred is None
    assert t.pred_mag.getData()[0] is None or not len(t.pred_mag.getData()[0])
    p = tmp_path / "res.csv"
    assert t.save_results(str(p))
    assert not any(r and r[0].startswith("what-if") for r in csv_rows(p))
    t.load_to.setCurrentIndex(loop_tab.LK_SAME)                # 'Nothing to predict'
    t.cfb_new.setValue(470)
    t.predict()
    assert t.pred is not None
    t.cfb_new.setValue(-1)
    t.predict()
    assert "Nothing to predict" in t.whatif_text.text() and t.pred is None


# --------------------------------------------------------------------------- FL11-5
def test_fl11_5_sweep_outside_1k_starts_at_its_end_nearest_1k(app):
    assert loop_tab.sweep_grid(1, 500, 8)[0] == 500
    first, up, down = loop_tab.sweep_grid(1, 500, 8)
    assert not up and down[0] < 500 and down[-1] == 1
    assert loop_tab.sweep_grid(2e3, 2e6, 8)[0] == 2e3
    assert loop_tab.sweep_grid(1, 2e6, 8)[0] == 1e3
    # LF fc 5.5 Hz, |T(1 Hz)| −34 dB: 1 Hz - 500 Hz was a false 'Hardly any loop gain'
    t = make_tab(ppd=8, lf_poles=(35.0, 4.0, 3.0))
    t.fstart.setText("1")
    t.fstop.setText("500")
    run(app, t)
    assert t.status.text().startswith("Done")
    assert t.points[0]["freq_hz"] == 500.0
    assert t.margins["lf"]["pm_deg"] == pytest.approx(34.18, abs=0.5)


# --------------------------------------------------------------------------- FL11-6
@pytest.mark.parametrize("fb, target", [(20.0, 0.01), (30.0, 0.05), (36.0, 0.1)])
def test_fl11_6_low_target_or_large_loop_gain_runs(app, fb, target):
    """The first point aims at most at half the target and an output merely above twice the
    target is measured again lower (was 'overloaded or oscillating' at 1 kHz)."""
    t = make_tab(ppd=4, feedback_db=fb)
    t.vy_target.setValue(target)
    run(app, t)
    assert t.status.text().startswith("Done"), t.status.text()
    p0 = t.points[0]
    assert p0["freq_hz"] == 1000.0
    assert p0["vy_pk"] <= loop_tab.VY_HIGH * target * math.sqrt(2)


def test_fl11_6_first_point_still_stops_on_clipping(app):
    """Clipping or distortion at the first point still blames the amplifier."""
    t = make_tab(vy_clip=0.02)
    run(app, t)
    s = t.status.text()
    assert "already at" in s and ("clipped" in s or "distorted" in s)


# --------------------------------------------------------------------------- FL11-7
def test_fl11_7_csv_tags_come_from_the_shown_data(app, tmp_path):
    """T from the Bode tab after a Simulate sweep: no '# Simulated', '# Wiring' or '# Load'
    from the last run or the spin boxes, but its source; a Simulate sweep keeps its tags."""
    from types import SimpleNamespace
    t = make_tab()
    run(app, t)
    p = tmp_path / "sim.csv"
    assert t.save_csv(str(p))
    c = comments(p)
    assert c["# Simulated"] == "loop_gain.LoopModel" and c["# Load"] == "8 Ω"
    assert c["# Wiring"] == loop_tab.WIRINGS[loop_tab.OPEN_W]
    m = lg.LoopModel()
    f = np.geomspace(10, 1e6, 60)
    H_cl = m.closed_loop(f)
    H_ol = H_cl * (1 + m.T(f))

    def pts(H):
        return [dict(freq_hz=float(x), gain_db=20 * math.log10(abs(h)),
                     phase_deg=math.degrees(np.angle(h))) for x, h in zip(f, H)]
    t.bode_tab = SimpleNamespace(results=pts(H_cl), refs=SimpleNamespace(
        slots=[SimpleNamespace(points=pts(H_ol)) for _ in range(4)]))
    t.load_c.setValue(1.0)
    t.ol_src.setCurrentIndex(0)
    t.cl_src.setCurrentIndex(len(loop_tab.BODE_SOURCES) - 1)
    t.t_from_bode()
    p2 = tmp_path / "bode.csv"
    assert t.save_csv(str(p2))
    c2 = comments(p2)
    assert "# Simulated" not in c2 and "# Wiring" not in c2 and "# Load" not in c2
    assert c2["# Source"].startswith("Bode tab: open loop Bode Ref 1")


# --------------------------------------------------------------------------- XC11-8
class _DummyWorker(QThread):
    """Stands in for the worker so that a refusal that did not happen cannot open the HS3."""
    point = Signal(object)
    trim_pass = Signal(object)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)
    made = []

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        _DummyWorker.made.append(cfg)

    def run(self):
        pass

    def stop(self):
        pass


def test_xc11_8_live_trim_of_another_kind_is_refused(app, monkeypatch, tmp_path):
    t = make_tab()
    run(app, t)
    monkeypatch.setattr(loop_tab, "LoopWorker", _DummyWorker)
    _DummyWorker.made.clear()
    t.simulate.setChecked(False)
    t._wired.setChecked(True)
    t.mode.setCurrentIndex(1)
    t.start()
    wait_done(app, t, timeout=5)
    assert not _DummyWorker.made                               # nothing was started
    s = t.status.text()
    assert "measured in Simulate" in s and "Run a full sweep on the HS3" in s
    p = tmp_path / "s.csv"
    assert t.save_csv(str(p))
    assert comments(p)["# Simulated"] == "loop_gain.LoopModel"
    t.simulate.setChecked(True)                                # the same kind: allowed
    t.start()
    wait_done(app, t, timeout=5)
    assert len(_DummyWorker.made) == 1 and _DummyWorker.made[0].simulate


# --------------------------------------------------------------------------- XC11-9
def test_xc11_9_max_power_below_target_stops_with_the_reason(app, quick):
    t = make_tab(ppd=8)
    t.start()
    wait_done(app, t, until=lambda: len(t.points) >= 4)
    t.setup.pmax = 0.005                                       # 0.2 V rms into 8 Ω
    t.update_from_setup()
    wait_done(app, t)
    s = t.status.text()
    assert "Max. output power was lowered to 0.005 W" in s and "Lower the Vy target" in s
    assert "RuntimeError" not in s and "Check the wiring" not in s
    crit = [a for n, a in quick if n == "critical"]
    assert crit and not crit[-1][1].startswith("RuntimeError")


def test_xc11_9_own_stop_reasons_have_no_exception_type(app):
    t = make_tab(dead_ch2=True)
    run(app, t)
    assert t.status.text().startswith("Error: Hardly any loop gain at CH2")


# --------------------------------------------------------------------------- XC11-6
class _ModelZs:
    """A Bias & balance tab with the agreed opt_zs(f, simulate=None): refuses a model of the
    other kind when simulate is given (the model here was measured in Simulate)."""

    def __init__(self):
        self.asked = []

    def opt_zs(self, f, simulate=None):
        self.asked.append(simulate)
        if simulate is not None and simulate is not True:
            return None, "the transformer model was measured in Simulate"
        return np.full(len(f), 1.5 + 0j), "Zs from the transformer model (test)"


def test_xc11_6_model_zs_is_asked_with_the_sweeps_simulate_flag(app, monkeypatch):
    t = make_tab()
    run(app, t)
    bt = _ModelZs()
    t.balance_tab = bt
    t.zs_src.setCurrentIndex(loop_tab.ZS_MODEL)
    t.correct.setChecked(True)
    assert bt.asked and bt.asked[-1] is True
    assert "Corrected for the opened loop (Zs from the transformer model" in t.result.text()
    # the same sweep marked as measured on the HS3: the simulated model is refused
    for p in t.points:
        p["simulate"] = False
    t._analyse()
    assert bt.asked[-1] is False
    assert "Loading correction not applied: the transformer model was measured in " \
           "Simulate" in t.result.text()
