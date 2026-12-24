"""Thirteenth review findings for the Feedback loop tab (FL13-1 … FL13-6, XC13-1).

Simulation only: nothing here opens the HS3. Qt offscreen; CSV files go to tmp_path; the
settings store and QSettings are sandboxed in tmp_path.
"""
import csv
import gc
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
import settings_store                                                # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    """No settling wait in Simulate; message boxes recorded, not shown; no settings read or
    written outside tmp_path."""
    from PySide6.QtCore import QSettings
    import theme
    monkeypatch.setattr(loop_tab, "SIM_SETTLE", 0.0)
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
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


def lead_off_from(monkeypatch, capture):
    """CH2's lead comes off at the given capture (counted over the run) and stays off; the
    log has (f, true output V pk, lead off) for every capture."""
    state = dict(n=0, log=[])
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        if self.running and self.amp > 0:
            state["n"] += 1
            if state["n"] >= capture:
                self.dead_ch2 = True
        out = orig(self, fs, n)
        if self.running and self.amp > 0:
            c2 = self.response(self.f)[1]
            state["log"].append((self.f, min(self.amp * self.kdiv() * abs(c2),
                                             self.model.vy_clip), self.dead_ch2))
        return out
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    return state


# the twelfth review's steep model and the thirteenth's low resonance (FL13-2)
STEEP = dict(f_hf=150e3, f_res=300e3, extra=((1e9, 400e3),))
LOW_RES = dict(f_hf=100e3, f_res=150e3, extra=((1e9, 200e3),))


# --------------------------------------------------------------------------- FL13-1
@pytest.mark.parametrize("target, capture", [(0.9, 70), (0.05, 85)])
def test_fl13_1_series_lead_off_during_an_averaged_point(app, monkeypatch, target, capture):
    """Series injection: CH2's lead comes off during a point that averages 8 captures (near a
    mains harmonic). The mixed reading no longer collapses the generator scale, so the next
    points stay at the target until the three-in-a-row stop (was: 4.24 V pk, 1.5 × the
    2.83 V pk cap, at Vy target 0.9 V rms; 8 × the target at 0.05 V rms)."""
    state = lead_off_from(monkeypatch, capture)
    t = make_tab(ppd=12, wiring=loop_tab.SERIES_W)
    t.vy_target.setValue(target)
    t.vy_max.setValue(2.0)
    run(app, t)
    st = t.status.text()
    assert "No signal at CH2 at 3 points in a row" in st, st
    off = [(f, v) for f, v, d in state["log"] if d]
    assert off and 60 < off[0][0] < 300                # it came off in the averaged LF part
    worst = max(v for _, v in off)
    assert worst <= loop_tab.VY_HIGH * t.cfg.vy_target_pk
    assert worst <= t.cfg.vy_cap_pk
    # the points measured after it are dead, never a T from the mixed reading
    assert all(p["dead_ch2"] for p in t.points if p["freq_hz"] < off[0][0])
    assert t.worker.dev.amp == 0.0


def test_fl13_1_generator_scale_steps_are_limited(app):
    """Once a reading has set it, the generator scale moves at most KDIV_STEP per point; the
    first reading (from the guess) is taken as it is."""
    w = loop_tab.LoopWorker(type("C", (), dict(wiring=loop_tab.SERIES_W, vx_max=1.0,
                                                vy_target_pk=0.42))())
    w._set_kdiv(0.31, None)
    assert w.kdiv == pytest.approx(0.31) and w._kdiv_set
    w._set_kdiv(0.2123 * 0.31, 0.31)
    assert w.kdiv == pytest.approx(0.31 / loop_tab.KDIV_STEP)
    w._set_kdiv(5.0, 0.31)
    assert w.kdiv == pytest.approx(0.31 * loop_tab.KDIV_STEP)
    w._set_kdiv(0.4, 0.31)
    assert w.kdiv == pytest.approx(0.4)


@pytest.mark.parametrize("wiring", [loop_tab.SERIES_W, loop_tab.FOOT_W])
def test_fl13_lead_off_below_a_resonance_stays_near_the_target(app, monkeypatch, wiring):
    """4 points/decade, an OPT resonance at 150 kHz: CH2's lead comes off at 17.8 kHz, while
    |T| rises towards the resonance between the unwatched points. Each lost point in a row
    halves the next drive, so the true output stays within twice the target until the
    three-in-a-row stop (was 0.928 V pk at 56 kHz, 2.2 × the 0.424 V pk target)."""
    # (two captures later than before FL19-1: the first point is checked at half the level)
    state = lead_off_from(monkeypatch, 11)
    t = make_tab(ppd=4, wiring=wiring, **LOW_RES)
    run(app, t)
    st = t.status.text()
    assert "No signal at CH2 at 3 points in a row" in st, st
    off = [(f, v) for f, v, d in state["log"] if d]
    assert off and 1.7e4 < off[0][0] < 1.9e4            # it came off at 17.8 kHz
    assert max(v for _, v in off) <= loop_tab.VY_HIGH * t.cfg.vy_target_pk


# --------------------------------------------------------------------------- FL13-2
def test_fl13_2_steep_band_end_at_few_points_per_decade(app, monkeypatch):
    """4 points/decade, an OPT resonance at 150 kHz: |T| drops 27 dB from 562 kHz to 1 MHz,
    from about 400 µV to below CH2's floor at Vx max. The band-end points are left out and the
    run goes on to 1 Hz with its LF margins (was: 'No signal at CH2 at 3 points in a row (last
    2 MHz)', lowest point 1 kHz)."""
    t = make_tab(ppd=4, **LOW_RES)
    t.vx_max.setValue(1.0)
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    assert "without a valid T" in st
    dead = [p for p in t.points if p["dead_ch2"]]
    assert len(dead) >= loop_tab.DEAD_IN_ROW and all(p["freq_hz"] > 9e5 for p in dead)
    assert min(p["freq_hz"] for p in t.points) == 1.0
    assert t.margins["lf"]["fc_hz"] is not None
    # FL11-1 there: CH2's lead off from 300 kHz (on the band end's slope, at Vx max) still
    # stops within three points, with the output below the target
    del t
    gc.collect()
    log = []
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        if self.running and self.f >= 3e5:
            self.dead_ch2 = True
        out = orig(self, fs, n)
        if self.running and self.amp > 0:
            c2 = self.response(self.f)[1]
            log.append((self.f, self.amp * self.kdiv() * abs(c2), self.dead_ch2))
        return out
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    t = make_tab(ppd=4, **LOW_RES)
    t.vx_max.setValue(1.0)
    run(app, t)
    st = t.status.text()
    assert "No signal at CH2 at 3 points in a row" in st, st
    assert "(last 1 MHz)" in st                       # 316 k, 562 k, 1 M: the third raised
    assert len([p for p in t.points if p["dead_ch2"]]) == loop_tab.DEAD_IN_ROW - 1
    assert max(v for _, v, d in log if d) <= t.cfg.vy_target_pk


# --------------------------------------------------------------------------- FL13-3
@pytest.mark.parametrize("fstart, fstop, first", [("1", "500", "500 Hz"),
                                                  ("2k", "2M", "2 kHz")])
def test_fl13_3_no_loop_gain_check_near_mid_band(app, fstart, fstop, first):
    """A first point near 1 kHz (an LF-only sweep's top, an HF sweep from 2 kHz) still gets
    the −26 dB 'no loop gain' wiring check (was: Done with 'Verdict: none', no hint)."""
    t = make_tab(feedback_db=0.2)
    t.fstart.setText(fstart)
    t.fstop.setText(fstop)
    run(app, t)
    st = t.status.text()
    assert st.startswith(f"Error: Hardly any loop gain at CH2: |T| at {first}"), st
    assert "Check that CH2 is on the secondary tap" in st


# --------------------------------------------------------------------------- FL13-4
@pytest.mark.parametrize("model, fstart", [({}, "1M"), ({}, "1.2M"), (STEEP, "600k")])
def test_fl13_4_sweep_far_above_the_crossover_runs(app, model, fstart):
    """A sweep starting where |T| is below about −45 dB (default model from 1 MHz, the steep
    one from 600 kHz): the first point, driven for |T| = 10, sees nothing at CH2, is measured
    once more higher and then re-levelled up as usual (was: 'No signal at CH2 at 1 MHz, the
    first point … Check that CH2 is on the secondary tap')."""
    t = make_tab(ppd=12, **model)
    t.fstart.setText(fstart)
    t.fstop.setText("2M")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Done"), st
    p0 = t.points[0]
    assert p0["freq_hz"] == loop_tab.parse_freq(fstart)
    assert not p0["dead_ch2"] and p0["gain_db"] < -40
    assert p0["relevels"] >= 2 and p0["vx_pk"] > 0.5 * t.vx_max.value()


def test_fl13_4_dead_ch2_far_above_is_still_refused_with_the_reason(app, monkeypatch):
    """With CH2 really off, the one blind measurement stays at about twice the target for
    |T| = 10, and the refusal says it was measured once more and that |T| may be too small."""
    log = []
    orig = loop_tab.SimLoop.acquire

    def acq(self, fs, n):
        out = orig(self, fs, n)
        if self.running and self.amp > 0:
            log.append((self.f, self.amp * self.kdiv()))
        return out
    monkeypatch.setattr(loop_tab.SimLoop, "acquire", acq)
    t = make_tab(ppd=12, dead_ch2=True)
    t.fstart.setText("1M")
    t.fstop.setText("2M")
    run(app, t)
    st = t.status.text()
    assert st.startswith("Error: No signal at CH2 at 1 MHz, the first point, even measured "
                         "once more higher"), st
    assert "|T| may be too small there" in st
    assert "Check that CH2 is on the secondary tap" in st
    vx = max(v for _, v in log)
    assert vx * loop_tab.T_GUESS <= loop_tab.VY_HIGH * t.cfg.vy_target_pk * 1.05


# --------------------------------------------------------------------------- FL13-5
def test_fl13_5_zs_change_keeps_a_whatif_that_takes_no_zs(app):
    """Correction off, a Cfb-only what-if: switching 'Zs from' keeps it (was: cleared with
    'the T shown changed since it was made'); a load-change what-if, which takes Zs, is
    cleared with Zs named as the cause."""
    t = make_tab()
    t.load_r.setValue(8.0)
    run(app, t)
    t.ref_slots[0].store_btn.click()
    app.processEvents()
    t.load_r.setValue(0.0)
    t.vy_target.setValue(0.3)
    run(app, t)
    t.ref_slots[1].store_btn.click()
    app.processEvents()
    t.zs_src.setCurrentIndex(1)                    # This sweep + Ref 1
    t.cfb_new.setValue(470)
    t.predict()
    assert t.pred is not None and "zs" not in t.pred["kw"]
    pm = t.pred["compare"]["after"]["hf"]["pm_deg"]
    t.zs_src.setCurrentIndex(3)                    # Ref 1 + Ref 2: T shown unchanged
    assert t.pred is not None and t.pred["compare"]["after"]["hf"]["pm_deg"] == pm
    # a load change takes Zs: changing Zs from drops it, naming Zs
    t.cfb_new.setValue(-1)
    t.zs_src.setCurrentIndex(1)
    t.load_to.setCurrentIndex(loop_tab.LK_OPEN)
    t.predict()
    assert t.pred is not None and "zs" in t.pred["kw"]
    t.zs_src.setCurrentIndex(3)
    assert t.pred is None
    txt = t.whatif_text.text()
    assert txt.startswith("The what-if was cleared: the Zs it used changed"), txt
    assert "T shown" not in txt and "Click Predict again" in txt


# --------------------------------------------------------------------------- FL13-6
def test_fl13_6_live_trim_that_turned_cfb_clears_whatif_and_suggest(app, tmp_path):
    """Simulate live trim with the Cfb box (the trimmer) turned: when the trim ends, the
    what-if and Suggest Cfb made with the old Cfb are dropped, Use disabled, and Save results
    has neither (was: kept under a header naming the new Cfb). A trim that did not turn it
    keeps them."""
    t = make_tab()
    run(app, t)
    t.cfb_new.setValue(470)
    t.predict()
    t.suggest_cfb()
    assert t.pred is not None and t.search is not None
    t.mode.setCurrentIndex(1)
    # a trim that does not turn Cfb keeps both
    t.start()
    t0 = time.monotonic()
    while t.trim is None:
        app.processEvents()
        time.sleep(0.005)
        assert time.monotonic() - t0 < 60, "no trim pass"
    t.stop()
    wait_done(app, t)
    assert t.pred is not None and t.search is not None and t.use_cfb_btn.isEnabled()
    # one that turns it drops them when it ends
    t.start()
    t0 = time.monotonic()
    while t.trim is None:
        app.processEvents()
        time.sleep(0.005)
        assert time.monotonic() - t0 < 60, "no trim pass"
    assert t.cfb.isEnabled()
    t.cfb.setValue(150)                            # the trimmer turned
    assert t.pred is not None                      # (not checked during the trim)
    t1 = time.monotonic()
    while time.monotonic() - t1 < 0.5:
        app.processEvents()
        time.sleep(0.005)
    t.stop()
    wait_done(app, t)
    gc.collect()
    assert t.cfb.value() == 150
    assert t.pred is None and t.search is None
    assert not t.use_cfb_btn.isEnabled()
    assert "Rk, Rfb or Cfb changed" in t.whatif_text.text()
    assert "Click Suggest Cfb again" in t.cfb_reason.text()
    p = tmp_path / "res.csv"
    assert t.save_results(str(p))
    rows = csv_rows(p)
    assert any(r and r[0].startswith("# Feedback network") and "150 pF" in ",".join(r)
               for r in rows)
    assert not any(r and (r[0].startswith("what-if") or r[0].startswith("Cfb")) for r in rows)
