"""Feedback loop tab (loop_tab.py): simulated sweeps against the LoopModel truth, the safety
refusals, Stop, the live generator limit, live trim, the what-if against a second simulated
run, Suggest Cfb, the CSV files, the settings round trip and the registration in the main
window. Qt offscreen, Simulate only; settings and QSettings in a temporary folder."""
import csv
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                   # noqa: E402
import pytest                                                        # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox              # noqa: E402

import loop_gain as lg                                               # noqa: E402
import loop_tab                                                      # noqa: E402

F_DENSE = np.geomspace(1, 2e6, 3000)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch):
    """Refusals and failures show a message box: record it instead of blocking."""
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


def make_tab(ppd=8, **sim):
    t = loop_tab.LoopTab()
    t.setup = FakeSetup()
    t.update_from_setup()
    t.simulate.setChecked(True)
    t.ppd.setValue(ppd)
    t._sim_kw = dict(sim)
    return t


def wait_done(app, t, timeout=60.0, until=None):
    t0 = time.monotonic()
    while t.is_running() and not (until is not None and until()):
        app.processEvents()
        time.sleep(0.003)
        assert time.monotonic() - t0 < timeout, "the run did not finish"
    app.processEvents()


def run(app, t, timeout=60.0):
    t.start()
    wait_done(app, t, timeout)


def truth(**kw):
    m = lg.LoopModel(**kw)
    return lg.margins(F_DENSE, m.measured_t(F_DENSE))


def close_margins(a, b, pm=2.0, gm=0.5):
    for side in ("hf", "lf"):
        assert abs(a[side]["pm_deg"] - b[side]["pm_deg"]) < pm, side
        assert abs(a[side]["gm_db"] - b[side]["gm_db"]) < gm, side
        assert a[side]["fc_hz"] == pytest.approx(b[side]["fc_hz"], rel=0.02)


# --------------------------------------------------------------------------- sweep
def test_sweep_margins_match_model(app):
    t = make_tab()
    run(app, t)
    assert t.status.text().startswith("Done")
    m = t.margins
    close_margins(m, truth())
    assert m["verdict"] == "good" and m["polarity"] == "negative"
    assert m["feedback_db"] == pytest.approx(20.0, abs=0.2)
    kinds = {p["kind"] for p in t.points}
    assert kinds == {"first", "sweep", "refine"}
    assert t.points[0]["freq_hz"] == 1000.0 and t.points[0]["vx_pk"] < 6e-3   # 5 mV first
    target = t.vy_target.value() * math.sqrt(2)
    assert max(p["vy_pk"] for p in t.points) <= loop_tab.VY_HIGH * target
    assert max(p["vx_pk"] for p in t.points) <= t.vx_max.value() * 1.01
    # the generator ended at 0 V, output off
    assert t.worker.dev.amp == 0.0 and not t.worker.dev.running
    # resolution per band
    for p in t.points:
        assert p["bits"] == loop_tab.resolution_for(p["freq_hz"])
    assert "Verdict: good" in t.result.text()
    assert t.save_btn.isEnabled() and t.results_btn.isEnabled()


def test_wiring_sketch_draws_in_the_theme_colours(app):
    """The wiring is drawn (not a box-drawing <pre>, which could not line up): it fits the
    300-pixel left panel, and repaints in the theme's text and accent colours."""
    import theme
    t = make_tab()
    assert isinstance(t.sketch, loop_tab.WiringSketch)
    assert t.sketch.sizeHint().width() <= 260
    try:
        for name in ("light", "dark"):
            theme.apply(name)
            img = t.sketch.grab().toImage()
            seen = {img.pixelColor(x, y).name() for x in range(img.width())
                    for y in range(img.height())}
            th = theme.THEMES[name]
            assert th["text"].lower() in seen and th["accent"].lower() in seen, name
    finally:
        theme.apply("light")


@pytest.mark.parametrize("wiring", [loop_tab.SERIES_W, loop_tab.FOOT_W])
def test_closed_loop_wirings_match_the_opened_loop(app, wiring):
    """Series injection and the divider foot (the loop closed) give the margins of the true
    T; the run is levelled on the injected level (Vy near the target), the points record the
    wiring, the injected level and H, and the loading correction is not applied."""
    t = make_tab()
    t.wiring_sel.setCurrentIndex(wiring)
    t.correct.setChecked(True)
    run(app, t)
    assert t.status.text().startswith("Done"), t.status.text()
    m = lg.LoopModel()
    close_margins(t.margins, lg.margins(F_DENSE, m.T(F_DENSE)), pm=1.0, gm=0.3)
    assert t.margins["verdict"] == "good"
    assert {p["wiring"] for p in t.points} == {wiring}
    target = t.vy_target.value() * math.sqrt(2)
    mid = [p for p in t.points if 100 <= p["freq_hz"] <= 10e3 and p["kind"] != "first"]
    assert all(0.6 * target < p["vy_pk"] < 1.5 * target for p in mid)
    assert all(p["drive_pk"] <= t.vx_max.value() * 1.01 for p in t.points)
    assert "No loading correction" in t._base_note
    if wiring == loop_tab.SERIES_W:
        # Vinj = Vx − Vy: about the output level where |T| ≫ 1, Vx much smaller
        p = t.points[0]
        assert p["drive_pk"] > 5 * p["vx_pk"]
    else:
        assert "Divider foot" in t._base_note


def test_divider_foot_follows_the_entered_network(app):
    """The divider-foot T comes from each point's H with Rk, Rfb and Cfb as entered: a
    corrected Rk changes the sweep shown at once (|T| high by about |1 + T|·e); the original
    value gives the original margins back. Live trim is refused with this wiring."""
    t = make_tab()
    t.wiring_sel.setCurrentIndex(loop_tab.FOOT_W)
    run(app, t)
    pm0 = t.margins["hf"]["pm_deg"]
    mag0 = t.margins["mag_db"].copy()
    t.rk.setValue(t.rk.value() * 1.1)
    i = int(np.argmin(np.abs(t.margins["f"] - 1e3)))
    assert t.margins["mag_db"][i] > mag0[i] + 0.5           # |T| ≈ 19 dB: +10 % → +1 dB
    t.rk.setValue(220.0)
    assert t.margins["hf"]["pm_deg"] == pytest.approx(pm0, abs=1e-9)
    t.mode.setCurrentIndex(1)
    t.start()
    assert not t.is_running() and "Live trim" in t.status.text()


def test_wiring_selector_texts_and_sketch(app):
    """The wiring text, sketch, checklist and level label follow the selector; each wiring
    is drawn differently."""
    t = make_tab()
    imgs = []
    for w in range(3):
        t.wiring_sel.setCurrentIndex(w)
        assert t.sketch.kind == w
        assert t.wiring.text() == loop_tab.WIRING_TEXTS[w]
        assert t._wired.toolTip() == loop_tab.WIRING_CHECKS[w]
        assert t.sweep_form.labelForField(t.vx_max).text() == loop_tab.DRIVE_LABELS[w]
        assert t.sketch.accessibleDescription() == loop_tab.WiringSketch.TEXTS[w]
        imgs.append(t.sketch.grab().toImage())
    assert imgs[0] != imgs[1] and imgs[1] != imgs[2] and imgs[0] != imgs[2]
    assert "transformer" in loop_tab.WIRING_TEXTS[1] and "foot" in loop_tab.WIRING_TEXTS[2]


def test_positive_feedback_says_swap(app):
    t = make_tab(positive=True)
    run(app, t)
    m = t.margins
    assert m["polarity"] == "positive" and m["verdict"] == "poor"
    assert m["swapped"] is not None and m["swapped"]["verdict"] == "good"
    assert "swap the feedback leads" in t.result.text()


@pytest.mark.parametrize("fault, text", [
    (dict(dead_ch1=True), "No signal at CH1"),
    (dict(dead_ch2=True), "Hardly any loop gain at CH2"),
    (dict(vy_clip=0.02), "already at"),
    (dict(osc_v=0.05), "oscillates on its own"),
])
def test_refusals_during_the_run(app, no_dialogs, fault, text):
    t = make_tab(**fault)
    run(app, t)
    assert text in t.status.text()
    assert no_dialogs and no_dialogs[-1][0] == "critical"
    assert len(t.points) == 0
    assert t.worker.dev.amp == 0.0                    # generator off after the refusal
    assert t.start_btn.isEnabled() and not t.stop_btn.isEnabled()


def test_refusals_before_the_run(app, no_dialogs):
    t = make_tab()
    t.vy_target.setValue(1.5)                         # 2 × 1.5 > Vy max 2
    t.start()
    assert t.worker is None and "Lower the Vy target" in t.status.text()
    t.vy_target.setValue(0.3)
    t.load_r.setValue(0)                              # open load: small signal only
    t.vy_target.setValue(0.8)
    t.start()
    assert t.worker is None and "small signal" in t.status.text()
    t.load_r.setValue(8)
    t.vy_target.setValue(0.3)
    t.simulate.setChecked(False)                      # the HS3: wiring check first
    t.start()
    assert t.worker is None and "Wiring checked" in t.status.text()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(1)                         # live trim without a sweep
    t.start()
    assert t.worker is None and "Run a full sweep first" in t.status.text()
    assert len(no_dialogs) == 4


def test_stop_ramps_down(app):
    t = make_tab(ppd=12)
    t.start()
    wait_done(app, t, until=lambda: len(t.points) >= 5)
    assert t.is_running()
    t.stop()
    wait_done(app, t)
    assert t.status.text().startswith("Stopped")
    assert 5 <= len(t.points) < 40
    assert t.worker.dev.amp == 0.0 and not t.worker.dev.running
    assert t.start_btn.isEnabled() and t.rk.isEnabled()


def test_controls_disabled_and_generator_limit_live(app):
    t = make_tab()
    t.start()
    wait_done(app, t, until=lambda: len(t.points) >= 3)
    assert not t.rk.isEnabled() and not t.fstart.isEnabled() and not t.predict_btn.isEnabled()
    t.setup.lim = 0.05                                # Amplifier tab lowers the limit
    t.update_from_setup()
    assert t.vx_max.maximum() <= 0.05
    n = len(t.points)
    wait_done(app, t)
    later = t.points[n + 1:]
    assert later and max(p["gen_pk"] for p in later) <= 0.05 + 1e-9


# --------------------------------------------------------------------------- live trim
def test_live_trim_follows_the_trimmer(app):
    t = make_tab()
    run(app, t)
    pm0 = t.margins["hf"]["pm_deg"]
    t.mode.setCurrentIndex(1)
    t.start()
    wait_done(app, t, until=lambda: t.trim is not None)
    assert t.live() and t.big.text()
    first = t.trim["margins"]["hf"]["pm_deg"]
    assert abs(first - pm0) < 1.0
    assert t.cfb.isEnabled()                          # Simulate: Cfb plays the trimmer
    t.cfb.setValue(100)
    n = t.trim["n"]
    wait_done(app, t, until=lambda: t.trim["n"] >= n + 2)
    pm1 = t.trim["margins"]["hf"]["pm_deg"]
    assert abs(pm1 - truth(cfb=100e-12)["hf"]["pm_deg"]) < 2.0
    assert "PM" in t.big.text() and "pass" in t.big.text()
    # the pass's own points, and a few more at the f180 and the fc of the passes before (FL25-1)
    at = [p["freq_hz"] for p in t.trim["points"]]
    own = t.worker.cfg.trim_freqs
    assert len(own) == loop_tab.TRIM_POINTS and set(own) <= set(at)
    assert len(own) < len(at) <= len(own) + sum(n for n, _ in loop_tab.TRIM_AT)
    t.stop()
    wait_done(app, t)
    assert t.status.text().startswith("Stopped") and t.worker.dev.amp == 0.0


# --------------------------------------------------------------------------- what-if
def test_whatif_cfb_matches_a_second_run(app):
    t = make_tab()
    run(app, t)
    t.cfb_new.setValue(100)
    t.predict()
    pred = t.pred["compare"]["after"]
    t2 = make_tab()
    t2.cfb.setValue(100)
    run(app, t2)
    meas = t2.margins
    assert abs(pred["hf"]["pm_deg"] - meas["hf"]["pm_deg"]) < 2.0
    assert abs(pred["hf"]["gm_db"] - meas["hf"]["gm_db"]) < 0.5
    assert "Cfb none → 100 pF" in t.whatif_text.text()
    # the predicted curves are drawn; the square wave falls back to "loop only"
    assert len(t.pred_mag.getData()[0]) > 10
    assert "loop only" in t.whatif_text.text()
    t.view.setCurrentIndex(2)                         # closed-loop change
    assert len(t.cl_ratio.getData()[0]) > 10
    t.clear_prediction()
    assert t.pred is None
    # with a square-wave record on the Square & stability tab: predicted from it
    import step_analysis as sa
    from types import SimpleNamespace
    f, T = t._base
    ok = np.isfinite(T)
    y = lg.loop_only_square(f[ok], T[ok], 1000.0, 2048)
    t.step_tab = SimpleNamespace(result=dict(
        mode=0, f=1000.0, period=1e-3,
        chans={1: dict(y=y, metrics=sa.square_metrics(y, 1e-3), clip=False, no_signal=False)}))
    t.predict()
    assert "CH2, 1 kHz square (Square & stability tab)" in t.whatif_text.text()
    ys = t.sq_new.getData()[1]
    assert len(ys) == len(y) and not np.allclose(ys, y)


def test_load_whatif_and_suggest_cfb_from_two_runs(app):
    t = make_tab()
    run(app, t)                                       # 8 Ω
    t.ref_slots[0].store_current()
    assert loop_tab.run_load(t.ref_slots[0].points) == (8.0, 0.0)
    t.load_r.setValue(0)                              # open, small signal
    run(app, t)
    t.zs_src.setCurrentIndex(1)                       # this sweep (open) + Ref 1 (8 Ω)
    t.load_to.setCurrentIndex(loop_tab.LK_RC)
    t.r_new.setValue(8)
    t.c_new.setValue(1.0)
    t.predict()
    after = t.pred["compare"]["after"]["hf"]
    true = truth(c_load=1e-6)["hf"]
    assert abs(after["pm_deg"] - true["pm_deg"]) < 3.0
    assert abs(after["gm_db"] - true["gm_db"]) < 0.5
    assert "load open → 8 Ω ∥ 1 µF" in t.whatif_text.text()
    t.suggest_cfb()
    s = t.search
    assert len(s["loads"]) == 3 + len(loop_tab.CFB_LOAD_CS)      # nominal, ∥ C, open, C alone
    assert s["proposed"] is not None and s["proposed"] in lg.e12_values()
    assert t.cfb_table.rowCount() == len(s["rows"]) + 1
    assert "Proposed" in t.cfb_reason.text()
    assert t.use_cfb_btn.isEnabled()
    t.use_cfb_btn.click()
    assert t.cfb_new.value() == pytest.approx(s["proposed"] * 1e12, abs=0.5)
    assert t.pred is not None


def test_suggest_cfb_single_run(app):
    t = make_tab()
    run(app, t)
    t.suggest_cfb()
    s = t.search
    assert s["loads"] == ["as measured"]
    assert s["proposed"] is not None and s["reason"]


def test_loading_correction(app):
    t = make_tab()
    run(app, t)
    pm_raw = t.margins["hf"]["pm_deg"]
    t.zs_ohm.setValue(1.5)
    t.correct.setChecked(True)
    assert "Corrected for the opened loop" in t.result.text()
    m = lg.LoopModel()
    true = lg.margins(F_DENSE, m.T(F_DENSE))
    assert abs(t.margins["hf"]["pm_deg"] - true["hf"]["pm_deg"]) < 2.0
    assert t.margins["hf"]["pm_deg"] != pm_raw


# --------------------------------------------------------------------------- Bode quick wins
class _FakeRefs:
    def __init__(self, n=4):
        from types import SimpleNamespace
        self.slots = [SimpleNamespace(points=[]) for _ in range(n)]


def test_from_the_bode_tab(app):
    from types import SimpleNamespace
    t = make_tab()
    m = lg.LoopModel()
    f = np.geomspace(10, 1e6, 120)
    H_cl = m.closed_loop(f)
    H_ol = H_cl * (1 + m.T(f))

    def pts(H):
        return [dict(freq_hz=float(x), gain_db=20 * math.log10(abs(h)),
                     phase_deg=math.degrees(np.angle(h))) for x, h in zip(f, H)]
    bode = SimpleNamespace(results=pts(H_cl), refs=_FakeRefs())
    bode.refs.slots[0].points = pts(H_ol)
    t.bode_tab = bode
    t.bode_bounds()
    assert "PM ≥" in t.bode_text.text() and "GM ≥" in t.bode_text.text()
    t.ol_src.setCurrentIndex(0)
    t.cl_src.setCurrentIndex(len(loop_tab.BODE_SOURCES) - 1)
    t.t_from_bode()
    assert t.points and t.points[0]["kind"] == "bode"
    true = lg.margins(f, m.T(f))
    assert abs(t.margins["hf"]["pm_deg"] - true["hf"]["pm_deg"]) < 0.5


# --------------------------------------------------------------------------- files
def test_csv_contents(app, tmp_path):
    t = make_tab()
    run(app, t)
    t.cfb_new.setValue(100)
    t.predict()
    t.suggest_cfb()
    p = tmp_path / "sweep.csv"
    assert t.save_csv(str(p))
    rows = list(csv.reader(open(p, encoding="utf-8")))
    assert rows[0] == ["# Device", "Test amp"]
    head_i = next(i for i, r in enumerate(rows) if r and r[0] == "freq_hz")
    head = rows[head_i]
    assert head[:5] == ["freq_hz", "t_db", "t_deg", "vx_pk", "vy_pk"]
    data = rows[head_i + 1:]
    assert len(data) == len(t.points)
    fs = [float(r[0]) for r in data]
    assert fs == sorted(fs)
    i1k = fs.index(1000.0)
    assert float(data[i1k][1]) == pytest.approx(19.1, abs=0.2)      # |T(1 kHz)|
    assert {"dead_ch1", "dead_ch2", "clip_ch2", "kind", "load_r"} <= set(head)
    r = tmp_path / "results.csv"
    assert t.save_results(str(r))
    res = {row[0]: row[1] for row in csv.reader(open(r, encoding="utf-8")) if len(row) >= 2}
    assert float(res["PM_HF"]) == pytest.approx(t.margins["hf"]["pm_deg"])
    assert res["verdict"] == "good" and "what-if PM_HF" in res and "Cfb proposed" in res
    # a reference slot can read the sweep CSV back (|T| as gain, ∠T as phase)
    from bode_refs import load_bode_csv
    back = load_bode_csv(str(p))
    assert len(back) == len(t.points)


# --------------------------------------------------------------------------- main window
@pytest.fixture
def window(app, tmp_path, monkeypatch):
    import settings_store
    import tiepie_gui
    from PySide6.QtCore import QSettings
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(tiepie_gui, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    w = tiepie_gui.MainWindow()
    yield w
    w._offer_save = lambda *a: True
    w.stop_all()
    for tab in w._measuring_tabs():
        if tab.is_running():
            tab.shutdown()
    w.close()


def test_registration(app, window):
    w = window
    titles = w._tab_titles()
    assert titles.index("Feedback loop") == titles.index("Bode plot") + 1
    assert w.loop in w._measuring_tabs()
    assert w.loop.setup is w.amp and w.loop.bode_tab is w.bode and w.loop.step_tab is w.step
    from PySide6.QtWidgets import QMenu
    menu = QMenu()
    sub = w.add_start_tab_menu(menu)
    assert "Feedback loop" in [a.data() for a in sub.actions()]
    w.set_start_tab("Feedback loop")
    assert w.start_tab() == "Feedback loop"
    # the generator limit reaches the tab
    w.amp.gen_limit.setValue(2.0)
    assert w.loop.vx_max.maximum() <= 2.0
    # Stop all stops a running sweep
    w.loop.simulate.setChecked(True)
    w.loop.start()
    wait_done(app, w.loop, until=lambda: len(w.loop.points) >= 2)
    assert w.loop.is_running()
    w.stop_all()
    wait_done(app, w.loop)
    assert not w.loop.is_running() and w.loop.status.text().startswith("Stopped")


def test_leaving_the_tab_stops_live_trim(app, window):
    w = window
    t = w.loop
    t.simulate.setChecked(True)
    t.ppd.setValue(6)
    w.tabs.setCurrentWidget(t)
    run(app, t)
    t.mode.setCurrentIndex(1)
    t.start()
    wait_done(app, t, until=lambda: t.trim is not None)
    w.tabs.setCurrentWidget(w.bode)
    wait_done(app, t)
    assert not t.is_running()


def test_settings_round_trip(app, window, tmp_path):
    import settings_store
    w = window
    t = w.loop
    t.fstart.setText("2")
    t.ppd.setValue(10)
    t.vy_target.setValue(0.25)
    t.load_r.setValue(16)
    t.load_c.setValue(0.47)
    t.rk.setValue(150)
    t.rfb.setValue(3300)
    t.cfb.setValue(220)
    t.cfb_new.setValue(150)
    t.cs_new.setValue(0)
    t.load_to.setCurrentIndex(loop_tab.LK_ZOBEL)
    t.zobel_r.setValue(6.8)
    t.zs_src.setCurrentIndex(2)
    t.view.setCurrentIndex(1)
    t.mode.setCurrentIndex(1)
    t.correct.setChecked(True)
    snap = settings_store.snapshot(w)["Feedback loop"]
    assert "simulate" not in snap and "_wired" not in snap
    path = str(tmp_path / "s.xml")
    settings_store.save(w, path)
    settings_store.apply_snapshot(w, w._defaults)
    assert t.rfb.value() == 4700 and t.load_to.currentIndex() == 0
    problems = settings_store.load(w, path)
    assert problems == []
    assert settings_store.snapshot(w)["Feedback loop"] == snap
    assert t.cfb_new.value() == 150 and t.cs_new.value() == 0
    assert t.load_to.currentIndex() == loop_tab.LK_ZOBEL and t.mode.currentIndex() == 1
