"""Output transformer model (opt_model.py, Bias & balance mode "Output transformer model"):
the fit gives back known transformers (with noise; with the leakage resonance above the sweep),
refuses what is no winding, the impedance from H and the series resistor, the values at the
primary, the predicted −3 dB points against the textbook formula, and the tab: the mode's
controls and defaults, a sweep in Simulate with its model and predicted response, the turns
ratio from the Output transformer sweep, the level limit, the CSV and the settings round trip.

Qt offscreen, Simulate only; settings, QSettings and CSV files in a temporary folder; no HS3.
"""
import csv
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import balance_tab as bt                                              # noqa: E402
import opt_model as om                                                # noqa: E402
import settings_store                                                 # noqa: E402

SE = dict(rw=0.9, ll=60e-6, lm=26e-3, c=0.45e-6, rc=900.0)   # single-ended 3.5 kΩ : 8 Ω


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


# ------------------------------------------------------------------------ analysis
@pytest.mark.parametrize("true", [om.SIM, SE])
def test_fit_gives_back_the_transformer(true):
    f = np.geomspace(10, 200e3, 64)
    rng = np.random.default_rng(3)
    noise = 0.02 * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    res = om.fit(f, om.z_secondary(f, true) * (1 + noise))
    for k in om.KEYS:
        assert res["p"][k] == pytest.approx(true[k], rel=0.05), k
    assert res["rms_db"] < 0.3 and res["fs_inside"]
    fp, fs = om.resonances(true)
    assert res["fp"] == pytest.approx(fp, rel=0.02)
    assert res["fs"] == pytest.approx(fs, rel=0.02)


def test_resonance_above_the_sweep():
    f = np.geomspace(10, 20e3, 40)
    res = om.fit(f, om.z_secondary(f, om.SIM))
    assert not res["fs_inside"]
    assert res["p"]["lm"] == pytest.approx(om.SIM["lm"], rel=0.02)
    assert res["p"]["c"] == pytest.approx(om.SIM["c"], rel=0.05)
    assert "above the sweep: estimated" in om.summary_html(res, 25, "entered", 4000, 8)


def test_no_winding_and_too_few_points():
    f = np.geomspace(10, 200e3, 30)
    with pytest.raises(ValueError, match="no inductance"):
        om.fit(f, np.full(len(f), 1e5 + 0j) / (1 + 2j * np.pi * f * 1e5 * 1e-10))
    with pytest.raises(ValueError, match="too few"):
        om.fit(f[:5], om.z_secondary(f[:5], om.SIM))
    # unmeasured points (None, NaN) are left out
    z = list(om.z_secondary(f, om.SIM))
    z[3], z[7] = None, complex("nan")
    assert om.fit(f, z)["n_points"] == len(f) - 2


def test_impedance_from_h():
    rs, z = 100.0, 3.0 + 4j
    y_scope = 1e-6 + 1e-7j
    zn = 1 / (1 / z + y_scope)
    h = zn / (rs + zn)
    assert om.z_from_h(h, rs, y_scope) == pytest.approx(z)
    assert om.z_from_h(1.0, rs) is None
    assert om.z_from_h(complex("nan"), rs) is None
    assert om.z_from_h(0.0, rs) == 0


def test_primary_values_and_bandwidth():
    q = om.primary(om.SIM, 25)
    assert q["lm"] == pytest.approx(25.0)
    assert q["ll"] == pytest.approx(12e-3)
    assert q["c"] == pytest.approx(1.04e-9)
    assert q["rc"] == pytest.approx(300e3)
    lo, hi, pk, _ = om.bandwidth(om.SIM, 25, 4000, 8)
    rsrc = 4000 / 625
    # textbook: f_lo = (ra' ∥ RL) / (2π Lm), Rw and Rc nearly out of it
    assert lo == pytest.approx(rsrc * 8 / (rsrc + 8) / (2 * math.pi * om.SIM["lm"]), rel=0.05)
    assert 40e3 < hi < 80e3 and pk == 0
    lo2, hi2, _, _ = om.bandwidth(om.SIM, 25, 80e3, 8)      # pentodes: narrower both ends
    assert lo2 > lo and hi2 < hi
    h = om.response([om.REF_F], om.SIM, 25, 4000, 8)
    assert abs(h[0]) == pytest.approx(1.0)


def test_summary_and_csv_rows():
    res = om.fit(np.geomspace(10, 200e3, 50), om.z_secondary(np.geomspace(10, 200e3, 50),
                                                             om.SIM))
    s = om.summary_html(res, 25, "entered", 4000, 8)
    assert "primary inductance Lp <b>25 H</b>" in s
    assert "leakage inductance <b>12 mH</b>" in s and "1.04 nF" in s
    assert "Predicted" in s and "14.5 Hz" in s
    s0 = om.summary_html(res, None, "", 4000, 8)
    assert "At the secondary" in s0 and "Predicted" not in s0
    rows = om.csv_rows(res, 25)
    lp = next(r for r in rows if r and r[0].startswith("primary inductance"))
    assert float(lp[2]) == pytest.approx(25.0, rel=1e-3)
    bad = dict(res, rms_db=3.0)
    assert "does not fit well" in om.summary_html(bad, 25, "entered", 4000, 8)


# ------------------------------------------------------------------------ the tab
def _tab():
    t = bt.BalanceTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(bt.OPTM)
    return t


def test_mode_controls_and_defaults(app):
    t = _tab()
    try:
        assert t.fstart.text() == "10" and t.fstop.text() == "200k"
        assert t.ppd.value() == 12 and t.amplitude.value() == 0.5
        assert t.resolution.currentText() == "12"
        assert (t.probe1.currentData(), t.probe2.currentData()) == (1, 1)
        for w in (t.opt_rs, t.opt_turns, t.opt_ra):
            assert not w.isHidden()
        for w in (t.rs, t.c_in, t.drive_turns, t.r1):
            assert w.isHidden()
        assert not t.cal_btn.isVisible() and "primary stays open" in t.wiring.text()
        t.mode.setCurrentIndex(3)
        assert t.ppd.value() == 6 and t.opt_rs.isHidden()
    finally:
        t.close()


def test_simulated_sweep_gives_the_model(app, tmp_path, monkeypatch):
    t = _tab()
    try:
        # the turns ratio of a transformer sweep first
        t.mode.setCurrentIndex(3)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert t._opt_turns() == pytest.approx(25.0, rel=0.01)
        t.mode.setCurrentIndex(bt.OPTM)
        t.start()
        assert t.is_running() and t.cfg.rs == 100.0
        assert pump(app, 120, lambda: not t.is_running())
        assert t.status.text() == "Done"
        res = t._opt_fit()
        assert isinstance(res, dict)
        q = om.primary(res["p"], t._opt_n()[0])
        assert q["lm"] == pytest.approx(25.0, rel=0.03)
        assert q["ll"] == pytest.approx(12e-3, rel=0.05)
        assert q["c"] == pytest.approx(1.04e-9, rel=0.05)
        s = t.summary.text()
        assert "from the transformer sweep" in s and "Predicted" in s
        assert len(t.top.listDataItems()) == 2 and len(t.bot.listDataItems()) == 2
        t.opt_ra.setValue(0)                       # off: no prediction
        assert "Predicted" not in t.summary.text() and not t.bot.listDataItems()
        t.opt_ra.setValue(4000)
        path = str(tmp_path / "optm.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        t.export_csv()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        head = next(i for i, r in enumerate(rows) if r and r[0] == "freq_hz")
        assert rows[head][-2:] == ["zsec_re", "zsec_im"]
        lp = next(r for r in rows if r and r[0].startswith("primary inductance"))
        assert float(lp[2]) == pytest.approx(25.0, rel=0.03)
    finally:
        t.close()


def test_level_limit_and_no_turns(app, _sandbox):
    t = _tab()
    try:
        t.amplitude.setValue(2.0)
        t.start()
        assert not t.is_running() and "Level too high" not in _sandbox
        assert any("limited to 1 V pk" in w for w in _sandbox)
        t.amplitude.setValue(0.5)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert "At the secondary" in t.summary.text()          # no turns ratio yet
        t.opt_turns.setValue(25.0)
        assert "n = 25 : 1, entered" in t.summary.text()
    finally:
        t.close()


def test_settings_round_trip(app, tmp_path):
    w1, w2 = _Win(_tab()), _Win(bt.BalanceTab())
    t, t2 = w1.tab, w2.tab
    t.opt_rs.setValue(47.0)
    t.opt_turns.setValue(19.5)
    t.opt_ra.setValue(60e3)
    settings_store.apply_snapshot(w2, settings_store.snapshot(w1))
    assert t2.mode.currentIndex() == bt.OPTM
    assert (t2.opt_rs.value(), t2.opt_turns.value(), t2.opt_ra.value()) == (47.0, 19.5, 60e3)
    for w in (w1, w2):
        w.tabs.deleteLater()
    app.processEvents()


class _Win:
    """What settings_store needs of the main window: its tabs."""

    def __init__(self, tab):
        from PySide6.QtWidgets import QTabWidget
        self.tab = tab
        self.tabs = QTabWidget()
        self.tabs.addTab(tab, "Bias & balance")


# ------------------------------------------------------------------------ Feedback loop: Zs
def test_source_z_is_the_thevenin_of_the_response():
    """Zs from the model: the loaded response over the unloaded one is ZL / (ZL + Zs)."""
    f = np.geomspace(10, 200e3, 50)
    zs = om.source_z(f, om.SIM, 25, 4000)
    z1 = om.source_z([om.REF_F], om.SIM, 25, 4000)[0]
    ratio = (om.response(f, om.SIM, 25, 4000, 8) / om.response(f, om.SIM, 25, 4000, None)
             * 8 / (8 + z1))
    assert np.allclose(ratio, 8 / (8 + zs), rtol=1e-9)
    # mid-band: about ra / n² ∥ Rc in series with Rw
    assert abs(om.source_z([1e3], om.SIM, 25, 4000)[0]) == pytest.approx(
        om.SIM["rw"] + 6.4 * 480 / (6.4 + 480), rel=0.15)


def test_balance_tab_gives_zs(app):
    t = _tab()
    try:
        f = np.geomspace(10, 100e3, 20)
        zs, why = t.opt_zs(f)
        assert zs is None and "run Bias & balance" in why
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        zs, why = t.opt_zs(f)
        assert zs is None and "turns ratio" in why
        t.opt_turns.setValue(25.0)
        t.opt_ra.setValue(0)
        assert "Source (ra-a)" in t.opt_zs(f)[1]
        t.opt_ra.setValue(4000)
        zs, why = t.opt_zs(f)
        assert np.allclose(zs, om.source_z(f, t._opt_fit()["p"], 25, 4000))
        assert "transformer model (4 kΩ plate to plate, n = 25 : 1)" in why
    finally:
        t.close()


class _ModelZs:
    """A Bias & balance tab whose transformer model gives the simulated amplifier's Zs."""

    def __init__(self, zs_fn, ok=True):
        self.zs_fn, self.ok = zs_fn, ok

    def opt_zs(self, f, simulate=None):           # simulate: review XC11-6
        if not self.ok:
            return None, "no transformer model: run Bias & balance → Output transformer model"
        return self.zs_fn(np.asarray(f, float)), "Zs from the transformer model (test)"


def test_loop_load_whatif_from_one_run_with_the_model(app):
    """One open-loop run plus Zs from the model predicts another load as two runs do."""
    import loop_gain as lg
    import loop_tab
    from test_loop_tab import make_tab, run, truth
    t = make_tab()
    try:
        t.load_r.setValue(0)                               # open, as the two-run test
        run(app, t)
        t.zs_src.setCurrentIndex(loop_tab.ZS_MODEL)
        t.load_to.setCurrentIndex(loop_tab.LK_RC)
        t.r_new.setValue(8)
        t.c_new.setValue(1.0)
        t.balance_tab = _ModelZs(None, ok=False)
        t.predict()
        assert t.pred is None or "load open" not in t.whatif_text.text()
        t.balance_tab = _ModelZs(lg.LoopModel().zs)
        t.predict()
        after = t.pred["compare"]["after"]["hf"]
        true = truth(c_load=1e-6)["hf"]
        assert abs(after["pm_deg"] - true["pm_deg"]) < 3.0
        assert abs(after["gm_db"] - true["gm_db"]) < 0.5
        assert "load open → 8 Ω ∥ 1 µF" in t.whatif_text.text()
        t.suggest_cfb()
        assert len(t.search["loads"]) == 3 + len(loop_tab.CFB_LOAD_CS)
    finally:
        t.close()
