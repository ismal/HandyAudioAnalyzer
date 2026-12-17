"""Eleventh review, group E: Bias & balance's Output transformer model and the Simulate tags of
the values other modes take over.

OT11-1  the model is drawn when the run finishes, also when the device closes slowly (HS3)
OT11-2  a shorted turn or a load left on (a low core loss Rc) is flagged; the loss at 1 kHz
OT11-3  the phase misfit counts in the fit verdict (a Zobel left on)
OT11-4  probe settings that do not match the 1:1 wiring stop the sweep; no model from it
OT11-5  the Output transformer sweep's turns ratio only for runs of the same Simulate kind
OS11-2 / XC11-2  … and the Amplifier tab's gain-test gain (Output stage under drive)
OT11-6  a low −3 dB point below 1 Hz reads 'below 1 Hz', green
XC11-6  opt_zs(f, simulate) refuses a model of the other Simulate kind; a dead CH2 is no model

Qt offscreen, Simulate only; settings and QSettings in a temporary folder; no HS3.
"""
import os
import re
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox               # noqa: E402

import balance_tab as bt                                              # noqa: E402
import drive_mode as dm                                               # noqa: E402
import hs3_common                                                     # noqa: E402
import opt_model as om                                                # noqa: E402
import settings_store                                                 # noqa: E402

SE = dict(rw=0.9, ll=60e-6, lm=26e-3, c=0.45e-6, rc=900.0)   # as tests/test_opt_model.py
F = np.geomspace(10, 200e3, 52)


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


def _text(html):
    return re.sub("<[^>]+>", "", html).replace("&nbsp;", " ")


def _optm(simulate=True):
    t = bt.BalanceTab()
    t.simulate.setChecked(simulate)
    t.mode.setCurrentIndex(bt.OPTM)
    t.ppd.setValue(6)
    return t


def _shunted(p, z_shunt):
    """A secondary with z_shunt across the magnetising branch (a shorted turn, referred)."""
    s = 2j * np.pi * F
    ysh = 1 / (s * p["lm"]) + 1 / p["rc"] + s * p["c"] + 1 / z_shunt
    return p["rw"] + s * p["ll"] + 1 / ysh


class _Recorder:
    """DriveWorker stand-in: records its cfg, opens nothing."""
    cfgs = []

    def __init__(self, cfg):
        _Recorder.cfgs.append(cfg)

    def __getattr__(self, name):
        class _Sig:
            def connect(self, *a):
                pass
        return _Sig()

    def start(self):
        pass

    def isRunning(self):
        return False

    def wait(self, *a):
        return True


# ------------------------------------------------------------------------ OT11-1
def test_OT11_1_model_drawn_when_close_is_slow(app, monkeypatch):
    """The HS3 ramps the generator down on close (0.3 s): the last point's redraw saw a
    running worker and left the Result box empty and no model curve."""
    monkeypatch.setattr(bt.SimBalance, "close",
                        lambda self: time.sleep(max(hs3_common.RAMP_SECONDS, 0.3)))
    t = _optm()
    try:
        t.opt_turns.setValue(25.0)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        pump(app, 0.2)
        assert t.status.text() == "Done"
        s = _text(t.summary.text())
        assert "At the primary" in s and "fit:" in s and "Predicted" in s
        assert len(t.top.listDataItems()) == 2          # measured and the model
        assert len(t.bot.listDataItems()) == 2          # loaded and unloaded response
    finally:
        t.close()


# ------------------------------------------------------------------------ OT11-2
@pytest.mark.parametrize("p", [om.SIM, SE])
def test_OT11_2_shorted_turn_or_load_is_flagged(p):
    for z_shunt in (5.0, 2.0, 1.0 + 2j * np.pi * F * 2e-6, 20.0):
        res = om.fit(F, _shunted(p, z_shunt))
        s = _text(om.summary_html(res, 25, "entered", 4000, 8.0))
        assert "Core loss Rc is only" in s and "a shorted turn" in s
        assert om.insertion_loss_db(res["p"], 25, 4000, 8.0) > 1.5
    for rl in (4.0, 8.0, 16.0):                          # a load left on the secondary
        res = om.fit(F, 1 / (1 / om.z_secondary(F, p) + 1 / rl))
        assert "Core loss Rc is only" in om.summary_html(res, 25, "entered", 4000, 8.0)


@pytest.mark.parametrize("p", [om.SIM, SE])
def test_OT11_2_healthy_transformer_no_warning(p):
    rng = np.random.default_rng(3)
    for k in (0.0, 0.02, 0.05):
        noise = k * (rng.standard_normal(len(F)) + 1j * rng.standard_normal(len(F)))
        res = om.fit(F, om.z_secondary(F, p) * (1 + noise))
        s = _text(om.summary_html(res, 25, "entered", 4000, 8.0))
        assert "Core loss Rc is only" not in s and "does not fit well" not in s
        assert om.fit_colour(res) == om.GOOD
        assert "loss at 1 kHz" in s
        assert om.insertion_loss_db(res["p"], 25, 4000, 8.0) < 1.0
    # the misfit text no longer names a shorted turn: it fits, Rc tells
    bad = om.summary_html(dict(res, rms_db=3.0), 25, "entered", 4000, 8.0)
    line = next(x for x in bad.split("<br>") if "does not fit well" in x)
    assert "shorted turn" not in line


# ------------------------------------------------------------------------ OT11-3
def test_OT11_3_phase_misfit_counts():
    for r, c in ((10, 0.47e-6), (10, 0.22e-6), (15, 0.22e-6)):
        zz = r + 1 / (2j * np.pi * F * c)
        res = om.fit(F, 1 / (1 / om.z_secondary(F, om.SIM) + 1 / zz))
        assert res["rms_db"] <= om.GOOD_FIT_DB            # |Z| alone passes …
        assert res["rms_deg"] > om.GOOD_FIT_DEG           # … its phase does not
        assert om.fit_colour(res) == om.BAD
        assert "does not fit well" in om.summary_html(res, 25, "entered", 4000, 8.0)
    res = om.fit(F, om.z_secondary(F, om.SIM))
    assert om.fit_colour(dict(res, rms_deg=7.0)) == om.WARN
    assert om.fit_colour(dict(res, rms_deg=12.0)) == om.BAD


# ------------------------------------------------------------------------ OT11-4
def _probe_run(app, monkeypatch, th, probes):
    monkeypatch.setattr(bt.SimBalance, "transfer_h", th)
    t = _optm()
    t._set_probes(*probes)
    t.opt_turns.setValue(25.0)
    t.start()
    assert pump(app, 120, lambda: not t.is_running())
    return t


def test_OT11_4_ch2_probe_setting_mismatch(app, monkeypatch, _sandbox):
    orig = bt.SimBalance.transfer_h
    # CH2 set ×10 (kept from mode 3), wired 1:1
    t = _probe_run(app, monkeypatch, lambda self, f: orig(self, f) * self.cfg.probe2, (1, 10))
    try:
        assert t.status.text().startswith("Error") and "probe settings do not match" in \
            t.status.text()
        assert any("both probes to 1×" in w for w in _sandbox)
        res = t._opt_fit()
        assert isinstance(res, str) and "probe settings" in res
        assert "No model" in t.summary.text()
        t.opt_ra.setValue(4000)
        zs, why = t.opt_zs(F)
        assert zs is None and "probe settings" in why
    finally:
        t.close()


def test_OT11_4_ch1_probe_setting_mismatch(app, monkeypatch, _sandbox):
    orig = bt.SimBalance.transfer_h
    # CH1 set ×10, wired 1:1: every value 10 × off with a good fit before
    t = _probe_run(app, monkeypatch, lambda self, f: orig(self, f) / self.cfg.probe1, (10, 1))
    try:
        assert "CH1 probe setting does not match" in t.status.text()
        assert not isinstance(t._opt_fit(), dict)
    finally:
        t.close()


def test_OT11_4_matching_probes_pass(app):
    t = _optm()
    try:
        t._set_probes(1, 10)                  # a real ×10 probe on CH2 (the simulator's)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert t.status.text() == "Done" and isinstance(t._opt_fit(), dict)
    finally:
        t.close()


# ------------------------------------------------------------------------ OT11-5
def test_OT11_5_turns_ratio_tagged(app, monkeypatch, _sandbox):
    t = bt.BalanceTab()
    try:
        t.simulate.setChecked(True)
        t.mode.setCurrentIndex(3)
        t.ppd.setValue(4)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert all(p["simulate"] for p in t.points[3])
        assert t._opt_turns_for(True)[0] == pytest.approx(25.0, rel=0.01)
        # Simulate unticked: the model at the primary has no turns ratio, and says why
        t.simulate.setChecked(False)
        t.mode.setCurrentIndex(bt.OPTM)
        n, why = t._opt_n()
        assert n is None and "measured in Simulate" in why
        n, why = t._opt_turns_for(False)
        assert n is None and "not used for HS3 runs" in why
        # Output stage under drive on the HS3: no power from the simulated ratio
        _Recorder.cfgs = []
        monkeypatch.setattr(dm, "DriveWorker", _Recorder)
        t.mode.setCurrentIndex(bt.DRIVE)
        t.start()
        assert not _Recorder.cfgs
        assert any("measured in Simulate" in w for w in _sandbox)
        # in Simulate the ratio is used
        t.simulate.setChecked(True)
        t.start()
        assert _Recorder.cfgs and _Recorder.cfgs[-1].turns == pytest.approx(25.0, rel=0.01)
        assert any("from the Output transformer sweep" in n for n in t.drive_notes)
    finally:
        t.close()


def test_OT11_5_model_uses_ratio_of_its_kind(app):
    """An OPTM sweep in Simulate takes a simulated ratio; an entered one always counts."""
    t = bt.BalanceTab()
    try:
        t.simulate.setChecked(True)
        t.mode.setCurrentIndex(3)
        t.ppd.setValue(4)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        t.mode.setCurrentIndex(bt.OPTM)
        t.ppd.setValue(6)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert t._opt_n()[1] == "from the transformer sweep"
        # the points of the mode-3 sweep now tagged as measured on the HS3
        for p in t.points[3]:
            p["simulate"] = False
        assert t._opt_n()[0] is None
        t._redraw()
        assert "measured on the HS3" in _text(t.summary.text())
        t.opt_turns.setValue(25.0)
        assert t._opt_n() == (25.0, "entered")
    finally:
        t.close()


# ------------------------------------------------------------------------ OS11-2 / XC11-2
def test_OS11_2_XC11_2_gain_test_tagged(app, monkeypatch, _sandbox):
    import amp_tab
    a = amp_tab.AmpTab()
    t = bt.BalanceTab()
    try:
        a.simulate.setChecked(True)
        a.start()
        assert pump(app, 120, lambda: not a.is_running())
        assert a.gain_test_simulate() is True
        g = a.small_signal_gain()
        assert g == pytest.approx(20.0, rel=0.02)          # callers without the tag
        assert a.small_signal_gain(simulate=True) == g
        assert a.small_signal_gain(simulate=False) is None
        t.setup = a
        assert t._amp_gain(True) == (g, "")
        gain, why = t._amp_gain(False)
        assert gain is None and "ran in Simulate" in why
        _Recorder.cfgs = []
        monkeypatch.setattr(dm, "DriveWorker", _Recorder)
        t.mode.setCurrentIndex(bt.DRIVE)
        t.simulate.setChecked(False)
        t.start()                              # HS3 run: neither gain nor turns ratio
        assert not _Recorder.cfgs
        assert any("gain test ran in Simulate" in w for w in _sandbox)
        t.drive_turns.setValue(30.0)           # a turns ratio entered: the gain is not used
        t.start()
        c = _Recorder.cfgs[-1]
        assert c.simulate is False and c.gain == 0.0 and c.turns == 30.0
        assert any("not used" in n and "ran in Simulate" in n for n in t.drive_notes)
        t.simulate.setChecked(True)
        t.drive_turns.setValue(0)
        t.start()
        assert _Recorder.cfgs[-1].gain == pytest.approx(g)
    finally:
        t.close()
        a.close()


# ------------------------------------------------------------------------ OT11-6
def test_OT11_6_low_end_below_1_hz_is_green():
    res = om.fit(F, om.z_secondary(F, om.SIM))
    assert om.bandwidth(res["p"], 25, 125, 8.0)[0] is None
    line = next(x for x in om.summary_html(res, 25, "entered", 125, 8.0).split("<br>")
                if "−3 dB" in x)
    assert f"<span style='color:{om.GOOD}'>below 1 Hz</span>" in line
    assert om.BAD not in line


# ------------------------------------------------------------------------ XC11-6
def test_XC11_6_opt_zs_simulate_tag(app):
    t = _optm()
    try:
        t.opt_turns.setValue(25.0)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert all(p["simulate"] for p in t.points[bt.OPTM])
        t.simulate.setChecked(False)
        zs, why = t.opt_zs(F, simulate=False)                # an HS3 loop sweep
        assert zs is None and "measured in Simulate" in why
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is not None and "Zs from the transformer model" in why and "⚠" not in why
        assert t.opt_zs(F)[0] is not None                    # None: no check
    finally:
        t.close()


def test_XC11_6_dead_ch2_is_no_model(app, monkeypatch, _sandbox):
    orig = bt.SimBalance.transfer_h
    rng = np.random.default_rng(1)

    def dead(self, f):
        if self.cfg.mode == bt.OPTM:
            return complex(rng.normal(0, 1e-3), rng.normal(0, 1e-3))
        return orig(self, f)
    monkeypatch.setattr(bt.SimBalance, "transfer_h", dead)
    t = _optm()
    try:
        t.opt_turns.setValue(25.0)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        assert t.status.text() != "Done" and "No signal on CH2" in t.status.text()
        res = t._opt_fit()
        assert isinstance(res, str) and "no signal on CH2" in res
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is None and "no signal on CH2" in why
        # the same points without the run's verdict (set otherwise) are refused too
        t.run_cfg[bt.OPTM] = None
        assert "no signal on CH2" in t._opt_fit()
    finally:
        t.close()


def test_XC11_6_poor_fit_marked_in_the_note(app, monkeypatch):
    """A Zobel left on: the Zs note says the model fits poorly."""
    orig = bt.SimBalance.transfer_h

    def zobel(self, f):
        if self.cfg.mode != bt.OPTM:
            return orig(self, f)
        y_scope = 1 / bt.SCOPE_R + 2j * np.pi * f * 100e-12
        z = 1 / (1 / complex(om.z_secondary(f, om.SIM)) + 1 / (8.2 + 1 / (2j * np.pi * f
                                                                        * 1e-6)))
        zn = 1 / (1 / z + y_scope)
        return zn / (self.cfg.rs + zn) * self.cfg.probe1 / self.cfg.probe2
    monkeypatch.setattr(bt.SimBalance, "transfer_h", zobel)
    t = _optm()
    try:
        t.opt_turns.setValue(25.0)
        t.start()
        assert pump(app, 120, lambda: not t.is_running())
        res = t._opt_fit()
        assert isinstance(res, dict) and om.fit_colour(res) == om.BAD
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is not None and "⚠ the model does not fit well" in why
    finally:
        t.close()
