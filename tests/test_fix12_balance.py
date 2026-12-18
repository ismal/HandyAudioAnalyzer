"""Twelfth review, group OD: Bias & balance's Output transformer model (OPTM).

OD12-1  the dead-CH2 check judges CH2 on its own level against its floor and the series
        resistor: a valid sweep through 47 kΩ / 100 kΩ is no longer refused as no signal
OD12-2  a CH2 probe setting above 1× that the probe check cannot verify (series resistor
        above 1 kΩ) is refused at Start, instead of a green model 10 × off
OD12-3  mains hum on a floating CH2 tip does not vouch for CH2: a point counts only when a
        re-read at half the level gives the same CH2 / CH1 (it follows the generator)

Qt offscreen, Simulate only; settings and QSettings in a temporary folder; no HS3.
"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox               # noqa: E402

import balance_tab as bt                                              # noqa: E402
import opt_model as om                                                # noqa: E402
import settings_store                                                 # noqa: E402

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


def _optm(rs=100.0, ppd=None):
    t = bt.BalanceTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(bt.OPTM)
    if ppd:
        t.ppd.setValue(ppd)
    t.opt_rs.setValue(rs)
    t.opt_turns.setValue(25.0)
    t.opt_ra.setValue(4000)
    return t


def _run(app, t):
    t.start()
    assert pump(app, 180, lambda: not t.is_running() and not t._active)
    return t


# ------------------------------------------------------------------------ OD12-1
def test_od12_1_threshold_scales_with_series_resistor():
    assert bt.opt_h_min(100.0) == bt.OPT_DEAD_H              # as before up to 100 Ω
    assert bt.opt_h_min(10.0) == bt.OPT_DEAD_H
    assert bt.opt_h_min(47e3) == pytest.approx(0.01 * 100 / 47e3)
    # through 47 kΩ a 480 Ω peak reads 1 %, 100 Ω reads 0.2 %: live; noise is not
    assert bt.opt_live(0.002, 1.0, 1e-3, 47e3)
    assert not bt.opt_live(0.002, 1.0, 1e-3, 100.0)          # 0.2 Ω through 100 Ω: dead
    # CH2's own floor: 1e-3 of CH1 at the HS3 inputs, and OPT_CH2_MIN_VPK
    assert not bt.opt_live(5e-4, 1.0, 2.5e-4, 100e3)
    assert not bt.opt_live(0.002, 1.0, 10e-6, 47e3)
    assert not bt.opt_live(complex(np.nan, 0), 1.0, 1e-3, 47e3)
    assert bt.opt_dead([True, True, False, False]) and not bt.opt_dead([True] * 3 + [False])


@pytest.mark.parametrize("rs", [47e3, 100e3])
def test_od12_1_large_series_resistor_gives_a_model(app, rs):
    """Rs 47 kΩ ended 'No signal on CH2 … at 52 of 53 frequencies' (CH2 up to 5 mV pk), 100 kΩ
    at 53 of 53; the same points fit within 1 % (Lm, C, Rc)."""
    t = _run(app, _optm(rs))
    try:
        assert t.status.text() == "Done", t.status.text()
        res = t._opt_fit()
        assert isinstance(res, dict)
        for key in ("lm", "c", "rc"):
            assert res["p"][key] == pytest.approx(om.SIM[key], rel=0.03)
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is not None and "Zs from the transformer model" in why
        # the points' own verdict, without the run's (a stopped run), agrees
        t.run_cfg[bt.OPTM] = None
        t._opt_cache = (None, None)
        assert isinstance(t._opt_fit(), dict)
    finally:
        t.close()


def test_od12_1_dead_ch2_through_large_series_resistor_still_refused(app, monkeypatch):
    rng = np.random.default_rng(1)
    monkeypatch.setattr(bt.SimBalance, "transfer_h",
                        lambda self, f: complex(rng.normal(0, 1e-5), rng.normal(0, 1e-5)))
    t = _run(app, _optm(100e3, ppd=6))
    try:
        assert t.status.text().startswith("Error") and "No signal on CH2" in t.status.text()
        assert "below 0.1 % of CH1" in t.status.text()
        res = t._opt_fit()
        assert isinstance(res, str) and "no signal on CH2" in res
        t.run_cfg[bt.OPTM] = None
        assert "no signal on CH2" in t._opt_fit()
    finally:
        t.close()


# ------------------------------------------------------------------------ OD12-2
def _ch2_x10_on_1to1(monkeypatch):
    orig = bt.SimBalance.transfer_h
    # CH2 set ×10 by hand (kept from mode 3), wired 1:1: the HS3 sees the true voltage
    monkeypatch.setattr(bt.SimBalance, "transfer_h",
                        lambda self, f: orig(self, f) * self.cfg.probe2)


@pytest.mark.parametrize("rs", [4.7e3, 10e3, 100e3])
def test_od12_2_unverifiable_ch2_probe_refused_at_start(app, monkeypatch, _sandbox, rs):
    """Rs 4.7 kΩ ended 'Done' with a green 0.04 dB fit, Lp 250 H (true 25 H), C 104 pF."""
    _ch2_x10_on_1to1(monkeypatch)
    t = _optm(rs, ppd=6)
    try:
        t._set_probes(1, 10)
        t.start()
        assert not t.is_running() and not t.points[bt.OPTM]
        assert any("cannot check that setting" in w and "Set CH2 to 1×" in w
                   for w in _sandbox)
        assert t._opt_fit() is None and not isinstance(t._opt_fit(), dict)
    finally:
        t.close()


def test_od12_2_probe_check_still_works_up_to_1k(app, monkeypatch):
    _ch2_x10_on_1to1(monkeypatch)
    t = _optm(1e3, ppd=6)
    try:
        t._set_probes(1, 10)
        _run(app, t)
        assert "probe settings do not match" in t.status.text()
        assert not isinstance(t._opt_fit(), dict)
    finally:
        t.close()


def test_od12_2_ch2_at_1x_runs_at_any_series_resistor(app, _sandbox):
    t = _optm(10e3, ppd=6)
    try:
        t._set_probes(1, 1)
        _run(app, t)
        assert t.status.text() == "Done" and isinstance(t._opt_fit(), dict)
        assert not any("cannot check" in w for w in _sandbox)
    finally:
        t.close()


# ------------------------------------------------------------------------ OD12-3
def _hum_on_ch2(monkeypatch, vpk, live=False):
    """A floating CH2 tip (no signal from the generator unless live) with mains hum: 50 Hz,
    0.5 × at 100 Hz and 0.6 × at 150 Hz, random phase per capture (mains not locked)."""
    orig = bt.SimBalance.acquire

    def acquire(self, fs, n):
        fs, x1, x2 = orig(self, fs, n)
        t = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi, 3)
        hum = vpk * (np.cos(2 * np.pi * 50 * t + th[0]) + 0.5 * np.cos(4 * np.pi * 50 * t + th[1])
                     + 0.6 * np.cos(6 * np.pi * 50 * t + th[2]))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + hum, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", acquire)
    if not live:
        monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: 0j)


@pytest.mark.parametrize("vpk", [1.0, 2.0])
def test_od12_3_hum_on_floating_ch2_is_no_signal(app, monkeypatch, vpk):
    """1 V pk of hum read 'live' at 14.6, 98.3 and 143.9 Hz and the sweep ended 'Done'."""
    _hum_on_ch2(monkeypatch, vpk)
    t = _run(app, _optm())
    try:
        st = t.status.text()
        assert st.startswith("Error") and "No signal on CH2" in st, st
        assert "do not follow the generator" in st          # the re-read told
        res = t._opt_fit()
        assert isinstance(res, str) and "no signal on CH2" in res
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is None and "no signal on CH2" in why
    finally:
        t.close()


def test_od12_3_connected_secondary_with_some_hum_is_done(app, monkeypatch):
    _hum_on_ch2(monkeypatch, 0.02, live=True)
    t = _run(app, _optm(ppd=6))
    try:
        assert t.status.text() == "Done", t.status.text()
        assert isinstance(t._opt_fit(), dict)
    finally:
        t.close()


def test_od12_3_vouch_rereads_at_half_level(app, monkeypatch):
    """The re-reads run at OPT_FOLLOW_LEVEL × the level, then the sweep ends 'Done'."""
    levels = []
    orig = bt.SimBalance.set_amplitude

    def set_amplitude(self, a):
        levels.append(a)
        return orig(self, a)
    monkeypatch.setattr(bt.SimBalance, "set_amplitude", set_amplitude)
    t = _run(app, _optm(ppd=6))
    try:
        assert t.status.text() == "Done"
        amp = t.amplitude.value()
        assert amp * bt.OPT_FOLLOW_LEVEL in levels
        assert levels.count(amp * bt.OPT_FOLLOW_LEVEL) >= bt.OPT_LIVE_MIN
    finally:
        t.close()
