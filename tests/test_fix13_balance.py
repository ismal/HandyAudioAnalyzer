"""Thirteenth review, group OD: Bias & balance's Output transformer model (OPTM).

OD13-1  capacitive pickup of the generator on a CH2 tip off the secondary passed the lowered
        bars of OD12-1 (series resistor above 100 Ω) and gave a green model: its shape (a
        first-order high pass at the HS3 input's corner, flat and in phase above it) is
        refused as no signal from the secondary
OD13-2  a CH2 setting above 1× that the probe check cannot verify: the Result box and the
        Zs for the Feedback loop say so at any series resistor; the Start refusal names the
        actual factor and no longer offers ≤ 1 kΩ as a check
OD13-3  points quiet only for CH2's 20 µV floor at the HS3 input: the error names the level
        and the series resistor, not the probe tip

Qt offscreen, Simulate only; settings and QSettings in a temporary folder; no HS3.
"""
import math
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


def _optm(rs=100.0, ppd=None, amp=None):
    t = bt.BalanceTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(bt.OPTM)
    if ppd:
        t.ppd.setValue(ppd)
    if amp is not None:
        t.amplitude.setValue(amp)
    t.opt_rs.setValue(rs)
    t.opt_turns.setValue(25.0)
    t.opt_ra.setValue(4000)
    return t


def _run(app, t):
    t.start()
    assert pump(app, 180, lambda: not t.is_running() and not t._active)
    return t


def _secondary(monkeypatch, p, ch2_factor=1.0):
    """The simulator's OPTM wiring with the secondary p; ch2_factor multiplies what the HS3
    reads on CH2 (a CH2 setting of ×10 on a 1:1 lead: the HS3 sees the true voltage)."""
    def transfer_h(self, f):
        c = self.cfg
        y_scope = 1 / bt.SCOPE_R + 2j * math.pi * f * 100e-12
        zn = 1 / (1 / complex(om.z_secondary(f, p)) + y_scope)
        return zn / (c.rs + zn) * c.probe1 / c.probe2 * ch2_factor
    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer_h)


def _pickup(monkeypatch, cc, cin=100e-12):
    """A CH2 tip off the secondary, next to the generator lead: coupled through cc into the
    HS3 input (1 MΩ ∥ cin)."""
    def transfer_h(self, f):
        s = 2j * math.pi * f
        return s * cc / (1 / bt.SCOPE_R + s * (cin + cc)) * self.cfg.probe1 / self.cfg.probe2
    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer_h)


def _text(html):
    return " ".join(re.sub("<[^>]+>", " ", html).split())


# ------------------------------------------------------------------------ OD13-1
def _h_through(z, rs, f, cin=100e-12):
    zn = 1 / (1 / z + 1 / bt.SCOPE_R + 2j * np.pi * f * cin)
    return zn / (rs + zn)


def test_od13_1_pickup_shape():
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f
    for cc, cin in ((0.5e-12, 100e-12), (1e-12, 50e-12), (2e-12, 300e-12)):
        h = s * cc / (1 / bt.SCOPE_R + s * (cin + cc))
        live = np.abs(h) >= 1e-3
        pk = bt.opt_pickup(f[live], h[live])
        assert pk is not None
        assert pk["h"] == pytest.approx(cc / (cin + cc), rel=0.05)
        assert pk["fc"] == pytest.approx(1 / (2 * np.pi * bt.SCOPE_R * cin), rel=0.1)
        assert pk["f_hi"] == pytest.approx(200e3, rel=0.01) and pk["rms"] < 0.01
    # secondaries (healthy, shorted turns, a load left on), a resistor, an inductance: not
    tap4 = dict(rw=0.27, ll=9.6e-6, lm=20e-3, c=1.3e-6, rc=150.0)
    zs = [om.z_secondary(f, om.SIM), om.z_secondary(f, dict(om.SIM, rc=2.0)),
          om.z_secondary(f, dict(om.SIM, rc=40.0)), om.z_secondary(f, tap4),
          1 / (1 / om.z_secondary(f, om.SIM) + 1 / 8.0), 8.0 + 0 * f, 2j * np.pi * f * 1e-3]
    for z in zs:
        for rs in (100.0, 1e3, 10e3, 100e3):
            h = _h_through(z, rs, f)
            live = np.abs(h) >= max(bt.opt_h_min(rs), 1e-3)
            assert bt.opt_pickup(f[live], h[live]) is None
    assert bt.opt_pickup([1e3, 2e3], [0.01, 0.01]) is None          # too few points


@pytest.mark.parametrize("cc,rs", [(0.5e-12, 470.0), (1e-12, 1e3), (1e-12, 10e3),
                                   (2e-12, 100.0)])
def test_od13_1_capacitive_pickup_is_no_signal(app, monkeypatch, cc, rs):
    """Cc 0.5 pF through 470 Ω, 1 pF through 1 kΩ / 10 kΩ ended 'Done' with a green fit
    (0.35 / 0.20 dB) and a Zs for the Feedback loop; 2 pF did so through 100 Ω as well."""
    _pickup(monkeypatch, cc)
    t = _run(app, _optm(rs, ppd=6))
    try:
        st = t.status.text()
        assert st.startswith("Error") and "No signal on CH2 from the secondary" in st, st
        assert "picking up the generator" in st
        res = t._opt_fit()
        assert isinstance(res, str) and "capacitive pickup" in res
        assert "No model" in t.summary.text()
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is None and "capacitive pickup" in why
    finally:
        t.close()


@pytest.mark.parametrize("rc,rs", [(480.0, 470.0), (40.0, 1e3), (480.0, 47e3)])
def test_od13_1_secondaries_still_give_a_model(app, monkeypatch, rc, rs):
    _secondary(monkeypatch, dict(om.SIM, rc=rc))
    t = _run(app, _optm(rs, ppd=6))
    try:
        assert t.status.text() == "Done", t.status.text()
        res = t._opt_fit()
        assert isinstance(res, dict)
        pts = [p for p in t.points[bt.OPTM] if p["live"]]
        assert bt.opt_pickup([p["freq"] for p in pts], [p["H"] for p in pts]) is None
    finally:
        t.close()


# ------------------------------------------------------------------------ OD13-2
def test_od13_2_unchecked_ch2_setting_is_said(app, monkeypatch):
    """CH2 ×10 on a 1:1 lead, a shorted turn (Rc 5 × the load), Rs 1 kΩ: 'Done', a green
    fit with Lp ×10, C ÷10 and no shorted-turn warning, and nothing said."""
    _secondary(monkeypatch, dict(om.SIM, rc=40.0), ch2_factor=10)
    t = _optm(1e3, ppd=6)
    try:
        t._set_probes(1, 10)
        _run(app, t)
        assert t.status.text() == "Done"          # the data cannot tell (see _opt_probe_*)
        assert isinstance(t._opt_fit(), dict)
        txt = _text(t.summary.text())
        assert "CH2 was set to 10×" in txt and "every value here is 10 × off" in txt
        assert "below 15 % of CH1" in txt and "176 Ω" in txt
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is not None and "CH2 was set to 10×" in why
    finally:
        t.close()
    # CH2 at 1×: nothing said, the shorted turn shows
    _secondary(monkeypatch, dict(om.SIM, rc=40.0))
    t = _optm(1e3, ppd=6)
    try:
        t._set_probes(1, 1)
        _run(app, t)
        txt = _text(t.summary.text())
        assert "CH2 was set" not in txt and "shorted turn" in txt
        assert "CH2 was set" not in t.opt_zs(F, simulate=True)[1]
    finally:
        t.close()


def test_od13_2_start_refusal_names_the_factor(app, _sandbox):
    t = _optm(4.7e3, ppd=6)
    try:
        t._set_probes(1, 100)
        t.start()
        assert not t.is_running() and not t.points[bt.OPTM]
        w = [x for x in _sandbox if "cannot check that setting" in x]
        assert w and "100 × off" in w[0] and "10 × off" not in w[0]
        assert "Set CH2 to 1×" in w[0] and "or use a series resistor" not in w[0]
    finally:
        t.close()


# ------------------------------------------------------------------------ OD13-3
def test_od13_3_bar_without_level():
    assert bt.opt_bar(0.002, 1.0, 100e3) and not bt.opt_live(0.002, 1.0, 10e-6, 100e3)
    assert not bt.opt_bar(5e-4, 1.0, 100e3) and not bt.opt_bar(0.005, 1.0, 100.0)
    assert not bt.opt_bar(complex(np.nan, 0), 1.0, 47e3)


def test_od13_3_quiet_for_the_level_names_the_level(app):
    """Rs 100 kΩ at 5 mV pk: CH2 up to 0.49 % of CH1 (24.5 µV), 2 of 53 points above 20 µV;
    the error said 'below 0.1 % of CH1 at 51 of 53' and blamed the probe tip."""
    t = _run(app, _optm(100e3, ppd=6, amp=0.005))
    try:
        st = t.status.text()
        assert st.startswith("Error") and "Too little signal on CH2" in st, st
        assert "20 µV" in st and "Raise the generator level" in st
        assert "smaller series resistor" in st and "probe tip" not in st
        n = int(re.search(r"or more at (\d+) of", st).group(1))
        assert n >= bt.OPT_LIVE_MIN
        res = t._opt_fit()
        assert isinstance(res, str) and "raise the generator level" in res
    finally:
        t.close()
    t = _run(app, _optm(100e3, ppd=6, amp=0.02))         # a higher level: a model
    try:
        assert t.status.text() == "Done", t.status.text()
        assert isinstance(t._opt_fit(), dict)
    finally:
        t.close()
