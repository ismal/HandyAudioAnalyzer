"""Fourteenth review, group OD: Bias & balance's Output transformer model (OPTM).

OD14-1  capacitive pickup on a floating CH2 tip that also picks up a few mV of mains hum
        passed as a transformer ('Done', a red or amber model, Zs handed on): opt_pickup is
        fitted away from mains, and a point near mains counts only where it fits
OD14-2  live points of 20-45 µV re-read at half the level in CH2's noise, 'did not follow'
        and were blamed on mains hum on a floating probe tip: such points are re-read at twice
        the level, and a re-read too close to CH2's noise counts as too little signal
OD14-3  a shorted-turn secondary swept 100 Hz-20 kHz was refused as pickup (a 12 % plateau
        above a corner at the grid's lower edge): pickup couples through at most 10 pF, its
        corner inside the grid
OD14-4  the CSV of a model records the CH1 / CH2 probe settings and the Result box's warnings

Qt offscreen, Simulate only; settings and QSettings in a temporary folder; no HS3.
"""
import csv
import math
import os
import re
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import balance_tab as bt                                              # noqa: E402
import bode_hs3                                                       # noqa: E402
import opt_model as om                                                # noqa: E402
import settings_store                                                 # noqa: E402

F = np.geomspace(10, 200e3, 52)
# the reviewer's transformer: 20.9 : 1 on 8 Ω, Lp 9.3 H, Cp 89 pF, Rc 13.7 Ω (1.7 × the load)
SHORTED = dict(rw=0.32, ll=8.199e-06, lm=0.02131, c=3.898e-08, rc=13.7)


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


def _optm(rs=100.0, ppd=None, amp=None, f0=None, f1=None):
    t = bt.BalanceTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(bt.OPTM)
    if ppd:
        t.ppd.setValue(ppd)
    if amp is not None:
        t.amplitude.setValue(amp)
    if f0:
        t.fstart.setText(f0)
    if f1:
        t.fstop.setText(f1)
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


def _hum(monkeypatch, vpk):
    """Mains hum on the floating CH2 tip (50 / 100 / 150 Hz, random phases): the OD12-3
    shape, vpk at the HS3 input."""
    acquire = bode_hs3.Simulated.acquire

    def hum_acquire(self, fs, n):
        fs, x1, x2 = acquire(self, fs, n)
        t = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi, 3)
        h = vpk * (np.cos(2 * np.pi * 50 * t + th[0]) + 0.5 * np.cos(4 * np.pi * 50 * t + th[1])
                   + 0.6 * np.cos(6 * np.pi * 50 * t + th[2]))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + h, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", hum_acquire)


def _text(html):
    return " ".join(re.sub("<[^>]+>", " ", html).split())


def _h_through(z, rs, f, cin=100e-12):
    zn = 1 / (1 / z + 1 / bt.SCOPE_R + 2j * np.pi * f * cin)
    return zn / (rs + zn)


# ------------------------------------------------------------------------ OD14-1
def test_od14_1_pickup_shape_with_hum_near_mains():
    """Pickup (1 pF into 100 pF) with three points near mains spoilt by hum (10-100 %
    misfit): the plain rms of all points (2-20 %) passed it as a transformer."""
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f
    h = s * 1e-12 / (1 / bt.SCOPE_R + s * 101e-12)
    live = np.abs(h) >= 1e-3
    f, h = f[live], h[live]
    near = (f > 90) & (f < 600)
    assert near.sum() >= 3
    hum = h.copy()
    idx = np.flatnonzero(near)[:3]
    hum[idx] *= np.array([1.1, 2.0, 1.5 * np.exp(0.8j)])
    pk = bt.opt_pickup(f, hum, near)
    assert pk is not None and pk["h"] == pytest.approx(1 / 101, rel=0.05)
    assert pk["cc"] == pytest.approx(1e-12, rel=0.1)
    # the same misfit away from mains, where hum leaks into a few points too, does not hide
    # the pickup either (review OD19-1; it did, and the sweep ended "Done")
    assert bt.opt_pickup(f, hum, np.zeros(len(f), bool))["cc"] == pytest.approx(1e-12, rel=0.1)
    # a secondary stays a secondary with or without near flags
    for z in (om.z_secondary(f, om.SIM), om.z_secondary(f, dict(om.SIM, rc=40.0))):
        for rs in (100.0, 1e3, 10e3):
            hs = _h_through(z, rs, f)
            ok = np.abs(hs) >= max(bt.opt_h_min(rs), 1e-3)
            assert bt.opt_pickup(f[ok], hs[ok], (f[ok] > 90) & (f[ok] < 2e3)) is None


@pytest.mark.parametrize("cc,rs,hum", [(1e-12, 1e3, 0.005), (1e-12, 10e3, 0.02),
                                       (0.5e-12, 470.0, 0.02)])
def test_od14_1_pickup_with_hum_is_no_signal(app, monkeypatch, cc, rs, hum):
    """Pickup through cc with a few mV of hum on the floating tip ended 'Done' (red or amber
    fit) and gave a Zs for the Feedback loop; without the hum it was refused."""
    _pickup(monkeypatch, cc)
    _hum(monkeypatch, hum)
    t = _run(app, _optm(rs, ppd=6))
    try:
        st = t.status.text()
        assert st.startswith("Error") and "No signal on CH2 from the secondary" in st, st
        res = t._opt_fit()
        assert isinstance(res, str) and "capacitive pickup" in res
        zs, why = t.opt_zs(F, simulate=True)
        assert zs is None
    finally:
        t.close()


def test_od14_1_hum_refuses_pickup_not_secondaries(app, monkeypatch):
    """The same hum on a real secondary (healthy, or with a shorted turn) still gives its
    model, while pickup with 2 mV of it (the verifier's amber 'Done') is refused."""
    _pickup(monkeypatch, 1e-12)
    _hum(monkeypatch, 0.002)
    t = _run(app, _optm(1e3, ppd=12))
    try:
        assert "No signal on CH2 from the secondary" in t.status.text(), t.status.text()
    finally:
        t.close()
    for rc, rs, hum in ((480.0, 100.0, 0.1), (40.0, 1e3, 0.02)):
        _secondary(monkeypatch, dict(om.SIM, rc=rc))
        _hum(monkeypatch, hum)
        t = _run(app, _optm(rs, ppd=6))
        try:
            assert t.status.text() == "Done", (rc, t.status.text())
            res = t._opt_fit()
            assert isinstance(res, dict) and res["rms_db"] < 0.5
        finally:
            t.close()


# ------------------------------------------------------------------------ OD14-2
def test_od14_2_low_level_is_not_blamed_on_hum(app, monkeypatch):
    """10 mV pk through 100 kΩ at 6 ppd: live points of 20-45 µV were re-read at half the
    level (10-22 µV, CH2's noise), 'did not follow the generator' and the error blamed mains
    hum on a floating probe tip. Re-read at twice the level they follow it."""
    levels = []
    reread = bt.SweepWorker._optm_reread

    def spy(self, *a, **k):
        levels.append(a[5] if len(a) > 5 else k.get("level", bt.OPT_FOLLOW_LEVEL))
        return reread(self, *a, **k)
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", spy)
    t = _run(app, _optm(100e3, ppd=6, amp=0.01))
    try:
        st = t.status.text()
        assert "mains hum" not in st and "probe tip" not in st, st
        assert st == "Done", st
        assert isinstance(t._opt_fit(), dict)
        assert levels and all(v == pytest.approx(2.0) for v in levels)
    finally:
        t.close()


def test_od14_2_reread_in_noise_says_too_little_signal(app, monkeypatch):
    """No room for a re-read at twice the level (the mode's cap just above the sweep's: at the
    cap no higher level is advised, OD18-3): the points too weak for a re-read count as too
    little signal, not as hum."""
    monkeypatch.setattr(bt, "mode_max_vpk", lambda mode: 0.012)
    t = _run(app, _optm(100e3, ppd=6, amp=0.01))
    try:
        st = t.status.text()
        assert st.startswith("Error") and "Too little signal on CH2" in st, st
        assert "mains hum" not in st and "probe tip" not in st
        assert "Raise the generator level" in st and "re-read" in st
        res = t._opt_fit()
        assert isinstance(res, str) and "raise the generator level" in res
    finally:
        t.close()


# ------------------------------------------------------------------------ OD14-3
def test_od14_3_shorted_turn_is_not_pickup():
    for f0, f1 in ((100, 20e3), (50, 20e3), (100, 50e3)):
        for ppd in (6, 12):
            f = np.geomspace(f0, f1, int(round(np.log10(f1 / f0) * ppd)) + 1)
            h = _h_through(om.z_secondary(f, SHORTED), 100.0, f)
            live = np.abs(h) >= 0.01
            assert bt.opt_pickup(f[live], h[live]) is None, (f0, f1, ppd)
    # pickup through up to 5 pF, on a 1:1 lead (1 MΩ ∥ 15-60 pF) and on a ×10 probe (10 MΩ ∥
    # 15-40 pF: a ×10 tip is 10-20 pF; 60 pF there is a shorted turn's corner, OD15-2),
    # with plateaus up to 25 %: still pickup
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f
    for r, probe in ((1e6, 1.0), (10e6, 10.0)):
        for cin in ((15e-12, 60e-12) if probe == 1.0 else (15e-12, 40e-12)):
            for cc in (0.5e-12, 1e-12, 5e-12):
                h = s * cc / (1 / r + s * (cin + cc))
                live = np.abs(h) >= 1e-3
                pk = bt.opt_pickup(f[live], h[live], probe=probe)
                assert pk is not None, (r, cin, cc)
                assert pk["cc"] == pytest.approx(cc, rel=0.1)


def test_od14_3_shorted_turn_swept_from_100_hz_gives_a_model(app, monkeypatch):
    """Swept 100 Hz-20 kHz it ended 'No signal on CH2 from the secondary … stays at 12 %'
    with no model; over 10 Hz-200 kHz the same transformer gives a model."""
    _secondary(monkeypatch, SHORTED)
    t = _run(app, _optm(100.0, ppd=6, f0="100", f1="20k"))
    try:
        assert t.status.text() == "Done", t.status.text()
        res = t._opt_fit()
        assert isinstance(res, dict)
        assert res["p"]["rc"] == pytest.approx(13.7, rel=0.05)
        assert "shorted turn" in _text(t.summary.text())
    finally:
        t.close()


# ------------------------------------------------------------------------ OD14-4
def _export(t, monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(path), "CSV (*.csv)")))
    t.export_csv()
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


def test_od14_4_csv_records_probes_and_warnings(app, monkeypatch, tmp_path):
    """CH2 ×10 on a 1:1 lead, a shorted turn, Rs 1 kΩ: the Result box warned that the
    model may be 10 × off, the CSV gave Lp 10 × and C ÷ 10 with nothing to say so."""
    _secondary(monkeypatch, dict(om.SIM, rc=40.0), ch2_factor=10)
    t = _optm(1e3, ppd=6)
    try:
        t._set_probes(1, 10)
        _run(app, t)
        assert t.status.text() == "Done"
        rows = _export(t, monkeypatch, tmp_path / "x10.csv")
        assert ["# CH1 / CH2 probe", "1×", "10×"] in rows
        warn = [r[1] for r in rows if r and r[0] == "# warning"]
        assert warn and "CH2 was set to 10×" in warn[0] and "10 × off" in warn[0]
        assert any(r and r[0] == "primary inductance (H)" for r in rows)
        # the points stay a plain table under their header
        i = next(i for i, r in enumerate(rows) if r and r[0] == "freq_hz")
        assert all(len(r) == 8 for r in rows[i + 1:i + 1 + len(t.points[bt.OPTM])])
    finally:
        t.close()
    # CH2 at 1×: the probe row, the shorted-turn warning, no probe warning
    _secondary(monkeypatch, dict(om.SIM, rc=40.0))
    t = _optm(1e3, ppd=6)
    try:
        t._set_probes(1, 1)
        _run(app, t)
        rows = _export(t, monkeypatch, tmp_path / "x1.csv")
        assert ["# CH1 / CH2 probe", "1×", "1×"] in rows
        warn = [r[1] for r in rows if r and r[0] == "# warning"]
        assert any("shorted turn" in w for w in warn)
        assert not any("CH2 was set" in w for w in warn)
    finally:
        t.close()
    # no model: why, in the CSV
    _pickup(monkeypatch, 1e-12)
    t = _run(app, _optm(1e3, ppd=6))
    try:
        rows = _export(t, monkeypatch, tmp_path / "none.csv")
        assert any(r and r[0] == "# no model" and "capacitive pickup" in r[1] for r in rows)
    finally:
        t.close()
