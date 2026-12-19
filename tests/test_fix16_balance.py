"""Sixteenth review, group OD (and XC16-2): Bias & balance's Output transformer model (OPTM).

OD16-1  the OD15-4 tip hint ('mains hum, which a CH2 probe tip off the secondary picks up as
        well') was given on a connected secondary: one hum-dominated point near mains was
        enough, even where another re-read followed the generator. With three live points
        the same gave 'No signal … not the secondary'. A point that followed means CH2 is on
        something the generator drives: too little signal, no tip hint
OD16-2  OD15-2's 45 pF bound on a ×10 tip let pickup through a tip on floating wiring (50-100
        pF to ground) end 'Done' with a nonsense model and a shorted-turn diagnosis. Above
        the bound it is pickup where the fit is as close as pickup's own (OPT_PICKUP_TIP_TOL),
        and the error says that a 1:1 lead tells it from a shorted turn
OD16-3  weak noise re-reads away from mains used up OPT_FOLLOW_TRIES before the hum points
        near mains were re-read, and a dead CH2 got 'Too little signal … Raise the generator
        level'. A weak re-read uses up no try; the points near mains are reached
XC16-2  with the generator limit lowered during the re-reads, 'Too little signal' quoted CH2
        readings taken at the old level (139 µV) and called them too little for a 40 µV
        re-read. They are quoted at the level in force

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
import bode_hs3                                                       # noqa: E402
import opt_model as om                                                # noqa: E402
import settings_store                                                 # noqa: E402

# the OD15-2 shorted turn (Rc 1.8 × a 16 Ω load), 5.5 % above 264 Hz through 500 Ω
SHORTED = dict(rw=0.10117, ll=8.854e-06, lm=0.017267, c=2.6267e-08, rc=28.882)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    warnings = []
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, **k: warnings.append(a[2] if len(a) > 2 else "")))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    return warnings


class _Setup:
    """The Amplifier tab as the Bias & balance tab sees it."""

    def __init__(self, gen_limit=12.0, mains=50.0, load=8.0):
        self.gen_limit, self.mains, self.load = gen_limit, mains, load

    def gen_limit_vpk(self):
        return self.gen_limit

    def mains_hz(self):
        return self.mains

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return 10.0

    def __getattr__(self, name):
        return lambda *a, **k: None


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


def _optm(rs=100.0, ppd=None, amp=None, f0=None, f1=None, setup=None, probes=None):
    t = bt.BalanceTab()
    if setup is not None:
        t.setup = setup
        t.amplitude.setMaximum(setup.gen_limit_vpk())     # as MainWindow._apply_setup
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
    if probes:
        t._set_probes(*probes)
    return t


def _run(app, t):
    t.start()
    assert pump(app, 240, lambda: not t.is_running() and not t._active)
    return t


def _hum(monkeypatch, vpk, seed, dead=False, mains=50.0):
    """Mains hum on CH2 (fundamental, 2nd and 3rd harmonic, random phases), vpk at the HS3
    input; the simulator's noise and the hum phases from seed. dead: CH2 off the
    secondary, no signal from the generator."""
    if dead:
        monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: 0j)
    acquire = bode_hs3.Simulated.acquire

    def hum_acquire(self, fs, n):
        if not getattr(self, "_seeded", False):
            self.rng = np.random.default_rng(seed)
            self._seeded = True
        fs, x1, x2 = acquire(self, fs, n)
        t = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi, 3)
        h = vpk * (np.cos(2 * np.pi * mains * t + th[0])
                   + 0.5 * np.cos(4 * np.pi * mains * t + th[1])
                   + 0.6 * np.cos(6 * np.pi * mains * t + th[2]))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + h, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", hum_acquire)


def _rereads(monkeypatch):
    """(frequency, level, |H| re-read, CH2 V pk) of every OPTM re-read."""
    log = []
    reread = bt.SweepWorker._optm_reread

    def spy(self, *a, **k):
        out = reread(self, *a, **k)
        log.append((float(a[4]), out[2], abs(out[0]), out[1]))
        return out
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", spy)
    return log


# ------------------------------------------------------------------------ OD16-1
@pytest.mark.parametrize("hum", [100e-6, 200e-6])
def test_od16_1_a_point_that_followed_gets_no_tip_hint(app, monkeypatch, hum):
    """The simulator's secondary at 5 mV pk through 100 kΩ, 12 ppd, with 100-200 µV of hum
    on CH2: 966 Hz (the Lp-C peak) follows the generator on its re-read, 98.3 Hz (hum) does
    not. 100 µV (two live points) gave the tip hint, 200 µV (three) 'No signal on CH2 …
    not the secondary'. Both are too little signal, the hum point named, no tip hint."""
    _hum(monkeypatch, hum, seed=1)
    log = _rereads(monkeypatch)
    t = _run(app, _optm(100e3, ppd=12, amp=0.005))
    try:
        st = t.status.text()
        assert any(abs(f - 966.25) < 1 for f, *_ in log), log
        assert "Too little signal on CH2" in st, st
        assert "not the secondary" not in st and "probe tip" not in st, st
        assert "Check the tip" not in st
        assert "98.3 Hz do not follow the generator" in st, st
        assert "while those at 966.3 Hz follow it" in st, st
        res = t._opt_fit()
        assert isinstance(res, str) and "probe tip" not in res, res
    finally:
        t.close()


# ------------------------------------------------------------------------ OD16-2
def _h_node(z, rs, f, r=10e6, cin=14e-12):
    zn = 1 / (1 / z + 1 / r + 2j * np.pi * f * cin)
    return zn / (rs + zn)


def test_od16_2_pickup_through_a_large_x10_tip_capacitance():
    """A ×10 tip on floating wiring, 50-100 pF to ground, picking up the generator through
    0.5-3 pF: pickup (it was a transformer from 45 pF up), flat and in phase to the top
    within OPT_PICKUP_TIP_TOL, also with 0.3 % of noise on every point. The OD15-2 shorted
    turn on the same probe misfits by 1.8 % or more: not pickup."""
    rng = np.random.default_rng(16)
    for f0, f1 in ((20, 20e3), (10, 200e3)):
        f = np.geomspace(f0, f1, int(round(np.log10(f1 / f0) * 6)) + 1)
        s = 2j * np.pi * f
        for ctip in (50e-12, 65e-12, 80e-12, 100e-12):
            for cc in (0.5e-12, 1e-12, 3e-12):
                for noise in (0.0, 0.003):
                    h = s * cc / (1 / 10e6 + s * (ctip + cc))
                    h = h * (1 + noise * (rng.standard_normal(len(f))
                                          + 1j * rng.standard_normal(len(f))) / math.sqrt(2))
                    live = np.abs(h) >= 1e-3
                    near = np.array([bt.near_mains(x, 20 / x, 50.0) for x in f[live]], bool)
                    pk = bt.opt_pickup(f[live], h[live], near, 10.0)
                    assert pk is not None, (f0, f1, ctip, cc, noise)
                    assert pk["tip_c"] == pytest.approx(ctip, rel=0.1)
                    assert pk["cc"] == pytest.approx(cc, rel=0.1)
    for f0, f1 in ((20, 20e3), (10, 20e3), (100, 20e3), (50, 20e3)):
        for ppd in (6, 12):
            f = np.geomspace(f0, f1, int(round(np.log10(f1 / f0) * ppd)) + 1)
            for rs in (100.0, 500.0, 1e3):
                h = _h_node(om.z_secondary(f, SHORTED), rs, f)
                live = np.abs(h) >= max(bt.opt_h_min(rs), 1e-3)
                near = np.array([bt.near_mains(x, 20 / x, 60.0) for x in f[live]], bool)
                assert bt.opt_pickup(f[live], h[live], near, 10.0) is None, (f0, f1, ppd, rs)


@pytest.mark.parametrize("ctip,cc", [(50e-12, 1e-12), (65e-12, 3e-12)])
def test_od16_2_x10_pickup_on_floating_wiring_is_no_signal(app, monkeypatch, ctip, cc):
    """End to end, ×10 probe, 20 Hz-20 kHz through 500 Ω: 'Done', Lp 3.15 H, winding
    capacitance 0.0001 pF and 'Core loss Rc is only 1.3 × the 8 Ω load … a shorted turn'.
    Now no model, and the error names both readings."""
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: (
        2j * math.pi * f * cc / (1 / 10e6 + 2j * math.pi * f * (ctip + cc))
        * self.cfg.probe1 / self.cfg.probe2))
    t = _run(app, _optm(500.0, ppd=6, f0="20", f1="20k", probes=(1, 10),
                        setup=_Setup(mains=50.0, load=8.0)))
    try:
        st = t.status.text()
        assert st.startswith("Error") and "No signal on CH2 from the secondary" in st, st
        m = re.search(r"about (\d+) pF to ground at the tip", st)
        assert m and float(m.group(1)) == pytest.approx(ctip * 1e12, rel=0.1), st
        assert "a secondary with a shorted turn can read the same" in st
        assert "sweep again with a 1:1 lead" in st
        res = t._opt_fit()
        assert isinstance(res, str) and "capacitive pickup" in res and "1:1 lead" in res
        assert "No model" in t.summary.text()
    finally:
        t.close()


# ------------------------------------------------------------------------ OD16-3
def test_od16_3_noise_rereads_do_not_hide_the_hum(app, monkeypatch):
    """A dead CH2 with 9 mV of hum, 10 mV pk through 100 kΩ, 12 ppd: six weak noise points
    away from mains (12-113 kHz, 4-31 µV) used up the six tries, 98.3 and 143.9 Hz (3.7
    and 0.9 mV of hum) were never re-read, and the run said 'Too little signal … Raise
    the generator level'. The hum points are re-read and do not follow the generator."""
    _hum(monkeypatch, 9e-3, seed=2, dead=True)
    log = _rereads(monkeypatch)
    t = _run(app, _optm(100e3, ppd=12, amp=0.01))
    try:
        st = t.status.text()
        assert "Too little signal" not in st, st
        assert st.startswith("Error: RuntimeError: No signal on CH2"), st
        assert re.search(r"98\.3, 143\.9 Hz do not follow the generator", st), st
        assert "not the secondary" in st
        fs = [f for f, *_ in log]
        assert any(abs(f - 98.3) < 0.5 for f in fs) and any(abs(f - 143.9) < 0.5 for f in fs)
        assert len(log) <= 2 * bt.OPT_FOLLOW_TRIES, log
        res = t._opt_fit()
        assert isinstance(res, str) and "probe tip" in res
    finally:
        t.close()


# ------------------------------------------------------------------------ XC16-2
def test_xc16_2_too_little_quotes_the_level_in_force(app, monkeypatch):
    """A sweep at 0.03 V pk through 100 kΩ under a 1 V pk limit; the limit lowered to 0.01 V
    pk when the re-reads start. The error said 'only 139 µV pk or less …, too little for
    the re-read … it needs 40 µV': the reading at 0.03 V pk. At 0.01 V pk it is ~46 µV,
    23 µV at half the level."""
    vouch = bt.SweepWorker._optm_vouch

    def lowered(self, *a, **k):
        self.set_gen_limit(0.01)
        return vouch(self, *a, **k)
    monkeypatch.setattr(bt.SweepWorker, "_optm_vouch", lowered)
    t = _run(app, _optm(100e3, ppd=6, amp=0.03, setup=_Setup(gen_limit=1.0)))
    try:
        st = t.status.text()
        assert "Too little signal on CH2" in st, st
        assert "now 0.01 V pk, the Amplifier tab's generator limit" in st, st
        m = re.search(r"only ([\d.]+) µV pk or less at the HS3 input", st)
        assert m, st
        v = float(m.group(1))
        # at half the level, the most the limit allows here, below the 40 µV it needs
        assert v * bt.OPT_FOLLOW_LEVEL < bt.OPT_FOLLOW_VPK * 1e6, st
        assert v < 60, st
        assert "scaled to the level now" in st, st
    finally:
        t.close()
