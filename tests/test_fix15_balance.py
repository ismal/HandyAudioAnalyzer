"""Fifteenth review, group OD: Bias & balance's Output transformer model (OPTM).

OD15-1  the OD14-2 re-read at twice the level checked only the mode's cap: with a generator
        limit of 0.01 V pk on the Amplifier tab the generator went to 0.02 V pk. Every level
        the sweep sets stays within the limit in force, one changed mid-sweep included
OD15-2  with a real ×10 probe on CH2 the OD14-3 coupling-capacitance guard was 10 × looser: a
        shorted-turn secondary that ends 'Done' on a 1:1 lead was refused as pickup. With a
        probe above 1× the fitted corner must be the probe tip's own (at most 45 pF)
OD15-3  the 'do not follow the generator' error said every point was re-read at 50 % of the
        level, also those re-read at 200 %: it names the level used
OD15-4  hum on a floating CH2 tip at a low generator level gave 'Too little signal … raise the
        generator level' instead of 'No signal on CH2': fewer live points than needed are
        re-read too, and hum shows as not following the generator

Qt offscreen, Simulate only; settings and QSettings in a temporary folder; no HS3.
"""
import math
import os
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

# a secondary with a shorted turn (Rc 1.8 × a 16 Ω load): Rc ∥ Lm is itself a first-order
# high pass, 5.5 % above 264 Hz through 500 Ω (the reviewer's case)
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


def _levels(monkeypatch):
    """Every level the simulated generator is set to."""
    levels = []
    orig = bt.SimBalance.set_amplitude

    def spy(self, a):
        levels.append(a)
        return orig(self, a)
    monkeypatch.setattr(bt.SimBalance, "set_amplitude", spy)
    return levels


def _dead_with_hum(monkeypatch, vpk, mains=50.0):
    """CH2 off the secondary: no signal from the generator, only mains hum on the floating
    tip (fundamental, 2nd and 3rd harmonic, random phases), vpk at the HS3 input."""
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: 0j)
    acquire = bode_hs3.Simulated.acquire

    def hum_acquire(self, fs, n):
        fs, x1, x2 = acquire(self, fs, n)
        t = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi, 3)
        h = vpk * (np.cos(2 * np.pi * mains * t + th[0])
                   + 0.5 * np.cos(4 * np.pi * mains * t + th[1])
                   + 0.6 * np.cos(6 * np.pi * mains * t + th[2]))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + h, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", hum_acquire)


# ------------------------------------------------------------------------ OD15-1
def test_od15_1_reread_stays_within_the_generator_limit(app, monkeypatch):
    """Generator limit 0.01 V pk, the level at it, 100 kΩ: the points too weak for a re-read
    at half the level went to 0.02 V pk. Twice the level does not fit, so they are re-read
    at half, and the error says the limit holds the level down."""
    levels = _levels(monkeypatch)
    t = _run(app, _optm(100e3, ppd=6, amp=0.01, setup=_Setup(gen_limit=0.01)))
    try:
        st = t.status.text()
        assert levels and max(levels) <= 0.01 * (1 + 1e-9), sorted(set(levels))
        assert "Too little signal on CH2" in st, st
        assert "now 0.01 V pk, the Amplifier tab's generator limit" in st, st
        assert "mains hum" not in st
    finally:
        t.close()
    # 0.03 V pk at the limit: re-read at half the level, the model is made
    levels.clear()
    t = _run(app, _optm(100e3, ppd=6, amp=0.03, setup=_Setup(gen_limit=0.03)))
    try:
        assert t.status.text() == "Done", t.status.text()
        assert max(levels) <= 0.03 * (1 + 1e-9), sorted(set(levels))
        assert isinstance(t._opt_fit(), dict)
    finally:
        t.close()


@pytest.mark.parametrize("limit,top", [(0.05, 0.05), (0.04, 0.03)])
def test_od15_1_limit_lowered_during_the_rereads(app, monkeypatch, limit, top):
    """A sweep at 0.03 V pk under a 1 V pk limit re-reads its weak points at 0.06 V pk. With
    the limit lowered when the re-reads start (as update_from_setup forwards it), 0.05 V pk
    is the largest level allowed (re-read there); 0.04 V pk leaves too little room, and the
    re-read is at half the level. Never above the limit in force."""
    levels = _levels(monkeypatch)
    vouch = bt.SweepWorker._optm_vouch

    def lowered(self, *a, **k):
        self.set_gen_limit(limit)
        return vouch(self, *a, **k)
    monkeypatch.setattr(bt.SweepWorker, "_optm_vouch", lowered)
    t = _run(app, _optm(100e3, ppd=6, amp=0.03, setup=_Setup(gen_limit=1.0)))
    try:
        assert t.status.text() == "Done", t.status.text()
        assert max(levels) == pytest.approx(top), sorted(set(levels))
        assert max(levels) <= limit * (1 + 1e-9)
    finally:
        t.close()


def test_od15_1_update_from_setup_reaches_the_sweep(app, monkeypatch):
    """A limit changed on the Amplifier tab reaches a running sweep's worker: below the
    level it lowers the level, as the Level box's own clamp does."""
    t = _optm(100e3, ppd=6, amp=0.03, setup=_Setup(gen_limit=1.0))
    try:
        cfg = type("Cfg", (), dict(mode=bt.OPTM, amplitude=0.03, gen_limit=1.0))()
        w = bt.SweepWorker(cfg)
        monkeypatch.setattr(bt.SweepWorker, "isRunning", lambda self: True)
        t.worker = w
        t.setup.gen_limit = 0.05
        t.update_from_setup()
        assert w._gen_max() == pytest.approx(0.05) and w._new_amp is None
        t.setup.gen_limit = 0.02
        t.update_from_setup()
        assert w._gen_max() == pytest.approx(0.02) and w._new_amp == pytest.approx(0.02)
        assert w._cap(1.0) == pytest.approx(0.02)
    finally:
        t.worker = None
        t.close()


# ------------------------------------------------------------------------ OD15-2
def _h_node(z, rs, f, r, cin):
    zn = 1 / (1 / z + 1 / r + 2j * np.pi * f * cin)
    return zn / (rs + zn)


def test_od15_2_x10_corner_must_be_the_probe_tips():
    """The shorted-turn secondary through 500 Ω on a ×10 probe (10 MΩ ∥ 14 pF): its fit
    (264 Hz, 5.5 %) implies 60 pF at a ×10 tip, not pickup. Pickup through a ×10 tip of
    5-40 pF (or a ×100 one) still is, with its coupling capacitance."""
    for f0, f1 in ((20, 20e3), (10, 20e3), (100, 20e3)):
        for ppd in (6, 12):
            f = np.geomspace(f0, f1, int(round(np.log10(f1 / f0) * ppd)) + 1)
            h = _h_node(om.z_secondary(f, SHORTED), 500.0, f, 10e6, 14e-12)
            live = np.abs(h) >= 0.01
            near = np.array([bt.near_mains(x, 20 / x, 60.0) for x in f[live]], bool)
            assert bt.opt_pickup(f[live], h[live], near, 10.0) is None, (f0, f1, ppd)
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f
    # (a ×100 tip above ~15 pF has its corner below the 100 Hz the fit looks at, as before)
    for r, probe, cins in ((10e6, 10.0, (5e-12, 14e-12, 25e-12, 40e-12)),
                           (100e6, 100.0, (5e-12, 14e-12))):
        for cin in cins:
            for cc in (0.5e-12, 1e-12, 3e-12):
                h = s * cc / (1 / r + s * (cin + cc))
                live = np.abs(h) >= 1e-3
                pk = bt.opt_pickup(f[live], h[live], probe=probe)
                assert pk is not None, (probe, cin, cc)
                assert pk["cc"] == pytest.approx(cc, rel=0.1)
    # a ×10 setting on a 1:1 lead (1 MΩ ∥ 40 pF + 1-2 m of cable) is still pickup
    for cin in (100e-12, 250e-12):
        h = s * 1e-12 / (1 / bt.SCOPE_R + s * (cin + 1e-12)) * 10
        live = np.abs(h) >= 1e-3
        assert bt.opt_pickup(f[live], h[live], probe=10.0) is not None, cin


def test_od15_2_shorted_turn_on_a_x10_probe_gives_a_model(app, monkeypatch):
    """End to end, 20 Hz-20 kHz, 60 Hz mains: on a 1:1 lead the sweep ended 'Done', on a
    real ×10 probe 'No signal on CH2 from the secondary' with no model and no Zs."""
    def transfer_h(self, f):
        c = self.cfg
        zn = 1 / (1 / complex(om.z_secondary(f, SHORTED)) + 1 / 10e6
                  + 2j * math.pi * f * 14e-12)
        return zn / (c.rs + zn) * c.probe1 / c.probe2
    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer_h)
    t = _run(app, _optm(500.0, ppd=6, f0="20", f1="20k", probes=(1, 10),
                        setup=_Setup(mains=60.0, load=16.0)))
    try:
        assert t.status.text() == "Done", t.status.text()
        res = t._opt_fit()
        assert isinstance(res, dict)
        assert res["p"]["rc"] == pytest.approx(SHORTED["rc"], rel=0.05)
    finally:
        t.close()
    # pickup through 1 pF into the same ×10 tip is still refused
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: (
        2j * math.pi * f * 1e-12 / (1 / 10e6 + 2j * math.pi * f * 15e-12)
        * self.cfg.probe1 / self.cfg.probe2))
    t = _run(app, _optm(500.0, ppd=6, f0="20", f1="20k", probes=(1, 10),
                        setup=_Setup(mains=60.0, load=16.0)))
    try:
        assert "No signal on CH2 from the secondary" in t.status.text(), t.status.text()
    finally:
        t.close()


# ------------------------------------------------------------------------ OD15-3
def test_od15_3_moved_points_name_the_level_they_were_reread_at(app, monkeypatch):
    """6 mV of hum on a dead CH2, 10 mV pk through 100 kΩ, 12 ppd: 14.64 Hz is re-read at
    twice the level and 98.3 and 143.9 Hz at half; the error said '50 %' for all three."""
    _dead_with_hum(monkeypatch, 6e-3)
    log = []
    reread = bt.SweepWorker._optm_reread

    def spy(self, *a, **k):
        out = reread(self, *a, **k)
        log.append((a[4], out[2]))
        return out
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", spy)
    t = _run(app, _optm(100e3, ppd=12, amp=0.01))
    try:
        st = t.status.text()
        assert "do not follow the generator" in st, st
        at = {round(lv, 3) for _, lv in log}
        assert at == {0.5, 2.0}, log
        assert "(re-read at 200% of the level)" in st and "(re-read at 50% of the level)" in st
        assert "14.64 Hz (re-read at 200% of the level)" in st, st
        assert "re-read at 50% of the level, CH2 / CH1" not in st
    finally:
        t.close()


# ------------------------------------------------------------------------ OD15-4
@pytest.mark.parametrize("hum", [0.97e-3, 1.97e-3])
def test_od15_4_hum_at_a_low_level_points_at_the_probe_tip(app, monkeypatch, hum):
    """1-2 mV of hum on a dead CH2 at 10 mV pk through 100 kΩ: two points near mains are
    live, too few to vouch and so never re-read, and the run ended 'Too little signal …
    Raise the generator level' with nothing about the probe tip. It still says too little
    signal (a weak secondary reads the same there), but the two are re-read, do not follow
    the generator, and the message says to check the tip first."""
    _dead_with_hum(monkeypatch, hum)
    t = _run(app, _optm(100e3, ppd=6, amp=0.01))
    try:
        st = t.status.text()
        assert "Too little signal on CH2" in st, st
        assert "98.3, 143.9 Hz do not follow the generator (re-read at 50% of the level" in st
        assert "probe tip off the secondary" in st and "Check the tip" in st, st
        res = t._opt_fit()
        assert isinstance(res, str) and "check the CH2 probe tip" in res, res
    finally:
        t.close()


def test_od15_4_connected_secondary_too_little_without_the_hint(app, monkeypatch):
    """The simulator's secondary at 2 mV pk through 100 kΩ, no hum: too little signal, and
    its few live points follow the generator: no word about hum on the probe tip."""
    t = _run(app, _optm(100e3, ppd=6, amp=0.002))
    try:
        st = t.status.text()
        assert "Too little signal on CH2" in st, st
        assert "do not follow" not in st and "probe tip" not in st, st
        assert "probe tip" not in t._opt_fit()
    finally:
        t.close()
