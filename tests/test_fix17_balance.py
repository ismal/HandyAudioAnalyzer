"""Seventeenth review, group OD: Bias & balance's Output transformer model (OPTM).

OD17-1  one chance agreement of hum decided the verdict: on a dead CH2 with mains hum the
        re-read at 143.9 Hz agreed within 25 % while CH2 stayed at 903 µV against 905 µV at
        half the level, and the run said 'Too little signal … Raise the generator level'
        instead of 'No signal … not the secondary'. CH2's own amplitude must scale with the
        level, and a single agreement away from mains (12.1, 14.64 Hz) must repeat
OD17-2  a ×10 tip on floating wiring at 0.2 V pk: CH2's noise pushed pickup's misfit past
        1.25 % and the run ended Done with a nonsense model and a shorted-turn diagnosis.
        Above 45 pF at the tip the shape is pickup within 2 % unless the fitted model's
        series branch (Rw, Ll) is real (opt_model.series_f)
OD17-3  a heavier shorted turn (Rc 16 Ω) through a ×10 probe fitted pickup within 1.25 % and
        was refused; it gets its model. A lighter one refused at the probe's own tip
        capacitance now gets the 1:1-lead advice
OD17-4  with fewer live points than needed and none low, re-reads that followed the
        generator were ignored: 'No signal … Check the CH2 probe tip'
OD17-5  a re-read that fell instead of rising was called too little for a 40 µV re-read,
        quoting a swept reading that gives 114 µV at the re-read level: it does not follow
OD17-6  Stop during the re-reads on a dead CH2 with mV of hum left a model of hum and noise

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

# the OD15-2 shorted-turn secondary; Rc 28.9 Ω there, 12-24 Ω here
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
    setup = setup or _Setup()
    t.setup = setup
    t.amplitude.setMaximum(setup.gen_limit_vpk())         # as MainWindow._apply_setup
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
        if not vpk:
            return fs, x1, x2
        t = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi, 3)
        h = vpk * (np.cos(2 * np.pi * mains * t + th[0])
                   + 0.5 * np.cos(4 * np.pi * mains * t + th[1])
                   + 0.6 * np.cos(6 * np.pi * mains * t + th[2]))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + h, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", hum_acquire)


def _secondary(monkeypatch, p, r_in=10e6, c_in=14e-12):
    """CH2 on a secondary of model p through the series resistor, the probe tip R_in ∥ C_in."""
    def transfer(self, f):
        z = complex(om.z_secondary(f, p))
        zn = 1 / (1 / z + 1 / r_in + 2j * math.pi * f * c_in)
        return zn / (self.cfg.rs + zn) * self.cfg.probe1 / self.cfg.probe2
    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer)


def _rereads(monkeypatch, stop_at=None):
    """(frequency, level, |H| re-read, CH2 V pk) of every OPTM re-read; stop_at: Stop is
    pressed as that re-read (counted from 1) starts."""
    log = []
    reread = bt.SweepWorker._optm_reread

    def spy(self, *a, **k):
        if stop_at is not None and len(log) + 1 == stop_at:
            log.append(None)
            self.stop()
        out = reread(self, *a, **k)
        log.append((float(a[4]), out[2], abs(out[0]), out[1]))
        return out
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", spy)
    return log


# ------------------------------------------------------------------------ OD17-1
def test_od17_1_a_follow_must_scale_ch2_with_the_level():
    """143.9 Hz on a dead CH2: H 0.0791∠114° swept, 0.0877∠126° re-read at half the level
    (within 30 %), but CH2 stayed at 903 µV against the 452 µV half the level gives."""
    h = 0.07911 * np.exp(1j * math.radians(114))
    h2 = 0.08765 * np.exp(1j * math.radians(126))
    assert abs(h2 - h) <= bt.OPT_FOLLOW_TOL * abs(h)              # the old test alone
    assert not bt.opt_follows(h, h2, 452.4e-6, 903.0e-6)
    assert bt.opt_follows(h, h2, 452.4e-6, 470e-6)
    assert not bt.opt_follows(h, complex(math.nan, math.nan), 452.4e-6, 470e-6)


@pytest.mark.parametrize("amp,ppd,where", [(0.005, 6, "143.9"), (0.03, 12, "14.64")])
def test_od17_1_a_chance_agreement_of_hum_is_no_signal(app, monkeypatch, amp, ppd, where):
    """A dead CH2 with 9 mV of hum through 100 kΩ, seed 4: at 0.005 V pk 143.9 Hz agreed
    (CH2 kept its volts), at 0.03 V pk 14.64 Hz agreed once at twice the level. Both ended
    'Too little signal … Raise the generator level' with no word of the probe tip. Both
    are 'No signal … not the secondary', the point that agreed named with the others."""
    _hum(monkeypatch, 9e-3, seed=4, dead=True)
    log = _rereads(monkeypatch)
    t = _run(app, _optm(100e3, ppd=ppd, amp=amp))
    try:
        st = t.status.text()
        assert "Too little signal" not in st, st
        assert st.startswith("Error: RuntimeError: No signal on CH2:"), st
        assert "not the secondary" in st and "Check the CH2 probe tip" in st, st
        assert where in st.split("not the secondary")[0], st
        assert "follow it" not in st
        if where == "14.64":
            # read again at the same level to confirm, and it did not agree again
            assert sum(1 for e in log if abs(e[0] - 14.64) < 0.1) == 2, log
        res = t._opt_fit()
        assert isinstance(res, str) and "probe tip" in res, res
    finally:
        t.close()


# ------------------------------------------------------------------------ OD17-2
def _pickup(monkeypatch, ctip, cc, seed):
    """A ×10 tip off the secondary, ctip to ground, picking up the generator through cc."""
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: (
        2j * math.pi * f * cc / (1 / 10e6 + 2j * math.pi * f * (ctip + cc))
        * self.cfg.probe1 / self.cfg.probe2))
    _hum(monkeypatch, 0.0, seed)


@pytest.mark.parametrize("seed", [1, 3])
def test_od17_2_x10_pickup_at_a_low_level_is_no_signal(app, monkeypatch, seed):
    """65 pF at the ×10 tip, 1 pF to the generator lead, 0.2 V pk through 500 Ω, 20 Hz-20 kHz:
    pickup misfitted its shape by 1.3-2 % for CH2's noise and the run ended Done (Lp
    3.16 H, leakage 0.0026 µH, Rw 3e-6 mΩ, 'Core loss Rc is only 0.96 × the 8 Ω load').
    The model's series branch is no more than noise: no signal from the secondary."""
    _pickup(monkeypatch, 65e-12, 1e-12, seed)
    t = _run(app, _optm(500.0, ppd=6, amp=0.2, f0="20", f1="20k", probes=(1, 10)))
    try:
        st = t.status.text()
        assert st != "Done", t.summary.text()
        assert st.startswith("Error") and "No signal on CH2 from the secondary" in st, st
        assert re.search(r"\(within (2|1\.25) %\)", st), st
        m = re.search(r"about (\d+) pF to ground at the tip", st)
        assert m and float(m.group(1)) == pytest.approx(65, rel=0.15), st
        assert "explain no more of it than CH2's noise does" in st, st
        assert "sweep again with a 1:1 lead" in st
        res = t._opt_fit()
        assert isinstance(res, str) and "capacitive pickup" in res and "1:1 lead" in res
        assert "No model" in t.summary.text()
    finally:
        t.close()


def test_od17_2_series_f_tells_a_winding_from_pickup():
    """opt_model.series_f: pickup (Rc ∥ Lm) with 0.7 % of noise on every point reads about
    1 or less, the Rc 16 Ω shorted turn with the same noise far more."""
    rng = np.random.default_rng(17)
    f = np.geomspace(20, 20e3, 19)
    noise = 0.005 * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    pick = dict(rw=1e-12, ll=1e-15, lm=5e-3, c=1e-12, rc=7.6)
    for p, lo, hi in ((pick, 0.0, bt.OPT_PICKUP_SERIES_F / 2),
                      (dict(SHORTED, rc=16.0), 2 * bt.OPT_PICKUP_SERIES_F, math.inf)):
        z = om.z_secondary(f, p) * (1 + noise)
        assert lo <= om.series_f(f, z) <= hi, p


# ------------------------------------------------------------------------ OD17-3
@pytest.mark.parametrize("ppd", [6, 12])
def test_od17_3_a_heavier_shorted_turn_on_x10_gets_its_model(app, monkeypatch, ppd):
    """The OD15-2 secondary with Rc 16 Ω (2 × the load), ×10 probe (10 MΩ ∥ 14 pF), 500 Ω,
    20 Hz-20 kHz: it fitted pickup within 0.9 % ('about 107 pF … at the tip') and was
    refused. Its series branch is real: Done, Rc 16 Ω and the shorted-turn warning."""
    _secondary(monkeypatch, dict(SHORTED, rc=16.0))
    t = _run(app, _optm(500.0, ppd=ppd, f0="20", f1="20k", probes=(1, 10),
                        setup=_Setup(load=8.0)))
    try:
        assert t.status.text() == "Done", t.status.text()
        res = t._opt_fit()
        assert isinstance(res, dict), res
        assert res["p"]["rc"] == pytest.approx(16.0, rel=0.05)
        assert res["p"]["lm"] == pytest.approx(SHORTED["lm"], rel=0.05)
        assert "shorted turn" in t.summary.text()
    finally:
        t.close()


def test_od17_3_x10_refusal_at_the_probes_own_tip_gives_the_1to1_advice(app, monkeypatch):
    """A lighter shorted turn (Lm 8 mH, Rc 29 Ω, Ll 20 µH) through a ×10 probe reads as
    pickup at the probe's own tip capacitance (≤ 45 pF): refused with no word that a 1:1
    lead tells them apart (it ends Done on one). At 0.1 V pk: at the default 0.5 V its
    winding is seen since OD18-1 and it gets its model."""
    _secondary(monkeypatch, dict(rw=0.1, ll=20e-6, lm=8e-3, c=26e-9, rc=29.0))
    t = _run(app, _optm(500.0, ppd=6, amp=0.1, f0="20", f1="20k", probes=(1, 10)))
    try:
        st = t.status.text()
        assert "No signal on CH2 from the secondary" in st, st
        assert "pF to ground at the tip" not in st
        assert "a secondary with a shorted turn can read the same" in st, st
        assert "sweep again with a 1:1 lead" in st
        assert "1:1 lead" in t._opt_fit()
    finally:
        t.close()


# ------------------------------------------------------------------------ OD17-4
@pytest.mark.parametrize("rc,amp,hum,seed,text", [
    (100.0, 0.025, 300e-6, 5, "while those at 1414 Hz follow it"),
    (105.0, 0.03, 150e-6, 1, "only the readings at 966.3, 1414 Hz follow the generator, fewer "
                             "than the 3 that vouch for CH2")])
def test_od17_4_a_reread_that_followed_is_too_little_signal(app, monkeypatch, rc, amp, hum,
                                                             seed, text):
    """The simulator's secondary with a shorted turn (Rc 100-105 Ω) through 100 kΩ at 25-30
    mV pk, 300/150 µV of hum: two live points, none low, and one or both re-reads follow
    the generator. The run ended 'No signal … Check the CH2 probe tip' (manual: too
    little signal however many readings pass)."""
    _secondary(monkeypatch, dict(om.SIM, rc=rc), r_in=1e6, c_in=100e-12)
    _hum(monkeypatch, hum, seed)
    t = _run(app, _optm(100e3, ppd=6, amp=amp))
    try:
        st = t.status.text()
        assert st.startswith("Error: RuntimeError: Too little signal on CH2"), st
        assert text in st, st
        assert "not the secondary" not in st and "probe tip" not in st, st
        # only the resistor helps: a higher level leaves CH2 / CH1 as it is (OD18-3)
        assert "smaller series resistor" in st and "Raise the generator level" not in st, st
        res = t._opt_fit()
        assert isinstance(res, str) and "probe tip" not in res, res
    finally:
        t.close()


# ------------------------------------------------------------------------ OD17-5
def test_od17_5_a_reread_that_falls_does_not_follow(app, monkeypatch):
    """A dead CH2 with 9 mV of hum, 0.005 V pk through 100 kΩ, 6 ppd, seed 4: 14.64 Hz swept
    at 56.8 µV and re-read at twice the level at 29.7 µV (114 µV expected) was 'only 56.8
    µV … too little for the re-read … it needs 40 µV'. It does not follow the generator,
    and the message says what it read and what the level gives."""
    _hum(monkeypatch, 9e-3, seed=4, dead=True)
    log = _rereads(monkeypatch)
    t = _run(app, _optm(100e3, ppd=6, amp=0.005))
    try:
        st = t.status.text()
        assert any(abs(f - 14.64) < 0.1 and lv == pytest.approx(2.0) and v < 40e-6
                   for f, lv, _, v in log), log
        assert "too little for the re-read" not in st and "needs 40" not in st, st
        m = re.search(r"nor do those at ([\d., ]+) Hz \(re-read at 200% of the level: CH2 read "
                      r"([\d.]+) µV pk or less at the HS3 input, where the generator's signal "
                      r"gives ([\d.]+) µV or more\)", st)
        assert m and "14.64" in m.group(1), st
        assert float(m.group(2)) < bt.OPT_FOLLOW_VPK * 1e6 <= float(m.group(3)), st
    finally:
        t.close()


# ------------------------------------------------------------------------ OD17-6
def test_od17_6_stop_during_the_rereads_leaves_no_model(app, monkeypatch):
    """A dead CH2 with 9 mV of hum (its noise points live at 20-60 µV), 0.01 V pk through
    100 kΩ, 12 ppd, Stop at the third re-read: 'Stopped', and the Result box showed Lp 314
    H, leakage 141 mH … fitted to hum and noise. No model now."""
    _hum(monkeypatch, 9e-3, seed=2, dead=True)
    log = _rereads(monkeypatch, stop_at=3)
    t = _run(app, _optm(100e3, ppd=12, amp=0.01))
    try:
        assert t.status.text() == "Stopped", t.status.text()
        assert None in log
        res = t._opt_fit()
        assert isinstance(res, str) and "stopped before the re-reads" in res, res
        assert "No model" in t.summary.text()
        assert "primary inductance Lp" not in t.summary.text()
    finally:
        t.close()
