"""Nineteenth review, group OD: Bias & balance's Output transformer model (OPTM).

OD19-1  50-400 mV of mains hum on a CH2 tip off the secondary leaks into a few points away
        from mains too, and those decided an rms: pickup of the generator ended 'Done' with a
        shorted-turn diagnosis. The misfit is judged by its median, and what a winding leaves
        unexplained by far more than the readings' uncertainty is no winding. The check of
        that fix: a load of 2-7 Ω left on, read through a ×10 probe, was taken for pickup
OD19-2  on a core whose permeability depends on the level CH2 / CH1 falls at half the level, to
        half at most: a sound transformer was refused as hum or as a probe tip off the
        secondary, with the advice to raise the level. The check of that fix: 'at a lower
        generator level' came nearly always for hum on a connected secondary, which more
        signal cures and less makes worse
OD19-3  '1e+03 mV' and the like just below a unit step

Cases marked 'guard' pass on the version reviewed as well. Qt offscreen, Simulate only;
settings and QSettings in a temporary folder; no HS3.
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

# healthy transformers whose permeability depends on the level: the secondary without flux and
# the flux linkage (V s) that doubles the permeability (about 2 mT in the core)
CORES = [(dict(rw=0.5, ll=0.4e-6, lm=27e-3, c=8.4e-6, rc=1700.0), 1.9e-4),
         (dict(rw=0.5, ll=0.49e-6, lm=22e-3, c=5.4e-6, rc=340.0), 1.9e-4)]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    ini = str(tmp_path / "q.ini")
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(ini, QSettings.IniFormat))

    def wait(seconds, check=None):          # no settling time in Simulate
        if check is not None and check():
            raise bt.Aborted
    monkeypatch.setattr(bt, "wait", wait)


class _Setup:
    """The Amplifier tab as the Bias & balance tab sees it."""

    def gen_limit_vpk(self):
        return 12.0

    def mains_hz(self):
        return 50.0

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return 10.0

    def __getattr__(self, name):
        return lambda *a, **k: None


def _optm(rs=100.0, ppd=None, amp=None, f0=None, f1=None, probes=None):
    t = bt.BalanceTab()
    t.setup = _Setup()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(bt.OPTM)
    if ppd:
        t.ppd.setValue(ppd)
    if amp is not None:
        t.amplitude.setValue(amp)
    if f0:
        t.fstart.setText(f0)
        t.fstop.setText(f1)
    t.opt_rs.setValue(rs)
    t.opt_turns.setValue(25.0)
    t.opt_ra.setValue(4000)
    if probes:
        t._set_probes(*probes)
    return t


def _run(app, t):
    t.start()
    end = time.monotonic() + 120
    while t.is_running() or t._active:
        assert time.monotonic() < end
        app.processEvents()
        time.sleep(0.002)
    app.processEvents()
    return t


def _device(monkeypatch, transfer, seed=0, hum=0.0, mains=50.0):
    """CH2 / CH1 at the HS3 inputs = transfer(f, generator V pk), the noise from seed, and hum
    V pk of mains hum (its harmonics as on a floating tip, the mains 0.02 % off) on CH2."""
    acquire = bode_hs3.Simulated.acquire
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: (
        transfer(f, self.amp) * self.cfg.probe1 / self.cfg.probe2))

    def seeded(self, fs, n):
        if not hasattr(self, "_hum"):
            self.rng = np.random.default_rng(seed)
            self._hum = np.random.default_rng(seed + 1000)
            self._phases = self._hum.uniform(0, 2 * np.pi, 5)
        fs, x1, x2 = acquire(self, fs, n)
        if not hum:
            return fs, x1, x2
        t = np.arange(n) / fs + self._hum.uniform(0, 1)
        h = hum * sum(a * np.cos(2 * np.pi * k * mains * 1.0002 * t + p) for k, a, p in zip(
            (1, 2, 3, 5, 7), (1, 0.1, 0.3, 0.15, 0.08), self._phases))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + h, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", seeded)


def _pickup(cin, cc):
    """A CH2 tip off the secondary, cin to ground, coupled to the generator lead by cc."""
    return lambda f, amp: 2j * math.pi * f * cc / (1e-6 + 2j * math.pi * f * (cin + cc))


def _core(p, b0, rs):
    """The secondary p through rs, its permeability rising with the flux (Rayleigh's law, at
    most 6 times): doubled at the flux linkage b0."""
    def transfer(f, amp):
        w, m = 2 * math.pi * f, 1.0
        for _ in range(40):
            y = 1 / (1j * w * p["lm"] * m) + 1 / p["rc"] + 1j * w * p["c"]
            z = p["rw"] + 1j * w * p["ll"] + 1 / y
            flux = abs(amp / (50 + rs + z) / y) / w
            m = 0.6 * m + 0.4 * min((1 + math.sqrt(1 + 8 * flux / b0)) / 2, 6.0)
        return z / (rs + z)
    return transfer


# ------------------------------------------------------------------------ OD19-1
@pytest.mark.parametrize("seed,hum,mains", [(0, 0.134, 60.0), (2, 0.3, 50.0),
                                             (4, 0.134, 60.0)])
def test_od19_1_pickup_with_hum_on_the_tip_is_no_signal(app, monkeypatch, seed, hum, mains):
    """1.2 pF to the generator lead and 60 pF at the tip, the default sweep: 'Done', a core
    loss resistance far below a sound transformer's, and a Zs for the Feedback loop."""
    monkeypatch.setattr(_Setup, "mains_hz", lambda self: mains)
    _device(monkeypatch, _pickup(60e-12, 1.2e-12), seed, hum, mains)
    t = _run(app, _optm())
    try:
        st = t.status.text()
        assert "No signal on CH2 from the secondary" in st, st
        assert isinstance(t._opt_fit(), str) and "No model" in t.summary.text()
        assert t.opt_zs([1e3], simulate=True)[0] is None
    finally:
        t.close()


def _judged(h, f, rng, probe=1, rs=100.0, amp=0.5):
    """opt_pickup's verdict on H at f, CH2's noise added, as _optm_vouch asks for it."""
    v2 = h * amp / probe + 3e-6 * (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f)))
    h, v2 = v2 * probe / amp, np.abs(v2)
    live = np.array([bt.opt_live(x, probe, v, rs) for x, v in zip(h, v2)])
    ok = live | (v2 >= bt.OPT_PICKUP_VPK)
    near = np.array([bt.near_mains(x, max(20 / x, 1e-3), 50.0) for x in f[ok]], bool)
    return bt.opt_pickup(f[ok], h[ok], near, float(probe), v2[ok], live[ok])


def test_od19_1_hum_leaking_into_the_ends_of_the_sweep():
    """Pickup with 3-100 % of hum in the points at 10-45 Hz and in every other one above 40 kHz
    (a 1 ms record, where hum is not fitted): recognised in at least 38 of 40."""
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f * 1e6
    found = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        cin = rng.uniform(60e-12, 200e-12)
        h = s * 0.02 * cin / (1 + s * 1.02 * cin)
        at = np.flatnonzero((f < 45) | (f > 40e3))[::2]
        size = np.where(f[at] < 45, rng.uniform(0.3, 1.0), rng.uniform(0.03, 0.1))
        h[at] *= 1 + size * np.exp(2j * np.pi * rng.uniform(size=len(at)))
        p = _judged(h, f, rng)
        found.append(p is not None and abs(p["cc"] / (0.02 * cin) - 1) < 0.1)
    assert sum(found) >= 38, np.flatnonzero(~np.array(found))


def test_od19_1_heavy_shorted_turns_do_not_pass_for_pickup():
    """Guard: the heaviest shorted turns (Rc 12-30 Ω) through a ×10 probe at 0.5-1 V pk, over
    five ranges, show their winding resistance below the percentage bar: 1-2 % pass for pickup.
    Judged on the points above the bar alone, 11-14 % did."""
    rng = np.random.default_rng(19)
    n = 0
    for i in range(200):
        f0, f1 = ((10, 200e3), (20, 20e3), (50, 20e3), (100, 100e3), (10, 20e3))[i % 5]
        f = np.geomspace(f0, f1, int(round(math.log10(f1 / f0) * (6, 12, 24)[i % 3])) + 1)
        rs = (100.0, 500.0, 1e3)[i // 3 % 3]
        z = om.z_secondary(f, dict(rw=0.101, ll=8.85e-6, lm=17.3e-3, c=26.3e-9,
                                   rc=rng.uniform(12, 30)))
        zn = 1 / (1 / z + 1e-7 + 2j * np.pi * f * 14e-12)
        n += _judged(zn / (rs + zn), f, rng, 10, rs, (0.5, 1.0)[i % 2]) is not None
    assert n <= 6, n


def test_od19_1_what_a_winding_leaves():
    """Guard: readings of a shorted turn that misfit by twice their uncertainty still show the
    winding (series_f): the limit on what is left does not hide it."""
    f = np.geomspace(10, 200e3, 53)
    sigma = np.hypot(0.003, 0.02 * f / np.hypot(f, 1e3))
    rng = np.random.default_rng(1)
    noise = sigma * (rng.normal(size=53) + 1j * rng.normal(size=53))
    z = om.z_secondary(f, dict(rw=0.1, ll=20e-6, lm=8e-3, c=26e-9, rc=29.0))
    for k in (0, 1, 2):
        assert om.series_f(f, z * (1 + k * noise), sigma) > 10 * bt.OPT_PICKUP_SERIES_F


def _loaded(f, p, rl, rs, y=1e-6 + 2e-10j * math.pi):
    """CH2 / CH1 on the secondary p with the load rl left on, through rs. y: CH2's input, its
    conductance and its susceptance per Hz (a 1:1 lead: 1 MΩ ∥ 100 pF)."""
    z = 1 / (1 / om.z_secondary(f, p) + 1 / rl + y.real + 1j * y.imag * f)
    return z / (rs + z)


X10 = 1e-7 + 2j * math.pi * 14e-12      # … a ×10 probe: 10 MΩ ∥ 14 pF


def test_od19_1_a_load_left_on_is_not_pickup():
    """2.3-3 Ω across a small secondary, 220 Ω, ×10, 0.2 V pk: the load cuts out the winding's
    resistance and leaves the dip of its leakage and capacitance, which the model with a low Rc
    does not have. 47 % were taken for pickup, 2 of 300 on the version reviewed."""
    rng = np.random.default_rng(19)
    f = np.geomspace(10, 200e3, 53)

    def between(a, b):
        return math.exp(rng.uniform(math.log(a), math.log(b)))
    n = 0
    for _ in range(100):
        p = dict(rw=between(0.1, 0.5), ll=between(5e-6, 40e-6), lm=between(1.5e-3, 3.5e-3),
                 c=between(0.08e-6, 0.4e-6), rc=between(150, 3000))
        h = _loaded(f, p, rng.uniform(2.3, 3), 220.0, X10)
        n += _judged(h, f, rng, 10, 220.0, 0.2) is not None
    assert n <= 3, n


@pytest.mark.parametrize("p,rl", [
    (dict(rw=0.197, ll=34.3e-6, lm=1.89e-3, c=88.1e-9, rc=380.0), 2.8),
    (dict(rw=0.163, ll=29.1e-6, lm=2.7e-3, c=83.6e-9, rc=237.0), 2.86)])
def test_od19_1_a_load_left_on_gets_its_model(app, monkeypatch, p, rl):
    """The whole sweep through a ×10 probe: 'No signal on CH2 … a probe tip off the secondary'.
    The model's low Rc names the load."""
    _device(monkeypatch, lambda f, amp: _loaded(f, p, rl, 220.0, X10))
    t = _run(app, _optm(rs=220.0, amp=0.2, probes=(1, 10)))
    try:
        assert t.status.text() == "Done", t.status.text()
        assert "or a load left on" in t.summary.text()
    finally:
        t.close()


def test_od19_1_pickup_through_a_divider_names_the_load(app, monkeypatch):
    """A ×10 tip off the secondary: what reads the same is a shorted turn or a load."""
    _device(monkeypatch, lambda f, amp: 2j * math.pi * f * 1e-12 / (
        1e-7 + 2j * math.pi * f * 21e-12))
    t = _run(app, _optm(probes=(1, 10)))
    try:
        st = t.status.text()
        assert "No signal on CH2 from the secondary" in st, st
        assert "with a load left on" in st and "disconnect any load and sweep again" in st, st
        assert "or a load left on can read the same" in t._opt_fit(), t._opt_fit()
    finally:
        t.close()


def test_od19_1_hum_on_pickup_is_no_load():
    """Guard: pickup with 5-60 µV of hum on it, strongest near 50 Hz, stays pickup. Seed 232
    fits a load with a leakage larger than its inductance."""
    f = np.geomspace(10, 200e3, 53)
    s = 2j * np.pi * f * 1e6
    for seed in (*range(20), 232):
        rng = np.random.default_rng(seed)
        cin, amp = rng.uniform(40e-12, 120e-12), (0.2, 0.5)[seed % 2]
        phase = np.exp(2j * np.pi * rng.uniform(size=53))
        hum = rng.uniform(5e-6, 60e-6) * np.minimum(1, 30 / np.abs(f - 50)) * (f < 400)
        h = s * 0.02 * cin / (1 + s * 1.02 * cin) + hum / amp * phase
        assert _judged(h, f, rng, 1, 100.0, amp) is not None, seed


# ------------------------------------------------------------------------ OD19-2
@pytest.mark.parametrize("p,b0", CORES)
def test_od19_2_a_core_that_depends_on_the_level_gets_its_model(app, monkeypatch, p, b0):
    """A sound transformer at 1 V pk, 100 Ω, the default sweep: 'No signal on CH2 … mains hum
    on a floating probe tip', or 'Raise the generator level'."""
    _device(monkeypatch, _core(p, b0, 100.0))
    t = _run(app, _optm(amp=1.0))
    try:
        assert t.status.text() == "Done", t.status.text()
        assert isinstance(t._opt_fit(), dict)
    finally:
        t.close()


@pytest.mark.parametrize("ratio,deg,v,level,ok", [
    (1.0, 0, 1.0, 0.5, True),           # a linear secondary
    (0.55, 5, 0.55, 0.5, True),         # Lm half at half the level
    (0.45, 0, 0.45, 0.5, False),
    (1.25, 0, 1.25, 0.5, True),
    (2.0, 0, 2.0, 0.5, False),          # hum: the volts stay
    (1.0, 0, 2.0, 0.5, False),          # hum near mains, H averaged down (OD17-1)
    (0.6, 25, 0.6, 0.5, False),
    (1.8, 5, 1.8, 2.0, True),           # the mirror image at twice the level
    (0.5, 0, 0.5, 2.0, False),          # hum
    (0.67, 0, 0.67, 1.5, False)])       # hum where 1.5 × is all the limit allows
def test_od19_2_the_rule(ratio, deg, v, level, ok):
    h = 0.03 - 0.02j
    h2 = h * ratio * np.exp(1j * math.radians(deg))
    assert bt.opt_follows(h, h2, 1e-3, v * 1e-3, level) == ok


def _rereads(monkeypatch, ratio):
    """Every re-read gives the sweep's H × ratio(f, how many times f was re-read before), CH2
    as H and the level give it."""
    seen = {}

    def reread(self, dev, c, rng, k, f, level=bt.OPT_FOLLOW_LEVEL, q=None):
        n = seen[f] = seen.get(f, -1) + 1
        r = ratio(f, n)
        return q["H"] * r, q["v2"] * level * abs(r), level, None
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", reread)


def test_od19_2_a_change_that_does_not_repeat_is_not_a_core(app, monkeypatch):
    """Guard: CH2 / CH1 that falls to 0.55 at half the level and reads 1.0 or 0.55 in turn is
    not a core's, which repeats, and vouches for nothing."""
    _rereads(monkeypatch, lambda f, n: (0.55, 1.0)[n % 2])
    t = _run(app, _optm())
    try:
        assert t.status.text().startswith("Error: RuntimeError: No signal on CH2: ")
        assert "do not follow the generator" in t.status.text()
    finally:
        t.close()


def _in_order(text, *parts):
    """The parts stand in text, in this order."""
    at = [text.find(x) for x in parts]
    assert min(at) >= 0 and at == sorted(at), (at, text)


@pytest.mark.parametrize("amp", [0.5, bt.OPT_MODEL_MAX_VPK])
def test_od19_2_a_lower_level_is_the_second_advice(app, monkeypatch, amp):
    """Two points follow and the others change with the level by more than a core does, all of
    them above the bar: hum nearly always, so more signal first (at the mode's limit only a
    smaller series resistor), a lower level where that changes nothing."""
    _device(monkeypatch, _core(*CORES[1], 100.0))
    first = []

    def ratio(f, n):
        if f not in first:
            first.append(f)
        return 1.0 if first.index(f) < 2 else 0.4 * np.exp(0.5j)
    _rereads(monkeypatch, ratio)
    t = _run(app, _optm(amp=amp, f0="100", f1="2k"))
    try:
        st, why = t.status.text(), t._opt_fit()
        assert "Too little signal on CH2" in st, st
        lead = "Check the CH2 lead and its ground clip."
        if amp < bt.OPT_MODEL_MAX_VPK:
            _in_order(st, "Raise the generator level (now 0.5 V pk)", "smaller series resistor",
                      lead, "If it is the same at a higher level", "at a lower generator level",
                      "permeability")
            _in_order(why, "raise the generator level", "at a lower generator level")
        else:
            _in_order(st, "Use a smaller series resistor", lead, "If it is the same then",
                      "at a lower generator level", "permeability")
            _in_order(why, "use a smaller series resistor", "at a lower generator level")
            for x in (st, why):
                assert "raise" not in x.lower() and "higher" not in x, x
    finally:
        t.close()


@pytest.mark.parametrize("hum,what", [(0.6, "Too little signal on CH2"),
                                       (1.0, "No signal on CH2: ")])
def test_od19_2_the_first_advice_cures_hum(app, monkeypatch, hum, what):
    """A sound secondary with a 4 Ω load left on and hum on CH2 at 0.05 V pk: 'Sweep again at a
    lower generator level' was the advice. Three times the level ends Done, a third does not."""
    _device(monkeypatch, lambda f, amp: _loaded(f, om.SIM, 4.0, 100.0), 0, hum)
    t = _run(app, _optm(amp=0.05))
    try:
        st = t.status.text()
        assert what in st, st
        _in_order(st, "aise the generator level (now 0.05 V pk)", "at a lower generator level")
        assert "higher generator level" in t._opt_fit() or "raise the" in t._opt_fit()
    finally:
        t.close()
    for amp, done in ((0.15, True), (0.05 / 3, False)):
        _device(monkeypatch, lambda f, amp: _loaded(f, om.SIM, 4.0, 100.0), 0, hum)
        t = _run(app, _optm(amp=amp))
        try:
            assert (t.status.text() == "Done") == done, (amp, t.status.text())
        finally:
            t.close()


@pytest.mark.parametrize("amp", [0.1, bt.OPT_MODEL_MAX_VPK])
def test_od19_2_no_signal_checks_the_probe_tip_first(app, monkeypatch, amp):
    """Hum on a dead CH2: the probe tip, then more signal, then a lower level."""
    _device(monkeypatch, lambda f, amp: 1e-6, 2, 0.2 * amp)
    t = _run(app, _optm(rs=10e3, ppd=6, amp=amp))
    try:
        st = t.status.text()
        assert "No signal on CH2" in st and "do not follow the generator" in st, st
        _in_order(st, "Check the CH2 probe tip", "If they are on it", "a smaller series resistor",
                  "If it is the same", "at a lower generator level")
        assert ("raise the generator level (now 0.1 V pk)" in st) == (amp < 1), st
        assert ("raise" in st or "higher" in st) == (amp < 1), st
    finally:
        t.close()


def test_od19_2_a_red_fit_names_the_core():
    res = dict(p=dict(om.SIM), rms_db=2.0, rms_deg=5.0, f_res=1e3, f=(10.0, 200e3))
    text = " ".join(om.model_warnings(res, 8.0))
    assert "does not fit well" in text and "lower generator level" in text, text


# ------------------------------------------------------------------------ OD19-3
@pytest.mark.parametrize("fmt,v,text", [
    (bt.fmt_v, 0.9998, "0.9998 V"), (bt.fmt_v, -0.9996, "-0.9996 V"),
    (bt.fmt_v, 0.9994, "999 mV"),
    (bt.fmt_a, 0.9997e-3, "1 mA"), (bt.fmt_a, 0.9994e-3, "999 µA"),
    (bt.fmt_a, 0.9997, "1 A"), (bt.fmt_a, 0.0352, "35.2 mA"),
    (om.fmt_h, 0.9997, "1 H"), (om.fmt_h, 0.9997e-3, "1 mH"), (om.fmt_h, 0.0123, "12.3 mH"),
    (om.fmt_c, 0.9997e-6, "1 µF"), (om.fmt_c, 0.9997e-9, "1 nF"), (om.fmt_c, 47e-9, "47 nF"),
    (om.fmt_r, 999.7, "1 kΩ"), (om.fmt_r, 0.9997, "1 Ω"), (om.fmt_r, 0.9997e6, "1 MΩ"),
    (om.fmt_r, 480.0, "480 Ω"),
    (om.fmt_f, 999.7, "1 kHz"), (om.fmt_f, 0.9997e6, "1 MHz"), (om.fmt_f, 3.2e6, "3.2 MHz"),
    (om.fmt_f, 123.0, "123 Hz")])
def test_od19_3_the_unit_fits_the_rounded_value(fmt, v, text):
    """The last case of each is a guard."""
    assert fmt(v) == text


def test_od19_3_no_exponent_at_any_unit_step():
    for fmt, lo, hi in ((bt.fmt_v, 1e-6, 100), (bt.fmt_a, 1e-7, 100), (om.fmt_h, 1e-7, 100),
                        (om.fmt_c, 1e-12, 1e-4), (om.fmt_r, 1e-4, 1e8), (om.fmt_f, 1, 1e8)):
        for x in np.geomspace(lo, hi, 5001):
            assert "e" not in fmt(x), (fmt.__name__, x, fmt(x))


def test_od19_3_microvolts_in_the_reread_message(app, monkeypatch):
    """CH2 at more than 1 mV in a re-read that does not follow: 'CH2 read 3.67e+03 µV pk'."""
    def reread(self, dev, c, rng, k, f, level=bt.OPT_FOLLOW_LEVEL, q=None):
        return q["H"], q["v2"], level, None         # H agrees, CH2 keeps its volts
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", reread)
    t = _run(app, _optm())
    try:
        st = t.status.text()
        assert re.search(r"CH2 read \d{4,6}, .* µV pk at the HS3 input", st), st
        assert "e+0" not in st, st
    finally:
        t.close()


# ----------------------------------------------------------------- the fit itself
def test_od19_the_result_box_fit_is_unchanged():
    """Guard: values of the version reviewed, to the last digits."""
    f = np.geomspace(10, 200e3, 53)
    rng = np.random.default_rng(4)
    z = om.z_secondary(f, om.SIM) * (1 + 0.005 * (rng.normal(size=53)
                                                  + 1j * rng.normal(size=53)))
    p = om.fit(f, z)["p"]
    assert [p[k] for k in om.KEYS] == pytest.approx([
        0.538792147547303, 1.9186346776095346e-05, 0.03999878874114033, 6.509384869859775e-07,
        481.27720721746437], rel=1e-9)
