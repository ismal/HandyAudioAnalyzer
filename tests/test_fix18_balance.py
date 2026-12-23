"""Eighteenth review, group OD: Bias & balance's Output transformer model (OPTM).

OD18-1  a CH2 tip on floating wiring through a ×10 probe at the default settings: a few points
        at 10-30 Hz with 10 % of noise improved the fit of a winding resistance, and 3 % of
        the sweeps ended Done with a nonsense model. opt_model.series_f weighs each point by
        its uncertainty: CH2's noise and the instrument's own error
OD18-2  pickup with its flat part at 1-1.15 × the percentage bar: the rise lies below the bar
        and was not judged, Done with a shorted-turn diagnosis. Judged are all unclipped
        points CH2 reads well
OD18-3  'Raise the generator level' where the percentage bar limits, a ratio the level does
        not change (also at the mode's 1 V pk): only the smaller series resistor is named
OD18-4  Stop during the sweep, or an instrument error, left a model of a CH2 that was never
        checked, and its Zs for the Feedback loop
OD18-5  'CH2 / CH1 changed by more than 30 %' for a re-read where it agreed, and 'check the
        CH2 probe tip' for re-reads without a CH1 signal or clipped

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

# a secondary with a shorted turn (OD17-3's lighter one)
SHORTED = dict(rw=0.1, ll=20e-6, lm=8e-3, c=26e-9, rc=29.0)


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


def _noise(monkeypatch, seed, hum=0.0):
    """The simulator's noise from seed, and hum V pk of mains hum (50, 100, 150 Hz, random
    phases) on CH2 at the HS3 input."""
    acquire = bode_hs3.Simulated.acquire

    def seeded(self, fs, n):
        if not getattr(self, "_seeded", False):
            self.rng = np.random.default_rng(seed)
            self._seeded = True
        fs, x1, x2 = acquire(self, fs, n)
        if not hum:
            return fs, x1, x2
        t = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi, 3)
        h = hum * sum(a * np.cos(2 * np.pi * 50 * k * t + p)
                      for k, a, p in zip((1, 2, 3), (1, 0.5, 0.6), th))
        r = self.rng_v[1]
        return fs, x1, np.clip(x2 + h, -r, r)
    monkeypatch.setattr(bt.SimBalance, "acquire", seeded)


def _pickup(monkeypatch, cin, cc, probe=1, seed=0):
    """A CH2 tip off the secondary, cin to ground, coupled to the generator lead by cc."""
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: (
        2j * math.pi * f * cc / (1 / (1e6 * probe) + 2j * math.pi * f * (cin + cc))
        * self.cfg.probe1 / self.cfg.probe2))
    _noise(monkeypatch, seed)


def _secondary(monkeypatch, p, r_in=10e6, c_in=14e-12, seed=0, hum=0.0):
    """CH2 on a secondary of model p through the series resistor, the probe tip R_in ∥ C_in."""
    def transfer(self, f):
        zn = 1 / (1 / complex(om.z_secondary(f, p)) + 1 / r_in + 2j * math.pi * f * c_in)
        return zn / (self.cfg.rs + zn) * self.cfg.probe1 / self.cfg.probe2
    monkeypatch.setattr(bt.SimBalance, "transfer_h", transfer)
    _noise(monkeypatch, seed, hum)


def _refused(t, what="No signal on CH2 from the secondary"):
    st = t.status.text()
    assert st.startswith("Error") and what in st, st
    assert isinstance(t._opt_fit(), str) and "No model" in t.summary.text()
    zs, why = t.opt_zs([1e3], simulate=True)
    assert zs is None and "no transformer model" in why
    return st


# ------------------------------------------------------------------------ OD18-1
@pytest.mark.parametrize("rs,ppd", [(100.0, None), (500.0, 6)])
def test_od18_1_x10_pickup_at_the_default_sweep_is_no_signal(app, monkeypatch, rs, ppd):
    """65 pF at the ×10 tip, 1 pF to the generator lead, 10 Hz-200 kHz at 0.5 V pk, noise seed
    10: 'Done', Lp 0.6-3 H, a green fit and 'Core loss Rc is only 0.19 × the 8 Ω load'."""
    _pickup(monkeypatch, 65e-12, 1e-12, 10, seed=10)
    t = _run(app, _optm(rs, ppd=ppd, probes=(1, 10)))
    try:
        st = _refused(t)
        assert "sweep again with a 1:1 lead" in st
        assert float(re.search(r"about (\d+) pF to ground", st).group(1)) == pytest.approx(
            65, rel=0.1)
    finally:
        t.close()


def _real(f, h, probe=1, r=1e6, cin=0.0, tan=0.0, delay=0.0, shelf=0.0, f_shelf=12e3):
    """H = h(f, admittance at the tip) read by an instrument that is not ideal: a loss tangent
    of the capacitance cin at the tip, a delay and a shelf between the channels. An HS3 with
    both channels on one signal reads CH2 / CH1 +1.0 % above ~12 kHz (0.29° there) and within
    0.04 % and 0.02° up to 300 Hz (hs3_through_2MHz.csv)."""
    w, u = 2j * math.pi * f, 1j * f / f_shelf
    y = 1 / (r * probe) + w * cin * (1 - 1j * tan)
    return h(f, y) * np.exp(-w * delay) * (1 + u * (1 + shelf)) / (1 + u)


def _offline(p2, rs, amp, rng, f0, f1, ppd, transfer):
    """The points of a sweep as _optm_vouch gives them to opt_pickup: CH2's noise 3 µV pk."""
    f = np.geomspace(f0, f1, int(round(math.log10(f1 / f0) * ppd)) + 1)
    h = np.array([transfer(x) for x in f])
    v = h * amp / p2 + 3e-6 * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    h, v2 = v * p2 / amp, np.abs(v)
    live = np.array([bt.opt_live(x, p2, v, rs) for x, v in zip(h, v2)])
    ok = live | (v2 >= bt.OPT_PICKUP_VPK)
    near = np.array([bt.near_mains(x, 20 / x, 50.0) for x in f[ok]], bool)
    return f[ok], h[ok], near, float(p2), v2[ok], live[ok]


def test_od18_1_both_sides_of_the_pickup_rule():
    """Over ranges, 6-40 points per decade, levels, ideal inputs and the HS3's own mismatch in
    either sign (with a loss tangent up to 0.3 %): pickup through a ×10 tip and a 1:1 lead is
    told as such, and a shorted turn through ×10 at 0.5-1 V pk that fits the shape is not."""
    rng = np.random.default_rng(18)
    ranges = ((10, 200e3), (20, 20e3), (100, 100e3), (50, 20e3))
    missed, conn = [], []
    for i in range(120):
        f0, f1 = ranges[i % 4]
        ppd = (6, 12, 24, 40)[i // 4 % 4]
        p2 = 1 if i % 3 else 10
        cin = rng.uniform(70e-12, 140e-12)
        amp, rs = rng.choice([0.1, 0.2, 0.5, 1.0]), rng.choice([100.0, 1e3])
        h = max(bt.opt_h_min(rs), 1e-3 * p2) * rng.uniform(1.1, 4)
        cc = cin * h / (1 - h)
        err = (dict() if i % 4 == 3 else
               dict(shelf=(0.01, -0.01)[i % 2], tan=rng.uniform(0, 0.003)))

        def pickup(x):
            return _real(x, lambda f, y: 2j * np.pi * f * cc / (y + 2j * np.pi * f * cc),
                         p2, cin=cin, **err)
        if bt.opt_pickup(*_offline(p2, rs, amp, rng, f0, f1, ppd, pickup)) is None:
            missed.append((i, p2, f0, ppd, amp, err))
    real, log = om.series_f, []
    om.series_f = lambda *a: log.append(real(*a)) or log[-1]
    try:
        for i in range(48):
            p = dict(SHORTED, rc=rng.uniform(26, 34))
            err = dict(shelf=(0.0, 0.01, -0.01)[i % 3])

            def transfer(x):
                def h(f, y):
                    zn = 1 / (1 / om.z_secondary(f, p) + y)
                    return zn / (500.0 + zn)
                return _real(x, h, 10, cin=14e-12, **err)
            args = _offline(10, 500.0, (0.5, 1.0)[i // 2 % 2], rng, (10, 20)[i % 2], 20e3,
                            (6, 12, 24)[i // 4 % 3], transfer)
            log.clear()
            assert bt.opt_pickup(*args) is None, (i, log)
            conn += log
    finally:
        om.series_f = real
    assert not missed, missed
    assert len(conn) >= 20 and min(conn) > 1.2 * bt.OPT_PICKUP_SERIES_F, sorted(conn)[:5]


@pytest.mark.parametrize("ppd,err", [
    (None, dict(tan=0.004, delay=-3e-9, shelf=-0.003, f_shelf=20e3)),
    (24, dict(tan=0.002, shelf=0.01)), (40, dict(tan=0.002, shelf=-0.01))])
def test_od18_1_pickup_read_by_a_real_instrument_is_no_signal(app, monkeypatch, ppd, err):
    """guard: a 1:1 lead off the secondary, 2.5 pF to the generator lead, read with a few
    tenths of a percent of error between the channels, the last two the HS3's own mismatch.
    That error does not average over more points: taken for noise it made a winding of
    0.01 µH and 0.5 pF, and the sweep ended Done with a shorted-turn diagnosis."""
    cin, cc = 140e-12, 2.5e-12
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: _real(
        f, lambda x, y: 2j * math.pi * x * cc / (y + 2j * math.pi * x * cc), cin=cin, **err))
    _noise(monkeypatch, 0)
    t = _run(app, _optm(ppd=ppd or 12))
    try:
        assert "rises up to about" in _refused(t)
    finally:
        t.close()


@pytest.mark.parametrize("probe,rs", [(1, 500.0), (10, 220.0)])
def test_od18_1_a_narrow_sweep_of_a_shorted_turn_names_the_way_out(app, monkeypatch, probe, rs):
    """A heavy shorted turn (Rc 13 Ω) swept over 500 Hz-5 kHz reads like pickup within the
    instrument's error: the message and the Result box say to sweep 10 Hz-200 kHz, on a 1:1
    lead too, and that sweep gives the right model."""
    p = dict(rw=0.12, ll=8e-6, lm=3e-3, c=70e-9, rc=13.0)
    _secondary(monkeypatch, p, r_in=1e6 * probe, c_in=14e-12 if probe == 10 else 100e-12)
    t = _run(app, _optm(rs, f0="500", f1="5k", probes=(1, probe)))
    assert _refused(t) is not False
    assert "sweep 10 Hz-200 kHz" in t.status.text(), t.status.text()
    assert "over 10 Hz-200 kHz" in t.summary.text()
    t = _run(app, _optm(rs, probes=(1, probe)))
    r = t._opt_fit()
    assert t.status.text().startswith("Done"), t.status.text()
    assert abs(r["p"]["rc"] / 13.0 - 1) < 0.05 and abs(r["p"]["lm"] / 3e-3 - 1) < 0.05


def test_od18_1_a_full_sweep_of_pickup_is_not_told_to_sweep_wider(app, monkeypatch):
    """Pickup over the default 10 Hz-200 kHz: no advice to sweep what was swept."""
    _pickup(monkeypatch, 140e-12, 2.5e-12)
    t = _run(app, _optm())
    assert "No signal on CH2 from the secondary" in t.status.text()
    assert "10 Hz-200 kHz" not in t.status.text() + t.summary.text(), t.status.text()


def test_od18_1_hum_on_a_few_points_is_no_winding():
    """Pickup through 0.5 pF at 0.5 V pk with 130 µV of hum leaking into the points below 45
    Hz, 20-40 × CH2's noise: a winding explains less than half of that misfit, but for one
    random pattern in ten at most. It explains that of a shorted turn."""
    f = np.geomspace(10, 200e3, 27)
    w = 2j * math.pi * f
    near = np.array([bt.near_mains(x, 20 / x, 50.0) for x in f], bool)
    pick = w * 0.5e-12 / (1e-6 + w * 100e-12)
    missed = []
    for i in range(30):
        rng = np.random.default_rng(i)
        v = 0.5 * pick + 3e-6 * (rng.standard_normal(27) + 1j * rng.standard_normal(27))
        v = v + 130e-6 * (f < 45) * np.exp(2j * np.pi * rng.uniform(0, 1, 27))
        v2, live = np.abs(v), np.abs(v) >= 0.5 * bt.opt_h_min(470.0)
        ok = live | (v2 >= bt.OPT_PICKUP_VPK)
        if bt.opt_pickup(f[ok], 2 * v[ok], near[ok], 1.0, v2[ok], live[ok]) is None:
            missed.append(i)
    assert len(missed) <= 3, missed
    noise = 0.005 * (rng.standard_normal(27) + 1j * rng.standard_normal(27))
    z = om.z_secondary(f, SHORTED) * (1 + noise)
    assert om.series_f(f, z, np.full(27, 0.005)) > 10 * bt.OPT_PICKUP_SERIES_F


def test_od18_1_the_result_box_fit_is_not_weighted():
    """guard: the weights are series_f's alone. The model of a noisy sweep is the one of
    before the weights to a millionth."""
    f = np.geomspace(10, 200e3, 53)
    rng = np.random.default_rng(1)
    z = om.z_secondary(f, om.SIM) * (1 + 0.01 * rng.standard_normal(53))
    res = om.fit(f, z)
    for k, v in dict(rw=0.5388849116, ll=1.9203049609e-05, lm=0.0400392024362,
                     c=6.50242184669e-07, rc=475.846496735).items():
        assert res["p"][k] == pytest.approx(v, rel=1e-6), k


# ------------------------------------------------------------------------ OD18-2
@pytest.mark.parametrize("probe,cin,bar", [(1, 140e-12, 1.06), (10, 90e-12, 1.03),
                                           (10, 14e-12, 1.06)])
def test_od18_2_pickup_just_above_the_bar_is_no_signal(app, monkeypatch, probe, cin, bar):
    """Default settings, the flat part at 1.03-1.06 × the 1 % bar (140 pF on a 1:1 lead:
    1.5 pF to the generator lead): 'Done', Lp 94 mH and a shorted turn, whatever the noise."""
    h = 0.01 * bar
    _pickup(monkeypatch, cin, cin * h / (1 - h), probe, seed=1)
    t = _run(app, _optm(ppd=6, probes=(1, probe)))
    try:
        st = _refused(t)
        fc, k = re.search(r"rises up to about ([\d.]+) (k?)Hz", st).groups()
        assert float(fc) * (1e3 if k else 1) == pytest.approx(
            1 / (2 * math.pi * 1e6 * probe * cin), rel=0.1), st
    finally:
        t.close()


@pytest.mark.parametrize("p,rs", [(dict(om.SIM, rc=20.0), 100.0), (dict(om.SIM), 100e3)])
def test_od18_2_a_secondary_partly_below_the_bar_gets_its_model(app, monkeypatch, p, rs):
    """guard: a shorted turn through 100 Ω and a sound secondary through 100 kΩ, both with
    points below the bar that are judged now, are no pickup."""
    _secondary(monkeypatch, p, 1e6, 100e-12, seed=2)
    t = _run(app, _optm(rs, ppd=6))
    try:
        assert t.status.text() == "Done", t.status.text()
        res = t._opt_fit()
        assert res["p"]["rc"] == pytest.approx(p["rc"], rel=0.1)
    finally:
        t.close()


# ------------------------------------------------------------------------ OD18-3
@pytest.mark.parametrize("amp", [0.5, 1.0])
def test_od18_3_where_the_ratio_limits_no_higher_level(app, monkeypatch, amp):
    """A sound secondary (Rc 108 Ω at the tip) through 100 kΩ reaches the 0.1 % bar at one
    frequency at any level: 'Raise the generator level (now 1 V pk)', the mode's limit."""
    _secondary(monkeypatch, dict(rw=0.5, ll=19e-6, lm=16e-3, c=2.2e-6, rc=108.0), 1e6, 100e-12,
               seed=7)
    t = _run(app, _optm(100e3, ppd=6, amp=amp))
    try:
        st = _refused(t, "Too little signal on CH2")
        for text in (st, t._opt_fit()):
            assert "smaller series resistor" in text, text
            assert "raise the generator" not in text.lower(), text
            assert "probe tip" not in text, text
    finally:
        t.close()


@pytest.mark.parametrize("cin,seed", [(90e-12, 0), (90e-12, 3), (14e-12, 4)])
def test_od18_3_pickup_at_the_bar_names_the_probe_tip(app, monkeypatch, cin, seed):
    """A ×10 tip off the secondary, the flat part at 0.99 × the bar: one or two noisy points
    pass and follow the generator, 'Too little signal … Raise the generator level'."""
    h = 0.0099
    _pickup(monkeypatch, cin, cin * h / (1 - h), 10, seed)
    t = _run(app, _optm(probes=(1, 10)))
    try:
        st = _refused(t, "")
        assert "probe tip" in st and "probe tip" in t._opt_fit(), st
        assert "Raise the generator level" not in st, st
    finally:
        t.close()


def test_od18_3_pickup_too_weak_to_judge_names_the_probe_tip(app, monkeypatch):
    """The same at 0.07 V pk through 1 kΩ, its rise too close to CH2's noise to be judged:
    'Too little signal', but CH2 / CH1 is flat and in phase up to the top, which a secondary
    near its peak is not."""
    _pickup(monkeypatch, 72e-12, 72e-12 * 0.01, 10, seed=2)
    t = _run(app, _optm(1e3, ppd=6, amp=0.07, f0="20", f1="20k", probes=(1, 10)))
    try:
        st = _refused(t, "Too little signal on CH2")
        assert re.search(r"CH2 / CH1 is the same from [\d.]+ k?Hz up", st), st
        assert "Check the tip" in st or "check the tip" in st, st
        assert "probe tip" in t._opt_fit()
        assert "Raise the generator level" not in st, st
    finally:
        t.close()


# ------------------------------------------------------------------------ OD18-4
def _at_point(t, n, act):
    """act() when sweep point n is measured."""
    seen = []

    def point(p):
        seen.append(p)
        if len(seen) == n:
            act()
    start = bt.SweepWorker.start

    def hooked(self, *a):
        self.point.connect(point, bt.Qt.DirectConnection)
        start(self, *a)
    return hooked


@pytest.mark.parametrize("n", [20, 27])
def test_od18_4_stop_during_the_sweep_leaves_no_model(app, monkeypatch, n):
    """A 1:1 lead off the secondary, 2.5 pF to the generator lead, Stop at sweep point 20 or
    at the last one: 'Stopped' with a green model, a shorted turn, and a Zs for the Feedback
    loop. No model now; the points stay on screen and go to the CSV with the reason."""
    _pickup(monkeypatch, 140e-12, 2.5e-12)
    t = _optm(ppd=6)
    monkeypatch.setattr(bt.SweepWorker, "start",
                        _at_point(t, n, lambda: t.worker.stop()))
    _run(app, t)
    try:
        assert t.status.text() == "Stopped", t.status.text()
        res = t._opt_fit()
        assert isinstance(res, str) and "stopped before the re-reads" in res, res
        assert "No model" in t.summary.text()
        zs, why = t.opt_zs([1e3], simulate=True)
        assert zs is None and "stopped before the re-reads" in why, why
        assert len(t.points[bt.OPTM]) == n
        assert ["# no model", res] in t._opt_csv_notes()
    finally:
        t.close()


def test_od18_4_an_instrument_error_in_the_rereads_leaves_no_model(app, monkeypatch):
    """The HS3 unplugged at the second re-read of a sound secondary: the error is shown, and
    the model it left is gone, for the reason that applies."""
    _secondary(monkeypatch, dict(om.SIM), 1e6, 100e-12)
    reread, n = bt.SweepWorker._optm_reread, []

    def broken(self, dev, *a, **k):
        n.append(1)
        if len(n) == 2:
            raise OSError("USB device removed")
        return reread(self, dev, *a, **k)
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", broken)
    t = _run(app, _optm(ppd=6))
    try:
        assert "USB device removed" in t.status.text()
        res = t._opt_fit()
        assert isinstance(res, str) and "stopped before the re-reads" in res, res
        assert t.opt_zs([1e3], simulate=True)[0] is None
    finally:
        t.close()


def test_od18_4_a_finished_sweep_keeps_its_model(app, monkeypatch):
    """guard: the vouched sweep has its model and Zs, also after a Start that was refused;
    the next sweep stopped has none, and the run after that one again."""
    _secondary(monkeypatch, dict(om.SIM), 1e6, 100e-12)
    t = _run(app, _optm(ppd=6))
    try:
        assert t.status.text() == "Done" and isinstance(t._opt_fit(), dict)
        assert t.opt_zs([1e3], simulate=True)[0] is not None
        t.fstart.setText("nonsense")
        t.start()
        assert not t.is_running() and isinstance(t._opt_fit(), dict)
        t.fstart.setText("10")
        with monkeypatch.context() as m:
            m.setattr(bt.SweepWorker, "start", _at_point(t, 27, lambda: t.worker.stop()))
            _run(app, t)
        assert t.status.text() == "Stopped"
        _run(app, t)
        assert t.status.text() == "Done" and isinstance(t._opt_fit(), dict)
    finally:
        t.close()


def test_od18_4_the_other_modes_are_not_marked(app, monkeypatch):
    """guard: only the transformer model's run is marked while it is not vouched."""
    t = _optm(ppd=6)
    t.mode.setCurrentIndex(2)
    monkeypatch.setattr(bt.SweepWorker, "start", _at_point(t, 5, lambda: t.worker.stop()))
    _run(app, t)
    try:
        assert t.status.text() == "Stopped" and t.points[2]
        assert not getattr(t.run_cfg[2], "invalid", None)
    finally:
        t.close()


# ------------------------------------------------------------------------ OD18-5
def _spoil_rereads(monkeypatch, first, ch1):
    """From re-read first on, CH1 without a signal (ch1) or CH2 clipped."""
    reread, n = bt.SweepWorker._optm_reread, []

    def spoiled(self, dev, *a, **k):
        n.append(1)
        if len(n) == first:
            acquire = dev.acquire

            def bad(fs, m):
                fs, x1, x2 = acquire(fs, m)
                return (fs, 1e-6 * np.sin(np.arange(len(x1)) ** 2.0), x2) if ch1 else (
                    fs, x1, np.full_like(x2, 80.0))
            dev.acquire = bad
        return reread(self, dev, *a, **k)
    monkeypatch.setattr(bt.SweepWorker, "_optm_reread", spoiled)


@pytest.mark.parametrize("first", [1, 2])
def test_od18_5_ch1_lost_at_the_rereads_is_not_blamed_on_ch2(app, monkeypatch, first):
    """CH1's lead off from re-read 1 or 2 on a sound secondary: 'CH2 / CH1 changed by more
    than 30 % … Check the CH2 probe tip', or 'Raise the generator level'."""
    _secondary(monkeypatch, dict(om.SIM), 1e6, 100e-12)
    _spoil_rereads(monkeypatch, first, True)
    t = _run(app, _optm(100e3, ppd=6))
    try:
        st = _refused(t, bt.NO_CH1)
        for text in (st, t._opt_fit()):
            assert "generator → CH1 wiring" in text, text
            assert "probe tip" not in text and "30%" not in text, text
            assert "generator level" not in text, text
    finally:
        t.close()


def test_od18_5_clipped_rereads_are_named_as_such(app, monkeypatch):
    _secondary(monkeypatch, dict(om.SIM), 1e6, 100e-12)
    _spoil_rereads(monkeypatch, 2, False)
    t = _run(app, _optm(100e3, ppd=6))
    try:
        st = _refused(t, "clipped when read again")
        for text in (st, t._opt_fit()):
            assert "probe tip" not in text and "30%" not in text, text
    finally:
        t.close()


def test_od18_5_the_reason_is_ch2s_own_amplitude(app, monkeypatch):
    """The OD17-1 case, a dead CH2 with 9 mV of hum: CH2 / CH1 at 143.9 Hz agreed within 25 %
    at half the level while CH2 stayed at 903 µV; the message said CH2 / CH1 changed."""
    monkeypatch.setattr(bt.SimBalance, "transfer_h", lambda self, f: 0j)
    _noise(monkeypatch, 4, hum=9e-3)
    t = _run(app, _optm(100e3, ppd=6, amp=0.005))
    try:
        st = _refused(t, "No signal on CH2")
        m = re.search(r"143\.9 Hz \((?:re-read at 50% of the level: )?CH2 read ([\d.]+) "
                      r"µV pk at the HS3 input, where the generator's signal gives "
                      r"([\d.]+) µV\)", st)
        assert m, st
        assert float(m.group(1)) > 1.3 * float(m.group(2))
        assert "143.9" not in st.split("CH2 / CH1 changed")[0], st
        assert "not the secondary" in st and "Check the CH2 probe tip" in st
    finally:
        t.close()
