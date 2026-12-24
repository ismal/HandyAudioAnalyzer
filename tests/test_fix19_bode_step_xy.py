"""Nineteenth review (2026-12) fixes for Crosstalk, Output impedance, Square & stability, XY:

TS19-1  Crosstalk, Output impedance: a point on a mains harmonic is measured beside it. The
        generator and the mains both run on, so their phase difference there stays the same:
        the hum did not average out and read as crosstalk (up to 35 dB too high), without
        scatter to show it. The Simulate mode's hum runs on between the captures as well.
TS19-3  Square wave above 1 kHz with ringing through the half period: the level, overshoot,
        rise time and ringing came from the median of a plateau that still rang. It is fitted
        with its ringing; where that is not possible, a warning and no figures, and the level
        is the waveform's peak. Repair: that fit found ringing in an amplifier that is only
        slow, its level 15 … 20 % too low, and the output rose above the Output level and
        Max. output power by that much; and the power of a ringing square wave is that of its
        rms, not of its plateaus. Second check: at 20 kHz an oscillation in the MHz range
        spoilt the fitted period, the level read far too low and the output rose above it.
TS19-4  XY transfer: a crossover kink at 20 … 100 Hz, moved off zero by the output
        transformer's phase shift, read as 100 % gain around zero.
OD19-3  Step tab: 0.99996 V read "1e+03 mV"; Output impedance: 1 GΩ read "1e+03 MΩ".

"Guard" in a test's comment: passes on the program before the fixes too ("before the
repair": on the first version of the fixes).
Simulation and fake instruments only: nothing here opens the HS3, writes settings or files.
"""
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bode_hs3  # noqa: E402
import crosstalk_tab as ct  # noqa: E402
import impedance_tab as it  # noqa: E402
import settings_store  # noqa: E402
import step_analysis as sa  # noqa: E402
import step_tab as st  # noqa: E402
import xy_analysis as xa  # noqa: E402
import xy_tab  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    """No dialogs, and nothing written into the user's Documents."""
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(ct.QMessageBox, name, staticmethod(lambda *a, **k: None))


# --------------------------------------------------------------------------- #
# TS19-1
# --------------------------------------------------------------------------- #
class Clocked:
    """An instrument on one time axis: the generator and the mains run on between the captures,
    and the sample rate is on the HS3's grid. Its own code, not bode_hs3.Simulated."""
    rate_grid, should_stop, last_timeout = True, None, False
    H = hum = None                                     # H(f, load); hum: {k: (V, phase)}
    mains, resolution, gain, load = 50.02, 14, 20.0, None

    def __init__(self, *args):
        self.rng = np.random.default_rng(1)
        self.sample_rate_max = bode_hs3.HS3_FS_MAX[self.resolution]
        self.t, self.v, self.f, self.a = 12.3, [8, 8], 1e3, 0.0

    def ranges(self, ch):
        return [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]

    def set_range(self, ch, v):
        self.v[ch] = min(x for x in self.ranges(ch) if x >= v * 0.999)
        return self.v[ch]

    def set_generator_trigger(self, on):
        pass

    def set_trigger_timeout(self, s):
        pass

    def start_generator(self, f, a):
        self.f, self.a = f, a
        return f

    def set_frequency(self, f):
        self.f = f
        self.t += 0.05 + 5 / f
        return f

    def set_amplitude(self, a):
        self.a = a
        return a

    def close(self):
        self.a = 0.0

    def acquire(self, fs, n):
        g = self.sample_rate_max
        while g > fs * 1.000001:
            g /= 2
        self.t += self.rng.uniform(0.014, 0.026)
        t = self.t + np.arange(n) / g
        self.t += n / g
        h, w = self.H(self.f, self.load), 2 * np.pi * self.f * t
        hum = sum(v * np.sin(2 * np.pi * k * self.mains * t + p)
                  for k, (v, p) in self.hum.items())
        out = []
        for ch, x in enumerate((np.sin(w), abs(h) * np.sin(w + np.angle(h)) + hum
                                / max(self.gain * self.a, 1e-9))):
            x = self.gain * self.a * x + self.rng.normal(0, 2e-4, n)
            q = 2 * self.v[ch] / 2 ** self.resolution
            out.append(np.clip(np.round(x / q) * q, -self.v[ch], self.v[ch]))
        return g, out[0], out[1]


HUM = {1: (1e-3, 0.4), 2: (2e-3, 1.9), 3: (3e-4, 3.0), 4: (6e-4, 5.1), 5: (2e-4, 0.9),
       6: (4e-4, 2.2), 8: (2e-4, 4.4)}


def _cfg(freqs, **kw):
    c = dict(freqs=[float(f) for f in freqs], simulate=True, mode="transfer", mains=50.0,
             record_length=10000, periods=20, run=1, resolution=14, gen_limit=12.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _run(worker):
    pts, failed = [], []
    worker.point.connect(pts.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed, failed
    return pts


@pytest.mark.parametrize("mains, off, res", [(50.0, 0.02, 14), (50.0, -0.05, 12),
                                             (60.0, 0.05, 14)])
def test_ts19_1_hum_on_a_harmonic_is_not_crosstalk(app, monkeypatch, mains, off, res):
    def xt(f, load=None):
        return 1e-4 * 1j * f / 1e3 - 1e-4 / (1 + 1j * f / 30)        # -80 dB and less
    monkeypatch.setattr(Clocked, "H", staticmethod(xt))
    monkeypatch.setattr(Clocked, "hum", HUM)
    monkeypatch.setattr(Clocked, "mains", mains + off)
    monkeypatch.setattr(Clocked, "resolution", res)
    monkeypatch.setattr(ct, "SimCrosstalk", Clocked)
    now = [0.0]                                              # no waiting in real time
    monkeypatch.setattr(ct, "time", SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda t: now.__setitem__(0, now[0] + max(t, 1e-3))))
    asked = [30.0] + [k * mains for k in (1, 2, 4, 6)] + [1e3]
    pts = _run(ct.CrosstalkWorker(_cfg(asked, direction=0, power=1.0, max_power=20.0, load=8.0,
                                       averages=4, resolution=res, mains=mains)))
    assert len(pts) == len(asked)
    for f, p in zip(asked, pts):
        true = ct.db(xt(p["freq"]))
        if p["measured"]:
            assert p["db"] == pytest.approx(true, abs=1.0), f
        else:
            assert p["db"] > true - 0.5, f
    for f, p in zip(asked, pts):
        moved = f not in (30.0, 1e3)
        assert (p["asked"] == f and 1 < abs(p["freq"] - f) < 0.08 * f) if moved \
            else (p["asked"] is None and p["freq"] == f)


@pytest.mark.parametrize("method", [0, 1])
def test_ts19_1_hum_on_a_harmonic_is_not_output_impedance(app, monkeypatch, method):
    def z(f):
        return 0.1 + 2j * math.pi * f * 1e-6

    def h(f, load):
        return z(f) / (47 + z(f)) if method == 0 else load / (load + z(f))
    monkeypatch.setattr(Clocked, "H", staticmethod(h))
    monkeypatch.setattr(Clocked, "gain", 1.0)
    monkeypatch.setattr(Clocked, "hum", {k: (2 * v, p) for k, (v, p) in HUM.items()})
    monkeypatch.setattr(it, "SimInjection", Clocked)
    monkeypatch.setattr(it, "SimTwoLoad", Clocked)
    monkeypatch.setattr(it, "wait", lambda s, stop=None: None)
    r1, r2 = 8.0, 4.0
    asked = [30.0, 50.0, 100.0, 200.0, 300.0, 1e3]
    w = it.ZoutWorker(_cfg(asked, method=method, r1=r1, r2=r2, channel=0, rs=47.0, load=0.0,
                           amplitude=2.0 if method == 0 else 1.0, max_power=50.0, averages=2))
    monkeypatch.setattr(Clocked, "load", r1)                  # the worker sets R2 itself
    w.swap.connect(lambda a, b: w.proceed())
    pts = _run(w)
    assert len(pts) == len(asked)
    for f, p in zip(asked, pts):
        true = z(p["freq"])
        assert abs(p["zout"] - true) < (0.03 if method == 0 else 0.2) * abs(true)
        assert (p["freq"] == f) == (f in (30.0, 1e3))
        # one reading per average: no 8-fold average beside the mains any more
        assert p["captures"] <= (4 if method == 0 else 8)


@pytest.mark.parametrize("res", [12, 14, 16])
@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_ts19_1_points_kept_clear_of_the_harmonics(mains, res):
    dev = SimpleNamespace(sample_rate_max=bode_hs3.HS3_FS_MAX[res], rate_grid=True)
    c = SimpleNamespace(mains=mains, record_length=10000, periods=20)
    clear = lambda f, side=0: bode_hs3.clear_of_mains(dev, f, c, side)       # noqa: E731
    asked = np.geomspace(10, 2000, 1500)
    got = np.array([clear(f) for f in asked])
    assert np.all(np.diff(got) > -0.03)                       # a sweep stays in order
    assert np.all(got[asked > 800] == asked[asked > 800])
    for f in got[asked < 450]:
        record_bin = bode_hs3.point_rate(dev, f, c) / 10000
        d = abs(f - max(1, round(f / mains)) * mains)
        assert d > min(1.42 * record_bin, 0.499 * mains)
        assert clear(f) == pytest.approx(f, abs=0.03)         # once moved, it stays there
    assert np.max(np.abs(got / asked - 1)) < 0.08
    for k in (1, 2, 4):                                       # the ends of a sweep: outwards
        assert clear(k * mains, -1) < k * mains < clear(k * mains, 1)
    c.mains = 0
    assert clear(200.0) == 200.0


def test_ts19_1_simulated_hum_runs_on():
    # Simulate: at a mains harmonic the hum's phase stays the same from capture to capture, as
    # on the instrument; it was drawn anew for each one, and averaged out only there
    dev = bode_hs3.Simulated(noise=0.0, hum=10e-3, resolution=14, gain=0.01)
    dev.set_range(0, 2.0)
    dev.set_range(1, 2.0)
    dev.start_generator(100.0, 1.0)
    args = SimpleNamespace(mains=0.0, record_length=10000, periods=20, mode="transfer")
    rs = [bode_hs3.measure_point(dev, 100.0, args, [2.0, 2.0]) for _ in range(12)]
    err = np.array([10 ** (r["gain_db"] / 20) * np.exp(1j * np.radians(r["phase_deg"]))
                    for r in rs]) - dev.transfer_h(100.0)
    assert np.std(err) < 0.1 * abs(np.mean(err))
    assert 1e-3 < abs(np.mean(err)) < 20e-3


def test_ts19_1_bode_keeps_its_frequencies():
    # guard: Bode sweeps are matched with calibrations and references by frequency
    dev = bode_hs3.Simulated(noise=0.0, resolution=14)
    dev.start_generator(100.0, 1.0)
    seen = []
    acquire = dev.acquire
    dev.acquire = lambda fs, n: seen.append(dev.f) or acquire(fs, n)
    args = SimpleNamespace(mains=50.0, record_length=10000, periods=20, mode="transfer")
    bode_hs3.measure_point(dev, 100.0, args, [2.0, 2.0])
    assert set(seen) == {100.0} and len(seen) >= 8
    assert bode_hs3.hum_terms(300.0, 100e3, 10000, 50.0)[0] == [50.0 * k for k in range(1, 6)]


def test_ts19_1_result_names_the_frequency_used(app):
    tab = ct.CrosstalkTab()
    base = dict(dir=0, run=1, phase=0.0, measured=True, H=1e-4, se=1e-7, v1=4.0, gen_vpk=0.2,
                power=1.0, load=8.0, clip=False, captures=4)
    tab.data[0] = [dict(base, freq=193.05, asked=200.0, db=-80.0),
                   dict(base, freq=1e3, asked=None, db=-70.0)]
    tab._update_summary()
    assert "200 → 193" in tab.summary.text()
    tab.deleteLater()


# --------------------------------------------------------------------------- #
# TS19-3
# --------------------------------------------------------------------------- #
FS_MAX = {12: 10e6, 14: 3.125e6}


def _amp(f0, z):
    def h(f):
        u = np.asarray(f, float) / f0
        return 1 / (1 - u * u + 2j * z * u)
    return h


def _truth(f0, z):
    """(overshoot %, 10 … 90 % rise time, ringing frequency) of one step of _amp()."""
    wd = math.sqrt(1 - z * z)
    x = np.linspace(0, 4 * math.pi, 400001)
    y = 1 - np.exp(-z * x) * (np.cos(wd * x) + z / wd * np.sin(wd * x))
    t10, t90 = (x[np.argmax(y >= v)] / (2 * math.pi * f0) for v in (0.1, 0.9))
    return 100 * math.exp(-math.pi * z / wd), t90 - t10, f0 * wd


def _square(f, h, level=4.0, noise=1e-3, seed=1):
    """(record, rate) of a square wave of level V pk through h."""
    n = 131072
    _bits, fs = sa.square_capture(f, FS_MAX, n)
    x = level * sa.periodic_square(h, f, fs, n, 0.3 / f)
    x = x + np.random.default_rng(seed).normal(0, noise, n)
    q = 16 / 2 ** 12
    return np.round(x / q) * q, fs


def _measure(f, h, **kw):
    x, fs = _square(f, h, **kw)
    t0, p = sa.period_fit(sa.edges(x))
    y = sa.fold(x, t0, p, sa.fold_bins(p))
    return sa.square_metrics(y, p / fs), y, p / fs


RINGING = [(10e3, 25e3, 0.2), (10e3, 40e3, 0.1), (10e3, 24.4e3, 0.13), (10e3, 30e3, 0.35),
           (5e3, 16e3, 0.15), (5e3, 20e3, 0.12), (3e3, 15e3, 0.12)]


@pytest.mark.parametrize("f, f0, z", RINGING)
def test_ts19_3_ringing_through_the_half_period(f, f0, z):
    m, _y, _p = _measure(f, _amp(f0, z))
    os_, rise, ring = _truth(f0, z)
    assert not m.get("unsettled")
    for k in ("overshoot", "undershoot"):
        assert m[k] == pytest.approx(os_, abs=2.0)
    for k in ("rise", "fall"):
        assert m[k] == pytest.approx(rise, rel=0.05)
    assert m["ring_hz"] == pytest.approx(ring, rel=0.03)
    assert m["zeta"] == pytest.approx(z, abs=0.03)
    assert m["edge_pp"] / 2 == pytest.approx(4.0, rel=0.02)
    # and so the Output level, set from it (the median of the plateau was 0.5 … 1.5 of it)
    assert st.StepWorker._square_amp(*_square(f, _amp(f0, z))) == pytest.approx(4.0, rel=0.02)


def test_ts19_3_the_level_is_never_too_low():
    # the output is driven to the Output level by it: too low a reading is too high an output
    rng = np.random.default_rng(3)
    unsettled = 0
    for i in range(40):
        f0, z = np.exp(rng.uniform(np.log(15e3), np.log(60e3))), np.exp(
            rng.uniform(np.log(0.12), np.log(0.9)))
        m, y, _p = _measure(10e3, _amp(f0, z), seed=i)
        assert m["edge_pp"] / 2 > 0.95 * 4.0, (f0, z)
        if m.get("unsettled"):
            unsettled += 1
            assert m["edge_pp"] == pytest.approx(np.ptp(y))
            assert m["rise"] is None and m["ring_hz"] is None and math.isnan(m["overshoot"])
    assert 0 < unsettled < 20


def _step_result(m, y, period, f):
    return dict(run=1, mode=0, f=f, fs=10e6, bits=12, period=period, amp=0.2, gain=20.0,
                chans={0: dict(y=y, metrics=m, clip=False, range=8.0, no_signal=False)},
                gain_peak=20.0, round=1, load="8 Ω", dead=[])


def test_ts19_3_no_figures_from_a_plateau_that_has_not_settled(app):
    m, y, period = _measure(10e3, _amp(16.3e3, 0.12))
    assert m.get("unsettled")
    tab = st.StepTab()
    tab._draw_square(_step_result(m, y, period, 10e3))
    text = tab.summary.text()
    assert "not settled" in text and "1 kHz" in text and "overshoot –" in text
    # ringing that is fitted needs no warning: the figures are those of one step
    m, y, period = _measure(10e3, _amp(25e3, 0.25))
    assert m["ring_left"] > sa.RING_LEFT_WARN
    tab._draw_square(_step_result(m, y, period, 10e3))
    text = tab.summary.text()
    assert "⚠" not in text and "ringing 24.21 kHz" in text
    tab.deleteLater()


@pytest.mark.parametrize("f, f0, z", [(10e3, 8e3, 0.85), (10e3, 7e3, 1.0), (10e3, 9e3, 0.9),
                                      (5e3, 4e3, 1.0), (20e3, 16e3, 0.85)])
def test_ts19_3_slow_amplifier_is_not_ringing(f, f0, z):
    # repair: the level was 0.84 … 0.85 of what the output reaches, without a warning
    m, y, _p = _measure(f, _amp(f0, z))
    assert m["edge_pp"] >= 0.99 * np.ptp(y)
    assert m["unsettled"] and m["rise"] is None and m["ring_hz"] is None
    x, fs = _square(f, _amp(f0, z))
    assert st.StepWorker._square_amp(x, fs) >= 0.99 * np.ptp(y) / 2


@pytest.mark.parametrize("f, share", [(1100.0, 0.20), (1100.0, 0.25), (1500.0, 0.22),
                                      (2000.0, 0.25), (3000.0, 0.25)])
def test_ts19_3_slew_limited_edges(f, share):
    # repair: edges that take a fifth to a quarter of the period read 2 … 9 % low
    m, _y, _p = _measure(f, lambda fr: _amp(60e3, 0.6)(fr) * np.sinc(fr * share / f))
    assert not m["unsettled"] and m["ring_hz"] is None
    assert m["edge_pp"] / 2 == pytest.approx(4.0, rel=0.01)
    assert m["rise"] == pytest.approx(0.8 * share / f, rel=0.015)
    assert m["overshoot"] < 1.2


@pytest.mark.parametrize("f, f0, z, f_l", [(5e3, 25e3, 0.15, 1000.0), (3e3, 20e3, 0.2, 600.0),
                                           (5e3, 30e3, 0.3, 1200.0), (3e3, 25e3, 0.15, 900.0)])
def test_ts19_3_level_at_the_edge_with_an_lf_corner(f, f0, z, f_l):
    # repair: the droop was taken as a straight line, the level at the edge read 6 … 9 % low
    m, _y, _p = _measure(f, lambda fr: _amp(f0, z)(fr) * (1j * fr / (1j * fr + f_l)))
    at_edge = 4.0 * 2 / (1 + math.exp(-math.pi * f_l / f))
    assert m["edge_pp"] / 2 > 0.965 * at_edge


def _run_tab(app, monkeypatch, f, amps, channel, level, max_power, gen_limit=12.0,
             osc=(0.0, 0.0, 0.0)):
    """A square wave run of the Step tab, Simulate, with amps [(f0, ζ)] for CH1 and CH2:
    (tab, generator V pk, per channel the output's peak and rms, all of the last capture).
    osc: (V pk, share of the output, Hz) of an oscillation on the output; the peak and rms
    are without it."""
    seen = {"max": 0.0}

    class Sim(st.SimStep):
        CH = [dict(p, gain=20.0, vmax=200.0, f_l=3.0, osc=0.0, f0=f0, zeta=z)
              for p, (f0, z) in zip(st.SimStep.CH, amps)]

        def _channel(self, ch, fs, n, t0):
            y = super()._channel(ch, fs, n, t0)
            if self.kind == "Square":
                seen[ch] = (self.amp, float(np.ptp(y)) / 2, float(np.std(y)))
                seen["max"] = max(seen["max"], self.amp)
                v = osc[0] + osc[1] * 20.0 * self.amp
                if v:
                    y = y + v * np.sin(2 * np.pi * osc[2] * (t0 + np.arange(n) / fs))
            return y
    monkeypatch.setattr(st, "SimStep", Sim)
    monkeypatch.setattr(st.StepTab, "_limits", lambda self: (8.0, max_power, gen_limit))
    tab = st.StepTab()
    tab.simulate.setChecked(True)
    tab.mode.setCurrentIndex(0)
    tab.averages.setValue(1)
    tab.repeat.setChecked(False)
    tab.channel.setCurrentIndex(tab.channel.findText(channel))
    tab.freq.setCurrentText(f)
    tab.level.setValue(level)
    tab.start()
    assert tab.cfg.simulate
    end = time.monotonic() + 20
    # the last status line comes after the worker has ended
    while time.monotonic() < end and not tab.status.text().startswith("Done"):
        app.processEvents()
        time.sleep(0.005)
    assert tab.status.text().startswith("Done"), tab.status.text()
    tab.gen_max = seen["max"]
    return tab, seen[0][0], [seen[ch][1:] for ch in (0, 1)]


def test_ts19_3_slow_amplifier_is_not_driven_above_the_level(app, monkeypatch):
    # repair: 8 kHz, ζ 0.85 at 10 kHz: the output reached 2.34 V pk for 2 V set
    tab, _gen, out = _run_tab(app, monkeypatch, "10k", [(8e3, 0.85)] * 2, "CH2", 2.0, 15.0)
    assert 0.95 * 2.0 < out[1][0] < 1.02 * 2.0
    assert "not settled" in tab.summary.text()
    tab.deleteLater()


@pytest.mark.parametrize("amps", [[(8e3, 0.85), (8e3, 0.85)], [(8e3, 1.0), (8.5e3, 0.9)]])
def test_ts19_3_slow_amplifier_stays_within_max_output_power(app, monkeypatch, amps):
    # repair: 6.7 … 7.0 W for a limit of 5 W
    tab, _gen, out = _run_tab(app, monkeypatch, "10k", amps, "CH1 + CH2", 20.0, 5.0)
    peak = max(p for p, _rms in out)
    assert 0.9 * 5.0 < peak ** 2 / 8.0 < 1.04 * 5.0
    tab.deleteLater()


@pytest.mark.parametrize("f0, z", [(30e3, 0.1), (25e3, 0.2), (45e3, 0.2)])
def test_ts19_3_power_of_a_ringing_square_wave(app, monkeypatch, f0, z):
    # repair: the plateaus at 5 W, but 6.3 … 16 W with the ringing's own power
    tab, gen, out = _run_tab(app, monkeypatch, "10k", [(f0, z)] * 2, "CH1 + CH2", 20.0, 5.0)
    assert max(rms for _p, rms in out) ** 2 / 8.0 == pytest.approx(5.0, rel=0.04)
    assert "Max. output power" in tab.status.text()
    # and the level shown is the plateau's
    m = tab.result["chans"][0]["metrics"]
    assert m["edge_pp"] / 2 == pytest.approx(20.0 * gen, rel=0.02)
    tab.deleteLater()


def test_ts19_3_ringing_amplifier_below_the_power_limit_keeps_its_level(app, monkeypatch):
    # guard (before the repair): the ringing's power lowers the output at the limit only
    tab, gen, _out = _run_tab(app, monkeypatch, "10k", [(25e3, 0.2)] * 2, "CH2", 2.0, 15.0)
    assert 20.0 * gen == pytest.approx(2.0, rel=0.02)
    assert "Max. output power" not in tab.status.text()
    tab.deleteLater()


def test_ts19_3_generator_limit_and_ringing_give_one_output(app, monkeypatch):
    # second check: "output 2 V pk instead of 3.49 V pk; output 3.49 V pk instead of 6.3 V pk"
    tab, gen, _out = _run_tab(app, monkeypatch, "10k", [(30e3, 0.1)] * 2, "CH1 + CH2", 6.3,
                              5.0, gen_limit=0.1)
    assert gen == pytest.approx(0.1)
    s = tab.status.text()
    assert s.count("instead of") == 1 and "generator limit: output 2 V pk" in s \
        and "instead of 6.3 V pk" in s, s
    tab.deleteLater()


def test_ts19_3_generator_limit_names_the_level_set(app, monkeypatch):
    # final check: "output 4 V pk instead of 6.06 V pk" for 6.32 V pk set (the ringing's share
    # of 0.96 lowered it a little too)
    tab, gen, _out = _run_tab(app, monkeypatch, "10k", [(30e3, 0.4)] * 2, "CH1 + CH2", 6.3,
                              5.0, gen_limit=0.2)
    assert gen == pytest.approx(0.2) and tab.status.text().count("instead of") == 1
    assert "output 4 V pk instead of 6.3 V pk" in tab.status.text()
    tab.deleteLater()


def _clipped_ringing(level):
    """2648 Hz through 14.8 kHz ζ 0.12, its overshoot clipped softly at 12 V."""
    f, n = 2648.0, 131072
    _bits, fs = sa.square_capture(f, FS_MAX, n)
    x = 12.0 * np.tanh(level * sa.periodic_square(_amp(14.8e3, 0.12), f, fs, n, 0.0) / 12.0)
    return x + np.random.default_rng(1).normal(0, 1e-3, n), fs, f


def test_ts19_3_clipped_overshoot_is_no_power():
    # final check: "The output reached 10.9 V pk (14.7 W …)" at a true 6 W
    x, fs, f = _clipped_ringing(7.59)
    w = st.StepWorker(SimpleNamespace(channels=[0], load=8.0))
    w._dead = []
    true = np.std(x) ** 2 / 8.0
    assert st.StepWorker._square_amp(x, fs, f) ** 2 / 8.0 > 1.2 * true
    w._check_square_power([x, x], fs, 1.02 * true, f)
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._check_square_power([x, x], fs, true / 1.2, f)


@pytest.mark.parametrize("f", [1e3, 5e3, 10e3])
def test_ts19_3_open_input_is_read(f):
    """An open HS3 input beside a good channel: noise and hum, no square wave. The first
    version of the period from the generator ended 1 run in 30 with 'SVD did not converge' or
    'argmax of an empty sequence'."""
    n = 131072
    _bits, fs = sa.square_capture(f, FS_MAX, n)
    rng, t = np.random.default_rng(19), np.arange(n) / fs
    for _ in range(60):
        x = rng.normal(0, 10 ** rng.uniform(-4, -3.3), n) + 10 ** rng.uniform(-4, -2.3) \
            * np.sin(2 * np.pi * 50.01 * t + rng.uniform(0, 2 * np.pi))
        q = 0.4 / 2 ** 12
        x = np.round(x / q) * q
        mid, pk, _ = st.StepWorker._square_readings(x, fs, f)
        assert 0 <= pk < 0.05 and (mid is None or np.isfinite(mid))
        assert np.isfinite(st.StepWorker._square_rms(x, fs, f))
    assert sa.period_fit(np.array([100.0, 120.0]), 1000.0) == pytest.approx((100.0, 20.0))


@pytest.mark.parametrize("osc", [(0.1, 0.0, 1.25e6), (0.4, 0.0, 0.93e6), (0.0, 0.05, 1.713e6),
                                 (0.0, 0.05, 0.71e6)])
def test_ts19_3_oscillation_does_not_raise_the_level(app, monkeypatch, osc):
    # second check: 20 kHz, 2 V pk set: 2 … 66 V pk before the review, 2 … 78 V pk after
    # the first repair, for an amplifier that could deliver it
    tab, _gen, _out = _run_tab(app, monkeypatch, "20k", [(60e3, 0.6)] * 2, "CH1 + CH2", 2.0,
                               5.0, osc=osc)
    assert 0.8 * 2.0 < 20.0 * tab.gen_max < 1.05 * 2.0
    tab.deleteLater()


@pytest.mark.parametrize("f, amp", [(20e3, 0.05), (20e3, 0.2), (10e3, 0.2)])
def test_ts19_3_period_from_the_generator(f, amp):
    """The level of a square wave with an oscillation on it, 40 frequencies each."""
    rng = np.random.default_rng(19)
    x, fs = _square(f, _amp(60e3, 0.6), level=2.0)
    t = np.arange(len(x)) / fs
    low = [fo for fo in rng.uniform(0.3e6, 3e6, 40)
           if st.StepWorker._square_amp(x + 2.0 * amp * np.sin(2 * np.pi * fo * t), fs, f)
           < 0.95 * 2.0]
    assert not low, low


@pytest.mark.parametrize("f, f0, z", [(1e3, 60e3, 0.4), (1e3, 25e3, 0.3), (5e3, 80e3, 0.5),
                                      (10e3, 90e3, 0.4), (10e3, 120e3, 0.25),
                                      (10e3, 150e3, 0.8)])
def test_ts19_3_healthy_amplifier_without_a_warning(app, f, f0, z):
    # guard: ringing that decays within the half period reads as before
    m, y, period = _measure(f, _amp(f0, z))
    os_, rise, _ring = _truth(f0, z)
    assert not m.get("unsettled")
    assert m["overshoot"] == pytest.approx(os_, abs=1.5)
    assert m["rise"] == pytest.approx(rise, rel=0.08)
    assert m["edge_pp"] / 2 == pytest.approx(4.0, rel=0.01)
    tab = st.StepTab()
    tab._draw_square(_step_result(m, y, period, f))
    assert "⚠" not in tab.summary.text()
    tab.deleteLater()


# --------------------------------------------------------------------------- #
# TS19-4
# --------------------------------------------------------------------------- #
def _xy(f, curve, f_l=5.0, noise=1e-3, pk=4.0, seed=2):
    """transfer() of an output stage curve(v / pk) behind a transformer with a corner f_l."""
    m, n = 8192, 131072
    y = np.fft.rfft(pk * curve(np.sin(2 * np.pi * np.arange(m) / m)))
    fr = np.arange(len(y)) * f
    y = np.fft.irfft(y * (1j * fr / (1j * fr + f_l)), m)
    fs = min(3.125e6, n * f / 20)
    turn = np.arange(n) * f / fs % 1
    rng = np.random.default_rng(seed)
    out = np.interp(turn * m, np.arange(m + 1), np.r_[y, y[0]]) + rng.normal(0, noise, n)
    inp = 0.2 * np.sin(2 * np.pi * turn) + rng.normal(0, 1e-4, n)
    bins = xa.bins_for(fs, f)
    return xa.transfer(xa.fold(inp, fs, f, bins), xa.fold(out, fs, f, bins))


def _kinked(x):
    return x - 0.35 * 0.04 * np.tanh(x / 0.04)              # gain 65 % over ±4 % of the peak


@pytest.mark.parametrize("f", [40.0, 50.0, 100.0, 200.0, 1000.0])
def test_ts19_4_kink_moved_off_zero_by_the_transformer(f):
    # 200 Hz, 1 kHz: guard
    d = xa.metrics(_xy(f, _kinked))
    assert d["kink"] and d["g_zero"] < 0.85


def test_ts19_4_a_kink_is_not_taken_for_noise():
    """Its own bend counted as noise and raised the gain near zero by 0.8 %: Simulate's CH1
    at 6 W, 93.5 %, read 94.2 % (95.0 % in the tab, no longer marked)."""
    f, fs, n = 1e3, 1e6, 131072
    x = math.sqrt(16 * 6.0) / 20 * np.sin(2 * np.pi * f * np.arange(n) / fs)
    y = xy_tab.SimXY.amplifier(x, 0) + np.random.default_rng(1).normal(0, 2e-3, n)
    t = xa.transfer(None, xa.fold(y, fs, f, xa.bins_for(fs, f)), True)
    m = xa.metrics(t)
    assert m["kink"] and m["g_zero"] == pytest.approx(0.935, abs=0.003)


@pytest.mark.parametrize("f", [20.0, 50.0, 100.0, 1000.0])
@pytest.mark.parametrize("h2", [0.0, 0.08, 0.16])
def test_ts19_4_second_harmonic_is_no_kink(f, h2):
    # guard: a single-ended stage's gain rises steadily through zero (HD2 0, 4 and 8 %)
    for noise in (1e-3, 0.05):
        d = xa.metrics(_xy(f, lambda x: x + h2 * x * x, noise=noise))
        assert not d["kink"] and d["g_zero"] == pytest.approx(1.0, abs=0.05)


def test_ts19_4_caution_below_200_hz(app):
    tab = xy_tab.XYTab()
    for f, curve, told in ((50.0, np.array, True), (1000.0, np.array, False),
                           (50.0, _kinked, False)):
        d = xa.metrics(_xy(f, curve))
        tab._summary(dict(mode=1, f=f, power=1.0, round=1,
                          chans={0: dict(m=dict(d, peak_pos=4.0, peak_neg=-4.0), clip=False)}))
        assert ("can hide" in tab.summary.text()) == told
        assert ("crossover kink" in tab.summary.text()) == d["kink"]
    tab.deleteLater()


def test_ts19_4_a_kink_below_30_hz_is_uncertain(app):
    # repair: a kink flagged at 20 or 25 Hz was given without the caution
    tab = xy_tab.XYTab()
    for f, curve, told in ((20.0, _kinked, True), (25.0, _kinked, True),
                           (30.0, _kinked, False), (1000.0, _kinked, False), (20.0, np.array, False)):
        d = dict(xa.metrics(_xy(50.0, curve)), peak_pos=4.0, peak_neg=-4.0)
        tab._summary(dict(mode=1, f=f, power=1.0, round=1, chans={0: dict(m=d, clip=False)}))
        text = tab.summary.text()
        assert ("kink is uncertain" in text) == told and ("400 Hz" in text) == (f < 30)
    tab.deleteLater()


# --------------------------------------------------------------------------- #
# OD19-3
# --------------------------------------------------------------------------- #
def test_od19_3_ohms_from_the_rounded_value():
    # repair; None and an infinite value: guard
    assert [it.fmt_ohm(z) for z in (0.9995 - 1e-13, 0.99996, 0.0999, 999.96, 47e3, 999.7e3,
                                    999.6e6, 2.5e9, 0.0, None, math.inf)] \
        == ["999 mΩ", "1 Ω", "99.9 mΩ", "1 kΩ", "47 kΩ", "1 MΩ", "1000 MΩ", "2500 MΩ", "0 mΩ",
            "open", "open"]


def test_od19_3_unit_from_the_rounded_value():
    assert [st.fmt_v(v) for v in (0.99996, -0.99996, 0.9994, 0.05, 1.0, 12.34, 0)] \
        == ["1 V", "-1 V", "999 mV", "50 mV", "1 V", "12.3 V", "0 mV"]
    assert [st.fmt_t(s) for s in (0.99996, 999.96e-6, 999.4e-6, 5.5e-6, 2.0, None)] \
        == ["1 s", "1 ms", "999 µs", "5.5 µs", "2 s", "–"]
