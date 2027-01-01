"""Eighteenth review findings for the Feedback loop tab (FL18-1 … FL18-6, XC18-1 … XC18-3).

Two questions decide whether a reading is kept, each answered at half the level: is there more
in CH2 than the generator's signal (distortion falls with the level; hum, noise and an
oscillation keep their volts), and is CH2 connected to something the generator drives (an
output falls and rises with the level, hum on a floating tip does not).

Simulation only: nothing here opens the HS3. Qt offscreen; no settings are read or written.
"""
import cmath
import gc
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication                           # noqa: E402

import loop_gain as lg                                               # noqa: E402
import loop_tab                                                      # noqa: E402

RMS = math.sqrt(2)
SIM = loop_tab.SimLoop                  # (run() patches loop_tab's)
OPEN, SERIES, FOOT = loop_tab.OPEN_W, loop_tab.SERIES_W, loop_tab.FOOT_W


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(loop_tab, "SIM_SETTLE", 0.0)
    yield
    gc.collect()


def make_dev(sc):
    """A SimLoop with more at CH2. sc: osc(n) → (V rms, Hz) added from capture n; tones / tip
    [(Hz, V pk)] at CH2 with its lead on / off, at a random common phase per capture; bb: noise
    (V rms) at CH2; im: hum modulating the output; hook(dev, n) before each capture;
    tipgain(n): factor on the tip's hum; xtalk: of the generator into the floating tip;
    slow(t): added to the output, t a running clock; rf: (V rms, Hz) at CH2, the generator on
    or off."""
    class Dev(SIM):
        log = []            # (f, true output V pk, lead off, V rms of the oscillation)

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.g = np.random.default_rng(sc.get("seed", 1))
            self.n = 0
            self.clock = 0.0
            Dev.log = []

        def acquire(self, fs, n):
            on = self.running and self.amp > 0
            if on:
                self.n += 1
                if sc.get("hook"):
                    sc["hook"](self, self.n)
            fs, x1, x2 = super().acquire(fs, n)
            t = np.arange(n) / fs
            drive = self.amp * self.kdiv() if on else 0.0
            ov = 0.0
            if on and sc.get("osc"):
                ov, fo = sc["osc"](self.n)
                x2 = x2 + ov * RMS * np.sin(2 * np.pi * fo * t + self.g.uniform(0, 6.28))
            if sc.get("im"):
                x2 = x2 * (1 + sc["im"]
                           * np.cos(2 * np.pi * 100.0 * t + self.g.uniform(0, 6.28)))
            if sc.get("slow"):
                x2 = x2 + sc["slow"](self.clock + t)
            self.clock += t[-1] + 0.1 + (5.0 / self.f if on else 0.0)
            if sc.get("rf"):
                x2 = x2 + sc["rf"][0] * RMS * np.sin(2 * np.pi * sc["rf"][1] * t
                                                     + self.g.uniform(0, 6.28))
            if self.dead_ch2:
                tones = sc.get("tip", ())
                gain = sc["tipgain"](self.n) if sc.get("tipgain") else 1.0
                x2 = x2 + sc.get("xtalk", 0.0) * drive * np.cos(2 * np.pi * self.f * t)
            else:
                tones, gain = sc.get("tones", ()), 1.0
                x2 = x2 + self.g.normal(0, sc.get("bb", 0.0), n)
            t0 = self.g.uniform(0, 1)
            for k, (hz, v) in enumerate(tones):
                x2 = x2 + gain * v * np.cos(2 * np.pi * hz * (t + t0) + 1.7 * k)
            if on:
                out = min(drive * abs(self.response(self.f)[1]), self.model.vy_clip)
                Dev.log.append((self.f, out, bool(self.dead_ch2), ov))
            r = self.rng_v[1]
            x2 = np.clip(x2, -r, r)
            self.last = (fs, x1, x2)
            if self.caps is not None:
                self.caps[-1] = (fs, x2)
            return self.last
    return Dev


def run(monkeypatch, target=0.3, wiring=OPEN, fstart=20.0, fstop=20e3, ppd=6, mains=50.0,
        vy_max=2.0, trim=None, passes=3, model=None, noise=3e-4, **sc):
    """A sweep (trim: a live trim at these frequencies, from the model's true T) in this
    thread: a namespace with the status, points, messages, log of true outputs and the
    worker."""
    dev = make_dev(sc)
    monkeypatch.setattr(loop_tab, "SimLoop", dev)
    m = lg.LoopModel(**(model or {}))
    first, up, down = loop_tab.sweep_grid(fstart, fstop, ppd)
    c = SimpleNamespace(
        trim=trim is not None, first=first, up=up, down=down, simulate=True, wiring=wiring,
        vy_target_pk=target * RMS, vy_max_rms=vy_max, vx_max=1.0, gen_limit=12.0,
        max_power=15.0, r_power=8.0, load_r=8.0, load_c=0.0, mains=mains, probes=None,
        fstart=fstart, fstop=fstop, rk=m.rk, rfb=m.rfb, cfb=m.cfb, model=m,
        sim_faults=dict(noise=noise))
    c.vy_cap_pk = loop_tab.vy_cap_pk(c)
    if trim is not None:
        f = np.geomspace(20.0, 2e6, 400)
        c.trim_freqs, c.level_f = list(trim), f
        c.level_T = m.measured_t(f) if wiring == OPEN else m.series_t(f)
        c.sweep_f, c.sweep_T = c.level_f, c.level_T
    w = loop_tab.LoopWorker(c)
    pts, msgs, fail, trims = [], [], [], []
    w.point.connect(pts.append)
    w.status.connect(msgs.append)
    w.failed.connect(fail.append)

    def one_pass(d):
        trims.append(d)
        pts.extend(d["points"])
        if len(trims) >= passes:
            w.stop()
    w.trim_pass.connect(one_pass)
    w.run()                                    # in this thread
    return SimpleNamespace(st="Error: " + fail[0] if fail else msgs[-1], pts=pts, msgs=msgs,
                           log=dev.log, w=w, cfg=c, trims=trims, model=m)


def from_capture(n0, v, f=1.3e6):
    return lambda n: (v if n > n0 else 0.0, f)


def after(r):
    """Captures made while the oscillation was there."""
    return sum(1 for row in r.log if row[3] > 0)


def unwatched(r):
    """The largest true output with CH2's lead off, in Vy targets."""
    return max([row[1] for row in r.log if row[2]], default=0.0) / r.cfg.vy_target_pk


def near(r, f, tol=0.01):
    return [p for p in r.pts if abs(p["freq_hz"] / f - 1) < tol]


def off_below(f_off):
    """The lead comes off on the way down at f_off (after the sweep up) and stays off."""
    st = dict(down=False, off=False)

    def hook(dev, n):
        st["down"] = st["down"] or (dev.f < 990.0 and n > 3)
        st["off"] = st["off"] or (st["down"] and dev.f <= f_off)
        dev.dead_ch2 = st["off"]
    return hook


def unrest(v, seed):
    """An output that wanders with the mains voltage: v V rms, 1/f, 0.05-8 Hz."""
    g = np.random.default_rng(seed)
    f, ph = np.geomspace(0.05, 8.0, 40), g.uniform(0, 2 * np.pi, 40)

    def x(t):
        return v * RMS / math.sqrt(len(f)) * sum(
            np.cos(2 * np.pi * fk * t + p) for fk, p in zip(f, ph))
    return x


TRIM_F = np.geomspace(20e3, 1e6, 8)


# --------------------------------------------------------------------------- (1) the residual
@pytest.mark.parametrize("target, lev, wiring", [
    (0.1, 0.05, OPEN), (0.05, 0.03, OPEN), (0.05, 0.08, SERIES), (0.02, 0.03, FOOT),
    (0.3, 0.02, OPEN), (1.0, 0.03, SERIES)])
def test_fl18_1_an_oscillation_in_a_sweep_stops_it(monkeypatch, target, lev, wiring):
    """An oscillation from capture 12 on, at any target and also as a small share of the output
    (20 mV of 0.3 V rms, 30 mV of 1 V rms). The sweep ended Done: the reading lowered three
    times was below 20 mV pk, where the residual was not looked at, and a share below 10 % was
    never looked at."""
    r = run(monkeypatch, target, wiring, fstart=200.0, fstop=200e3,
            osc=from_capture(12, lev))
    assert "clipping or oscillating" in r.st and "Oscillation check" in r.st, r.st
    assert "did not fall" in r.st or "stays at any level" in r.st, r.st
    assert after(r) <= 6, after(r)


@pytest.mark.parametrize("target, lev, wiring", [
    (0.1, 0.05, OPEN), (0.05, 0.1, SERIES), (0.05, 1.0, OPEN), (1.0, 0.02, OPEN)])
def test_xc18_2_an_oscillation_in_a_live_trim_stops_it(monkeypatch, target, lev, wiring):
    """The same in a live trim, from its second pass on: it ran on until Stop with a normal PM
    and GM, or stopped for 'no valid T, check the probes'."""
    r = run(monkeypatch, target, wiring, trim=TRIM_F, osc=from_capture(10, lev))
    assert "clipping or oscillating" in r.st, r.st
    assert after(r) <= 12, after(r)


def test_xc18_2_the_live_trim_names_points_measured_below_the_target(monkeypatch):
    """An amplifier that clips at half the target: the live trim's status says how many points
    were measured below it, as the sweep's does."""
    r = run(monkeypatch, 0.3, trim=TRIM_F, passes=1, model=dict(vy_clip=0.21))
    low = [p for p in r.pts if p["low_dist"]]
    assert low, r.msgs
    done = [m for m in r.msgs if m.startswith("Live trim: pass 1 done")]
    assert done and f"{len(low)} point(s) measured below the target" in done[0], done


@pytest.mark.parametrize("lev", [0.3, 1.0, 3.0])
def test_fl18_3_a_large_oscillation_is_not_a_missing_signal(monkeypatch, lev):
    """0.1 V rms target, Vy max 2 V rms, 0.3 … 3 V rms of oscillation from capture 12 on: the
    lowered readings were 'no signal at CH2' and the sweep ended Done with 26 points left out,
    at 3 V rms above Vy max. Above Vy max it stops at the first reading that shows it."""
    r = run(monkeypatch, 0.1, fstart=200.0, fstop=200e3, osc=from_capture(12, lev))
    assert "clipping or oscillating" in r.st, r.st
    assert ("above the limit of 2 V rms" in r.st) == (lev > 2.0), r.st
    assert after(r) <= 8, after(r)              # some of them to find the range


@pytest.mark.parametrize("bb, wiring", [(2e-3, OPEN), (3e-3, OPEN), (2e-3, SERIES)])
def test_fl18_4_noise_at_a_band_end_is_not_clipping(monkeypatch, bb, wiring):
    """2-3 mV rms of noise at CH2, nothing clips: at the top of a sweep to 2 MHz, driven at Vx
    max, the output comes down to the noise. The run ends Done and no point says that the
    output clipped or distorted."""
    r = run(monkeypatch, 0.3, wiring, fstart=1000.0, fstop=2e6, ppd=6, bb=bb)
    assert r.st.startswith("Done"), r.st
    assert not any(p["low_dist"] for p in r.pts), [
        p["freq_hz"] for p in r.pts if p["low_dist"]]
    assert not any("clipped or distorted" in m for m in r.msgs)


def test_fl18_4_clipping_above_the_target_is_not_the_targets(monkeypatch):
    """An amplifier that clips at 2.1 × the target, read at more than that after a coarse step
    onto its resonance: lowered once and kept at 1.4 × the target, so it was not 'measured
    below the target'."""
    r = run(monkeypatch, 0.3, FOOT, fstart=120.0, fstop=100e3, ppd=3, mains=60.0, vy_max=3.0,
            model=dict(feedback_db=12.3, lf_poles=(8.7, 17.5, 155.0), f_res=115.8e3, q_res=4.8,
                       vy_clip=0.9))
    assert r.st.startswith("Done"), r.st
    lowered = [p for p in r.pts if p["relevels"] and p["freq_hz"] > 5e4]
    assert lowered and lowered[0]["vy_pk"] > r.cfg.vy_target_pk
    assert not any(p["low_dist"] for p in r.pts)


def test_fl18_4_guard_clipping_at_the_target_is_named(monkeypatch):
    """Guard (passes before and after): the output clips at 0.6 × the target from 1 kHz up to
    a point's own level, and the point measured lower carries low_dist."""
    state = {}

    def hook(dev, n):
        state.setdefault("clip", dev.model.vy_clip)
        dev.model.vy_clip = 0.25 if dev.f > 5e3 else state["clip"]
    r = run(monkeypatch, 0.3, fstart=1000.0, hook=hook)
    assert r.st.startswith("Done"), r.st
    low = [p for p in r.pts if p["low_dist"]]
    assert low and all(p["vy_pk"] < 0.25 and p["freq_hz"] > 5e3 for p in low)


def test_fl18_1_guard_intermodulation_with_hum_is_not_an_oscillation(monkeypatch):
    """Guard (passes before and after): hum that modulates a 1 V rms output by 4 % leaves lines
    100 Hz beside f as large as an oscillation worth naming (20 mV rms each), but they fall
    with the level: the sweep ends Done, every point at its own level."""
    r = run(monkeypatch, 1.0, fstart=200.0, ppd=3, vy_max=3.0, im=0.04)
    assert r.st.startswith("Done"), r.st
    assert not any(p["low_dist"] or p["dead_ch2"] for p in r.pts)
    assert all(p["vy_pk"] > 0.4 * RMS for p in r.pts if p["kind"] != "first")


@pytest.mark.parametrize("off", [0.0, 0.02, 0.05])
@pytest.mark.parametrize("wiring", [OPEN, SERIES])
def test_xc18_3_hum_stays_hum_with_the_mains_off_nominal(monkeypatch, off, wiring):
    """100 mV pk of 150 Hz and 40 mV pk of 350 Hz from mid-sweep on, 0.05 V rms target, the
    real mains 0.02 and 0.05 Hz off: hum, not clipping (at 68 Hz the verdict turned at 0.02 Hz;
    with the opened loop and exactly 50 Hz it was right before too)."""
    m = 50.0 + off

    def hook(dev, n):       # (n > 8 before FL19-1: the first point makes more captures now)
        sc["tones"] = [(3 * m, 0.10), (7 * m, 0.04)] if dev.f < 600.0 and n > 10 else []
    sc = dict(hook=hook, seed=3)
    r = run_shared(monkeypatch, sc, 0.05, wiring, fstart=60.0, fstop=2e3)
    assert "it is hum at CH2, not distortion" in r.st and "raise the Vy target" in r.st, r.st
    assert "Lower the Vy target" not in r.st


def run_shared(monkeypatch, sc, target, wiring, **k):
    """run() whose hook changes sc itself (tones that start mid-sweep)."""
    made = make_dev(sc)
    monkeypatch.setattr(sys.modules[__name__], "make_dev", lambda _sc: made)
    return run(monkeypatch, target, wiring, **k)


@pytest.mark.parametrize("off", [0.0, 0.04])
def test_xc18_3_rectifier_buzz_beyond_the_20th_harmonic_is_hum(monkeypatch, off):
    """Buzz at 100 Hz and its multiples up to 2.9 kHz, flat, from mid-sweep on: most of it is
    above the 20th harmonic, where only that of 50 Hz was looked for."""
    m = 100.0 + 2 * off

    def hook(dev, n):
        sc["tones"] = [(k * m, 0.012) for k in range(1, 30)] if dev.f < 700.0 and n > 8 else []
    sc = dict(hook=hook, seed=5)
    r = run_shared(monkeypatch, sc, 0.05, OPEN, fstart=60.0, fstop=2e3)
    assert "it is hum at CH2, not distortion" in r.st, r.st


@pytest.mark.parametrize("f, real", [(33.3, 50.03), (68.13, 49.97), (215.4, 50.05),
                                     (12.0, 59.95)])
def test_xc18_3_real_mains(f, real):
    """The mains frequency from one capture: within 1 mHz with 30 mV pk of hum beside a
    0.4 V pk output, and the nominal one where nothing but noise is there."""
    nominal = 50.0 if real < 55 else 60.0
    n, fs = 10000, f * 10000 / (10 if f < 20 else 20)
    t, g = np.arange(n) / fs, np.random.default_rng(1)
    x = 0.4 * np.cos(2 * np.pi * f * t + 1) + g.normal(0, 5e-4, n)
    hum = sum(0.03 / k * np.cos(2 * np.pi * k * real * t + k) for k in (1, 2, 3, 5))
    assert abs(loop_tab.real_mains(fs, x + hum, f, nominal) - real) < 1e-3
    assert (abs(loop_tab.real_mains(fs, x, f, nominal) - nominal)
            <= loop_tab.MAINS_TOL * nominal)


def test_fl18_1_residual_parts():
    """An oscillation is a line off the harmonics, noise is spread, buzz sits at the mains
    harmonics, a clipped sine's harmonics are none of them."""
    f, n, fs = 681.3, 10000, 681.3 * 500
    t, g = np.arange(n) / fs, np.random.default_rng(1)
    y = 0.1 * np.cos(2 * np.pi * f * t)

    def parts(x):
        return loop_tab.residual_parts(fs, x + g.normal(0, 1e-4, n), f, 50.0)
    p = parts(y + 0.05 * RMS * np.sin(2 * np.pi * 61234.5 * t))
    assert abs(p.line / 0.05 - 1) < 0.05 and p.mains < 0.005
    p = parts(y + g.normal(0, 0.01, n))
    assert abs(p.off / 0.01 - 1) < 0.1 and p.line < 0.25 * p.off
    p = parts(y + sum(0.01 * np.cos(2 * np.pi * 100.06 * k * t + k) for k in range(4, 25)))
    # (those within the spectrum's resolution of f's harmonics count as f's)
    assert p.mains > 0.8 * 0.01 * math.sqrt(21 / 2) and p.off < 0.05 * p.mains
    p = parts(np.clip(y, -0.05, 0.05))
    assert p.own > 0.01 and p.off < 1e-3 and p.mains < 1e-3


@pytest.mark.parametrize("clip", [0.09, 0.16])
def test_fl18_1_an_output_far_above_its_clip_level_is_distorted_not_missing(monkeypatch, clip):
    """The output clips at 0.1 × a low target: it does not follow the level, but its residual
    is at its own harmonics. The run says so (a sweep of wrong values that ended Done
    before)."""
    r = run(monkeypatch, 0.05, SERIES, fstart=200.0, model=dict(vy_clip=clip * 0.05 * RMS))
    assert "distorted" in r.st and "No signal" not in r.st, r.st


@pytest.mark.parametrize("wiring, v, seed", [
    (OPEN, 0.012, 1), (SERIES, 0.012, 2), (OPEN, 0.02, 3), (SERIES, 0.02, 4), (FOOT, 0.02, 5)])
def test_fl18_1_a_slow_wander_of_the_output_is_no_oscillation(monkeypatch, wiring, v, seed):
    """12 and 20 mV rms of 1/f unrest below 8 Hz (the mains voltage moves), nothing else wrong:
    neither an oscillation (at a low f all of it falls into one 'line') nor distortion, and no
    reason to stop at the first point. The sweep ends Done with the right T, no point measured
    lower, and a note from 10 mV rms up."""
    r = run(monkeypatch, 0.3, wiring, fstart=1.0, slow=unrest(v, seed), seed=seed)
    assert r.st.startswith("Done"), r.st
    assert not any(p["low_dist"] or p["dead_ch2"] for p in r.pts), r.msgs
    assert v < 0.015 or "wandered" in r.st and "Motorboating check" in r.st, r.st
    T = {OPEN: r.model.measured_t, SERIES: r.model.series_t}.get(wiring)
    for p in r.pts if T else ():
        db = 20 * math.log10(abs(complex(T([p["freq_hz"]])[0])))
        assert abs(p["gain_db"] - db) < 2.0, (p["freq_hz"], p["gain_db"], db)


def test_fl18_1_a_wander_at_the_first_point_names_the_motorboating_check(monkeypatch):
    """60 mV rms at 8 Hz beside the first point's small output: it keeps its volts, so it no
    longer stops the run as distortion (review FL19-2), but the status names the check that
    finds it."""
    r = run(monkeypatch, 0.3, slow=lambda t: 0.06 * RMS * np.sin(2 * np.pi * 8.0 * t))
    assert "Motorboating check" in r.st, r.st


def test_fl18_1_a_wander_larger_than_the_target_is_named(monkeypatch):
    """80 mV rms at 5 Hz (motorboating) with a 0.05 V rms target: the run stops, and the
    message names the check that looks for a slow line."""
    def hook(dev, n):
        st["on"] = st["on"] or (n > 5 and dev.f < 90.0)
    st = dict(on=False)
    r = run(monkeypatch, 0.05, fstart=5.0, fstop=2e3, hook=hook,
            slow=lambda t: st["on"] * 0.08 * RMS * np.sin(2 * np.pi * 5.0 * t))
    assert "slow wander" in r.st and "Motorboating check" in r.st, r.st
    assert "raise the Vy target" in r.st, r.st


@pytest.mark.parametrize("f, mains", [(1.0, 50.0), (3.162, 50.0), (1.0, 60.0), (3.162, 60.0),
                                      (10.0, 60.0), (31.6, 50.0)])
def test_xc18_3_an_oscillation_at_a_low_point_is_rarely_hum(f, mains):
    """70 mV rms at a random RF beside the output and little hum: at a low f it aliases
    anywhere. The mains harmonics are looked for at the real mains frequency, so few of them
    land there (at +-0.2 % of each harmonic up to 56 %)."""
    n, fs, g = 10000, f * 10000 / (10 if f < 20 else 20), np.random.default_rng(4)
    t = np.arange(n) / fs
    fo = np.exp(g.uniform(np.log(6e4), np.log(2.5e6), 100))
    hum = 0
    for k in fo:
        x = (0.4 * np.cos(2 * np.pi * f * t + 1) + 0.07 * RMS * np.sin(2 * np.pi * k * t)
             + 0.004 * np.cos(2 * np.pi * mains * 1.0004 * t) + g.normal(0, 3e-4, n))
        p = loop_tab.residual_parts(fs, x, f, loop_tab.real_mains(fs, x, f, mains))
        hum += p.mains > 0.05
    assert hum <= 20, hum


def test_xc18_3_an_oscillation_from_a_low_point_on_is_named(monkeypatch):
    """100 mV rms at 501 kHz from 4 Hz down, 60 Hz mains: at 3.162 Hz it aliases 0.15 % above
    the 22nd mains harmonic, 2 Hz beside it. That is no hum ('it is hum at CH2 ... raise the Vy
    target')."""
    def hook(dev, n):
        st["on"] = st["on"] or (n > 5 and dev.f < 4.0)
    st = dict(on=False)
    r = run(monkeypatch, 0.3, SERIES, fstart=1.0, fstop=2e3, mains=60.0, hook=hook,
            tones=[(60.03, 0.004)], osc=lambda n: (0.1 if st["on"] else 0.0, 500962.5))
    assert "clipping or oscillating" in r.st, r.st
    assert "it is hum" not in r.st, r.st


def test_fl18_1_strong_hum_with_the_mains_off_nominal_is_no_oscillation(monkeypatch):
    """20 mV rms of the 11th mains harmonic (mains 0.05 Hz off: 0.55 Hz there) from the way
    down on, 2 % of a 1 V rms output: not a line of its own."""
    def hook(dev, n):
        sc["tones"] = [(50.05, 0.01), (100.1, 0.02), (550.55, 0.03)] if dev.f < 990.0 else []
    sc = dict(hook=hook, seed=3)
    r = run_shared(monkeypatch, sc, 1.0, OPEN, fstart=1.0, fstop=2e3, vy_max=3.0)
    assert r.st.startswith("Done"), r.st


@pytest.mark.parametrize("nominal, off", [(50.0, 0.08), (50.0, -0.11), (50.0, 0.2),
                                          (50.0, -0.24), (60.0, 0.13), (60.0, -0.29)])
def test_fl18_1_mains_further_off_nominal_is_found_in_a_long_record(nominal, off):
    """Ordinary strong ripple beside the output at 1 Hz (10 s records): over the record the hum
    turns by up to 15 periods of phase against the nominal mains, and the fit fell back to
    nominal from 0.06 Hz off. Found within 1 mHz, so no line of it is left."""
    m, n, fs = nominal + off, 10000, 1000.0
    t, g = np.arange(n) / fs, np.random.default_rng(6)
    x = (1.4 * np.cos(2 * np.pi * t + 1) + g.normal(0, 3e-4, n)
         + sum(a * np.cos(2 * np.pi * k * m * t + k)
               for k, a in ((1, 0.01), (2, 0.04), (4, 0.02), (6, 0.025))))
    real = loop_tab.real_mains(fs, x, 1.0, nominal)
    assert abs(real - m) < 1e-3, real
    assert loop_tab.residual_parts(fs, x, 1.0, real).line < 2e-3


@pytest.mark.parametrize("off", [0.08, -0.11, 0.24])
def test_fl18_1_steady_hum_is_no_oscillation_with_the_mains_further_off(monkeypatch, off):
    """The same hum through a whole sweep from 1 Hz at 1 V rms: it stopped as 'oscillating' at
    2 Hz and below."""
    m = 50.0 + off
    r = run(monkeypatch, 1.0, OPEN, fstart=1.0, fstop=2e3, vy_max=3.0, seed=3,
            model=dict(lf_poles=(4.0, 0.6, 0.4)),
            tones=[(m, 0.01), (2 * m, 0.04), (4 * m, 0.02), (6 * m, 0.025)])
    assert r.st == "Done", r.st


@pytest.mark.parametrize("k", [dict(fstart=200.0, fstop=200e3), dict(trim=TRIM_F)])
def test_fl18_1_a_wander_is_named_also_in_short_records(monkeypatch, k):
    """120 mV rms at 12 Hz while the generator is on, in runs whose records are all too short to show
    12 Hz as such: left out of the residual, T is right, and the status line names it (it said
    nothing). In a live trim in every pass that has it."""
    st = dict(on=False)

    def hook(dev, n):
        st["on"] = n > (0 if "trim" in k else 4)
    r = run(monkeypatch, 0.3, hook=hook,
            slow=lambda t: st["on"] * 0.12 * RMS * np.cos(2 * np.pi * 12.0 * t + 1), **k)
    said = ([m for m in r.msgs if "Live trim: pass" in m] if "trim" in k else []) + [r.st]
    assert r.st.startswith("Stopped  ⚠" if "trim" in k else "Done"), r.st
    assert len(said) == (4 if "trim" in k else 1)
    assert all("Motorboating and Oscillation checks" in m for m in said), said
    for p in r.pts:
        db = 20 * math.log10(abs(complex(r.model.measured_t([p["freq_hz"]])[0])))
        assert abs(p["gain_db"] - db) < 0.5, (p["freq_hz"], p["gain_db"], db)


def test_fl18_1_a_live_trims_wander_note_goes_with_the_wander(monkeypatch):
    """The wander is there in pass 1 only: pass 2 and the end say nothing of it."""
    st = dict(on=False)

    def hook(dev, n):
        st["on"] = n <= 10
    r = run(monkeypatch, 0.3, trim=TRIM_F, hook=hook,
            slow=lambda t: st["on"] * 0.12 * RMS * np.cos(2 * np.pi * 12.0 * t + 1))
    said = [m for m in r.msgs if "Live trim: pass" in m]
    assert ["Motorboating" in m for m in said] == [True, False, False], said
    assert r.st == "Stopped", r.st


@pytest.mark.parametrize("at_end", [False, True])
def test_fl18_1_a_pop_at_a_records_end_is_no_wander(monkeypatch, at_end):
    """1 V for 1 % of the record, at its start or end, once, at 31.6 Hz: the spectrum's taper
    hides it there, and the reading was kept, 0.5 dB off, with a wander note. Now measured
    again."""
    dev = make_dev({})
    acquire = dev.acquire

    def popped(self, fs, n):
        fs, x1, x2 = acquire(self, fs, n)
        if self.running and 30 < self.f < 33 and not hasattr(self, "popped"):
            self.popped = True
            x2 = x2 + (np.arange(n)[::-1 if at_end else 1] < n // 100)
            self.last = (fs, x1, x2)
            if self.caps is not None:
                self.caps[-1] = (fs, x2)
        return self.last
    dev.acquire = popped
    monkeypatch.setattr(sys.modules[__name__], "make_dev", lambda _sc: dev)
    r = run(monkeypatch, 0.3, fstart=20.0, fstop=2e3)
    assert r.st == "Done", r.st
    p, = near(r, 31.62)
    db = 20 * math.log10(abs(complex(r.model.measured_t([p["freq_hz"]])[0])))
    assert abs(p["gain_db"] - db) < 0.1, (p["gain_db"], db)


def test_fl18_1_pickup_the_idle_check_let_pass_is_no_oscillation(monkeypatch):
    """6 mV rms at 711 kHz at CH2 from the start (the idle check notes 'RF pickup?'): the sweep
    to 2 MHz ends Done with that note, no point 'clipped or distorted'. An oscillation above it
    still stops the run."""
    k = dict(fstart=1000.0, fstop=2e6, vy_max=3.0, rf=(6e-3, 711e3),
             model=dict(feedback_db=27.0))
    r = run(monkeypatch, 1.0, **k)
    assert r.st.startswith("Done") and "RF pickup?" in r.st, r.st
    assert not any(p["low_dist"] for p in r.pts)
    r = run(monkeypatch, 1.0, osc=from_capture(8, 0.03, 600e3), **k)
    assert "clipping or oscillating" in r.st, r.st


# ----------------------------------------------------------------- (2) is CH2 connected
@pytest.mark.parametrize("wiring", [OPEN, SERIES, FOOT])
def test_fl18_2_the_reading_returned_is_the_one_vouched_for(monkeypatch, wiring):
    """The lead is off at 121 Hz, on for the first two levels at 100 Hz, then off again (50 mV
    pk of 100 Hz on the tip): the third reading was kept as valid, its false T set the next
    level and the output reached 20-27 × the target."""
    st = dict(amp=None, lv=0)

    def hook(dev, n):
        if 95 < dev.f < 105:
            if st["amp"] is None or abs(dev.amp / st["amp"] - 1) > 0.2:
                st["amp"], st["lv"] = dev.amp, st["lv"] + 1
            dev.dead_ch2 = st["lv"] >= 3
        else:
            dev.dead_ch2 = dev.f < 130.0
    r = run(monkeypatch, 0.3, wiring, ppd=12, hook=hook, tip=[(100.0, 0.05), (50.0, 0.05)],
            tones=[(100.0, 0.005)])
    assert unwatched(r) <= 2.05, (unwatched(r), r.st)
    assert all(p["dead_ch2"] for p in near(r, 100.0)), r.st


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("wiring", [OPEN, FOOT])
def test_fl18_2_tip_hum_that_drifts_is_not_an_output(monkeypatch, wiring, seed):
    """Lead off for good from 121 Hz down, the tip's hum falls by 45 % between the first two
    readings and comes back: it passed as an output that fell with the level."""
    r = run(monkeypatch, 0.3, wiring, ppd=12, hook=off_below(125.0), seed=seed,
            tip=[(100.0, 0.09), (50.0, 0.09)],
            tipgain=lambda n: 1.0 if n // 8 % 2 else 0.55)
    assert unwatched(r) <= 2.05, (unwatched(r), r.st)
    assert not [p for p in r.pts if math.isfinite(p["gain_db"]) and p["freq_hz"] < 119.0], r.st


@pytest.mark.parametrize("wiring, lf, ppd, f_off, df", [
    (OPEN, (35.0, 2.2, 1.8), 10, 190.0, 0.02), (OPEN, (80.0, 60.0, 40.0), 12, 260.0, -0.05),
    (SERIES, (35.0, 2.2, 1.8), 10, 130.0, 0.02),
    (SERIES, (80.0, 60.0, 40.0), 12, 190.0, -0.05)])
def test_xc18_1_lead_off_with_the_mains_off_nominal(monkeypatch, wiring, lf, ppd, f_off, df):
    """0.2 V pk of 50 Hz (0.1 of 100, 0.06 of 150 Hz) on the tip, the real mains 0.02 or 0.05
    Hz off: what the hum fit left at a point beside a mains harmonic passed as its output, very
    small, and drove the next ones to 4-35 × the target (Vy max is 6.7 ×)."""
    m = 50.0 + df
    r = run(monkeypatch, 0.3, wiring, ppd=ppd, fstop=2e3, seed=2, hook=off_below(f_off),
            tip=[(m, 0.2), (2 * m, 0.1), (3 * m, 0.06)], model=dict(lf_poles=lf))
    assert unwatched(r) <= 2.05, (unwatched(r), r.st)
    assert "No signal at CH2 at 3 points in a row" in r.st, r.st
    bad = [p["freq_hz"] for p in r.pts if math.isfinite(p["gain_db"]) and p["freq_hz"] < f_off]
    assert not bad, bad


def test_fl18_2_generator_crosstalk_into_a_floating_tip_is_no_output(monkeypatch):
    """Guard (passes before and after): what couples from the generator into the floating tip
    follows the level too, but 1/2000 of it is far below any step of T: no signal at CH2."""
    r = run(monkeypatch, 0.3, ppd=12, hook=off_below(200.0), xtalk=5e-4, tip=[(50.02, 0.02)])
    assert "No signal at CH2 at 3 points in a row" in r.st, r.st
    assert unwatched(r) <= 2.05


@pytest.mark.parametrize("target, hum", [(0.3, 0.2), (0.1, 0.06), (0.1, 0.3)])
def test_fl18_5_lost_points_count_from_the_level_before_the_halving(monkeypatch, target, hum):
    """Lead off for good at the first refinement point, mains hum on the tip: each lost point
    halves the next level, and the third was no longer 'expected to be seen' above the hum
    taken for noise (6 and more points lost before the stop, or Done)."""
    def hook(dev, n):
        dev.dead_ch2 = dev.dead_ch2 or dev.kind_refine()
    monkeypatch.setattr(loop_tab.SimLoop, "kind_refine", lambda self: st["ref"], raising=False)
    st = dict(ref=False)
    orig = loop_tab.LoopWorker._measure

    def measure(self, dev, f, vx, kind, rng, *a, **k):
        st["ref"] = st["ref"] or kind == "refine"
        return orig(self, dev, f, vx, kind, rng, *a, **k)
    monkeypatch.setattr(loop_tab.LoopWorker, "_measure", measure)
    r = run(monkeypatch, target, fstart=1.0, fstop=200e3, hook=hook, ppd=6,
            tip=[(50.0, hum), (100.0, 0.3 * hum)])
    lost = [p for p in r.pts if p["kind"] == "refine" and p["dead_ch2"]]
    assert "No signal at CH2 at 3 points in a row" in r.st, r.st
    assert len(lost) == loop_tab.DEAD_IN_ROW - 1, len(lost)      # the third stops the run


@pytest.mark.parametrize("target, hum", [(0.05, 0.02), (0.1, 0.03)])
def test_fl18_6_an_output_as_large_as_the_hum_is_kept(monkeypatch, target, hum):
    """Steep LF roll-off at 3 points per decade: the 100 Hz point reads far below the last |T|,
    its output about as large as the hum there. It fell by less than a quarter at half the
    level and was called 'hum only' in half of the sweeps."""
    kept, err = 0, []
    for seed in range(3):
        r = run(monkeypatch, target, fstop=2e3, fstart=90.0, ppd=3, seed=seed,
                tones=[(50.0, hum), (100.0, hum)], model=dict(lf_poles=(300.0, 200.0, 150.0)))
        assert r.st.startswith("Done"), r.st
        p = near(r, 100.0)[0]
        if math.isfinite(p["gain_db"]):
            kept += 1
            err.append(p["gain_db"] - 20 * math.log10(abs(r.model.measured_t([100.0])[0])))
    assert kept >= 2, kept
    assert abs(np.median(err)) < 3.0, err


def _q(level, s, h, ph, n=8):
    """A reading as _follows takes it: the output s at level 1, hum h on f at the phases ph."""
    z = level * s + h * np.exp(1j * np.asarray(ph))
    return SimpleNamespace(amp=level, n=n, z=complex(z.mean()), a_min=float(np.min(np.abs(z))),
                           p2=float(np.mean(np.abs(z) ** 2)))


def test_fl18_6_follows():
    """The two parts are told apart by the level: output with as much hum follows, hum alone
    does not (steady, or falling by 30 % as it drifts), nor does a last reading that is hum, or
    with the lead on in part of its captures; off the harmonics CH2/CH1 must be the same
    at each level."""
    F = loop_tab.LoopWorker._follows
    ph = np.arange(8) * 2.4
    ok, s = F([_q(1.0, 1.0, 1.0, ph), _q(0.5, 1.0, 1.0, ph + 1)])
    assert ok and abs(s - 1.0) < 0.3
    assert not F([_q(1.0, 0.0, 1.0, ph), _q(0.5, 0.0, 1.0, ph + 1)])[0]
    assert not F([_q(1.0, 0.0, 1.0, ph), _q(0.5, 0.0, 0.7, ph + 1)])[0]
    assert not F([_q(1.0, 1.0, 0.0, ph), _q(0.5, 1.0, 0.0, ph), _q(1.0, 0.0, 0.1, ph)])[0]
    part = _q(1.0, 1.0, 0.0, ph)
    part.z, part.p2, part.a_min = 0.75 * part.z, 0.75 * part.p2, 0.01
    assert not F([_q(1.0, 1.0, 0.0, ph), _q(0.5, 1.0, 0.0, ph), part])[0]
    one = [0.0]
    assert F([_q(1.0, 1.0, 0.0, one, 1), _q(0.5, 1.0, 0.0, one, 1)])[0]
    assert not F([_q(1.0, 0.0, 1.0, one, 1), _q(0.5, 0.0, 1.0, one, 1)])[0]
    assert not F([_q(1.0, 0.0, 1.0, one, 1), _q(0.5, 0.0, 0.5, [1.5], 1)])[0]


@pytest.mark.parametrize("wiring, lf, ppd", [
    (OPEN, (35.0, 2.2, 1.8), 12), (SERIES, (35.0, 2.2, 1.8), 6),
    (OPEN, (300.0, 200.0, 150.0), 6)])
def test_fl18_2_guard_valid_sweeps_need_no_check(monkeypatch, wiring, lf, ppd):
    """Guard (passes before and after): with CH2 on, 4 mV pk of hum and the mains 0.03 Hz off
    no point is lost and T is right; only a steep roll-off has points measured again to check
    CH2."""
    r = run(monkeypatch, 0.3, wiring, ppd=ppd, tones=[(50.03, 0.003), (100.06, 0.004)],
            model=dict(lf_poles=lf))
    assert r.st.startswith("Done"), r.st
    assert lf[0] > 100.0 or not any("half the level" in m for m in r.msgs), r.msgs
    assert not any(p["dead_ch2"] for p in r.pts)
    T = r.model.measured_t if wiring == OPEN else r.model.series_t
    for p in r.pts:
        db = 20 * math.log10(abs(complex(T([p["freq_hz"]])[0])))
        assert abs(p["gain_db"] - db) < 1.0, (p["freq_hz"], p["gain_db"], db)
    assert cmath.isfinite(lg.margins(*loop_tab.points_t(r.pts))["hf"]["fc_hz"] or 0.0)
