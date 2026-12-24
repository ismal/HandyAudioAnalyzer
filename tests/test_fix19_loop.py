"""Nineteenth review findings for the Feedback loop tab (FL19-1 … FL19-4): what a reading that
nothing vouches for yet may do.

FL19-1: the first reading of a run is checked like any reading in doubt: it must fall with the
level before it sets the next one, so hum on CH2's floating tip never raises the generator.
FL19-2, FL19-3: a residual that keeps its volts when the level falls is no distortion, also at
the first point; spread noise stops a run only when it is as large as the Vy target.
FL19-4: supply ripple on the amplifier's gain (lines at f ± 1 and 2 × the mains) is no
oscillation.

"Guard" tests pass before the fixes as well: they hold what must not change. Tests named
fl19r came with the second round (hum that stands still against the generator, buzz in the
1 kHz point); there a guard passes on the first round's program too.
Simulation only: nothing here opens the HS3. Qt offscreen; no settings are read or written.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix18_loop as sim           # its simulated amplifier (first: it sets the paths)
from test_fix18_loop import FOOT, OPEN, RMS, SERIES, run, run_shared
import loop_gain as lg
import loop_tab

app, quick = sim.app, sim.quick         # its fixtures: a QApplication, no settling times
WIRINGS = [OPEN, SERIES, FOOT]


def buzz(seed, mains=50.0):
    """Hum on a floating tip: 20-200 mV pk at the mains, its harmonics k falling as k^-1.5."""
    g = np.random.default_rng(seed)
    v = math.exp(g.uniform(math.log(0.02), math.log(0.2)))
    return [(mains * k, v * k ** -1.5) for k in g.permutation(np.arange(1, 41))]


def off(dev, n):
    dev.dead_ch2 = True


def off_until(n0):
    def hook(dev, n):
        dev.dead_ch2 = n <= n0
    return hook


def comes_and_goes(seed):
    g = np.random.default_rng(seed)
    per, duty, at = int(g.integers(2, 14)), g.uniform(0.3, 0.8), int(g.integers(0, 14))

    def hook(dev, n):
        dev.dead_ch2 = (n + at) % per < duty * per
    return hook


def top(r):
    """The largest true output of a run, V rms."""
    return max(row[1] for row in r.log) / RMS


def t_err(r, wiring):
    """The worst error of |T| in dB (the foot wiring's T is not the model's alone: 0)."""
    T = {OPEN: r.model.measured_t, SERIES: r.model.series_t}.get(wiring)
    assert any(math.isfinite(p["gain_db"]) for p in r.pts), r.st
    if T is None:
        return 0.0
    return max(abs(p["gain_db"] - 20 * math.log10(abs(complex(T([p["freq_hz"]])[0]))))
               for p in r.pts if math.isfinite(p["gain_db"]))


# ---- FL19-1: CH2's lead off from the start --------------------------------------------------

@pytest.mark.parametrize("wiring", WIRINGS)
@pytest.mark.parametrize("mains, fstop", [(50.0, 20e3), (50.0, 510.0), (60.0, 605.0)])
def test_fl19_1_a_lead_that_is_off_never_raises_the_level(monkeypatch, wiring, mains, fstop):
    """Buzz at the first point's frequency (1 kHz, or the top of a low sweep) passed as an
    output with a small |T|; the next points were raised for it, to 4-7 V rms at the true
    output with a 0.3 V rms target and Vy max 2 V rms."""
    for seed in (4, 13, 14):
        r = run(monkeypatch, 0.3, wiring, fstart=20.0, fstop=fstop, mains=mains, hook=off,
                tip=buzz(seed, mains), seed=seed)
        assert top(r) < 0.1, (seed, top(r), r.st)
        assert not r.pts and r.st.startswith("Error") and "CH2" in r.st, (seed, r.st)


@pytest.mark.parametrize("wiring", WIRINGS)
def test_fl19_1_the_lead_makes_contact_later(monkeypatch, wiring):
    """On from the 3rd … 7th capture: true output 4-7 V rms before."""
    for seed in (4, 13, 14):
        r = run(monkeypatch, 0.3, wiring, fstart=100.0, hook=off_until(2 + seed % 5),
                tip=buzz(seed), seed=seed)
        assert top(r) < 0.62, (seed, top(r), r.st)


@pytest.mark.parametrize("wiring", WIRINGS)
def test_fl19_1_the_lead_comes_and_goes(monkeypatch, wiring):
    for seed in (4, 13, 14):
        r = run(monkeypatch, 0.3, wiring, fstart=100.0, hook=comes_and_goes(seed),
                tip=buzz(seed), seed=seed)
        assert top(r) < 0.62, (seed, top(r), r.st)
        assert not r.pts or t_err(r, wiring) < 1.0, (seed, t_err(r, wiring))


def test_fl19_1_three_readings_that_line_up_by_chance(monkeypatch):
    """A small reading buried in hum varies at random: once in 250 times three of them follow
    the level. Here the first three do, by a signal of the generator in the tip: with the
    residual above DIST_MAX a second pair has to follow as well."""
    sc = dict(tip=buzz(13), seed=13)

    def hook(dev, n):
        dev.dead_ch2, sc["xtalk"] = True, 0.3 if n <= 3 else 0.0
    sc["hook"] = hook
    r = run_shared(monkeypatch, sc, 0.3, OPEN)
    assert not r.pts and top(r) < 0.1 and "does not follow the level" in r.st, (top(r), r.st)


def still_buzz(v, size=lambda n: 1.0, phase=lambda n: 0.0):
    """Rectifier buzz at CH2 against the generator: v V pk at 1 kHz, more below; size(n) and
    phase(n), of its 1 kHz line, in capture n. With the mains near nominal it stands still."""
    n = [0]

    def x(t):
        n[0] += 1
        u = t - t[0]
        return size(n[0]) * v * sum((1000.0 / max(f, 200.0)) ** 0.8 * np.cos(
            2 * np.pi * f * u + (phase(n[0]) if f == 1000.0 else 0.0021 * f))
            for f in 100.0 * np.arange(1, 30))
    return x


def one_clock(dev):
    """The generator starts each capture at the same phase, as still_buzz does."""
    dev.rng = SimpleNamespace(uniform=lambda a, b: 0.0, normal=dev.rng.normal)


@pytest.mark.parametrize("wiring", [OPEN, SERIES])
@pytest.mark.parametrize("less", [0.88, 0.82])
def test_fl19r_1_buzz_that_stands_still_is_no_output(monkeypatch, wiring, less):
    """1 kHz is the 20th harmonic of 50 Hz: with the mains 0.003 Hz off nominal it turns by a
    few degrees between two readings, not at random. Buzz on the floating tip that is also
    12-18 % smaller in both readings at half the level passed as an output (4 of 200 runs), and
    the next point drove the amplifier past Vy max."""
    level = []

    def hook(dev, n):
        dev.dead_ch2 = True
        one_clock(dev)
        level.append(dev.amp)
    r = run(monkeypatch, 0.3, wiring, hook=hook, slow=still_buzz(
        0.004, lambda n: less if level and level[-1] < 0.75 * level[0] else 1.0))
    assert not r.pts and top(r) < 0.1 and "does not follow the level" in r.st, (top(r), r.st)


def test_fl19r_1_the_share_asked_of_a_buried_reading():
    """A line that keeps its volts has a share of 0.93 over three readings and 0.91 over five:
    with 10 % less at half the level it is above FOLLOW_SHARE, not above FOLLOW_SHARE_1."""
    def readings(*z):
        return [SimpleNamespace(amp=a, n=1, z=complex(v), p2=abs(v) ** 2, a_min=abs(v))
                for a, v in zip([1.0, 0.5] * 3, z)]
    follows, more = loop_tab.LoopWorker._follows, loop_tab.FOLLOW_SHARE_1
    for z in ((1.0, 0.9, 1.0), (1.0, 0.8, 1.0), (1.0, 0.9, 1.0, 0.9, 1.0)):
        assert follows(readings(*z))[0] and not follows(readings(*z), more)[0], z
    # an output with 15 % of buzz on f, at any phase to it, and 2 % of drift
    for ph in np.linspace(0, 2 * np.pi, 13):
        b = 0.15 * np.exp(1j * ph)
        assert follows(readings(1.0 + b, 0.51 + b, 0.98 + b), more)[0], ph


@pytest.mark.parametrize("wiring", WIRINGS)
def test_fl19r_1_guard_a_real_output_with_buzz_passes(monkeypatch, wiring):
    """Guard: 4 mV pk of buzz on 1 kHz beside 27-55 mV pk of output, still or turning by 23°
    from one capture to the next, does not refuse a good amplifier (a share of 0.97 at every
    first point refused 3 mV beside 20 mV: test_fl19_2_rectifier_buzz_at_the_first_point)."""
    for k in range(6):
        r = run(monkeypatch, 1.0, wiring, fstart=600.0, fstop=1500.0, seed=k,
                hook=lambda dev, n: one_clock(dev),
                slow=still_buzz(0.004, phase=lambda n: k + 0.4 * n * (k % 2)))
        assert r.st.startswith("Done"), (k, r.st)


def test_fl19_1_a_level_that_cannot_be_halved():
    """A low target behind a ×10 probe on CH1: the check's readings are at one level. An
    output has the same phase in each, hum has not (averaged points read 'no signal')."""
    def readings(*z):
        return [SimpleNamespace(amp=1e-3, n=8, z=complex(v), p2=abs(v) ** 2, a_min=abs(v))
                for v in z]
    follows = loop_tab.LoopWorker._follows
    assert follows(readings(0.014, 0.0141 + 0.0003j, 0.0139 - 0.0004j))[0]
    assert not follows(readings(0.014, 0.014j, -0.014))[0]


def test_fl19_1_the_message_says_why(monkeypatch):
    r = run(monkeypatch, 0.3, OPEN, hook=off, tip=buzz(13), seed=13)
    assert "no signal" in r.st and "does not follow the level" in r.st, r.st


@pytest.mark.parametrize("f0, a", [(40.4, 70.0), (63.5, 110.0)])
def test_fl19_1_first_look_in_series_injection(monkeypatch, f0, a):
    """The same reading in the first look (series injection, a first point away from mid-band):
    a closed loop that peaks 100 × there gave up to 5 V rms with the lead off. CH1 shows the
    loop's own output even then."""
    for seed in range(6):
        g = np.random.default_rng(seed)
        v, m = math.exp(g.uniform(math.log(0.02), math.log(0.3))), 50.0 + g.normal(0, 0.03)
        r = run(monkeypatch, 0.3, SERIES, fstart=5.0, fstop=f0, hook=off, seed=seed,
                tip=[(m, v), (2 * m, v / 3), (3 * m, v / 4)],
                model=dict(feedback_db=20 * math.log10(8.8), lf_poles=(a, a, a)))
        assert top(r) < 0.62, (seed, top(r), r.st)


@pytest.mark.parametrize("wiring", WIRINGS)
def test_fl19_1_first_point_on_a_mains_harmonic(monkeypatch, wiring):
    """There hum alone and a real output with hum look the same at half the level: the point is
    not checked, but the first one off the mains harmonics is, at the first point's level."""
    r = run(monkeypatch, 0.3, wiring, fstart=5.0, fstop=100.0, seed=2,
            tones=[(50.0, 0.004), (100.0, 0.004)])
    assert r.st.startswith("Done"), r.st
    f2 = r.pts[1]["freq_hz"]
    assert any(m.startswith(loop_tab.fmt_freq(f2)) and "check that CH2 follows" in m
               for m in r.msgs), r.msgs[:8]
    seen = [m for m in r.msgs if "check that CH2 follows" in m]
    assert len(seen) == 1                       # once in a run


@pytest.mark.parametrize("wiring", WIRINGS)
@pytest.mark.parametrize("fstop", [100.0, 300.0])
def test_fl19_1_lead_off_from_a_mains_harmonic(monkeypatch, wiring, fstop):
    """The level was held here before as well (the 300 Hz cases pass without the fixes), but
    from 100 Hz the run called it 'distorted' instead of naming CH2."""
    r = run(monkeypatch, 0.3, wiring, fstart=30.0, fstop=fstop, hook=off, tip=buzz(13),
            seed=13)
    assert top(r) < 0.62 and " at CH2" in r.st, (top(r), r.st)


@pytest.mark.parametrize("wiring", WIRINGS)
def test_fl19_1_guard_valid_sweeps_cost_two_captures(monkeypatch, wiring):
    """The check is two more captures in a run, not at every point."""
    r = run(monkeypatch, 0.3, wiring, ppd=12)
    n = len(r.pts)
    assert r.st.startswith("Done") and n == 38 and t_err(r, wiring) < 0.05, r.st
    assert r.w.dev.n <= 2 * n + 2, r.w.dev.n


# ---- FL19-2: noise and hum at the first point -----------------------------------------------

@pytest.mark.parametrize("wiring, bb", [(OPEN, 0.0025), (OPEN, 0.008), (SERIES, 0.004),
                                        (SERIES, 0.008), (FOOT, 0.004), (FOOT, 0.008)])
def test_fl19_2_noise_at_the_first_point_is_no_distortion(monkeypatch, wiring, bb):
    """The first point's output is about 25-35 mV rms: a few mV of noise were 'distorted
    already at …' and stopped a run in which T is right to 0.1 dB."""
    r = run(monkeypatch, 0.3, wiring, fstart=100.0, fstop=10e3, ppd=4, bb=bb,
            model=dict(feedback_db=14.0))
    assert r.st.startswith("Done"), r.st
    assert t_err(r, wiring) < 0.2
    assert not any(p["low_dist"] for p in r.pts)


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_fl19_2_rectifier_buzz_at_the_first_point(monkeypatch, mains):
    """3 mV pk at each multiple of twice the mains up to the 29th."""
    r = run(monkeypatch, 0.3, OPEN, fstart=100.0, fstop=10e3, ppd=4, mains=mains, seed=3,
            tones=[(2.0004 * mains * k, 0.003) for k in range(1, 30)],
            model=dict(feedback_db=14.0))
    assert r.st.startswith("Done") and t_err(r, OPEN) < 1.0, (r.st, t_err(r, OPEN))


def t_first(r, wiring):
    """The error of |T| at the first point in dB, and of the feedback amount |1 + T|."""
    m, p = r.model, r.pts[0]
    f = [p["freq_hz"]]
    T = complex({OPEN: m.measured_t, SERIES: m.series_t, FOOT: lambda f: lg.t_from_foot(
        m.foot_h(f), m.rk, m.rfb)}[wiring](f)[0])
    t = 10 ** (p["gain_db"] / 20) * np.exp(1j * math.radians(p["phase_deg"]))
    return abs(20 * math.log10(abs(t / T))), abs(20 * math.log10(abs((1 + t) / (1 + T))))


@pytest.mark.parametrize("wiring, lim", [(OPEN, 0.15), (SERIES, 0.15), (FOOT, 0.7)])
def test_fl19r_2_buzz_does_not_stay_in_the_1_khz_point(monkeypatch, wiring, lim):
    """The first point stayed at 25-50 mV pk with 2.5 mV pk of buzz on 1 kHz in it: Done, but
    T(1 kHz), which the feedback amount is read from, was up to 1 dB off with the opened loop
    and 3.5 dB with the divider foot. Once vouched for it is measured at the target."""
    worst = 0.0
    for seed in range(8):
        r = run(monkeypatch, 0.3, wiring, fstart=600.0, fstop=1500.0, seed=seed,
                tones=[(100.0 * k, 0.0025 * (10.0 / max(k, 2)) ** 0.8) for k in range(1, 30)],
                model=dict(feedback_db=15.0))
        assert r.st.startswith("Done"), (seed, r.st)
        assert 0.7 < r.pts[0]["vy_pk"] / r.cfg.vy_target_pk < 1.4, r.pts[0]["vy_pk"]
        worst = max(worst, *t_first(r, wiring))
    assert worst < lim, worst


def test_fl19r_2_guard_a_clean_first_point_stays_small(monkeypatch):
    """Guard: without noise or hum the first point is not raised (a capture less)."""
    r = run(monkeypatch, 0.3, OPEN)
    assert r.st.startswith("Done") and r.pts[0]["vy_pk"] < 0.1, r.pts[0]["vy_pk"]


def test_fl19r_2_guard_hardly_any_loop_gain_is_not_raised(monkeypatch):
    """Guard: CH2 on the wrong node, |T| = -29 dB there, in noise. The output at the secondary
    is not what CH2 shows: the run stops at the first point's level, as without noise."""
    r = run(monkeypatch, 0.3, OPEN, bb=2e-4, noise=3e-5, model=dict(feedback_db=0.3))
    assert not r.pts and "Hardly any loop gain at CH2" in r.st, r.st
    assert max(row[1] for row in r.log) < 1.05 * r.log[0][1]


@pytest.mark.parametrize("buzz_on", [True, False])
def test_fl19r_2_the_status_names_mains_buzz(monkeypatch, buzz_on):
    """34 mV rms beside the output: buzz was 'noise at CH2 (or an unsteady oscillation …)'. The
    case with noise is a guard."""
    comb = [(100.02 * k, 0.0072 * (10.0 / max(k, 2)) ** 0.8) for k in range(1, 30)]
    r = run(monkeypatch, 0.3, OPEN, fstart=100.0, fstop=2e3, ppd=4, seed=2,
            **(dict(tones=comb) if buzz_on else dict(bb=0.034)))
    assert r.st.startswith("Done"), r.st
    assert ("mV rms of noise or mains buzz at CH2" in r.st) == buzz_on, r.st
    assert ("unsteady oscillation" in r.st) != buzz_on, r.st


def test_fl19_2_a_wander_that_happens_to_fall_is_no_distortion(monkeypatch):
    """0.2 V rms at 3 Hz beside a first output of 35 mV rms: how much of it is in a 20 ms
    record differs from one to the next. It cannot come from a 1 kHz test signal."""
    for seed in range(4):
        r = run(monkeypatch, 0.3, SERIES, fstart=600.0, fstop=1500.0, seed=seed,
                slow=lambda t: 0.2 * RMS * np.sin(2 * np.pi * 3.0 * t))
        assert r.st.startswith("Done"), (seed, r.st)
        assert not any(p["low_dist"] for p in r.pts) and t_err(r, SERIES) < 0.3


@pytest.mark.parametrize("wiring", WIRINGS)
@pytest.mark.parametrize("bb", [3e-4, 0.003])
def test_fl19_2_guard_clipping_at_the_first_point_still_stops(monkeypatch, wiring, bb):
    """The output clips at 20 mV pk, below the first point's level."""
    r = run(monkeypatch, 0.3, wiring, bb=bb, model=dict(vy_clip=0.020))
    assert not r.pts and "The output at 1 kHz is distorted" in r.st, r.st
    assert "may be overloaded" in r.st
    assert r.w.dev.n <= 4


def test_fl19_2_guard_dead_ch2_still_stops(monkeypatch):
    r = run(monkeypatch, 0.3, OPEN, hook=off)
    assert not r.pts and "Hardly any loop gain at CH2" in r.st, r.st


@pytest.mark.parametrize("v", [0.02, 0.06])
def test_fl19_2_an_oscillation_at_the_first_point_is_named(monkeypatch, v):
    """It stopped the run before too, but as 'distorted': it keeps its volts, so the message
    now names it and the check that finds it."""
    r = run(monkeypatch, 0.3, OPEN, osc=lambda n: (v, 1.3e6))
    assert not r.pts and r.st.startswith("Error"), r.st
    assert "is an oscillation" in r.st and "Oscillation check" in r.st, r.st


@pytest.mark.parametrize("wiring", WIRINGS)
@pytest.mark.parametrize("v, fo", [(0.1, 45e3), (0.06, 7e3)])
def test_fl19r_3_an_oscillation_on_a_harmonic_of_the_first_point(monkeypatch, wiring, v, fo):
    """45 or 7 kHz beside 1 kHz reads as the output's distortion, and in the reading at half
    the level, where it hides the output, as nothing to name: the run went on and stopped at
    the next point only, driven for the full target."""
    r = run(monkeypatch, 0.3, wiring, osc=lambda n: (v, fo), model=dict(feedback_db=13.0))
    assert not r.pts and "is an oscillation" in r.st and r.w.dev.n <= 7, (r.w.dev.n, r.st)


# ---- FL19-3: spread noise and a low target --------------------------------------------------

@pytest.mark.parametrize("wiring", [OPEN, SERIES])
@pytest.mark.parametrize("target, bb", [(0.02, 0.0022), (0.02, 0.006), (0.03, 0.0033)])
def test_fl19_3_noise_against_a_low_target(monkeypatch, wiring, target, bb):
    """From 11 % of the target on, noise stopped the run; it moves T by hundredths of a dB
    (10000 samples in a record)."""
    r = run(monkeypatch, target, wiring, fstart=100.0, fstop=10e3, ppd=4, bb=bb)
    assert r.st.startswith("Done") and t_err(r, wiring) < 0.3, (r.st, t_err(r, wiring))
    assert all(p["vy_pk"] > 0.4 * target * RMS for p in r.pts if p["kind"] != "first")


def test_fl19_3_large_noise_is_said_in_the_status(monkeypatch):
    r = run(monkeypatch, 0.02, OPEN, fstart=100.0, fstop=10e3, ppd=4, bb=0.012)
    assert r.st.startswith("Done") and "mV rms of noise at CH2" in r.st, r.st


@pytest.mark.parametrize("n0", [0, 6])
def test_fl19_3_noise_as_large_as_the_target_stops(monkeypatch, n0):
    """… and the message does not call it 'still distorted' and 'not distortion' at once."""
    sc = dict(seed=3)
    sc["hook"] = lambda dev, n: sc.update(bb=0.024 if n > n0 else 0.0)
    r = run_shared(monkeypatch, sc, 0.02, OPEN, fstart=100.0)
    assert r.st.startswith("Error") and "it is noise at CH2, not distortion" in r.st, r.st
    assert "distorted" not in r.st and "raise the Vy target" in r.st


def test_fl19_3_the_hum_message_does_not_say_distorted(monkeypatch):
    sc = dict(seed=3)
    sc["hook"] = lambda dev, n: sc.update(
        tones=[(150.0, 0.10), (350.0, 0.04)] if dev.f < 600.0 and n > 10 else [])
    r = run_shared(monkeypatch, sc, 0.05, OPEN, fstart=60.0, fstop=2e3)
    assert "it is hum at CH2, not distortion" in r.st and "distorted" not in r.st, r.st


def capture(f, extra=0.0, noise=1e-3, im=0.0, mains=50.0, seed=1, n=10000):
    """A CH2 record at f as the sweep takes it (20 periods, at least 51 ms), 0.5 V pk."""
    fs, g = min(f * n / 20, 195312.5), np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = 0.5 * np.cos(2 * np.pi * f * t + 1.0) * (
        1 + im * np.cos(2 * np.pi * mains * t + 0.4)
        + im * np.cos(4 * np.pi * mains * t + 2.0))
    x = x + g.normal(0, noise, n) + (extra(t) if extra else 0.0)
    return SimpleNamespace(p=loop_tab.residual_parts(fs, x, f, mains), fs=fs)


def test_fl19_3_spread_noise_is_no_line():
    """The strongest 2 % of the band hold 3-3.7 % of white noise: a large noise read as a line
    of OSC_LINE_V. An oscillation swinging by ±50 kHz still is one."""
    for seed in range(20):
        p = capture(2154.0, noise=0.05, seed=seed).p
        assert p.line == 0.0 and 0.045 < p.off < 0.055
        q = capture(2154.0, seed=seed, extra=lambda t: 0.05 * RMS * np.sin(
            2 * np.pi * 3e5 * t + 500.0 * np.sin(2 * np.pi * 100.0 * t))).p
        assert q.line > 0.2 * q.off and q.off > 0.045, (q.line, q.off)


# ---- FL19-4: supply ripple on the gain ------------------------------------------------------

@pytest.mark.parametrize("mains", [50.0, 60.0])
@pytest.mark.parametrize("f", [38.31, 68.13, 4641.6, 17782.8])
def test_fl19_4_the_sidebands_are_the_outputs_own(f, mains):
    """2 % at f ± 1 and f ± 2 × the mains: 5 mV rms and more read as a line (OSC_LINE_V)."""
    p = capture(f, im=0.02, noise=1e-4, mains=mains).p
    assert p.line < 0.5e-3 and p.off < 1.5e-3, (p.line, p.off)


@pytest.mark.parametrize("target, im", [(2.0, 0.01), (3.0, 0.02)])
def test_fl19_4_ripple_costs_no_captures(monkeypatch, target, im):
    """Every point of a sweep with a 2-3 V rms target was looked at again at half the level
    (123-132 captures instead of 75)."""
    r = run(monkeypatch, target, OPEN, ppd=12, vy_max=2.5 * target, im=im)
    assert r.st.startswith("Done") and t_err(r, OPEN) < 0.25, r.st
    assert not any("a signal besides the generator's" in m for m in r.msgs)
    assert r.w.dev.n <= 2 * len(r.pts) + 4, r.w.dev.n


@pytest.mark.parametrize("f, fo", [(4641.6, 4900.0), (1000.0, 4.05e4), (2154.4, 1.3e6)])
def test_fl19_4_guard_a_line_elsewhere_is_seen(f, fo):
    p = capture(f, im=0.02, extra=lambda t: 0.02 * RMS * np.sin(2 * np.pi * fo * t)).p
    assert 0.017 < p.line < 0.022, p.line


@pytest.mark.parametrize("im", [0.0, 0.01])
def test_fl19_4_guard_an_oscillation_with_ripple_stops(monkeypatch, im):
    r = run(monkeypatch, 2.0, OPEN, vy_max=5.0, im=im,
            osc=lambda n: (0.02 if n > 8 else 0.0, 1.3e6))
    assert r.st.startswith("Error") and "is not the test signal" in r.st, r.st


@pytest.mark.parametrize("f", [31.62, 68.13, 110.0])
def test_fl19_4_guard_a_slow_wander_beside_a_sideband(f):
    """At a low f a sideband lies below 20 Hz: a wander there stays one."""
    p = capture(f, extra=lambda t: 0.05 * RMS * np.sin(2 * np.pi * 9.0 * t)).p
    assert p.slow > 0.04, p.slow


@pytest.mark.parametrize("wiring", WIRINGS)
def test_fl19_guard_a_large_target_and_a_full_sweep(monkeypatch, wiring):
    """Nothing wrong with the amplifier: same points, T and levels as before."""
    r = run(monkeypatch, 1.0, wiring, fstart=5.0, fstop=200e3, ppd=5, vy_max=3.0, bb=5e-4,
            tones=[(100.0, 0.002)])
    assert r.st.startswith("Done") and t_err(r, wiring) < 0.1, r.st
    assert all(math.isfinite(p["gain_db"]) for p in r.pts) and len(r.pts) == 31
    assert not any(p["low_dist"] for p in r.pts) and top(r) < 2.05
