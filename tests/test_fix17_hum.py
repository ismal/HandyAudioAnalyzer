"""Seventeenth review, Hum & noise tab: the Crackle hunter / warm-up log (HB17-1 .. HB17-4).

HB17-1  on an amplifier with a rectifier buzz, a lasting rise of the noise (the volume turned
        up, standby to operate) gives no events: the buzz's ring makes the record held, but
        its level is not held down where the noise has risen. A click after the rise is
        still found.
HB17-2  a burst going on 15 ms or more into the next record is found once, there, from its
        start, also when its level varies (40 Hz AM, log-normal steps) or it sits on a buzz.
HB17-3  after a burst that ended in the dead time, a click 2.5 ms into the next record is
        found when a buzz's ring that stays below the threshold fills its first 0.5 ms.
HB17-4  a burst going on into the next record and swelling 8 x there 0.5-0.7 ms in is
        counted once.

Pure analysis (crackle_analysis), as CrackleWorker runs it; no HS3, no Qt window.
"""
import gc
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402

import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402

FS, N = crackle.FS, crackle.N
L = N / FS                                  # one record, 0.67 s
PER = L + crackle.SIM_DEAD                  # ... and the dead time after it
NOISE = 50e-6
T_B = 2 * PER + L - 0.1                     # a burst's start, 100 ms before record 2's end
T3 = 3 * PER                                # record 3's start


@pytest.fixture(autouse=True, scope="module")
def _no_gc():
    gc.disable()
    yield
    gc.enable()


def _loop(records, chs=(0,)):
    """CrackleWorker.run's analysis without the threads: records (t0, [x per channel]), each
    high-passed when it comes and analysed once the next one is in, the last with nothing
    after it. Returns the events."""
    tr = ca.SigmaTracker()
    tails, evs = {}, []

    def finish(t0, xs, ys, nxt):
        rec = []
        for i, ch in enumerate(chs):
            ref = tr.ref(ch)
            st, ev = ca.analyze_record(
                xs[i], FS, 50.0, ref, ca.DEFAULT_FACTOR, t0, ch, 0.8, snippets=False,
                prev_tail=tails.get(ch, 0),
                next_noise=None if nxt is None else ca.head_noise(nxt[i], FS, ref), y=ys[i])
            tr.add(ch, st["sigma"])
            tails[ch] = st["tail"]
            rec += ev
        evs.extend(ca.mark_both(rec))

    held = None
    for t0, xs in records:
        ys = [ca.highpass(x, FS) for x in xs]
        if held is not None:
            finish(*held, ys)
        held = (t0, xs, ys)
    if held is not None:
        finish(*held, None)
    return evs


def _records(n_rec, f, seed):
    """n_rec records of 50 µV noise plus f(tt, rng) (tt: time since the log's start), back
    to back with the simulated dead time, 16 bit at ±0.8 V."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_rec):
        t0 = k * PER
        tt = t0 + np.arange(N) / FS
        x = rng.normal(0.0, NOISE, N) + f(tt, rng)
        q = 1.6 / 2 ** 16
        out.append((t0, [np.round(x / q) * q]))
    return out


def _buzz(tt, fm, peak, lag=0.0):
    """3 mV of hum at fm and a rectifier's ring (3 kHz, τ 3 ms, peak V) after each charging
    pulse, the pulses lag s after the log's start (and every 1 / 2 fm)."""
    ph = np.mod(tt - lag, 1 / (2 * fm))
    return (3e-3 * np.sin(2 * np.pi * fm * tt)
            + peak * np.exp(-ph / 0.003) * np.sin(2 * np.pi * 3000 * ph))


def _fmt(ev):
    return [(round(e["t"], 4), round(e["dur"] * 1e3, 1)) for e in ev]


# ------------------------------------------------------------------------ HB17-1
@pytest.mark.parametrize("fm", [50.03, 60.0])
def test_hb17_1_a_noise_rise_on_a_buzzing_amp_gives_no_events(fm):
    """A 0.5 mV peak rectifier ring at 50 or 60 Hz mains, and the noise rising to 6 x over
    50 ms or to 10 x over 300 ms, 0.2 s into record 2, and staying: no event (before: 1-18
    per log, in the record of the rise, which the ring makes held). The same with a 10 mV
    click 0.5 s into record 2, after the rise: the click alone is found."""
    t_a, t_c = 2 * PER + 0.2, 2 * PER + 0.5
    for i, (g, ramp) in enumerate(((6.0, 0.05), (10.0, 0.3))):
        for click in (False, True):
            def f(tt, rng, g=g, ramp=ramp, click=click):
                k = np.clip((tt - t_a) / ramp, 0.0, 1.0)
                out = ((g - 1) * NOISE * k * rng.normal(0.0, 1.0, len(tt))
                       + _buzz(tt, fm, 0.5e-3))
                if click and abs(tt[0] - 2 * PER) < 1e-9:
                    out += ca.synth_click(N, FS, int(round((t_c - tt[0]) * FS)), 10e-3,
                                          rng=np.random.default_rng(3))
                return out

            ev = _loop(_records(5, f, seed=1700 + 10 * i + int(fm)))
            what = (fm, g, ramp, click, _fmt(ev))
            if click:
                assert len(ev) == 1 and abs(ev[0]["t"] - t_c) < 0.001, what
            else:
                assert ev == [], what


# ------------------------------------------------------------------------ HB17-2
@pytest.mark.parametrize("kind", ["steps", "am", "buzz"])
def test_hb17_2_a_varying_burst_going_on_is_counted_once(kind):
    """A 2 mV noise burst from 100 ms before record 2's end going on 20 or 40 ms into record
    3: its level in log-normal steps every 3 ms (σ 0.5), 40 Hz AM of ± 50 %, or steady on a
    0.5 mV buzz. One event, in record 3 from its start, as long as the part there (before:
    also the burst's first 53.5 ms in record 2, in most runs)."""
    for c in (0.020, 0.040):
        for s in range(3):
            def f(tt, rng, c=c, s=s):
                if kind == "steps":
                    steps = np.exp(0.5 * np.random.default_rng(1000 + s).normal(0, 1, 2000))
                    env = steps[np.clip(((tt - T_B) / 0.003).astype(int), 0, 1999)]
                else:
                    env = (1 + 0.5 * np.sin(2 * np.pi * 40 * tt + s) if kind == "am" else 1.0)
                on = (tt >= T_B) & (tt < T3 + c)
                out = np.where(on, 2e-3 * env, 0.0) * rng.normal(0.0, 1.0, len(tt))
                return out + (_buzz(tt, 50.03, 0.5e-3) if kind == "buzz" else 0.0)

            ev = _loop(_records(5, f, seed=4200 + s))
            what = (kind, c, s, _fmt(ev))
            assert len(ev) == 1, what
            assert abs(ev[0]["t"] - T3) < 0.003 and abs(ev[0]["dur"] - c) < 0.005, what


# ------------------------------------------------------------------------ HB17-3
@pytest.mark.parametrize("buzz, amp", [(1.5e-3, 10e-3), (0.5e-3, 3e-3)])
def test_hb17_3_a_click_after_a_burst_and_a_ring_below_the_threshold_is_found(buzz, amp):
    """A 100 ms, 2 mV noise burst runs to record 2's end and ends in the dead time; at 60 Hz
    mains a rectifier ring starts 0-0.6 ms before record 3 (it stays below the threshold),
    and the simulator's click comes 2.5 ms into record 3: both are found (before: the click
    was taken for the burst going on and dropped, 0 of 4 at each level)."""
    t_b = 2 * PER + L - 0.1
    for j, d in enumerate((-0.0006, -0.0004, -0.0002, 0.0)):
        def f(tt, rng, d=d):
            out = _buzz(tt, 60.0, buzz, lag=T3 + d)
            out += np.where((tt >= t_b) & (tt < 2 * PER + L), 2e-3, 0.0) * rng.normal(
                0.0, 1.0, len(tt))
            if abs(tt[0] - T3) < 1e-9:
                out += ca.synth_click(N, FS, int(round(0.0025 * FS)), amp, "click",
                                      np.random.default_rng(7))
            return out

        ev = _loop(_records(5, f, seed=5000 + j))
        what = (buzz, amp, d, _fmt(ev))
        assert len([e for e in ev if abs(e["t"] - t_b) < 0.002]) == 1, what
        assert len([e for e in ev if abs(e["t"] - (T3 + 0.0025)) < 0.0015]) == 1, what


# ------------------------------------------------------------------------ HB17-4
@pytest.mark.parametrize("shape", ["noise", "sine"])
def test_hb17_4_a_burst_swelling_early_in_the_next_record_is_counted_once(shape):
    """A 1 mV burst (noise or 3 kHz) from 100 ms before record 2's end, going on into record
    3 and swelling 8 x there 0.5 or 0.7 ms in. Ending 8 ms in: one event, in record 2 at its
    start, about 100 ms; ending 30 ms in: one event, in record 3 from its start (before: two
    events, one in each record)."""
    for m in (0.0005, 0.0007):
        for e in (0.008, 0.030):
            def f(tt, rng, m=m, e=e):
                car = (rng.normal(0.0, 1.0, len(tt)) if shape == "noise" else
                       np.sqrt(2) * np.sin(2 * np.pi * 3000 * tt + 0.3))
                a = (np.where((tt >= T_B) & (tt < T3 + m), 1e-3, 0.0)
                     + np.where((tt >= T3 + m) & (tt < T3 + e), 8e-3, 0.0))
                return a * car

            for s in range(2):
                ev = _loop(_records(5, f, seed=7300 + s))
                what = (shape, m, e, s, _fmt(ev))
                assert len(ev) == 1, what
                if e < 0.015:
                    assert abs(ev[0]["t"] - T_B) < 0.003 and abs(ev[0]["dur"] - 0.1) < 0.013, what
                else:
                    assert abs(ev[0]["t"] - T3) < 0.003 and abs(ev[0]["dur"] - e) < 0.005, what
