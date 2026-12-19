"""Sixteenth review, Hum & noise tab: the Crackle hunter / warm-up log (HB16-1).

HB16-1  a burst that runs on unbroken across the dead time into the next record is counted
        once, also when it swells there (more than 2.5 x its level in the record's first
        0.5 ms) or a separate pop follows it within about 10 ms: whether the record goes on
        from the one before is judged by the burst's own level, not by the louder part after.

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
T_B = 2 * PER + L - 0.1                     # the burst's start, 100 ms before record 2's end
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


def _records(n_rec, parts, shape, seed):
    """n_rec records of 50 µV noise, back to back with the simulated dead time, 16 bit at
    ±0.8 V, cut from one continuous signal: parts (start s, end s, V rms) in time since the
    log's start, each noise or a 5 kHz oscillation (one phase throughout, so parts that
    touch are one unbroken burst)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_rec):
        t0 = k * PER
        tt = t0 + np.arange(N) / FS
        x = rng.normal(0.0, NOISE, N)
        carrier = (rng.normal(0.0, 1.0, N) if shape == "noise" else
                   np.sqrt(2) * np.sin(2 * np.pi * 5000 * tt))
        for a, b, amp in parts:
            x += np.where((tt >= a) & (tt < b), amp, 0.0) * carrier
        q = 1.6 / 2 ** 16
        out.append((t0, [np.round(x / q) * q]))
    return out


def _fmt(ev):
    return [(round(e["t"], 4), round(e["dur"] * 1e3, 1)) for e in ev]


@pytest.mark.parametrize("shape", ["noise", "sine"])
def test_hb16_1_a_burst_that_swells_across_the_dead_time_is_counted_once(shape):
    """One unbroken 2 mV burst from 100 ms before record 2's end, through the dead time,
    into record 3, where it swells to 3 or 5 x after 1-2 ms. Ending 8-10 ms in: one event,
    in record 2 at its start, 100 ms (before: a second one at record 3's start, 3 of 3).
    Ending 30 ms in: one event, in record 3 from its start (before: the record 2 part as
    well), as for a burst that does not swell."""
    for i, (g, m, e) in enumerate(((3.0, 0.001, 0.008), (5.0, 0.001, 0.008),
                                   (5.0, 0.002, 0.010), (3.0, 0.001, 0.030),
                                   (5.0, 0.002, 0.030))):
        for s in range(2):
            parts = [(T_B, T3 + m, 2e-3), (T3 + m, T3 + e, g * 2e-3)]
            ev = _loop(_records(5, parts, shape, seed=1600 + 10 * i + s))
            what = (shape, g, m, e, s, _fmt(ev))
            assert len(ev) == 1, what
            if e < 0.015:
                assert abs(ev[0]["t"] - T_B) < 0.003 and abs(ev[0]["dur"] - 0.1) < 0.013, what
            else:
                assert abs(ev[0]["t"] - T3) < 0.003 and abs(ev[0]["dur"] - e) < 0.005, what


@pytest.mark.parametrize("shape", ["noise", "sine"])
def test_hb16_1_a_burst_going_on_then_a_pop_is_two_events(shape):
    """The 2 mV burst goes on 3-8 ms into record 3, then after a 3-8 ms gap a separate
    20 mV pop of 15-30 ms: two events, the burst at its start in record 2 (about 100 ms)
    and the pop (before: the burst's last ms at record 3's start as a third event, e.g.
    4 ms on, 6 ms gap)."""
    for i, (c, gap, d) in enumerate(((0.004, 0.006, 0.020), (0.005, 0.007, 0.030),
                                     (0.008, 0.008, 0.030), (0.003, 0.003, 0.020),
                                     (0.003, 0.008, 0.015))):
        t_pop = T3 + c + gap
        parts = [(T_B, T3 + c, 2e-3), (t_pop, t_pop + d, 20e-3)]
        ev = _loop(_records(5, parts, shape, seed=1700 + i))
        what = (shape, c, gap, d, _fmt(ev))
        assert len(ev) == 2, what
        assert abs(ev[0]["t"] - T_B) < 0.003 and abs(ev[0]["dur"] - 0.1) < 0.013, what
        assert abs(ev[1]["t"] - t_pop) < 0.002 and abs(ev[1]["dur"] - d) < 0.005, what
