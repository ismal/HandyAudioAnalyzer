"""Fifteenth review, Hum & noise tab: the Crackle hunter / warm-up log (HB15-1, HB15-2).

HB15-1  after a burst that runs to a record's end and ends in the dead time, a separate click
        or pop in the next record's first ms is found: only an event loud from the record's
        first samples is the burst's last ms (HB14-2).
HB15-2  a burst that ends in the dead time is found when the next record starts, a few ms in,
        with a separate pop of 10 ms or more: that pop, back at the noise within its record,
        does not make the record start loud.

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


def _add(x, i0, i1, shape, rng, amp):
    """A burst of amp V rms in x[i0:i1]: noise, or a 5 kHz oscillation."""
    n = i1 - i0
    x[i0:i1] += (rng.normal(0.0, amp, n) if shape == "noise" else
                 amp * np.sqrt(2) * np.sin(2 * np.pi * 5000 * np.arange(n) / FS))


def _records(n_rec, bursts, seed, buzz=0.0, click=None):
    """n_rec records of 50 µV noise, back to back with the simulated dead time, 16 bit at
    ±0.8 V; with buzz > 0 also 3 mV hum and a rectifier ring (3 kHz, τ 3 ms, buzz V peak)
    after each charging pulse. bursts: (record, start s, end s, shape, V rms); click:
    (record, time s, V), the simulator's click (synth_click)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_rec):
        t0 = k * PER
        tt = t0 + np.arange(N) / FS
        x = rng.normal(0.0, NOISE, N)
        if buzz:
            ph = np.mod(tt, 1 / 100.06)
            x += (3e-3 * np.sin(2 * np.pi * 50.03 * tt)
                  + buzz * np.exp(-ph / 0.003) * np.sin(2 * np.pi * 3000 * ph))
        for kb, a, b, shape, amp in bursts:
            if kb == k:
                _add(x, int(round(a * FS)), min(N, int(round(b * FS))), shape, rng, amp)
        if click is not None and click[0] == k:
            x += ca.synth_click(N, FS, int(click[1] * FS), click[2], "click",
                                np.random.default_rng(seed))
        q = 1.6 / 2 ** 16
        out.append((t0, [np.round(x / q) * q]))
    return out


def _found(ev, t, tol):
    return [e for e in ev if abs(e["t"] - t) < tol]


def _burst_and_pop(ev, t_burst, t_pop, what):
    """Exactly two events: the 100 ms burst at its start (about its length) and the pop."""
    assert len(ev) == 2, (what, [(round(e["t"], 4), round(e["dur"] * 1e3, 1)) for e in ev])
    b = _found(ev, t_burst, 0.003)
    assert len(b) == 1 and abs(b[0]["dur"] - 0.1) < 0.013, (what, "burst", b)
    assert len(_found(ev, t_pop, 0.004)) == 1, (what, "pop")


# ------------------------------------------------------------------------ HB15-1
@pytest.mark.parametrize("shape", ["sine", "noise"])
def test_hb15_1_a_pop_after_a_burst_ended_in_the_dead_time_is_found(shape):
    """A 100 ms, 2 mV burst runs to record 2's end and ends in the dead time; a separate 3-8,
    6-10 or 8-14 ms pop of 5 mV in record 3: both are found (before: the pop was taken for
    the burst's last ms and dropped, 0 of 18). A burst going on 3 ms into record 3 is still
    one event, at its start in record 2 (HB14-2)."""
    t_b = 2 * PER + L - 0.1
    for i, (a, b) in enumerate(((0.003, 0.008), (0.006, 0.010), (0.008, 0.014))):
        ev = _loop(_records(5, [(2, L - 0.1, L, shape, 2e-3), (3, a, b, shape, 5e-3)],
                            seed=11 + i))
        _burst_and_pop(ev, t_b, 3 * PER + a, (shape, a, b))
    ev = _loop(_records(5, [(2, L - 0.097, L, shape, 2e-3), (3, 0.0, 0.003, shape, 2e-3)],
                        seed=15))
    assert len(ev) == 1 and abs(ev[0]["t"] - (2 * PER + L - 0.097)) < 0.003, [
        (round(e["t"], 4), round(e["dur"] * 1e3, 1)) for e in ev]


def test_hb15_1_a_click_after_a_burst_on_a_rectifier_buzz_is_found():
    """The same with a 0.5 mV peak 100 Hz rectifier ring: the simulator's 3 mV click 2.5, 4
    or 6 ms into record 3, after a 100 ms, 2 mV noise burst to record 2's end, is found,
    and so is the burst (before: the buzz's loud first block made every click in it the
    burst's last ms, 0 of 4 at each time)."""
    t_b = 2 * PER + L - 0.1
    for t_click in (0.0025, 0.004, 0.006):
        for s in range(3):
            ev = _loop(_records(5, [(2, L - 0.1, L, "noise", 2e-3)], seed=500 + s,
                                buzz=0.5e-3, click=(3, t_click, 3e-3)))
            assert len(_found(ev, t_b, 0.003)) == 1, (t_click, s, "burst")
            assert len(_found(ev, 3 * PER + t_click, 0.002)) == 1, (t_click, s, [
                (round(e["t"], 4), round(e["dur"] * 1e3, 1)) for e in ev])


# ------------------------------------------------------------------------ HB15-2
def test_hb15_2_a_burst_ended_in_the_dead_time_is_found_before_a_pop():
    """A 100 ms, 2 mV burst runs to record 2's end and ends in the dead time; record 3 has a
    separate 20 mV pop of 10, 20 or 50 ms starting 2-12 ms in: both are found, the burst at
    its start with its length (before: the pop made record 3 start loud, so the burst was
    taken for a new noise level and lost, e.g. 0 of 3 for a 20 ms pop)."""
    t_b = 2 * PER + L - 0.1
    i = 0
    for shape in ("noise", "sine"):
        for s, d in ((0.002, 0.020), (0.004, 0.010), (0.008, 0.050), (0.012, 0.020)):
            ev = _loop(_records(5, [(2, L - 0.1, L, shape, 2e-3),
                                    (3, s, s + d, shape, 20e-3)], seed=40 + i))
            _burst_and_pop(ev, t_b, 3 * PER + s, (shape, s, d))
            i += 1


def test_hb15_2_head_noise_of_a_record_with_a_pop_after_a_quiet_start():
    """head_noise: a 20 ms pop after the record's first 3 ms of noise, back at the noise
    after it: the noise (before: inf); the same pop from the first sample (a burst going on
    from the record before) and a rise that lasts: inf, as before."""
    rng = np.random.default_rng(3)
    for start, n_ms, finite in ((0.003, 20, True), (0.006, 30, True), (0.0, 20, False),
                                (0.003, 600, False)):
        x = rng.normal(0.0, NOISE, N)
        _add(x, int(start * FS), int((start + n_ms * 1e-3) * FS), "noise", rng, 20e-3)
        h = ca.head_noise(ca.highpass(x, FS), FS, NOISE)
        assert np.isfinite(h) == finite, (start, n_ms, h)
        if finite:
            assert h < 1.5 * NOISE, (start, n_ms, h)
