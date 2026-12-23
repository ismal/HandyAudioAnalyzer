"""Eighteenth review, Hum & noise tab: the Crackle hunter / warm-up log (HB18-1 .. HB18-7).

HB18-1  after a rise of the noise, a burst is one event with its own duration (its blocks no
        longer raise the threshold under it).
HB18-2, HB18-5  a pop at the moment the noise rises for good is found.
HB18-3  frying or dense crackle that lasts longer than 0.5 s is an event, whatever its
        spectrum, and the verdict names it; steady noise, also in a narrow band or on a
        rectifier buzz, is still a noise level.
HB18-4  a loud pop 0.5-1 ms into a record does not hide the burst before it, or itself.
HB18-6  after a rise, a burst that ends in the dead time is found.
HB18-7  a pop that decays across a record's end is one event, with its own start and peak.

Through crackle.CrackleWorker with a simulated device that plays given signals; no HS3, no
window. The cases marked "guard" passed before the change too.
"""
import gc
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication                            # noqa: E402

import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402

FS, N = crackle.FS, crackle.N
L = N / FS                                  # one record, 0.67 s
PER = L + crackle.SIM_DEAD                  # ... and the dead time after it
NOISE = 50e-6


@pytest.fixture(scope="module", autouse=True)
def _app():
    app = QApplication.instance() or QApplication([])
    gc.disable()
    yield app
    gc.enable()


@pytest.fixture
def log(monkeypatch):
    """log(n_rec, f, seed): the events of a log of n_rec records of 50 µV noise plus f(tt,
    rng) (tt: time since the log's start; one signal, or a list of one per channel), 16 bit
    at ±0.8 V, recorded and analysed by the worker. No hum figures: they are not used."""
    monkeypatch.setattr(ca.ha, "analyze", lambda *a, **k: SimpleNamespace(
        hum_rms=1e-4, noise_rms=5e-5, mains=50.0))

    def run(n_rec, f, seed, channels=(0,)):
        rng = np.random.default_rng(seed)

        class Play(crackle.SimCrackle):
            def capture(self, should_stop=None):
                tt = self.t + np.arange(N) / FS
                self.t += PER
                xs = f(tt, rng)
                xs = [x + rng.normal(0.0, NOISE, N)
                      for x in (xs if isinstance(xs, list) else [xs])]
                q = 1.6 / 2 ** 16
                return [np.clip(np.round(x / q) * q, -0.8, 0.8 - q) for x in xs]

        monkeypatch.setattr(crackle, "SimCrackle", Play)
        w = crackle.CrackleWorker(SimpleNamespace(
            simulate=True, channels=list(channels), range=0.8, duration=n_rec * PER - 0.01,
            factor=8.0, mains=50.0, run=1, open_timeout=1.0, seed=0))
        recs, failed = [], []
        w.record.connect(recs.append)
        w.failed.connect(failed.append)
        w.run()
        assert not failed and len(recs) == n_rec
        return [e for r in recs for e in r["events"]]

    return run


def _rise(tt, rng, t, g, ramp=1e-9):
    """What makes the noise g x as loud from t on, over ramp s."""
    k = np.clip((tt - t) / ramp, 0.0, 1.0)
    return NOISE * np.sqrt((1 + (g - 1) * k) ** 2 - 1) * rng.normal(0.0, 1.0, len(tt))


def _on(tt, t, dur, x):
    return np.where((tt >= t) & (tt < t + dur), x, 0.0)


def _lowpassed(x, fc, order):
    """x through a roll-off of 6 dB / octave (order 1) or 12 (order 2) from fc on."""
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return np.fft.irfft(np.fft.rfft(x) / np.sqrt(1 + (f / fc) ** (2 * order)), len(x))


def _ring(tt, t, peak, f0, tau):
    q = np.clip(tt - t, 0.0, None)
    return np.where(tt >= t, peak * np.exp(-q / tau) * np.sin(2 * np.pi * f0 * q), 0.0)


def _buzz(tt, fm, peak):
    """3 mV of hum at fm and a rectifier's ring (3 kHz, τ 3 ms) after each charging pulse."""
    return (3e-3 * np.sin(2 * np.pi * fm * tt)
            + _ring(np.mod(tt, 1 / (2 * fm)), 0.0, peak, 3000.0, 0.003))


def _fmt(ev):
    return [(round(e["t"], 4), round(e["dur"] * 1e3, 1), round(e["peak"] * 1e3, 2))
            for e in ev]


# ------------------------------------------------------------------------ HB18-1
@pytest.mark.parametrize("kind, g", [("noise", 5.0), ("sine", 10.0)])
def test_hb18_1_bursts_after_a_noise_rise_are_whole(log, kind, g):
    """The noise rises g x in record 4 and stays; a 50 ms burst of 12 x the new noise in each
    of records 5-8: four events of 50 ms (before: in pieces, or a few ms long)."""
    times = [k * PER + x for k, x in ((5, 0.21), (6, 0.318), (7, 0.402), (8, 0.277))]

    def f(tt, rng):
        x = _rise(tt, rng, 4 * PER + 0.3, g)
        for t in times:
            x += _on(tt, t, 0.05, 12 * g * NOISE
                     * (rng.normal(0.0, 1.0, N) if kind == "noise"
                        else np.sqrt(2) * np.sin(2 * np.pi * 5000 * (tt - t))))
        return x

    ev = log(10, f, seed=1)
    assert len(ev) == 4, _fmt(ev)
    for e, t in zip(ev, times):
        assert abs(e["t"] - t) < 0.002 and abs(e["dur"] - 0.05) < 0.003, _fmt(ev)


# ------------------------------------------------------------------- HB18-2, HB18-5
@pytest.mark.parametrize("pop", ["ring", "noise30", "noise15", "noise150"])
def test_hb18_2_5_a_pop_at_the_moment_the_noise_rises_is_found(log, pop):
    """The noise rises 5 x and stays; at that moment a 30 mV ring (τ 7.5 ms), a 10 mV rms
    noise burst of 30 ms, one of 2 mV and 15 ms, or one of 10 mV and 150 ms, up to 20 ms
    before the record's end: one event, from there (before: none in most positions)."""
    for pos in (0.25, 0.4, 0.5):
        t = 3 * PER + pos

        def f(tt, rng):
            z = rng.normal(0.0, 1.0, N)
            return _rise(tt, rng, t, 5.0) + {
                "ring": lambda: _ring(tt, t, 30e-3, 2500.0, 0.0075),
                "noise30": lambda: _on(tt, t, 0.030, 10e-3 * z),
                "noise15": lambda: _on(tt, t, 0.015, 2e-3 * z),
                "noise150": lambda: _on(tt, t, 0.150, 10e-3 * z)}[pop]()

        ev = log(6, f, seed=2)
        assert len(ev) == 1 and abs(ev[0]["t"] - t) < 0.002, (pos, _fmt(ev))
        if pop != "ring":
            assert abs(ev[0]["dur"] - float(pop[5:]) / 1e3) < 0.004, (pos, _fmt(ev))


def test_hb18_2_a_pop_at_a_rise_in_a_records_last_ms_is_found(log):
    """The same, a 15 or 25 ms, 10 mV rms noise burst 5 or 10 ms before the record's end,
    ended in the dead time or just before the next record: found from its start (it was
    lost: its few blocks were all the record showed of the new noise)."""
    for before_end, dur in ((0.005, 0.015), (0.01, 0.015), (0.01, 0.025)):
        t = 3 * PER + L - before_end
        ev = log(6, lambda tt, rng: _rise(tt, rng, t, 5.0)
                 + _on(tt, t, dur, 10e-3 * rng.normal(0.0, 1.0, N)), seed=3)
        assert len(ev) == 1 and abs(ev[0]["t"] - t) < 0.002, (before_end, dur, _fmt(ev))
        assert ev[0]["peak"] > 0.02, (before_end, dur, _fmt(ev))


# ------------------------------------------------------------------------ HB18-3
def _episode(kind, t, dur, seed):
    """f(tt, rng) of 1.5 mV noise from t on for dur s: its level in log-normal steps every
    3 ms (frying, σ 0.3), or 3000 short pops a second (dense crackle), or steady."""
    r = np.random.default_rng(seed)
    if kind == "crackle":
        n = int(dur * FS)
        x = np.zeros(n + 200)
        for i in r.integers(0, n, int(3000 * dur)):
            x[i:i + 60] += r.normal() * np.exp(-np.arange(60) / 15.0)
        x *= 2e-3 / np.std(x)
    steps = np.exp(0.3 * r.normal(0.0, 1.0, int(dur / 0.003) + 2))

    def f(tt, rng):
        k = np.round((tt - t) * FS).astype(int)
        if kind == "crackle":
            return np.where((k >= 0) & (k < len(x)), x[np.clip(k, 0, len(x) - 1)], 0.0)
        env = (steps[np.clip((k / FS / 0.003).astype(int), 0, len(steps) - 1)]
               if kind == "frying" else 1.0)
        return _on(tt, t, dur, 1.5e-3 * env * rng.normal(0.0, 1.0, N))
    return f


@pytest.mark.parametrize("kind", ["frying", "crackle"])
@pytest.mark.parametrize("dur", [0.8, 2.5])
def test_hb18_3_long_frying_and_dense_crackle_are_events(log, kind, dur):
    """An episode of 0.8 or 2.5 s, 30 x the noise: events, from its start on, over most of it
    (before: none, or a few single peaks)."""
    t = 2 * PER + 0.35
    ev = log(8, _episode(kind, t, dur, seed=4003), seed=5)
    assert ev and abs(ev[0]["t"] - t) < 0.003 and len(ev) < 8, _fmt(ev)
    assert sum(e["dur"] for e in ev) > 0.7 * dur, _fmt(ev)


@pytest.mark.parametrize("kind, spread, fc, order", [
    ("noise", 0.3, 40e3, 1), ("noise", 0.3, 15e3, 1), ("noise", 0.5, 3e3, 2),
    ("oscillation", 0.5, 0, 0)])
def test_hb18_3_long_frying_of_any_spectrum_is_an_event(log, kind, spread, fc, order):
    """As above, 0.8 and 2.5 s, but of noise rolled off as an output transformer does it, or
    more, or an 8 kHz oscillation whose level jumps: events over most of it (rolled-off
    frying was still taken for steady noise in the first repair, all of it before)."""
    for i, dur in enumerate((0.8, 2.5)):
        t = 2 * PER + 0.35
        g = np.exp(spread * np.random.default_rng(40 + i).normal(0, 1, int(dur / 0.004) + 2))

        def f(tt, rng):
            x = (_lowpassed(rng.normal(0.0, 1.0, N), fc, order) if kind == "noise"
                 else np.sqrt(2) * np.sin(2 * np.pi * 8000 * tt))
            return _on(tt, t, dur, 1.5e-3 * x * g[np.clip(((tt - t) / 0.004).astype(int), 0,
                                                          len(g) - 1)])

        ev = log(8, f, seed=50 + i)
        assert ev and abs(ev[0]["t"] - t) < 0.004, (dur, _fmt(ev))
        assert sum(e["dur"] for e in ev) > 0.7 * dur, (dur, _fmt(ev))


@pytest.mark.parametrize("fc, order", [(20e3, 1), (1e3, 2), (4e3, None)])
def test_hb18_3_steady_hiss_of_any_spectrum_is_a_noise_level(log, fc, order):
    """Guard: 0.8 mV rms of hiss that comes on and stays, or stops after 2 s, rolled off from
    20 or 1 kHz on, or of 3.4-4.6 kHz only (its level scatters more, the narrower its band;
    the first repair took that for frying): no events."""
    f = np.fft.rfftfreq(N, 1 / FS)

    def hiss(rng):
        x = rng.normal(0.0, 1.0, N)
        x = (_lowpassed(x, fc, order) if order
             else np.fft.irfft(np.fft.rfft(x) * (np.abs(f - fc) < 600), N))
        return 0.8e-3 * x / np.std(np.fft.irfft(np.fft.rfft(x) * (f > 1000), N))

    for i, dur in enumerate((99.0, 2.0)):
        t = 2 * PER + 0.35
        ev = log(8, lambda tt, rng: _on(tt, t, dur, hiss(rng)), seed=70 + i)
        assert ev == [], (dur, _fmt(ev))


def test_hb18_3_the_verdict_names_a_long_burst():
    """One burst of 8 s in 30 min is 0.03 events per minute: the verdict still names it; not
    when it is in both channels, nor a short burst."""
    st = dict(hum=1e-3, noise=1e-4, dc=0.0)
    recs = [dict(t=i * PER, dur=L, ch={0: st, 1: st}) for i in range(int(1800 / PER))]

    def lines(*ev):
        ev = [dict(t=60.0 * i, ch=ch, peak=0.01, dur=dur, kind="burst", both=both,
                   clipped=False) for i, (ch, dur, both) in enumerate(ev)]
        return ca.verdict(ca.summarize(recs, ev, [0, 1]), [0, 1])

    v = lines((0, 8.0, False))
    assert len(v) == 1 and v[0][0] == "warn" and "CH1: 8.0 s of frying" in v[0][1], v
    v = lines((1, 1.0, False), *[(1, 0.1, False)] * 4)
    assert ["occasional click" in t for _, t in v] == [True, False], v
    assert "0.14 per minute" in v[0][1] and "CH2: 1.0 s of frying" in v[1][1], v
    assert lines((0, 0.4, False)) == []
    assert not any("frying" in t for _, t in lines((0, 8.0, True), (1, 8.0, True)))


@pytest.mark.parametrize("fm, buzz", [(50.03, 0.0), (49.97, 0.4e-3), (60.0, 0.4e-3)])
def test_hb18_3_steady_noise_is_still_a_noise_level(log, fm, buzz):
    """Guard: 1.5 mV of steady noise for 0.8 or 2.5 s, or a rise by 3 or 10 x that stays,
    with and without a rectifier's buzz: no events."""
    t = 2 * PER + 0.35
    fs = [_episode("steady", t, dur, seed=1) for dur in (0.8, 2.5)]
    fs += [lambda tt, rng, g=g, r=r: _rise(tt, rng, t, g, r)
           for g, r in ((3, 0.3), (10, 0.02))]
    for i, f in enumerate(fs):
        ev = log(8, lambda tt, rng: f(tt, rng) + _buzz(tt, fm, buzz), seed=10 + i)
        assert ev == [], (i, _fmt(ev))


def test_hb18_3_the_last_ms_of_a_louder_noise_are_no_event(log):
    """Guard: noise 20 x as loud for 2.4 s that stops 5, 10 or 30 ms into a record: the
    part at that record's start is the noise's, not a burst."""
    for ms in (5, 10, 30):
        t = 2 * PER + 0.35
        f = _episode("steady", t, 5 * PER + ms / 1e3 - t, seed=1)
        ev = log(7, f, seed=20 + ms)
        assert ev == [], (ms, _fmt(ev))


# ------------------------------------------------------------------------ HB18-4
@pytest.mark.parametrize("kind, peak, d", [("noise", 0.1, 0.7), ("ring", 0.1, 0.5),
                                           ("ring", 0.3, 1.0)])
def test_hb18_4_a_pop_just_after_a_burst_in_the_dead_time(log, kind, peak, d):
    """A 100 ms, 2 mV burst to record 2's end, ended in the dead time; d ms into record 3 a
    5 ms noise burst or a 3 kHz ring (τ 2 ms) of 100-300 mV: both are found (before: the
    high-pass's ringing ahead of the pop was taken for the burst going on, one was lost)."""
    t_b, t_p = 2 * PER + L - 0.1, 3 * PER + d / 1e3

    def f(tt, rng):
        z = rng.normal(0.0, 1.0, N)
        return _on(tt, t_b, 0.11, 2e-3 * z) + (
            _on(tt, t_p, 0.005, 0.4 * peak * z) if kind == "noise"
            else _ring(tt, t_p, peak, 3000.0, 0.002))

    for s in range(2):
        ev = log(5, f, seed=60 + s)
        assert len(ev) == 2, _fmt(ev)
        assert abs(ev[0]["t"] - t_b) < 0.003 and abs(ev[1]["t"] - t_p) < 0.002, _fmt(ev)
        assert ev[1]["peak"] > 0.3 * peak, _fmt(ev)       # (2 ms from the edge on)


# ------------------------------------------------------------------------ HB18-6
@pytest.mark.parametrize("kind", ["noise", "sine"])
def test_hb18_6_a_burst_into_the_dead_time_soon_after_a_rise(log, kind):
    """The noise rises 5 x in record 5 and stays; a 100 ms burst of 12 x the new noise ends
    10 ms after the end of record 5 (of the rise), 6 or 8: one event (before: none)."""
    for k in (5, 6, 8):
        t = k * PER + L - 0.09

        def f(tt, rng):
            z = (rng.normal(0.0, 1.0, N) if kind == "noise"
                 else np.sqrt(2) * np.sin(2 * np.pi * 5000 * (tt - t)))
            return _rise(tt, rng, 5 * PER + 0.2, 5.0) + _on(tt, t, 0.1, 3e-3 * z)

        ev = log(10, f, seed=30 + k)
        assert len(ev) == 1 and abs(ev[0]["t"] - t) < 0.002, (k, _fmt(ev))
        assert ev[0]["dur"] > 0.085, (k, _fmt(ev))


# ------------------------------------------------------------------------ HB18-7
@pytest.mark.parametrize("before_end", [0.02, 0.05, 0.08])
def test_hb18_7_a_pop_decaying_across_a_records_end(log, before_end):
    """A 300 mV ring (3 kHz, τ 20 ms) so long before record 2's end: one event, at its start,
    with its peak, about 140 ms long, also when record 3 is the log's last (before: from
    record 3's start, 2-36 mV)."""
    t = 2 * PER + L - before_end
    for n_rec in (4, 5):
        ev = log(n_rec, lambda tt, rng: _ring(tt, t, 0.3, 3000.0, 0.02), seed=11)
        assert len(ev) == 1 and abs(ev[0]["t"] - t) < 0.004, _fmt(ev)
        assert ev[0]["peak"] > 0.25 and 0.12 < ev[0]["dur"] < 0.16, _fmt(ev)
        assert ev[0]["kind"] == "burst"


def test_hb18_7_both_channels_across_a_records_end(log):
    """The ring in CH1 across the record's end, a 5 ms one at the same moment in CH2, and
    later a click in CH2 only: the first two are marked as in both channels."""
    t = 2 * PER + L - 0.05

    def f(tt, rng):
        return [_ring(tt, t, 0.3, 3000.0, 0.02),
                sum(_ring(tt, a, 0.05, 3000.0, 0.001) for a in (t, 3 * PER + 0.3))]

    ev = sorted(log(5, f, seed=12, channels=(0, 1)), key=lambda e: (e["ch"], e["t"]))
    assert [(e["ch"], e["both"]) for e in ev] == [(0, True), (1, True), (1, False)], _fmt(ev)
    assert ev[0]["peak"] > 0.25 and abs(ev[0]["t"] - t) < 0.004, _fmt(ev)


@pytest.mark.parametrize("dur, before_end, least", [(0.45, 0.25, 0.17), (0.3, 0.0113, 0.25)])
def test_hb18_7_a_burst_across_the_end_of_the_logs_first_record(log, dur, before_end, least):
    """A 5 kHz oscillation of 5 mV across the end of record 1, where no earlier record gives
    the noise: its own blocks set the noise there, and the rest of it, in record 2, was lost
    against that ('No clicks or crackles in the log', or the first 11 ms alone)."""
    t = L - before_end
    ev = log(5, lambda tt, rng: _on(tt, t, dur, 5e-3 * np.sin(2 * np.pi * 5e3 * (tt - t))),
             seed=15)
    assert ev and max(e["dur"] for e in ev) > least, _fmt(ev)
    assert sum(e["dur"] for e in ev) < dur + 0.01, _fmt(ev)


@pytest.mark.parametrize("ch", [0, 1])
@pytest.mark.parametrize("before_end", [0.05, 0.3, 0.45])
def test_hb18_7_a_rise_in_the_other_channel_is_no_event_in_both(log, ch, before_end):
    """The noise of both channels rises 6 x for good so long before record 4's end, with a
    10 mV click in one of them 1 ms later: one event, not marked as in both channels (the
    other channel's rise was still undecided at the record's end)."""
    t = 3 * PER + L - before_end

    def f(tt, rng):
        xs = [_rise(tt, rng, t, 6.0) for _ in (0, 1)]
        xs[ch] = xs[ch] + _ring(tt, t + 0.001, 10e-3, 4e3, 1e-3)
        return xs
    ev = log(7, f, seed=3, channels=(0, 1))
    assert [(e["ch"], e["both"]) for e in ev] == [(ch, False)], _fmt(ev)


@pytest.mark.parametrize("n_rec", [2, 3])
def test_hb18_7_a_held_back_event_is_not_lost_when_the_log_ends(log, n_rec):
    """An oscillation in CH1 over the end of record 2 and a click in CH2 at its start, which
    waits for the verdict on it: given out also when the log ends there."""
    t = PER + L - 0.3

    def f(tt, rng):
        return [_on(tt, t, 0.6, 5e-3 * np.sin(2 * np.pi * 5e3 * (tt - t))),
                _ring(tt, t, 10e-3, 4e3, 2e-3)]
    ev = [e for e in log(n_rec, f, seed=16, channels=(0, 1)) if e["ch"] == 1]
    assert len(ev) == 1 and abs(ev[0]["t"] - t) < 0.002, _fmt(ev)


def test_hb18_7_a_held_back_event_outlives_a_failed_analysis(monkeypatch, tmp_path):
    """CH2 fries for 2 s from the end of record 2 on, with a pop in CH1 at its start that waits
    for the verdict; a sample of record 4 is invalid and the analysis ends with that error. The
    pop is in the page's table, count and CSV all the same, and the log's length stays that of
    the records analysed. The CSV's events are in the order of their times."""
    def analyze(xs, *a, **k):
        if not np.all(np.isfinite(xs)):
            raise ValueError("The record holds invalid samples (NaN or infinite).")
        return SimpleNamespace(hum_rms=1e-4, noise_rms=5e-5, mains=50.0)
    monkeypatch.setattr(ca.ha, "analyze", analyze)
    t, rng = PER + L - 0.12, np.random.default_rng(17)
    lev = np.random.default_rng(18).uniform(0.4, 1.6, 400)

    class Play(crackle.SimCrackle):
        def capture(self, should_stop=None):
            tt = self.t + np.arange(N) / FS
            k = round(self.t / PER)
            self.t += PER
            x1 = rng.normal(0.0, NOISE, N) + _ring(tt, t + 0.001, 20e-3, 4e3, 1e-3)
            x2 = rng.normal(0.0, NOISE, N) + _on(
                tt, t, 2.0, 2e-3 * lev[(tt * 100).astype(int) % 400] * rng.normal(0, 1, N))
            if k == 3:
                x1[1000] = np.nan
            return [x1, x2]
    monkeypatch.setattr(crackle, "SimCrackle", Play)
    w = crackle.CrackleWorker(SimpleNamespace(
        simulate=True, channels=[0, 1], range=0.8, duration=6 * PER, factor=8.0, mains=50.0,
        run=1, open_timeout=1.0, seed=0))
    recs, failed = [], []
    w.record.connect(recs.append)
    w.failed.connect(failed.append)
    w.run()
    assert failed and "invalid samples" in failed[0], failed
    ev = [e for r in recs for e in r["events"] if e["ch"] == 0]
    assert len(ev) == 1 and abs(ev[0]["t"] - t - 0.001) < 0.002, _fmt(ev)
    assert recs[-1]["ch"] == {} and abs(recs[-1]["t"] - recs[-2]["t"] - L) < 1e-9
    page = crackle.CracklePage()
    for r in recs:
        page.add_record(r)
    page.flush()
    assert page.table.rowCount() == len(page.events) and page.events.count(ev[0]) == 1
    s = ca.summarize(page.records, page.events, [0, 1])
    assert s["ch"][0]["n"] == 1 and abs(s["elapsed"] - recs[-2]["t"] - L) < 1e-9
    page.events.append(dict(ev[0], t=0.1))              # (one that came late)
    crackle.write_csv(str(tmp_path / "c.csv"), page)
    rows = (tmp_path / "c.csv").read_text(encoding="utf-8").splitlines()
    i = rows.index(",".join(crackle.EVENT_HEADER))
    times = [float(r.split(",")[0]) for r in rows[i + 1:]]
    assert len(times) == len(page.events) and times == sorted(times)
    page.deleteLater()


def test_hold_back():
    """Kept back are the events within 3 ms of an undecided one in the other channel."""
    def e(ch, t):
        return dict(ch=ch, t=t)
    evs = [e(0, 1.0), e(1, 1.0), e(1, 1.01), e(1, 0.998)]
    assert ca.hold_back(evs, [e(0, 1.0)]) == ([evs[0], evs[2]], [evs[1], evs[3]])
    assert ca.hold_back(evs, []) == (evs, []) and ca.hold_back([], [e(0, 1.0)]) == ([], [])


def test_hb18_7_a_rise_across_a_records_end_leaves_the_pops_on_it(log):
    """Guard: the noise rises 8 x 100 ms before record 2's end and stays, with a click 50 ms
    after: the rise waits for record 3 and is a noise level; the click is one event."""
    t = 2 * PER + L - 0.1
    ev = log(5, lambda tt, rng: _rise(tt, rng, t, 8.0) + _ring(tt, t + 0.05, 30e-3, 4e3, 3e-4),
             seed=13)
    assert len(ev) == 1 and abs(ev[0]["t"] - t - 0.05) < 0.002, _fmt(ev)


# ------------------------------------------------------------------------ the converter
def test_no_events_below_three_steps_of_the_converter(log):
    """A power-on transient clips for 0.6 s (a constant code, no noise at all): no events of
    a few microvolts or less in it (one step at ±0.8 V is 24 µV). Nor are there any in 5 µV
    of noise, a last digit that toggles now and then."""
    t = 2 * PER + 0.2
    ev = log(7, lambda tt, rng: np.where(
        tt >= t, 5.0 * np.exp(-np.clip(tt - t, 0, None) / 0.35)
        * (1 - np.exp(-np.clip(tt - t, 0, None) / 0.004)), 0.0), seed=14)
    assert ev and min(e["peak"] for e in ev) > 73e-6, _fmt(ev)
    q = 1.6 / 2 ** 16
    x = q * np.round(np.random.default_rng(5).normal(0.0, 5e-6, N) / q)
    assert len(np.unique(x)) > 1
    assert ca.analyze_record(x, FS, rng=0.8, carry={})[1] == []


# ------------------------------------------------------------------------ the reference
def test_hb18_1_6_the_reference_follows_a_rise_at_once():
    """SigmaTracker: the median of the last records, or the new noise level from its record
    on (the median since the rise), until the noise falls."""
    tr = ca.SigmaTracker()
    assert tr.ref(0) is None
    for _ in range(10):
        tr.add(0, 1.0)
    tr.add(0, 1.0, 5.0)
    assert tr.ref(0) == 5.0
    for s in (6.0, 6.0, 40.0):              # still rising a little; one odd record
        tr.add(0, s)
    assert tr.ref(0) == 6.0
    tr.add(0, 1.0)
    assert tr.ref(0) == 1.0
