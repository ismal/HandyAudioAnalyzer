"""Fourteenth review, Hum & noise tab: the Crackle hunter / warm-up log (HB14-1 … HB14-4).

HB14-1  a burst on a rectifier buzz is found however loud: the buzz's loud blocks between
        quiet ones no longer join it into one record-long 'buzz' run, nor make the next
        record start loud; the buzz alone still gives no event (HB13-2).
HB14-2  a burst that ends in the next record's first few ms is found once, in its record.
HB14-3  a burst that comes back to the noise near the end of the log's last record is found.
HB14-4  the records are analysed while the next one is captured: with a device that records
        in real time the log records about 97 % of the time, not about 76 %.

Qt offscreen, Simulate only (a real-time stub of it for HB14-4); settings in a temporary
folder; no HS3.
"""
import os
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox               # noqa: E402

import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402
import settings_store                                                 # noqa: E402

FS, N = crackle.FS, crackle.N
L = N / FS                                  # one record, 0.67 s
PER = L + crackle.SIM_DEAD                  # ... and the dead time after it
NOISE = 50e-6


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    monkeypatch.setattr(crackle, "SIM_TIME", 0.0)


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


def _records(n_rec, bursts, shape, seed, amp=2e-3, buzz=0.0, f_mains=50.03):
    """n_rec records of 50 µV noise, back to back with the simulated dead time; with buzz > 0
    also 3 mV hum and a rectifier ring (3 kHz, τ 3 ms, buzz V peak) after each charging
    pulse, 16 bit at ±0.8 V. bursts: (record, start s, end s) of amp V rms."""
    rng = np.random.default_rng(seed)
    for k in range(n_rec):
        t0 = k * PER
        tt = t0 + np.arange(N) / FS
        x = rng.normal(0.0, NOISE, N)
        if buzz:
            ph = np.mod(tt, 1 / (2 * f_mains))
            x += (3e-3 * np.sin(2 * np.pi * f_mains * tt)
                  + buzz * np.exp(-ph / 0.003) * np.sin(2 * np.pi * 3000 * ph))
        for kb, a, b in bursts:
            if kb == k:
                _add(x, int(round(a * FS)), min(N, int(round(b * FS))), shape, rng, amp)
        if buzz:
            q = 1.6 / 2 ** 16
            x = np.round(x / q) * q
        yield t0, [x]


def _one_event(ev, t, dur, what):
    assert len(ev) == 1, (what, [(round(e["t"] - t, 4), round(e["dur"], 4)) for e in ev])
    e = ev[0]
    assert abs(e["t"] - t) < 0.003, (what, e["t"] - t)
    assert abs(e["dur"] - dur) < 0.1 * dur + 0.003, (what, e["dur"])
    assert e["kind"] == "burst", what


# ------------------------------------------------------------------------ HB14-1
@pytest.mark.parametrize("buzz", [0.5e-3, 1.5e-3])
def test_hb14_1_a_burst_on_a_rectifier_buzz_is_found(buzz):
    """A 100 ms burst (2 or 20 mV rms, a 5 kHz oscillation or noise) on a 0.5 or 1.5 mV peak
    100 Hz rectifier ring: mid-record, at a record's start and at its end (the rest in the
    dead time), each found once with its start and length. Before: the buzz's loud blocks
    joined the burst into one record-long run that the HB13-2 share rule took for the buzz
    (1.5 mV: 3 of 10 found mid-record, however loud the burst)."""
    cases = [(0.25, 0.35), (0.42, 0.52), (0.0, 0.1), (L - 0.1, L)]
    i = 0
    for shape, amp in (("sine", 20e-3), ("noise", 2e-3)):
        for a, b in cases:
            ev = _loop(_records(6, [(4, a, b)], shape, seed=60 + i, amp=amp, buzz=buzz))
            _one_event(ev, 4 * PER + a, b - a, (shape, amp, a, b))
            i += 1


def test_hb14_1_the_buzz_alone_still_gives_no_event():
    """The HB13-2 case at the buzz levels of HB14-1: no event, and the dense-core rule finds
    no burst in loud blocks that alternate with quiet ones, a burst among them still one."""
    for amp in (0.5e-3, 1.5e-3):
        assert _loop(_records(30, [], "sine", seed=7, buzz=amp)) == [], amp
    for period in (2, 3):
        for phase in range(period):
            bs = np.ones(134)
            bs[phase::period] = 4.0
            assert not ca.burst_blocks(bs, sigma_ref=1.0)[0].any(), (period, phase)
            bs[60:80] = 40.0                # a burst on it: its blocks (and a buzz block
            m, lev = ca.burst_blocks(bs, sigma_ref=1.0)     # right next to it), no others
            assert set(range(60, 80)) <= set(np.flatnonzero(m)) <= set(range(59, 81)), (
                period, phase)
            assert np.all(lev[m] == 1.0)


def test_hb14_1_a_buzz_does_not_make_a_record_start_loud():
    """With a 0.5 or 1.5 mV peak buzz, head_noise of each record is the noise between its
    pulses, never inf, and the buzz gives no prev_tail for the next record (before: inf for
    4-7 of 11 records, so a burst at the end of the record before was taken for a new noise
    level, and tails of 133-134 blocks made a burst at the next record's start too long)."""
    for amp in (0.5e-3, 1.5e-3):
        tr = ca.SigmaTracker()
        for k, (t0, xs) in enumerate(_records(12, [], "sine", seed=7, buzz=amp)):
            y = ca.highpass(xs[0], FS)
            ref = tr.ref(0)
            if ref is not None:
                h = ca.head_noise(y, FS, ref)
                assert np.isfinite(h) and h < ref, (amp, k, h, ref)
            st, ev = ca.analyze_record(xs[0], FS, 50.0, ref, y=y, snippets=False)
            tr.add(0, st["sigma"])
            assert st["tail"] == 0 and ev == [], (amp, k, st["tail"], len(ev))


# ------------------------------------------------------------------------ HB14-2
@pytest.mark.parametrize("shape", ["sine", "noise"])
def test_hb14_2_a_burst_ending_just_into_the_next_record_is_found_once(shape):
    """A 100 ms burst of 20 mV rms whose last 0.5-10 ms fall in the next record: one event,
    at its start in the record before, about its length there (before: none at 0.5-2 ms, and
    from 3 ms only a 3.5-4.5 ms event at the next record's start). From 15 ms on it is one
    event in the next record, as before."""
    for i, in_b in enumerate((0.0005, 0.001, 0.002, 0.003, 0.006, 0.010)):
        a = L - (0.1 - in_b)
        ev = _loop(_records(5, [(2, a, L), (3, 0.0, in_b)], shape, seed=80 + i, amp=20e-3))
        _one_event(ev, 2 * PER + a, L - a, (shape, in_b))
    ev = _loop(_records(5, [(2, L - 0.08, L), (3, 0.0, 0.02)], shape, seed=89, amp=20e-3))
    _one_event(ev, 3 * PER, 0.02, (shape, 0.02))


def test_hb14_2_a_short_loud_start_does_not_make_the_record_start_loud():
    """head_noise with one or two loud blocks first (the last ms of a burst): the noise after
    them; with three or more (a burst or a new level going on): inf, as before."""
    rng = np.random.default_rng(5)
    for n_ms, loud in ((2, False), (6, False), (20, True), (L * 1e3, True)):
        x = rng.normal(0.0, NOISE, N)
        _add(x, 0, int(n_ms * 1e-3 * FS), "sine", rng, 20e-3)
        h = ca.head_noise(ca.highpass(x, FS), FS, NOISE)
        assert (h == np.inf) == loud, (n_ms, h)
        if not loud:
            assert h < 1.5 * NOISE, (n_ms, h)


# ------------------------------------------------------------------------ HB14-3
@pytest.mark.parametrize("shape", ["sine", "noise"])
def test_hb14_3_a_burst_near_the_end_of_the_logs_last_record_is_found(shape):
    """A 2 mV rms burst that comes back to the noise 11 ms before the end of the log's last
    record (90 or 290 ms long): found, as in any other record (before: 0 of 6, 'lasts on').
    One that runs to the last block still counts as lasting on: no event."""
    for i, (a, b) in enumerate(((0.571, 0.660), (0.371, 0.660))):
        for last in (True, False):
            ev = _loop(_records(6 if last else 7, [(5, a, b)], shape, seed=90 + i, amp=2e-3))
            _one_event(ev, 5 * PER + a, b - a, (shape, a, b, last))
    assert _loop(_records(6, [(5, L - 0.1, L)], shape, seed=95, amp=2e-3)) == []


# ------------------------------------------------------------------------ HB14-4
def _realtime(mp, delay=0.05, fail_at=None):
    """SimCrackle as the HS3 runs: each record takes its real time and the dead time (its
    clock is real time, as CrackleHS3's), and each channel's analysis at least delay s more.
    fail_at: the capture that raises a device error. Returns the state: the captures, and
    per analysed record and channel (t0, next_noise is None)."""
    mp.setattr(crackle, "SIM_TIME", 0.0)
    mp.setattr(crackle, "SIM_RATES", {k: 0.0 for k in crackle.SIM_RATES})
    orig, analyze = crackle.SimCrackle.capture, ca.analyze_record
    st = dict(n=0, calls=[], t0=time.monotonic())

    def capture(self, should_stop=None):
        st["n"] += 1
        if st["n"] == fail_at:
            raise RuntimeError("device lost")
        end = time.monotonic() + self.n / self.fs + crackle.SIM_DEAD
        while time.monotonic() < end:
            if should_stop and should_stop():
                raise InterruptedError
            time.sleep(0.005)
        return orig(self, should_stop)

    def analyze_record(x, fs, mains, sigma_ref, factor, t0, *a, **k):
        time.sleep(delay)
        st["calls"].append((t0, k.get("next_noise") is None))
        return analyze(x, fs, mains, sigma_ref, factor, t0, *a, **k)

    mp.setattr(crackle.SimCrackle, "capture", capture)
    mp.setattr(crackle.SimCrackle, "elapsed", lambda self: time.monotonic() - st["t0"])
    mp.setattr(ca, "analyze_record", analyze_record)
    return st


def _worker(duration):
    cfg = SimpleNamespace(run=1, channels=[0, 1], range=0.8, duration=duration, factor=8.0,
                          mains=50.0, simulate=True, open_timeout=1.0, seed=1, on_at=0.0,
                          warm_tau=1.0)
    w = crackle.CrackleWorker(cfg)
    out = dict(recs=[], failed=[], status=[])
    w.record.connect(out["recs"].append)
    w.failed.connect(out["failed"].append)
    w.status.connect(out["status"].append)
    return w, out


def _check_records(out, st):
    """Every record came, in order, each channel analysed once, only the last one with
    nothing after it."""
    t = [r["t"] for r in out["recs"]]
    assert t == sorted(t) and len(set(t)) == len(t)
    assert [c[0] for c in st["calls"]] == [x for x in t for _ in (0, 1)]
    assert [c[1] for c in st["calls"]] == [False] * (2 * len(t) - 2) + [True] * 2


def _coverage(out):
    return ca.summarize(out["recs"], [], [0, 1])["coverage"]


def test_hb14_4_the_analysis_does_not_add_to_the_dead_time(monkeypatch):
    """With a device that records in real time (0.67 s + 20 ms dead time) and an analysis of
    at least 0.1 s a record, a 4 s log records about 97 % of the time: the next record is
    captured while the last one is analysed. Before: capture, analysis, capture … in turn,
    so the analysis added to the dead time (76 % on the reviewer's PC with no extra delay;
    at most 87 % here). Every record still comes, in order, the last one too."""
    st = _realtime(monkeypatch)
    w, out = _worker(4.0)
    w.run()
    assert not out["failed"] and out["status"][-1] == "Done"
    assert "Logging" in out["status"][-2]
    assert len(out["recs"]) == st["n"] >= 5
    _check_records(out, st)
    assert _coverage(out) > 0.9, _coverage(out)


def test_hb14_4_stop_and_errors_with_the_analysis_thread():
    """Stop during a capture: the records captured so far all come (the last analysed with
    nothing after it), then 'Stopped'; with an analysis of 0.3 s a record still about 97 %
    of the time recorded (before: 78 %). A device error: the
    records before it all come, then the error. An error in the analysis: reported once, and
    the log ends."""
    with pytest.MonkeyPatch.context() as mp:
        st = _realtime(mp, delay=0.15)
        w, out = _worker(None)
        timer = threading.Timer(3.0, w.stop)
        timer.start()
        t = time.monotonic()
        w.run()
        timer.join()
        assert time.monotonic() - t < 4.5
        assert not out["failed"] and out["status"][-1] == "Stopped"
        assert len(out["recs"]) in (st["n"] - 1, st["n"]) and len(out["recs"]) >= 2
        _check_records(out, st)
        assert _coverage(out) > 0.9, _coverage(out)

    with pytest.MonkeyPatch.context() as mp:
        st = _realtime(mp, delay=0.0, fail_at=5)
        w, out = _worker(None)
        w.run()
        assert out["failed"] == ["RuntimeError: device lost"]
        assert len(out["recs"]) == 4
        _check_records(out, st)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(crackle, "SIM_TIME", 0.0)
        calls = []

        def broken(*a, **k):
            calls.append(1)
            raise ValueError("analysis broke")

        mp.setattr(ca, "analyze_record", broken)
        w, out = _worker(None)
        t = time.monotonic()
        w.run()
        assert time.monotonic() - t < 5.0
        assert out["failed"] == ["ValueError: analysis broke"] and out["recs"] == []
        assert len(calls) == 1
