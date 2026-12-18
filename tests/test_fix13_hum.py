"""Thirteenth review, Hum & noise tab: the Crackle hunter / warm-up log (HB13-1 … HB13-3).

HB13-1  a noise-like or ringing burst is found wherever it lies: at a record's start or end
        (also one that ends in the HS3's dead time), across two records, and up to about
        0.5 s long; a lasting change of the noise level still gives no event.
HB13-2  a steady rectifier buzz whose 5 ms blocks alternate loud and quiet is not taken as a
        record-long burst (it gave dozens of false events per minute and a 'crackles' verdict).
HB13-3  a new log shows all of itself, not the previous log's zoom or pan.

Qt offscreen, Simulate only; settings in a temporary folder; no HS3.
"""
import os
import sys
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
    """CrackleWorker.run's analysis without the thread: records (t0, [x per channel]), each
    high-passed when it comes and analysed once the next one is in (its start tells a burst
    from a new noise level), the last with nothing after it. Returns the events."""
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


def _add(x, i0, i1, shape, rng, amp=2e-3):
    """A burst of amp V rms in x[i0:i1]: noise, or a 5 kHz oscillation."""
    n = i1 - i0
    x[i0:i1] += (rng.normal(0.0, amp, n) if shape == "noise" else
                 amp * np.sqrt(2) * np.sin(2 * np.pi * 5000 * np.arange(n) / FS))


def _records(n_rec, bursts, shape, seed, level=lambda t: NOISE):
    """n_rec records of noise (level(t) V rms) with bursts (record, start s, end s) added."""
    rng = np.random.default_rng(seed)
    for k in range(n_rec):
        t0 = k * PER
        x = rng.normal(0.0, 1.0, N) * level(t0 + np.arange(N) / FS)
        for kb, a, b in bursts:
            if kb == k:
                _add(x, int(round(a * FS)), min(N, int(round(b * FS))), shape, rng)
        yield t0, [x]


# ------------------------------------------------------------------------ HB13-1
@pytest.mark.parametrize("shape", ["noise", "sine"])
def test_hb13_1_bursts_at_a_record_end_or_start_and_long_ones_are_found(shape):
    """Bursts (2 mV rms on 50 µV) ending 0, 1 or 3 ms before a record's end (the rest in the
    dead time), 200-300 ms from a record's start, 400 and 500 ms long: each is one event of
    its start and duration. Before: none of them was found ('No clicks or crackles')."""
    cases = [(L - 0.03, L), (L - 0.061, L - 0.001), (L - 0.123, L - 0.003),
             (0.0, 0.2), (0.0, 0.3), (0.1, 0.5), (0.15, 0.65)]
    for i, (a, b) in enumerate(cases):
        ev = _loop(_records(4, [(2, a, b)], shape, seed=30 + i))
        assert len(ev) == 1, ((a, b), [(e["t"], e["dur"]) for e in ev])
        e = ev[0]
        assert abs(e["t"] - (2 * PER + a)) < 0.003, ((a, b), e["t"] - 2 * PER)
        assert abs(e["dur"] - (b - a)) < 0.1 * (b - a) + 0.003, ((a, b), e["dur"])
        assert e["kind"] == "burst"


def test_hb13_1_a_burst_across_two_records_is_found_once():
    """A burst over the gap between two records (its last 50-200 ms in the first, 200-250 ms
    in the next), or one that ends in the dead time: found once, where it is (before:
    nothing). Longer than 0.5 s in all it is a noise level, as is one that lasts."""
    for in_a, in_b in ((0.05, 0.2), (0.1, 0.25), (0.2, 0.2)):
        ev = _loop(_records(5, [(2, L - in_a, L), (3, 0.0, in_b)], "noise", seed=40))
        assert [(round(e["t"] - 3 * PER, 3), round(e["dur"], 2)) for e in ev] == [
            (0.0, in_b)], (in_a, in_b)
    ev = _loop(_records(5, [(2, L - 0.3, L)], "sine", seed=41))
    assert [(round(e["t"] - 2 * PER - (L - 0.3), 3), round(e["dur"], 2)) for e in ev] == [
        (0.0, 0.3)]
    assert _loop(_records(5, [(2, L - 0.3, L), (3, 0.0, 0.3)], "noise", seed=42)) == []


def test_hb13_1_worker_finds_bursts_at_both_ends_of_a_record(app, monkeypatch):
    """The real CrackleWorker on SimCrackle (no simulated clicks), a 20 mV rms 5 kHz
    oscillation in CH1 for the first 250 ms of the 8th record, then one for the last 120 ms
    of the 12th: both found, each once, with its start and length (before: 'No clicks or
    crackles in the log.'). Every record still comes, in order, the last one too."""
    monkeypatch.setattr(crackle, "SIM_RATES", {k: 0.0 for k in crackle.SIM_RATES})
    orig = crackle.SimCrackle.capture
    state = dict(n=0, t=[])

    def capture(self, should_stop=None):
        t0 = self.t
        out = orig(self, should_stop)
        state["n"] += 1
        for k, a, b in ((8, 0, int(0.25 * FS)), (12, N - int(0.12 * FS), N)):
            if state["n"] == k:
                n = b - a
                out[0][a:b] += 20e-3 * np.sqrt(2) * np.sin(2 * np.pi * 5000 * np.arange(n) / FS)
                state["t"].append((t0 + a / FS, n / FS))
        return out

    monkeypatch.setattr(crackle.SimCrackle, "capture", capture)
    cfg = SimpleNamespace(run=1, channels=[0, 1], range=0.8, duration=10.0, factor=8.0,
                          mains=50.0, simulate=True, open_timeout=1.0, seed=1, on_at=0.0,
                          warm_tau=1.0)
    w = crackle.CrackleWorker(cfg)
    recs, failed = [], []
    w.record.connect(recs.append)
    w.failed.connect(failed.append)
    w.run()
    assert not failed and len(state["t"]) == 2
    assert len(recs) == state["n"]
    assert [r["t"] for r in recs] == sorted(r["t"] for r in recs)
    ev = [e for r in recs for e in r["events"]]
    assert [(e["ch"], e["kind"], e["both"]) for e in ev] == [(0, "burst", False)] * 2
    for e, (t, d) in zip(ev, state["t"]):
        assert abs(e["t"] - t) < 0.003 and abs(e["dur"] - d) < 0.1 * d


def test_hb13_1_lasting_noise_changes_stay_a_noise_level():
    """In the worker's loop a step of the noise 10 ms before a record's end (3 ×), a fast
    rise to 10 × (τ 1 s) and 10 × the noise for 5.3 s give no event, while a 100 ms burst
    before the long one, ending with its record, is found. Before: the step gave a false
    event (its few blocks took the old noise around them) and the burst was missed."""
    t_end = 6 * PER - crackle.SIM_DEAD - 0.01       # 10 ms before the 6th record's end
    levels = [lambda t: np.where(t < t_end, NOISE, 3 * NOISE),
              lambda t: np.sqrt(NOISE ** 2 + (10 * NOISE * (1 - np.exp(
                  -np.clip(t - t_end, 0, None) / 1.0))) ** 2)]
    for i, level in enumerate(levels):
        assert _loop(_records(12, [], "noise", seed=50 + i, level=level)) == [], i
    on, off = 5 * PER + 0.2, 5 * PER + 5.5
    ev = _loop(_records(14, [(3, L - 0.1, L)], "noise", seed=53,
                        level=lambda t: np.where((t >= on) & (t < off), 10 * NOISE, NOISE)))
    assert [(round(e["t"] - 3 * PER - (L - 0.1), 3), round(e["dur"], 2)) for e in ev] == [
        (0.0, 0.1)]


# ------------------------------------------------------------------------ HB13-2
def test_hb13_2_alternating_blocks_are_not_a_burst():
    """burst_blocks on a steady pattern with a loud block every 2nd or 3rd block: no burst,
    whatever the phase (before: the whole record, when the last block was quiet). A burst
    on its own is still one."""
    for period in (2, 3):
        for phase in range(period):
            bs = np.ones(134)
            bs[phase::period] = 4.0
            m, _ = ca.burst_blocks(bs, sigma_ref=1.0)
            assert not m.any(), (period, phase)
            assert not ca.burst_blocks(bs)[0].any(), (period, phase)
    bs = np.ones(134)
    bs[60:80] = 10.0
    m, lev = ca.burst_blocks(bs, sigma_ref=1.0)
    assert list(np.flatnonzero(m)) == list(range(60, 80)) and np.all(lev[m] == 1.0)


def _buzz(n_rec, f_mains, amp, seed):
    """A rectifier ring (3 kHz, τ 3 ms) after each charging pulse, amp V peak (amp(t) if a
    function), on 50 µV noise and 3 mV hum, 16 bit at ±0.8 V; random dead times."""
    rng = np.random.default_rng(seed)
    per, t0 = 1 / (2 * f_mains), 0.0
    for _ in range(n_rec):
        t0 += L + rng.uniform(0.01, 0.03)
        tt = t0 + np.arange(N) / FS
        ph = np.mod(tt, per)
        a = amp(tt) if callable(amp) else amp
        x = (rng.normal(0.0, NOISE, N) + 3e-3 * np.sin(2 * np.pi * f_mains * tt)
             + a * np.exp(-ph / 0.003) * np.sin(2 * np.pi * 3000 * ph))
        q = 1.6 / 2 ** 16
        yield t0, [np.round(x / q) * q]


def test_hb13_2_steady_rectifier_buzz_gives_no_events():
    """A steady 100 Hz ring of 0.45 and 0.5 mV peak (its blocks about 2.5-3 × the quiet ones
    between them) on 50.03 Hz mains, and one rising slowly from 0.3 to 0.6 mV on 49.9 Hz:
    no event (before: 27 events in these 45 records at 0.45 mV, about 75-145 a minute,
    and 'CH1 crackles on its own')."""
    for f_mains, amp in ((50.03, 0.45e-3), (50.03, 0.5e-3),
                         (49.9, lambda t: 0.3e-3 + 0.3e-3 * np.clip(t / 30, 0, 1))):
        ev = _loop(_buzz(45, f_mains, amp, seed=3))
        assert ev == [], (f_mains, len(ev))


# ------------------------------------------------------------------------ HB13-3
def _rec(t, events=()):
    st = dict(dc=1e-3, hum=1e-3, noise=1e-4, sigma=1e-4, held=False, clipped=False,
              mains=50.0, tail=0)
    return dict(run=1, t=t, dur=0.67, ch={0: st, 1: dict(st)}, events=list(events))


def _ev(t):
    return dict(t=t, ch=0, peak=2e-3, dur=1e-3, kind="click", both=False, clipped=False)


def _x_ranges(app, page):
    page.grab()                                             # auto-range runs before a paint
    app.processEvents()
    return [p.getViewBox().viewRange()[0] for p in (page.ev_plot, page.hn_plot, page.dc_plot)]


def test_hb13_3_a_new_log_shows_all_of_itself(app):
    """Log 1 zoomed (and panned) on the hum plot, then a new log of 4.6 min with events all
    along: all three plots show the new log from 0 to its end, auto-ranging again (before:
    still log 1's 0.35-0.65 min, until the user clicked 'A')."""
    page = crackle.CracklePage()
    page.resize(1100, 800)
    try:
        page.clear([0, 1], 600.0)
        for k in range(200):
            page.add_record(_rec(k * 0.69, [_ev(k * 0.69 + 0.1)] if k % 40 == 0 else []))
        page.flush()
        page.hn_plot.getViewBox().scaleBy((0.3, 1.0))      # the user zooms the hum plot
        page.dc_plot.getViewBox().translateBy(y=1e-4)       # ... and pans the DC plot
        lo, hi = _x_ranges(app, page)[0]
        assert hi - lo < 0.4
        page.clear([0, 1], 600.0)                            # Start: a new log
        for k in range(400):
            page.add_record(_rec(k * 0.69, [_ev(k * 0.69 + 0.1)] if k % 40 == 0 else []))
        page.flush()
        end = page.elapsed / 60
        assert end > 4.5
        for lo, hi in _x_ranges(app, page):
            assert lo <= 0.01 and end <= hi < end * 1.1, (lo, hi)
        assert page.ev_plot.getViewBox().autoRangeEnabled()[0]     # x: the others follow it
        for p in (page.ev_plot, page.hn_plot, page.dc_plot):
            assert p.getViewBox().autoRangeEnabled()[1]
    finally:
        page.deleteLater()
        app.processEvents()


def test_hb13_3_a_new_log_grows_record_by_record(app):
    """As in a real log, the records come one by one with the GUI running between them: the
    trend plots follow the log to its end, the x range set by the events plot alone (the hum
    and DC plots are x-linked to it and auto-range only y)."""
    page = crackle.CracklePage()
    page.resize(1100, 800)
    try:
        page.clear([0, 1], 600.0)
        page.hn_plot.getViewBox().scaleBy((0.3, 1.0))          # a zoom left from a log
        page.clear([0, 1], 600.0)                                # Start: a new log
        for k in range(60):
            page.add_record(_rec(k * 0.69, [_ev(k * 0.69 + 0.1)] if k % 20 == 0 else []))
            page.flush()
            app.processEvents()
        end = page.elapsed / 60
        assert end > 0.6
        for lo, hi in _x_ranges(app, page):
            assert lo <= 0.01 and end <= hi < end * 1.2, (lo, hi, end)
        assert page.ev_plot.getViewBox().autoRangeEnabled()[0]
        for p in (page.hn_plot, page.dc_plot):
            assert not p.getViewBox().autoRangeEnabled()[0]
            assert p.getViewBox().autoRangeEnabled()[1]
    finally:
        page.deleteLater()
        app.processEvents()
