"""Twelfth review, Hum & noise tab: the Crackle hunter / warm-up log and the Microphonics tap
test (HB12-1 … HB12-3).

HB12-1  a noise-like or ringing burst of tens of ms (a frying resistor, a parasitic
        oscillation) is found, however loud, with its duration; a real, lasting change of the
        noise level (HN11-1) still gives no false events.
HB12-2  the events, hum/noise and DC plots show the whole log while their x auto-range is on,
        not only the span of the events.
HB12-3  a tap list that mixes simulated and real taps marks the simulated ones in the table,
        the result and the CSV (a 'simulated' column and a header tag from the taps).

Qt offscreen, Simulate only; settings in a temporary folder; no HS3.
"""
import csv
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402
import settings_store                                                 # noqa: E402
import tap_test as tt                                                 # noqa: E402

FS, N = crackle.FS, crackle.N
DUR = N / FS + crackle.SIM_DEAD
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


# ------------------------------------------------------------------------ HB12-1
def _burst(shape, amp, dur, rng, at=0.25):
    """A record of 50 µV rms noise with a burst of amp V rms, dur s long, from `at` s."""
    x = rng.normal(0.0, NOISE, N)
    i0, n = int(at * FS), int(dur * FS)
    if shape == "noise":
        x[i0:i0 + n] += rng.normal(0.0, amp, n)
    else:                                                   # a 5 kHz oscillation
        x[i0:i0 + n] += amp * np.sqrt(2) * np.sin(2 * np.pi * 5000 * np.arange(n) / FS)
    return x


@pytest.mark.parametrize("shape", ["noise", "sine"])
def test_hb12_1_noise_and_sine_bursts_are_found(shape):
    """Bursts of 30, 60 and 150 ms at 5, 10 and 100 × the noise (rms): each is one event of
    its own duration (± 15 %), a 'burst', and nothing else is found; also in the first record
    of a log (no running reference). Before, none of them was found: the 5 ms blocks inside a
    burst looked clean and set the threshold to the burst's own level."""
    rng = np.random.default_rng(11)
    ref = ca.robust_sigma(ca.highpass(rng.normal(0.0, NOISE, N), FS))
    for amp in (0.25e-3, 0.5e-3, 5e-3):
        for dur in (0.03, 0.06, 0.15):
            for sigma_ref in (ref, None):
                x = _burst(shape, amp, dur, rng)
                st, ev = ca.analyze_record(x, FS, sigma_ref=sigma_ref, snippets=False)
                case = (amp, dur, sigma_ref)
                assert len(ev) == 1, (case, [(e["t"], e["dur"]) for e in ev])
                e = ev[0]
                assert abs(e["t"] - 0.25) < 0.003, case
                assert 0.85 * dur < e["dur"] < 1.15 * dur, (case, e["dur"])
                assert e["kind"] == "burst" and e["peak"] > 1.2 * amp, case
                assert st["sigma"] == pytest.approx(ref, rel=0.1), case   # not the burst's


def test_hb12_1_ringing_burst_and_burst_on_a_raised_level():
    """A decaying 3 kHz ring (5 mV pk, τ 30 ms) is found from its start; a 60 ms noise burst
    after the noise stepped up within the same record is found too, and the step is not."""
    rng = np.random.default_rng(12)
    ref = ca.robust_sigma(ca.highpass(rng.normal(0.0, NOISE, N), FS))
    x = rng.normal(0.0, NOISE, N)
    i0 = int(0.3 * FS)
    t = np.arange(N - i0) / FS
    x[i0:] += 5e-3 * np.exp(-t / 0.03) * np.sin(2 * np.pi * 3000 * t)
    _, ev = ca.analyze_record(x, FS, sigma_ref=ref, snippets=False)
    assert len(ev) == 1 and abs(ev[0]["t"] - 0.3) < 0.002 and ev[0]["dur"] > 0.05
    x = rng.normal(0.0, NOISE, N)
    x[int(0.1 * FS):] *= 3.0                                # 50 → 150 µV at 0.1 s, lasting
    i0, n = int(0.4 * FS), int(0.06 * FS)
    x[i0:i0 + n] += rng.normal(0.0, 2e-3, n)
    _, ev = ca.analyze_record(x, FS, sigma_ref=ref, snippets=False)
    assert [round(e["t"], 2) for e in ev] == [0.4]
    assert 0.05 < ev[0]["dur"] < 0.07


def test_hb12_1_worker_finds_a_burst_in_the_simulator(app, monkeypatch):
    """The real CrackleWorker on SimCrackle (no simulated clicks) with a 20 mV rms, 60 ms
    noise burst added to CH1 in the 8th record: found as one CH1 burst of about 60 ms (before:
    'No clicks or crackles in the log.')."""
    monkeypatch.setattr(crackle, "SIM_RATES", {k: 0.0 for k in crackle.SIM_RATES})
    orig = crackle.SimCrackle.capture
    state = dict(n=0, t=None)

    def capture(self, should_stop=None):
        t0 = self.t
        out = orig(self, should_stop)
        state["n"] += 1
        if state["n"] == 8:
            rng = np.random.default_rng(3)
            i0, n = int(0.30 * FS), int(0.060 * FS)
            out[0][i0:i0 + n] += rng.normal(0.0, 20e-3, n)
            state["t"] = t0 + 0.30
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
    assert not failed and state["t"] is not None
    ev = [e for r in recs for e in r["events"]]
    assert len(ev) == 1
    e = ev[0]
    assert e["ch"] == 0 and not e["both"] and e["kind"] == "burst"
    assert abs(e["t"] - state["t"]) < 0.005 and 0.05 < e["dur"] < 0.07


def _log(level, n_rec, seed):
    """The worker's loop over n_rec records of white noise of level(t) V rms plus hum."""
    rng = np.random.default_rng(seed)
    tr = ca.SigmaTracker()
    evs = []
    for k in range(n_rec):
        t0 = k * DUR
        tt_ = t0 + np.arange(N) / FS
        x = rng.normal(0.0, 1.0, N) * level(tt_) + 1e-3 * np.sin(2 * np.pi * 100 * tt_)
        st, ev = ca.analyze_record(x, FS, 50.0, tr.ref(0), ca.DEFAULT_FACTOR, t0, 0, 0.8,
                                   snippets=False)
        tr.add(0, st["sigma"])
        evs += ev
    return evs


def test_hb12_1_lasting_noise_changes_give_no_false_events():
    """What HN11-1 fixed stays fixed: the noise stepping up (3 × and 10 ×) or down in the
    middle of a record, or rising fast (τ 0.3 s), gives no event; the first record of a log
    that starts loud and gets quieter neither."""
    t_on = 5.5 * DUR - 0.2
    cases = [lambda t: np.where(t < t_on, 50e-6, 150e-6),
             lambda t: np.where(t < t_on, 50e-6, 500e-6),
             lambda t: np.where(t < t_on, 150e-6, 50e-6),
             lambda t: np.sqrt(50e-6 ** 2 + (200e-6 * (1 - np.exp(
                 -np.clip(t - t_on, 0, None) / 0.3))) ** 2)]
    for i, level in enumerate(cases):
        assert _log(level, 10, seed=20 + i) == [], i
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, NOISE, N)
    x[:int(0.2 * FS)] *= 4.0                                # loud at the start, no reference
    _, ev = ca.analyze_record(x, FS, snippets=False)
    assert ev == []


def test_hb12_1_simulator_warm_up_gives_no_false_events():
    """SimCrackle switched on 4 s after the log started with a 1 s warm-up (the noise jumps
    from the HS3's floor at once): every injected event is found and nothing else."""
    d = crackle.SimCrackle(SimpleNamespace(channels=[0, 1], seed=7, on_at=4.0, warm_tau=1.0))
    tr = ca.SigmaTracker()
    evs = []
    while d.elapsed() < 20:
        t0 = d.elapsed()
        caps = d.capture()
        rec = []
        for ch in (0, 1):
            st, ev = ca.analyze_record(caps[ch], d.fs, 50.0, tr.ref(ch), ca.DEFAULT_FACTOR,
                                       t0, ch, 0.8, snippets=False)
            tr.add(ch, st["sigma"])
            rec += ev
        evs += ca.mark_both(rec)
    inj = d.injected
    assert inj
    for t, k, _ in inj:
        for ch in ([0, 1] if k == "both" else [1] if k == "ch2" else [0]):
            assert [e for e in evs if e["ch"] == ch and abs(e["t"] - t) < 0.03], (t, k, ch)
    assert [e for e in evs if not any(abs(e["t"] - t) < 0.03 for t, _, _ in inj)] == []


def test_hb12_1_burst_blocks_rules():
    """burst_blocks on block sigmas: a loud run that returns to the noise is a burst (its
    level the noise around it); one lasting to the end, one at the start with no reference,
    and a rise in steps are not."""
    bs = np.full(100, 1.0)
    bs[40:50] = 10.0
    m, lev = ca.burst_blocks(bs)
    assert list(np.flatnonzero(m)) == list(range(40, 50)) and np.all(lev[m] == 1.0)
    bs = np.full(100, 1.0)
    bs[60:] = 10.0                                          # a new level
    assert not ca.burst_blocks(bs)[0].any()
    bs = np.full(100, 1.0)
    bs[:10] = 10.0                                          # at the start
    assert not ca.burst_blocks(bs)[0].any()
    assert ca.burst_blocks(bs, sigma_ref=1.0)[0][:10].all()
    assert not ca.burst_blocks(bs, sigma_ref=10.0)[0].any()     # the level came down
    bs = np.repeat([1.0, 2.0, 4.0, 8.0], 25)                # rising in steps of 2 ×
    assert not ca.burst_blocks(bs)[0].any()


# ------------------------------------------------------------------------ HB12-2
def _rec(t, events=()):
    st = dict(dc=1e-3 * (1 + t / 100), hum=1e-3 * (1 + 1 / (1 + t)), noise=1e-4, sigma=1e-4,
              held=False, clipped=False, mains=50.0)
    return dict(run=1, t=t, dur=0.67, ch={0: st, 1: dict(st)}, events=list(events))


def _ev(t, ch=0):
    return dict(t=t, ch=ch, peak=2e-3, dur=1e-3, kind="click", both=False, clipped=False)


def _x_ranges(app, page):
    page.grab()                                             # auto-range runs before a paint
    app.processEvents()
    return [p.getViewBox().viewRange()[0] for p in (page.ev_plot, page.hn_plot, page.dc_plot)]


def _drawn(page, key):
    c = page._items[(0, key)]
    c._datasetDisplay = None
    d = c._getDisplayDataset()
    return d.x[0], d.x[-1]


def test_hb12_2_trend_plots_show_the_whole_log(app):
    """A 4-min log with no events, then one with events only in the first 40 s: the three
    plots span the whole log and the hum and DC curves are drawn to its end (before: the
    first minute, or only the span of the events). The events plot's y range is still the
    events'. Zoomed in by hand, a refresh leaves the view; auto-range again shows it all."""
    page = crackle.CracklePage()
    page.resize(1100, 800)
    page.clear([0, 1], 240.0)
    for k in range(int(240 / 0.69)):
        page.add_record(_rec(k * 0.69))
    page.flush()
    end = page.elapsed / 60
    assert end > 3.9
    for lo, hi in _x_ranges(app, page):
        assert lo <= 0.01 and end <= hi < end * 1.1, (lo, hi)
    for key in ("hum", "dc"):
        a, b = _drawn(page, key)
        assert a < 0.02 and b > end - 0.02, (key, a, b)
    # events only early on
    page.clear([0, 1], 240.0)
    for k in range(int(240 / 0.69)):
        t = k * 0.69
        page.add_record(_rec(t, [_ev(t + 0.1)] if t < 40 and k % 10 == 0 else []))
    page.flush()
    assert page.events and max(e["t"] for e in page.events) < 40
    for lo, hi in _x_ranges(app, page):
        assert lo <= 0.01 and end <= hi < end * 1.1, (lo, hi)
    assert _drawn(page, "hum")[1] > end - 0.02
    ylo, yhi = page.ev_plot.getViewBox().viewRange()[1]
    assert ylo < np.log10(2e-3) < yhi and yhi - ylo < 2     # around the events' peaks
    # the user zooms in: the refresh keeps that view
    page.ev_plot.setXRange(1.0, 2.0, padding=0)             # (linked by pixels: ± a bit)
    page.add_record(_rec(page.elapsed + 0.02))
    page.flush()
    for lo, hi in _x_ranges(app, page):
        assert lo == pytest.approx(1.0, abs=0.05) and hi == pytest.approx(2.0, abs=0.05)
    page.ev_plot.getViewBox().enableAutoRange(x=True)       # the 'A' button
    end = page.elapsed / 60
    for lo, hi in _x_ranges(app, page):
        assert lo <= 0.01 and end <= hi < end * 1.1, (lo, hi)
    # a redraw (theme change) keeps it; clearing goes back to the empty plot
    page.redraw()
    for lo, hi in _x_ranges(app, page):
        assert end <= hi < end * 1.1
    page.clear([0, 1], 240.0)
    page.add_record(_rec(0.0))
    page.flush()
    assert _x_ranges(app, page)[0][1] < 0.1


# ------------------------------------------------------------------------ HB12-3
def _tap(num, simulate, kind="quiet"):
    m = dict(peak_v=0.01, peak_db=30.0, t_peak=0.0, noise_rms=3e-4,
             decay_s=0.19 if kind == "ring" else 0.01, decay_open=False, decay_to="-20 dB",
             ring_hz=2300.0, tonal=0.9 if kind == "ring" else 0.1, bursts=1, span_s=0.2,
             kind=kind, score=3.0 if kind == "ring" else 0.0)
    return dict(num=num, name="", chs=[0], metrics=[m], clipped=[False], simulate=simulate,
                xs=[np.zeros(20000, np.float32)], trig=2000, fs=tt.FS, level=1e-3)


def _armed(sim):
    return dict(noise={0: 3e-4}, range={0: 0.8}, level=1e-3, kind="rising", simulate=sim,
                big=[])


def test_hb12_3_mixed_tap_list_marks_the_simulated_taps(app, tmp_path, monkeypatch):
    """Armed in Simulate (a quiet and a ringing tap), then on the HS3 without Clear taps (two
    real taps): the table, the result box and the CSV mark the simulated taps; the CSV header
    says 'partly simulated' (before: the simulated ring was reported as a real microphonic
    tube, with no 'simulated' anywhere)."""
    import hum_tab
    tab = hum_tab.HumTab()
    try:
        tab.mode.setCurrentIndex(hum_tab.TAP)
        page = tab.tap.page
        page.set_armed(_armed(True))
        for t in (_tap(1, True), _tap(2, True, "ring")):
            page.add_tap(t)
        page.set_armed(_armed(False))
        for t in (_tap(3, False), _tap(4, False)):
            page.add_tap(t)
        assert [page.table.item(r, 6).text() for r in range(4)] == [
            "quiet (sim.)", "rings at 2.3 kHz for 190 ms (sim.)", "quiet", "quiet"]
        assert "simulated" in page.table.item(1, 6).toolTip()
        res = page.result.text()
        assert "Tap 2 (sim.)</b>" in res and "2 simulated" in res
        assert "Loudest: Tap 1 (sim.)" in res
        page.table.selectRow(1)
        app.processEvents()
        assert "Tap 2</b> (sim.)" in page.key.text()
        rows = tt.csv_rows(page.taps)
        assert tt.CSV_HEADER[-1] == "simulated"
        assert [r[-1] for r in rows] == ["yes", "yes", "no", "no"]
        assert all(len(r) == len(tt.CSV_HEADER) for r in rows)
        path = str(tmp_path / "taps.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.tap.export_csv()
        out = list(csv.reader(open(path, encoding="utf-8")))
        head = next(r for r in out if r[:1] == ["# Microphonics tap test"])
        assert head[-1] == "partly simulated (see the simulated column)"
        body = out[out.index(tt.CSV_HEADER) + 1:]
        assert [r[-1] for r in body] == ["yes", "yes", "no", "no"]
        # only real taps: no marks and no tag, also when the last arming was in Simulate
        page.clear_taps()
        page.add_tap(_tap(1, False, "ring"))
        page.set_armed(_armed(True))
        assert "(sim.)" not in page.table.item(0, 6).text()
        assert "(sim.)" not in page.result.text()
        tab.tap.export_csv()
        out = list(csv.reader(open(path, encoding="utf-8")))
        head = next(r for r in out if r[:1] == ["# Microphonics tap test"])
        assert "simulated" not in head[-1]
        # only simulated taps, the last arming on the HS3: the result and the CSV say so
        page.clear_taps()
        page.add_tap(_tap(1, True, "ring"))
        page.set_armed(_armed(False))
        assert page.table.item(0, 6).text() == "rings at 2.3 kHz for 190 ms"
        assert "<i>simulated</i>" in page.result.text()
        tab.tap.export_csv()
        out = list(csv.reader(open(path, encoding="utf-8")))
        head = next(r for r in out if r[:1] == ["# Microphonics tap test"])
        assert head[-1] == "simulated"
    finally:
        tab.close()
