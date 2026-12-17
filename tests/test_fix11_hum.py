"""Eleventh review, Hum & noise tab: the Microphonics tap test and the Crackle hunter / warm-up
log (HN11-1 … HN11-4).

HN11-1  the crackle threshold follows a real rise of the noise (an amplifier switched on after
        the log started, standby to operate) at once, with no false events; dense crackle still
        does not raise its own threshold; the simulator can be switched on after the log started.
HN11-2  the tap test never compares simulated taps with a real reference, or real ones with a
        simulated reference, and says so.
HN11-3  the crackle events table shows the channels in the theme's colours, also after a switch.
HN11-4  above MAX_TABLE events a selected event keeps its row and waveform; when its row goes,
        the waveform and its label are cleared.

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
import tap_test as tt                                                 # noqa: E402

FS, N = crackle.FS, crackle.N
DUR = N / FS + crackle.SIM_DEAD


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


# ------------------------------------------------------------------------ HN11-1
def _log(level, n_rec, clicks=(), seed=4):
    """The worker's loop (analyze_record with the running sigma, then add) over n_rec records
    of white noise of level(t) V rms (t: array of times) plus some hum; clicks: (t, V peak)."""
    rng = np.random.default_rng(seed)
    tr = ca.SigmaTracker()
    evs, held = [], 0
    for k in range(n_rec):
        t0 = k * DUR
        tt_ = t0 + np.arange(N) / FS
        x = rng.normal(0.0, 1.0, N) * level(tt_) + 1e-3 * np.sin(2 * np.pi * 100 * tt_)
        for tc, amp in clicks:
            if t0 <= tc < t0 + N / FS:
                x += ca.synth_click(N, FS, int((tc - t0) * FS), amp, rng=rng)
        st, ev = ca.analyze_record(x, FS, 50.0, tr.ref(0), ca.DEFAULT_FACTOR, t0, 0, 0.8,
                                   snippets=False)
        tr.add(0, st["sigma"])
        held += st["held"]
        evs += ev
    return evs, held


def test_HN11_1_noise_step_and_fast_rise_give_no_false_events():
    """The noise steps from 50 to 150 µV rms in the middle of a record (standby to operate),
    or rises with a 1.5 s time constant (an amplifier switched on after the log started): no
    event (the old threshold, held by the median of the last 30 records for about 10 s,
    counted hundreds). A click before and one after the rise (12 to 20 × the noise) are
    found."""
    t_on = 5.5 * DUR - 0.2                                  # within the 6th record
    step = lambda t: np.where(t < t_on, 50e-6, 150e-6)      # noqa: E731
    clicks = [(2.1, 20 * 50e-6), (7.9, 20 * 150e-6)]
    evs, held = _log(step, 13, clicks)
    assert sorted(round(e["t"], 1) for e in evs) == [2.1, 7.9]
    assert held == 0
    rise = lambda t: np.sqrt(50e-6 ** 2 + (200e-6 * (1 - np.exp(              # noqa: E731
        -np.clip(t - t_on, 0, None) / 1.5))) ** 2)
    evs, _ = _log(rise, 13)
    assert evs == []


def test_HN11_1_dense_crackle_does_not_raise_its_threshold():
    """A record full of pops (one every 3 ms at about 20 × the noise; the record's MAD sigma
    1.5 ×) is held: its noise stays that of the quiet record before, and the crackle is found.
    Many small pops (4 × the noise every millisecond) are held too."""
    rng = np.random.default_rng(5)
    noise = rng.normal(0.0, 150e-6, N)
    sig = ca.robust_sigma(ca.highpass(noise, FS))
    unit = ca.synth_click(N, FS, 20000, 1.0, rng=np.random.default_rng(1))
    p1 = np.max(np.abs(ca.highpass(unit, FS)))
    for spacing, amp in ((3e-3, 20), (1e-3, 4)):
        x = noise.copy()
        for s0 in np.arange(300, N - 300, int(spacing * FS)):
            x += ca.synth_click(N, FS, int(s0 + rng.integers(0, 50)), amp * sig / p1 * 1.25,
                                rng=rng)
        y = ca.highpass(x, FS)
        level, _, held = ca.noise_level(y, FS, sig)
        assert held, spacing
        assert np.median(level) <= sig * 1.001
        if amp == 20:
            assert ca.robust_sigma(y) > 1.4 * sig
            st, ev = ca.analyze_record(x, FS, 50.0, sigma_ref=sig, snippets=False)
            assert st["held"] and ev
            assert sum(e["dur"] for e in ev) > 0.5          # the crackle, not a few peaks
    # sparse clicks in plain noise: not held, the noise is the record's own
    x = noise + ca.synth_click(N, FS, 30000, 20 * sig / p1, rng=rng)
    level, s, held = ca.noise_level(ca.highpass(x, FS), FS, sig * 0.5)
    assert not held and s == pytest.approx(sig, rel=0.05)
    assert np.median(level) == pytest.approx(sig, rel=0.05)


def test_HN11_1_simulator_switched_on_later():
    """SimCrackle switched on 6 s after the log started with a 3 s warm-up (cfg.on_at,
    cfg.warm_tau): before power-on only the HS3's noise and no events; after it every injected
    click, burst and pop is found in its channel(s), and nothing else (the old threshold gave
    false events in both channels right after power-on)."""
    d = crackle.SimCrackle(SimpleNamespace(channels=[0, 1], seed=2, on_at=6.0, warm_tau=3.0))
    tr = ca.SigmaTracker()
    evs, sig = [], []
    while d.elapsed() < 24:
        t0 = d.elapsed()
        caps = d.capture()
        rec = []
        for ch in (0, 1):
            st, ev = ca.analyze_record(caps[ch], d.fs, 50.0, tr.ref(ch), ca.DEFAULT_FACTOR,
                                       t0, ch, 0.8, snippets=False)
            tr.add(ch, st["sigma"])
            rec += ev
            if ch == 0:
                sig.append((t0, st["sigma"]))
        evs += ca.mark_both(rec)
    inj = d.injected
    assert inj and all(t >= 6.0 for t, _, _ in inj)
    off = [s for t, s in sig if t < 5.5]
    warm = [s for t, s in sig if t > 18]
    assert np.median(warm) > 2.5 * np.median(off)           # a real rise of the noise
    for t, k, _ in inj:
        for ch in ([0, 1] if k == "both" else [1] if k == "ch2" else [0]):
            assert [e for e in evs if e["ch"] == ch and abs(e["t"] - t) < 0.03], (t, k, ch)
    false = [e for e in evs if not any(abs(e["t"] - t) < 0.03 for t, _, _ in inj)]
    assert false == []


def test_HN11_1_simulator_default_unchanged():
    """Without on_at / warm_tau the simulator starts at power-on with SIM_WARM_TAU."""
    d = crackle.SimCrackle(SimpleNamespace(channels=[0], seed=1))
    assert d.on_at == 0.0 and d.warm_tau == crackle.SIM_WARM_TAU


# ------------------------------------------------------------------------ HN11-2
def _tap(num, simulate, kind="quiet", name=""):
    m = dict(peak_v=0.01, peak_db=30.0, t_peak=0.0, noise_rms=3e-4,
             decay_s=0.19 if kind == "ring" else 0.01, decay_open=False, decay_to="-20 dB",
             ring_hz=2300.0, tonal=0.9 if kind == "ring" else 0.1, bursts=1, span_s=0.2,
             kind=kind, score=3.0 if kind == "ring" else 0.0)
    return dict(num=num, name=name, chs=[0], metrics=[m], clipped=[False], simulate=simulate,
                xs=[np.zeros(20000, np.float32)], trig=2000, fs=tt.FS, level=1e-3)


def test_HN11_2_simulated_reference_not_compared_with_real_taps():
    ref = [_tap(1, True), _tap(2, True), _tap(3, True, "ring")]
    real = [_tap(1, False), _tap(2, False), _tap(3, False)]
    assert all(tt.match_ref(t, ref) is None for t in real)
    assert tt.match_ref(_tap(3, True), ref) is ref[2]       # simulated with simulated
    html = tt.summary_html(real, ref=ref)
    assert "Against the reference" not in html and "rings at" not in html
    assert "reference is from simulated taps" in html and "3 here" in html
    assert all(r[16:21] == [""] * 5 for r in tt.csv_rows(real, ref))
    # the other way round: a real reference, simulated taps
    html = tt.summary_html([_tap(1, True)], ref=[_tap(1, False, "ring")])
    assert "reference is from real taps" in html and "Against" not in html
    # a reference of the same kind still compares
    html = tt.summary_html(real, ref=[_tap(1, False), _tap(3, False, "ring")])
    assert "Against the reference" in html and "not compared" not in html


def test_HN11_2_table_reference_column(app):
    page = tt.TapPage()
    for t in (_tap(1, True, "ring"), _tap(2, True)):
        page.add_tap(t)
    page.set_ref(True)
    page.clear_taps()
    page.add_tap(_tap(1, False))
    assert page.table.item(0, 7).text() == ""
    assert "not compared" in page.result.text()


# ------------------------------------------------------------------------ HN11-3
def _ev(t, ch, snippet=False):
    e = dict(t=t, ch=ch, peak=2e-3, dur=1e-3, kind="click", both=False, clipped=False)
    if snippet:
        e.update(snippet=np.ones(50, np.float32) * 1e-3, snippet_hp=np.ones(50, np.float32),
                 snip_t0=-0.01)
    return e


def _rec(t, events):
    st = dict(dc=0.0, hum=1e-3, noise=1e-4, sigma=1e-4, held=False, clipped=False, mains=50.0)
    return dict(run=1, t=t, dur=0.67, ch={0: st, 1: st}, events=events)


def test_HN11_3_table_channel_colours_follow_the_theme(app):
    import theme
    light = theme.THEMES["light"]
    page = crackle.CracklePage()
    page.clear([0, 1], 300.0)
    page.add_record(_rec(0.0, [_ev(1.0, 0), _ev(2.0, 1)]))
    page.flush()
    cols = lambda: [page.table.item(r, 1).foreground().color().name()   # noqa: E731
                    for r in range(page.table.rowCount())]
    assert cols() == ["#1f77b4", "#d62728"]
    try:
        theme.apply("dark")
        page.redraw()                       # what HumTab.changeEvent does on PaletteChange
        dark = [theme.map_color("#1f77b4"), theme.map_color("#d62728")]
        assert dark != ["#1f77b4", "#d62728"] and cols() == dark
        page.add_record(_rec(0.7, [_ev(1.5, 0)]))
        page.flush()
        assert cols() == dark + dark[:1]
    finally:
        if theme.current() is not light:
            theme.apply("light")
    page.redraw()
    assert cols() == ["#1f77b4", "#d62728", "#1f77b4"]


# ------------------------------------------------------------------------ HN11-4
def test_HN11_4_selection_survives_a_sliding_table(app, monkeypatch):
    monkeypatch.setattr(crackle, "MAX_TABLE", 10)
    page = crackle.CracklePage()
    page.clear([0, 1], None)
    page.add_record(_rec(0.0, [_ev(0.1 * i, 0, snippet=True) for i in range(12)]))
    page.flush()
    assert page.table.rowCount() == 10 and page._offset == 2
    page.table.selectRow(3)                                 # event 5
    sel = page.events[5]
    label = page.snip_label.text()
    assert "peak" in label and page.snip_plot.listDataItems()
    page.add_record(_rec(0.7, [_ev(1.3, 1)]))               # the window slides by one
    page.flush()
    assert page.table.rowCount() == 10 and page._offset == 3
    rows = page.table.selectionModel().selectedRows()
    assert [r.row() for r in rows] == [2] and page._selected_event() is sel
    assert page.snip_label.text() == label and page.snip_plot.listDataItems()
    assert page.table.item(9, 0).text().startswith("0:01.3")
    assert page.table.item(0, 0).text().startswith("0:00.3")
    # the selected event leaves the table: no selection, no waveform, no stale label
    page.add_record(_rec(1.4, [_ev(1.4 + 0.01 * i, 0) for i in range(4)]))
    page.flush()
    assert page._offset == 7 and page._selected_event() is None
    assert not page.table.selectionModel().selectedRows()
    assert page.snip_label.text() == crackle.SNIP_HINT and not page.snip_plot.listDataItems()
    texts = [page.table.item(r, 0).text() for r in range(10)]
    assert texts == [crackle.fmt_clock(e["t"]) + f".{int((e['t'] % 1) * 1000):03d}"
                     for e in page.events[7:]]


# ------------------------------------------------------------------------ follow-up
def _vary(i):
    st0 = dict(dc=1e-3 * i, hum=1e-3 * (1 + 0.01 * i), noise=1e-4 if i % 5 else 0.0,
               sigma=1e-4, held=False, clipped=False, mains=50.0)
    st1 = dict(st0, dc=-1e-3 * i, hum=2e-3)
    ev = [dict(_ev(i * 0.69 + 0.1, i % 2), both=(i % 3 == 0))] if i % 4 == 0 else []
    return dict(run=1, t=i * 0.69, dur=0.67, ch={0: st0, 1: st1}, events=ev)


def test_crackle_page_refresh_updates_the_same_items_with_all_data(app):
    """While logging, the timer updates the existing plot items (no rebuild of every record)
    and their data are exactly what a full rebuild from the records gives."""
    page = crackle.CracklePage()
    page.clear([0, 1], 600.0)
    for i in range(20):
        page.add_record(_vary(i))
    page.flush()
    items = dict(page._items)
    for i in range(20, 60):
        page.add_record(_vary(i))
    page._timer.stop()
    page._refresh()
    assert page._items == items                       # the same objects: only setData
    recs = page.records
    for ch in (0, 1):
        t = np.array([r["t"] / 60 for r in recs])
        for key in ("hum", "noise"):
            v = np.array([r["ch"][ch][key] for r in recs])
            x, y = page._items[(ch, key)].getOriginalDataset()
            assert np.allclose(x, t[v > 0]) and np.allclose(y, v[v > 0])
        x, y = page._items[(ch, "dc")].getOriginalDataset()
        assert np.allclose(y, [r["ch"][ch]["dc"] for r in recs])
        for both in (False, True):
            ev = [e for e in page.events if e["ch"] == ch and e["both"] == both]
            x, y = page._items[(ch, both)].getOriginalDataset()
            x = [] if x is None else list(x)              # an empty set reads as None
            y = [] if y is None else list(y)
            assert y == [e["peak"] for e in ev]
            assert np.allclose(x, [e["t"] / 60 for e in ev])
    assert any(len(xs) for xs, _ in page._ev_pts.values())


def test_crackle_summary_from_the_series_equals_the_one_from_the_records(app):
    page = crackle.CracklePage()
    page.clear([0, 1], 600.0)
    for i in range(60):
        page.add_record(_vary(i))
    page._timer.stop()
    a = ca.summarize(page.records, page.events, [0, 1])
    b = ca.summarize(page.records, page.events, [0, 1], series=page.series)
    assert a == b
    assert (crackle.summary_html(page.records, page.events, [0, 1], 600.0)
            == crackle.summary_html(page.records, page.events, [0, 1], 600.0, page.series))


def test_crackle_clear_empties_the_series(app):
    page = crackle.CracklePage()
    page.clear([0, 1], 600.0)
    for i in range(8):
        page.add_record(_vary(i))
    page.flush()
    page.clear([0], 60.0)
    assert all(not page.series[ch]["t"] for ch in (0, 1))
    assert all(not xs for xs, _ in page._ev_pts.values())
    page.add_record(_vary(1))
    page.flush()
    x, _ = page._items[(0, "dc")].getOriginalDataset()
    assert len(x) == 1 and (1, "dc") not in page._items
