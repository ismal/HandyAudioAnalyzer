"""Crackle hunter / warm-up log (Hum & noise tab): crackle_analysis (the high-pass without
ringing at the record's ends, no false events in quiet records, clicks and bursts with their
times and kinds, events in both channels, the threshold held by the running sigma, the
settle time, the summary and its verdict), the simulated amplifier's injected events all
found, and the mode (switch, a log in Simulate, the events table and a waveform, the CSV,
Stop, an "Until Stop" log, the busy guard of the other modes, leaving the tab keeps a log
running and Stop all ends it, a continuous hum measurement still stops when the tab is left).

Qt offscreen, Simulate only; settings and CSV files in a temporary folder; no HS3.
"""
import csv
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402
import hum_analysis as ha                                             # noqa: E402
import hum_tab                                                        # noqa: E402
import settings_store                                                 # noqa: E402

FS, N = crackle.FS, crackle.N


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: warnings.append(a[2] if len(a) > 2 else "")))
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: warnings.append(a[2] if len(a) > 2 else "")))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    monkeypatch.setattr(crackle, "SIM_TIME", 0.0)
    return warnings


def pump(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            for _ in range(20):
                app.processEvents()
            return True
        time.sleep(0.005)
    app.processEvents()
    return until()


# ------------------------------------------------------------------------ analysis
def test_quiet_records_give_no_events():
    """Hum (with its harmonics), noise and a DC offset: no events, also at the record's ends
    (the mirrored high-pass does not ring there)."""
    rng = np.random.default_rng(7)
    for _ in range(25):
        x = ha.synth(FS, N, rng=rng) + 0.01
        st, ev = ca.analyze_record(x, FS, 50.0)
        assert ev == []
        assert st["dc"] == pytest.approx(0.01, abs=1e-4)
        assert st["hum"] > 1e-3 and st["noise"] < st["hum"]
    y = ca.highpass(np.sin(2 * np.pi * 100 * np.arange(N) / FS), FS)
    assert np.max(np.abs(y)) < 5e-3                          # 100 Hz gone, ends included
    assert np.max(np.abs(y[2000:-2000])) < 2e-3


def test_clicks_bursts_and_both_channels():
    rng = np.random.default_rng(3)
    x0 = ha.synth(FS, N, rng=rng)
    x1 = ha.synth(FS, N, rng=rng) * 0.8
    x0 += ca.synth_click(N, FS, 10000, 5e-3, rng=rng)
    x0 += ca.synth_click(N, FS, 30000, 3e-3, "burst", rng=rng)
    x0 += ca.synth_click(N, FS, 50000, 4e-3, rng=rng)
    x1 += ca.synth_click(N, FS, 50050, 3e-3, rng=rng)
    _, e0 = ca.analyze_record(x0, FS, 50.0, ch=0, t0=100.0)
    _, e1 = ca.analyze_record(x1, FS, 50.0, ch=1, t0=100.0)
    ev = ca.mark_both(e0 + e1)
    assert [round((e["t"] - 100) * FS) for e in e0] == pytest.approx([10000, 30000, 50000],
                                                                     abs=3)
    assert [e["kind"] for e in e0] == ["click", "burst", "click"]
    assert e0[1]["dur"] > 0.01
    assert [e["both"] for e in e0] == [False, False, True] and e1[0]["both"]
    assert len(ev) == 4
    s = e0[0]
    assert len(s["snippet"]) == int(ca.SNIP_PRE_S * FS) + int(ca.SNIP_POST_S * FS)
    assert s["snip_t0"] == pytest.approx(-ca.SNIP_PRE_S, abs=1 / FS)


def test_running_sigma_holds_the_threshold():
    """A record of noise with a click is judged by its own noise: a lower running sigma (the
    quieter records before: the noise rose) does not lower the threshold (review HN11-1), a
    higher one changes nothing. A record full of crackle does not raise its own threshold.
    The tracker keeps the median of the last records."""
    rng = np.random.default_rng(11)
    noise = ha.synth(FS, N, rng=rng)
    sigma = ca.robust_sigma(ca.highpass(noise, FS))
    unit = ca.synth_click(N, FS, 20000, 1.0, rng=np.random.default_rng(1))
    p1 = np.max(np.abs(ca.highpass(unit, FS)))
    x = noise + unit * 6.5 * sigma / p1                 # a click of 6.5 sigma: under 8 sigma
    st, own = ca.analyze_record(x, FS, 50.0)
    assert own == [] and not st["held"]
    _, rose = ca.analyze_record(x, FS, 50.0, sigma_ref=st["sigma"] * 0.65)
    assert rose == []
    _, high = ca.analyze_record(x, FS, 50.0, sigma_ref=st["sigma"] * 3)
    assert high == []
    dense = noise.copy()                                # a pop of ~20 sigma every 3 ms
    for i0 in range(1000, N - 1000, 293):
        dense += ca.synth_click(N, FS, i0, 20 * sigma / p1, rng=rng)
    st, ev = ca.analyze_record(dense, FS, 50.0, sigma_ref=sigma)
    assert ca.robust_sigma(ca.highpass(dense, FS)) > 1.3 * sigma
    assert st["sigma"] < 1.1 * sigma                    # not raised by the crackle
    assert ev and abs(ev[0]["t"] * FS - 1000) < 30
    tr = ca.SigmaTracker(n=5)
    for s in (1, 2, 3, 100, 4, 5, 6):
        tr.add(0, s)
    assert tr.ref(0) == 5 and tr.ref(1) is None


def test_settle_time():
    t = np.arange(200) * 0.7
    v = 1e-3 * (1 + 2 * np.exp(-t / 15))
    ts = ca.settle_time(t, v)
    # 2·exp(-t/15) < 10^(1/20) − 1 (= 0.122) from t ≈ 42 s
    assert ts == pytest.approx(15 * np.log(2 / 0.122), abs=1.0)
    assert ca.settle_time(t, np.full_like(t, 1e-3)) == 0.0
    assert ca.settle_time(t[:5], v[:5]) is None
    assert ca.settle_time(t, 1e-3 * (1 + t / 10)) is None       # still rising at the end


def _rec(t, ch_hum):
    return dict(t=t, dur=0.67, ch={ch: dict(hum=h, noise=1e-4, dc=0.0, clipped=False)
                                   for ch, h in ch_hum.items()})


def _ev(t, ch, both=False, kind="click"):
    return dict(t=t, ch=ch, both=both, kind=kind, peak=1e-3, dur=1e-3, clipped=False)


def test_summary_and_verdict():
    recs = [_rec(i * 0.69, {0: 1e-3, 1: 1e-3}) for i in range(870)]      # 10 min
    ev = [_ev(i * 30.0, 0) for i in range(20)]                            # CH1: 2 / min
    ev += [_ev(100.0, 0, True), _ev(100.001, 1, True)]
    s = ca.summarize(recs, ev, [0, 1])
    assert s["ch"][0]["n"] == 21 and s["ch"][0]["n_only"] == 20 and s["n_both"] == 1
    assert s["ch"][0]["rate_only"] == pytest.approx(20 / (870 * 0.67 / 60))
    assert s["coverage"] == pytest.approx(0.67 / 0.69, rel=1e-3)
    v = ca.verdict(s, [0, 1])
    assert v[0][0] == "bad" and "CH1 crackles on its own" in v[0][1]
    assert any("both channels at once" in text for _, text in v)
    quiet = ca.verdict(ca.summarize(recs, [], [0, 1]), [0, 1])
    assert quiet[0] == ("ok", "No clicks or crackles in the log.")


def test_simulated_events_all_found():
    """Three minutes of the simulated amplifier warming up: every injected click, burst and
    pop is found in its channel(s), nothing else; the pops are marked as both."""
    d = crackle.SimCrackle(SimpleNamespace(channels=[0, 1], seed=2))
    tr = ca.SigmaTracker()
    evs = []
    while d.elapsed() < 180:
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
    assert any(k == "both" for _, k, _ in inj)
    for t, k, _ in inj:
        for ch in ([0, 1] if k == "both" else [1] if k == "ch2" else [0]):
            hit = [e for e in evs if e["ch"] == ch and abs(e["t"] - t) < 0.03]
            assert hit, (t, k, ch)
            assert all(e["both"] == (k == "both") for e in hit)
    assert all(any(abs(e["t"] - t) < 0.03 for t, _, _ in inj) for e in evs)


# ------------------------------------------------------------------------ the mode
def _tab(app, duration=60.0, seed=2):
    t = hum_tab.HumTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(hum_tab.CRACKLE)
    t.crk_duration.setItemData(0, duration)
    t.crk_duration.setCurrentIndex(0)
    t.crackle.seed = seed
    return t


def test_crackle_mode_switch(app):
    t = hum_tab.HumTab()
    t.mode.setCurrentIndex(hum_tab.CRACKLE)
    assert t.pages.currentWidget() is t.crackle.page
    assert not t.crackle.box.isHidden() and t.ripple.box.isHidden()
    assert not t.crk_start_btn.isHidden() and t.measure_btn.isHidden()
    assert t.crk_duration.currentText() == "30 min"
    assert not t.export_btn.isEnabled()
    t.mode.setCurrentIndex(hum_tab.TAP)
    assert t.crackle.box.isHidden() and t.crk_start_btn.isHidden()


def test_crackle_log_simulated(app, tmp_path, monkeypatch):
    t = _tab(app)
    t.crk_start_btn.click()
    assert t.is_running() and not t.crk_start_btn.isEnabled() and not t.mode.isEnabled()
    assert pump(app, 120, lambda: not t.is_running())
    assert t.status.text() == "Done"
    pg_ = t.crackle.page
    assert pg_.records and pg_.records[-1]["t"] < 60.0 <= pg_.elapsed + 0.7
    assert pg_.events and pg_.table.rowCount() == len(pg_.events)
    assert "Logged 1 min" in pg_.summary.text()
    pg_.table.selectRow(0)
    assert "peak" in pg_.snip_label.text() and pg_.snip_plot.listDataItems()
    assert t.export_btn.isEnabled() and t.crk_start_btn.isEnabled()
    path = str(tmp_path / "crk.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (path, "")))
    t.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    i = next(i for i, r in enumerate(rows) if r and r[0] == "time_s")
    assert rows[i][1:] == ["CH1_dc_V", "CH1_hum_Vrms", "CH1_noise_Vrms", "CH1_clipped",
                           "CH2_dc_V", "CH2_hum_Vrms", "CH2_noise_Vrms", "CH2_clipped"]
    j = next(j for j, r in enumerate(rows) if r == crackle.EVENT_HEADER)
    assert j - i - 2 == len(pg_.records)
    assert len(rows) - j - 1 == len(pg_.events)
    assert any("simulated" in r for r in rows[:i])


def test_until_stop_and_the_other_modes(app, _sandbox):
    """An "Until Stop" log runs until Stop; while it runs the other modes cannot start."""
    t = _tab(app, duration=None)
    t.crk_start_btn.click()
    assert pump(app, 30, lambda: len(t.crackle.page.records) >= 3)
    t.ripple.measure()
    t.tap.arm()
    assert t.ripple.worker is None and t.tap.worker is None
    t.stop()
    assert pump(app, 30, lambda: not t.is_running())
    pump(app, 0.2)
    assert t.status.text() == "Stopped" and t.crk_start_btn.isEnabled()


def test_leaving_the_tab_keeps_a_log(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    import tiepie_gui
    monkeypatch.setattr(tiepie_gui, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "w.ini"), QSettings.IniFormat))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    try:
        h = w.hum
        w.tabs.setCurrentWidget(h)
        h.simulate.setChecked(True)
        h.mode.setCurrentIndex(hum_tab.CRACKLE)
        h.crk_duration.setCurrentIndex(len(crackle.DURATIONS) - 1)      # until Stop
        h.crk_start_btn.click()
        assert pump(app, 30, lambda: len(h.crackle.page.records) >= 2)
        w.tabs.setCurrentWidget(w.bode)
        n = len(h.crackle.page.records)
        assert pump(app, 30, lambda: len(h.crackle.page.records) > n + 2)
        assert h.crackle.is_running()
        w.stop_all()
        assert pump(app, 30, lambda: not h.is_running())
        # a continuous hum measurement still stops when the tab is left
        w.tabs.setCurrentWidget(h)
        h.mode.setCurrentIndex(hum_tab.HUM)
        h.start(True)
        assert h.is_running()
        w.tabs.setCurrentWidget(w.bode)
        assert pump(app, 30, lambda: not h.is_running())
    finally:
        w.stop_all()
        pump(app, 10, lambda: not w._busy())
        w.close()
        w.deleteLater()
        app.processEvents()
