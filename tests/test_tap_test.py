"""Microphonics tap test (Hum & noise tab): tap_analysis (band limit, trigger level, ring
frequency, decay time, crackle, quiet and slow taps, spectrogram), the HS3 trigger set-up
against a fake scope (window or rising edge, level, pre-trigger, the trigger sample of a
record with fewer pre-samples), the worker on the simulated amplifier (a ringing tube, a
crackle, quiet thumps, CH2, Stop, a full list, a level that does not fit the range, Auto
range after a clipping tap), and the tab (mode switch, Arm / Stop, table, rename,
reference, CSV, settings, busy guard, Sequence keeps hum & noise, Stop all and leaving
the tab stop an armed test).

Qt offscreen, Simulate only; settings, QSettings and CSV files in a temporary folder; no HS3.
"""
import csv
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import (QApplication, QFileDialog, QMessageBox,  # noqa: E402
                               QTabWidget, QVBoxLayout, QWidget)

import hum_tab                                                        # noqa: E402
import settings_store                                                 # noqa: E402
import tap_analysis as ta                                             # noqa: E402
import tap_test as tt                                                 # noqa: E402

FS = ta.FS
N = ta.N_REC
PRE = int(round(ta.PRE_S * FS))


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
    monkeypatch.setattr(tt, "SIM_WAIT_MAX", 0.0)        # simulated time, no real waiting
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


# ------------------------------------------------------------------------ signals
def _t():
    return (np.arange(N) - PRE) / FS


def _noise(seed=1, rms=150e-6, hum=300e-6):
    rng = np.random.default_rng(seed)
    return rng.normal(0, rms, N) + hum * math.sqrt(2) * np.sin(2 * np.pi * 100.06 * _t())


def _thump(amp=0.015, seed=2):
    t = _t()
    u = np.where(t >= 0, t, 0.0)
    on = t >= 0
    rng = np.random.default_rng(seed)
    return on * (amp * np.exp(-u / 0.006) * np.sin(2 * np.pi * 90 * u)
                 + 0.5 * amp * np.exp(-u / 0.0015) * rng.normal(0, 1, N))


def _ring(f=2300.0, decay=0.18, amp=0.06):
    t = _t()
    u = np.where(t >= 0, t, 0.0)
    return (t >= 0) * amp * (1 - np.exp(-u / 0.001)) * np.exp(-u / (decay / math.log(10))) \
        * np.sin(2 * np.pi * f * u)


def _crackle(n=7, amp=0.03, seed=3):
    rng = np.random.default_rng(seed)
    x = np.zeros(N)
    for k in range(n):
        i = PRE + int((k * 0.035 + rng.uniform(0, 0.01)) * FS)
        m = int(rng.uniform(0.001, 0.003) * FS)
        x[i:i + m] += amp * rng.uniform(0.4, 1) * rng.normal(0, 1, m) * np.hanning(m)
    return x


def _idle():
    return ta.idle_noise(_noise(seed=9), FS)


# ------------------------------------------------------------------------ analysis
def test_band_limit():
    t = np.arange(N) / FS
    for f, gain in ((1000.0, 1.0), (200.0, 1.0), (2.0, 0.0)):
        y = ta.band_limit(np.sin(2 * np.pi * f * t) + 0.3, FS)
        mid = y[N // 4:3 * N // 4]
        assert np.sqrt(2 * np.mean(mid ** 2)) == pytest.approx(gain, abs=0.02)
    assert ta.band_limit(np.zeros(4), FS).tolist() == [0, 0, 0, 0]


def test_idle_noise_and_trigger_level():
    rms, peak = _idle()
    assert rms == pytest.approx(math.hypot(150e-6, 300e-6), rel=0.1)
    assert peak > rms
    assert ta.trigger_level(1e-3, 2e-3, 5.0) == pytest.approx(5e-3)
    # the idle peak sets a floor: hum peaks don't trigger
    assert ta.trigger_level(1e-3, 6e-3, 5.0) == pytest.approx(ta.PEAK_MARGIN * 6e-3)


def test_ring_frequency_and_decay():
    rms, _ = _idle()
    for f, decay in ((2300.0, 0.18), (1200.0, 0.08), (4500.0, 0.4)):
        m = ta.analyze(_noise() + _thump() + _ring(f, decay), FS, PRE, rms)
        assert m["kind"] == "ring"
        assert m["ring_hz"] == pytest.approx(f, rel=0.005)
        assert m["tonal"] > 0.9
        assert m["decay_s"] == pytest.approx(decay, rel=0.1, abs=0.01)
        assert m["decay_to"] == "-20 dB" and not m["decay_open"]
    assert ta.verdict(m).startswith("rings at 4.5 kHz for 4")


def test_ring_longer_than_record_is_open():
    rms, _ = _idle()
    m = ta.analyze(_noise() + _ring(1800.0, 5.0), FS, PRE, rms)
    assert m["kind"] == "ring" and m["decay_open"]
    assert ta.verdict(m).startswith("rings at 1.8 kHz for > 1.")


def test_quiet_thump():
    rms, _ = _idle()
    m = ta.analyze(_noise() + _thump(), FS, PRE, rms)
    assert m["kind"] == "quiet" and ta.verdict(m) == "quiet"
    assert m["decay_s"] < 0.03
    assert m["peak_v"] == pytest.approx(0.017, rel=0.2)
    assert m["peak_db"] == pytest.approx(20 * math.log10(m["peak_v"] / rms))
    assert m["score"] == 0.0


def test_crackle():
    rms, _ = _idle()
    m = ta.analyze(_noise() + 0.5 * _thump() + _crackle(), FS, PRE, rms)
    assert m["kind"] == "crackle"
    assert m["bursts"] >= 5 and m["tonal"] < 0.3
    assert 0.15 < m["span_s"] < 0.3
    assert ta.verdict(m).startswith("crackle (")
    # ranked below a ring, above a quiet tap
    ring = ta.analyze(_noise() + _ring(decay=0.06), FS, PRE, rms)
    assert ring["score"] > m["score"] > 0


def test_slow_broadband_decay():
    rms, _ = _idle()
    rng = np.random.default_rng(4)
    t = _t()
    x = (t >= 0) * 0.03 * np.exp(-np.where(t >= 0, t, 0) / 0.05) * rng.normal(0, 1, N)
    m = ta.analyze(_noise() + x, FS, PRE, rms)
    assert m["kind"] == "slow"
    assert ta.verdict(m).startswith("decays slowly (")


def test_noise_alone_and_a_small_ring_are_quiet():
    rms, _ = _idle()
    m = ta.analyze(_noise(seed=5), FS, PRE, rms)
    assert m["kind"] == "quiet" and m["decay_s"] == 0.0
    # within 12 dB of the noise: too small to ring audibly
    m = ta.analyze(_noise(seed=5) + _ring(amp=4 * rms), FS, PRE, rms)
    assert m["kind"] == "quiet" and m["decay_to"] == "noise"


def test_noise_from_the_pretrigger_and_a_short_pretrigger():
    m = ta.analyze(_noise() + _thump() + _ring(), FS, PRE, None)
    assert m["kind"] == "ring" and m["noise_rms"] == pytest.approx(_idle()[0], rel=0.2)
    # a tap right after re-arming: only 20 pre-trigger samples
    x = (_noise() + _thump() + _ring())[PRE - 20:]
    m = ta.analyze(x, FS, 20, _idle()[0])
    assert m["kind"] == "ring" and m["ring_hz"] == pytest.approx(2300, rel=0.005)


def test_spectrogram():
    t = np.arange(N) / FS
    x = math.sqrt(2) * np.sin(2 * np.pi * 1000 * t)          # 1 V rms: 0 dBV
    sp = ta.spectrogram(x, FS, PRE)
    assert sp["log"] and sp["img"].shape[1] == 240
    assert float(sp["img"].max()) == pytest.approx(0.0, abs=0.6)
    fr = np.geomspace(20, 20e3, 240)
    assert fr[int(np.argmax(sp["img"][100]))] == pytest.approx(1000, rel=0.05)
    assert sp["t0"] < -0.07 and 1.2 < sp["t1"] < 1.25
    lin = ta.spectrogram(_noise() + _ring(), FS, PRE, log=False)
    assert not lin["log"] and lin["f1"] == pytest.approx(20e3, rel=0.01)
    df = FS / 4096
    k = int(np.argmax(lin["img"][int((0.05 - lin["t0"]) * FS / 512)]))
    assert k * df == pytest.approx(2300, abs=df)


def test_formats():
    assert ta.fmt_hz(2300.0) == "2.3 kHz" and ta.fmt_hz(450.0) == "450 Hz"
    assert ta.fmt_hz(float("nan")) == "–"
    assert ta.fmt_ms(0.18) == "180 ms" and ta.fmt_ms(1.25, True) == "> 1.25 s"


# ------------------------------------------------------------------------ the HS3 trigger
class _Levels(list):
    pass


class _FakeTrigger:
    def __init__(self, kinds):
        self.kinds = kinds
        self.kind = None
        self.levels = _Levels([0.5, 0.5])
        self.hystereses = _Levels([0.05, 0.05])
        self.enabled = False


class _FakeChannel:
    def __init__(self, kinds, rng=0.2):
        self.range = rng
        self.trigger = _FakeTrigger(kinds)


class _FakeScope:
    def __init__(self, kinds, data_len=None):
        self.record_length = N
        self.sample_rate = FS
        self.channels = [_FakeChannel(kinds), _FakeChannel(kinds)]
        self.pre_sample_ratio = 0.0
        self.trigger = SimpleNamespace(timeout=0)
        self.is_running = False
        self.is_data_ready = True
        self._len = data_len or N

    def start(self):
        pass

    def get_data(self):
        return [np.full(self._len, 0.01), np.full(self._len, 0.02)]


def _fake_hs3(kinds, data_len=None, k=(1.0, 1.0)):
    lt = SimpleNamespace(TK_RISINGEDGE=1, TK_OUTWINDOW=8, TO_INFINITY=-1.0)
    dev = tt.TapHS3.__new__(tt.TapHS3)           # no __init__: nothing is opened
    dev.lt, dev.scp, dev.chs, dev.k = lt, _FakeScope(kinds, data_len), [0, 1], k
    dev._post = None
    return dev


def test_hs3_window_trigger():
    dev = _fake_hs3(kinds=1 | 8)
    assert dev.arm(0.002) == "window"
    tr = dev.scp.channels[0].trigger
    assert tr.kind == 8 and tr.enabled and not dev.scp.channels[1].trigger.enabled
    assert tr.levels[0] == pytest.approx(0.5 + 0.002 / 0.2 / 2)
    assert tr.levels[1] == pytest.approx(0.5 - 0.002 / 0.2 / 2)
    assert tr.hystereses[0] == pytest.approx(0.0025)      # half the level, of 2 x range
    assert dev.scp.pre_sample_ratio == pytest.approx(PRE / N, rel=1e-3)
    assert dev.scp.trigger.timeout == -1.0


def test_hs3_rising_edge_and_probe():
    dev = _fake_hs3(kinds=1, k=(10.0, 1.0))
    assert dev.arm(0.02) == "rising edge"                 # 20 mV at the tip of a 10:1 probe
    tr = dev.scp.channels[0].trigger
    assert tr.kind == 1 and tr.levels[0] == pytest.approx(0.5 + 0.002 / 0.2 / 2)
    assert tr.hystereses[0] == pytest.approx(0.0025)
    # a big level: the hysteresis stays at 1 % of the full scale
    dev.arm(0.5)
    assert tr.hystereses[0] == pytest.approx(0.01)


def test_hs3_trigger_sample_with_missing_presamples():
    dev = _fake_hs3(kinds=1 | 8, data_len=N - PRE + 37)      # only 37 valid pre-samples
    dev.arm(0.002)
    xs, trig = dev.triggered_capture(lambda: False)
    assert trig == 37 and len(xs) == 2 and len(xs[0]) == N - PRE + 37
    assert xs[1][0] == pytest.approx(0.02)
    dev = _fake_hs3(kinds=1 | 8)
    dev.arm(0.002)
    assert dev.triggered_capture(lambda: False)[1] == pytest.approx(PRE, abs=1)


def test_hs3_stop_while_waiting(monkeypatch):
    dev = _fake_hs3(kinds=8)
    dev.arm(0.002)
    dev.scp.is_data_ready = False
    halted = []
    monkeypatch.setattr(tt, "halt", lambda scp: halted.append(scp))
    with pytest.raises(tt.Aborted):
        dev.triggered_capture(lambda: True)
    assert halted == [dev.scp]


# ------------------------------------------------------------------------ worker
def _cfg(**kw):
    c = dict(channels=[0, 1], factor=5.0, range=None, holdoff=0.0, max_taps=6,
             simulate=True, open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _run(cfg, stop_after=None):
    w = tt.TapWorker(cfg)
    armed, taps, status, fail = [], [], [], []
    w.armed.connect(armed.append)
    w.status.connect(status.append)
    w.failed.connect(fail.append)

    def on_tap(d):
        taps.append(d)
        if stop_after is not None and len(taps) >= stop_after:
            w.stop()
    w.tap.connect(on_tap)
    w.run()                    # in this thread: the signals arrive directly
    return armed, taps, status, fail


def _kind(d, i=0):
    return d["metrics"][i]["kind"]


def test_worker_simulated_taps():
    armed, taps, status, fail = _run(_cfg())
    assert not fail
    assert status[-1].startswith("Done: 6 taps; the list is full")
    a = armed[0]
    assert a["kind"] == "window" and a["simulate"]
    assert a["level"] == pytest.approx(5 * a["noise"][0], rel=0.3)
    assert a["range"] == {0: 0.2, 1: 0.2}                # Auto: room for 40 x the level
    assert [_kind(d) for d in taps] == ["quiet", "quiet", "ring", "quiet", "crackle", "quiet"]
    ring = taps[2]["metrics"][0]
    assert ring["ring_hz"] == pytest.approx(2300, rel=0.01)
    assert ring["decay_s"] == pytest.approx(0.18, rel=0.12)
    # CH2 picks up only a little thump: quiet
    assert all(_kind(d, 1) == "quiet" for d in taps)
    d = taps[0]
    assert d["trig"] == PRE and len(d["xs"][0]) == N and d["xs"][0].dtype == np.float32
    assert abs(d["xs"][0][d["trig"]]) <= a["level"] * 3
    assert not any(d["clipped"]) and d["chs"] == [0, 1]


def test_worker_stop():
    armed, taps, status, fail = _run(_cfg(max_taps=50), stop_after=2)
    assert not fail and status[-1] == "Stopped" and len(taps) == 2


def test_worker_level_does_not_fit_the_range():
    armed, taps, status, fail = _run(_cfg(range=0.2, factor=1000.0))
    assert not armed and not taps
    assert "does not fit the CH1 range" in fail[0]


def test_worker_auto_range_after_a_clipping_tap(monkeypatch):
    monkeypatch.setattr(tt, "SIM_EVENTS", (dict(kind="thump", amp=0.5),))
    armed, taps, status, fail = _run(_cfg(channels=[0], max_taps=3))
    assert not fail
    rngs = [d["range"][0] for d in taps]
    assert rngs[0] == 0.2 and taps[0]["clipped"] == [True]
    assert rngs[1] > rngs[0] and rngs[2] >= rngs[1]


def test_worker_fixed_range_stays(monkeypatch):
    monkeypatch.setattr(tt, "SIM_EVENTS", (dict(kind="thump", amp=0.5),))
    armed, taps, status, fail = _run(_cfg(channels=[0], max_taps=2, range=0.2))
    assert [d["range"][0] for d in taps] == [0.2, 0.2]
    assert all(d["clipped"] == [True] for d in taps)


def test_sim_passes_over_taps_below_the_level(monkeypatch):
    monkeypatch.setattr(tt, "SIM_EVENTS", (dict(kind="thump", amp=0.0005),
                                           dict(kind="ring", amp=0.015, ring=0.06,
                                                f=2300.0, decay=0.18)))
    armed, taps, status, fail = _run(_cfg(channels=[0], max_taps=2))
    assert [_kind(d) for d in taps] == ["ring", "ring"]


# ------------------------------------------------------------------------ helpers
def _tap(num, kind, decay=0.01, peak=0.01, name="", clipped=False):
    m = dict(peak_v=peak, peak_db=30.0, t_peak=0.0, noise_rms=3e-4, decay_s=decay,
             decay_open=False, decay_to="-20 dB", ring_hz=2300.0, tonal=0.9 if kind == "ring"
             else 0.1, bursts=5 if kind == "crackle" else 1, span_s=0.2, kind=kind,
             score={"ring": 3.0, "crackle": 2.0, "slow": 1.0}.get(kind, 0.0) + decay)
    return dict(num=num, name=name, chs=[0], metrics=[m], clipped=[clipped], xs=[np.zeros(10)],
                trig=2, fs=FS, level=1e-3)


def test_worst_loudest_and_reference_matching():
    taps = [_tap(1, "quiet", peak=0.05), _tap(2, "crackle", 0.3), _tap(3, "ring", 0.18),
            _tap(4, "slow", 0.5)]
    worst, loud = tt.worst_tap(taps)
    assert worst is taps[2] and loud is taps[0]
    assert tt.worst_tap([_tap(1, "quiet")])[0] is None
    ref = [_tap(1, "ring", 0.2, name="V1"), _tap(2, "quiet")]
    assert tt.match_ref(_tap(2, "quiet"), ref) is ref[1]           # the same number
    assert tt.match_ref(_tap(5, "quiet", name="v1"), ref) is ref[0]  # the same name
    assert tt.match_ref(_tap(1, "quiet", name="V9"), ref) is None    # named: by name only
    assert tt.match_ref(_tap(1, "quiet"), None) is None
    html = tt.summary_html(taps, ref=ref)
    assert "★ Tap 3" in html and "rings at 2.3 kHz for 180 ms" in html
    assert "Against the reference" in html
    assert "All taps quiet" in tt.summary_html([_tap(1, "quiet")])
    assert "clipped" in tt.summary_html([_tap(1, "quiet", clipped=True)])


# ------------------------------------------------------------------------ tab
def _arm_and_collect(app, tab, n):
    tab.tap_arm_btn.click()
    assert tab.is_running()
    assert pump(app, 60, lambda: len(tab.tap.page.taps) >= n)
    tab.stop()
    assert pump(app, 30, lambda: not tab.is_running())
    pump(app, 0.2)


def _tab():
    tab = hum_tab.HumTab()
    tab.mode.setCurrentIndex(hum_tab.TAP)
    tab.simulate.setChecked(True)
    tab.tap_holdoff.setValue(0.0)
    return tab


def test_tab_mode_switch(app):
    tab = hum_tab.HumTab()
    try:
        assert tab.mode.currentIndex() == 0 and tab.pages.currentIndex() == 0
        assert tab.tap.box.isHidden() and tab.tap_arm_btn.isHidden()
        assert not tab.measure_btn.isHidden()
        tab.mode.setCurrentIndex(hum_tab.TAP)
        assert not tab.tap.box.isHidden() and not tab.tap_arm_btn.isHidden()
        assert all(b.isHidden() for b in tab.hum_boxes)
        assert tab.measure_btn.isHidden() and tab.cont_btn.isHidden()
        assert tab.pages.currentIndex() == hum_tab.TAP
        assert not tab.export_btn.isEnabled() and not tab.tap_clear_btn.isEnabled()
        assert "No taps yet" in tab.tap.page.result.text()
        tab.mode.setCurrentIndex(0)
        assert tab.tap.box.isHidden() and tab.pages.currentIndex() == 0
    finally:
        tab.close()


def test_tab_arm_table_rename_reference_export(app, tmp_path, monkeypatch):
    tab = _tab()
    try:
        tab.tap_channel.setCurrentIndex(1)               # CH1 + CH2
        tab.tap_arm_btn.click()
        assert not tab.mode.isEnabled() and not tab.tap_factor.isEnabled()
        assert not tab.simulate.isEnabled() and tab.stop_btn.isEnabled()
        assert pump(app, 60, lambda: len(tab.tap.page.taps) >= 6)
        assert tab.status.text().startswith(("Armed", "Tap captured"))
        tab.stop()
        assert pump(app, 30, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.status.text() == "Stopped"
        assert tab.mode.isEnabled() and tab.tap_arm_btn.isEnabled()
        page = tab.tap.page
        n = len(page.taps)
        assert page.table.rowCount() == n and n >= 6
        assert page.table.item(2, 0).text() == "★ 3"
        assert page.table.item(2, 6).text().startswith("rings at 2.3 kHz for ")
        assert page.table.item(2, 4).text() == "2.3 kHz"
        assert page.table.item(4, 6).text().startswith("crackle (")
        assert page.table.item(0, 6).text() == "quiet"
        assert page.selected() == n - 1                   # the newest is shown
        # selecting a tap shows it: waveform, spectrogram, key
        page.table.selectRow(2)
        app.processEvents()
        assert page.selected() == 2 and "rings at 2.3 kHz" in page.key.text()
        assert page.image.image is not None and page.image.image.shape[0] == 240
        tab.tap_faxis.setCurrentIndex(1)                  # linear frequency axis
        assert not page.log_f and page.image.image.shape[0] > 800
        tab.tap_faxis.setCurrentIndex(0)
        # rename
        page.rename(2, "V2a")
        assert page.taps[2]["name"] == "V2a" and page.table.item(2, 1).text() == "V2a"
        assert "V2a" in page.result.text() and page.selected() == 2
        page.recolour()                                   # a theme change keeps the selection
        assert page.selected() == 2 and page.table.item(2, 1).text() == "V2a"
        page.rename(2, "Tap 3")                           # the default name: unnamed again
        assert page.taps[2]["name"] == ""
        page.rename(2, "V2a")
        # reference, clear, a second round
        assert tab.export_btn.isEnabled() and tab.tap_ref_btn.isEnabled()
        tab.tap_ref_btn.click()
        assert tab.tap_clear_ref_btn.isEnabled() and len(page.ref) == n
        tab.tap_clear_btn.click()
        assert not page.taps and page.table.rowCount() == 0
        assert not tab.export_btn.isEnabled()
        _arm_and_collect(app, tab, 3)
        assert page.taps[0]["num"] == 1                   # numbering starts again
        assert page.table.item(0, 7).text().startswith("quiet · ")    # tap 1 of the reference
        assert page.table.item(2, 7).text().startswith("rings at 2.3 kHz")
        assert "Against the reference" in page.result.text()
        page.rename(0, "V2a")                             # by name: tap 1 against V2a
        assert page.table.item(0, 7).text().startswith("rings at 2.3 kHz")
        # export
        path = str(tmp_path / "taps.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.export_csv()
        assert tab.status.text().startswith("Saved")
        rows = list(csv.reader(open(path, encoding="utf-8")))
        assert any(r[:1] == ["# Microphonics tap test"] for r in rows)
        assert any(r[:1] == ["trigger level (V)"] for r in rows)
        i = rows.index(tt.CSV_HEADER)
        body = rows[i + 1:]
        assert len(body) == 2 * len(page.taps)            # one row per tap and channel
        assert body[0][:3] == ["1", "V2a", "CH1"] and body[1][2] == "CH2"
        assert body[0][16] == "V2a" and body[0][17].startswith("rings at 2.3 kHz")
        assert body[4][12] == "ring" and "longest ring" in body[4][15]
        tab.tap_clear_ref_btn.click()
        assert page.ref is None and page.table.item(2, 7).text() == ""
    finally:
        tab.close()


def test_tab_busy_guard(app, _sandbox):
    from scope_tab import DeviceGuard
    guard = DeviceGuard()
    guard.acquire("Oscilloscope")
    tab = hum_tab.HumTab(guard)
    try:
        tab.mode.setCurrentIndex(hum_tab.TAP)
        tab.simulate.setChecked(False)                    # the guard refuses: nothing opens
        tab.tap_arm_btn.click()
        assert not tab.is_running() and "in use by the Oscilloscope" in _sandbox[-1]
        assert guard.owner == "Oscilloscope"
        tab.simulate.setChecked(True)                     # Simulate needs no guard
        tab.tap_arm_btn.click()
        assert tab.is_running()
        tab.stop()
        assert pump(app, 30, lambda: not tab.is_running())
        assert guard.owner == "Oscilloscope"
    finally:
        tab.close()


def test_tab_list_full(app, _sandbox, monkeypatch):
    monkeypatch.setattr(tt, "MAX_TAPS", 3)
    tab = _tab()
    try:
        tab.tap_arm_btn.click()
        assert pump(app, 60, lambda: not tab.is_running())
        pump(app, 0.2)
        assert len(tab.tap.page.taps) == 3
        assert tab.status.text().startswith("Done: 3 taps; the list is full")
        tab.tap_arm_btn.click()
        assert not tab.is_running() and "Clear taps" in _sandbox[-1]
    finally:
        tab.close()


def test_tab_failure_is_reported(app, _sandbox):
    tab = _tab()
    try:
        tab.tap_range.setCurrentIndex(1)                  # ±0.2 V
        tab.tap_factor.setValue(1000.0)
        tab.tap_arm_btn.click()
        assert pump(app, 30, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.status.text().startswith("Error: The trigger level")
        assert "does not fit" in _sandbox[-1] and tab.tap_arm_btn.isEnabled()
    finally:
        tab.close()


def test_queued_finished_of_the_other_mode(app):
    """A run's `finished` still queued when the other mode starts must not release the
    HS3 or the controls of the run now going."""
    tab = _tab()
    try:
        tab.tap_arm_btn.click()
        assert tab.tap.is_running()
        tab._on_finished()                                # the hum worker's, late
        assert not tab.mode.isEnabled() and tab.stop_btn.isEnabled()
        assert not tab.tap_arm_btn.isEnabled()
        tab.stop()
        assert pump(app, 30, lambda: not tab.is_running())
        tab.mode.setCurrentIndex(0)
        tab.start(True)                                   # hum & noise, continuous
        assert tab._running()
        tab.tap._on_finished()                            # the tap worker's, late
        assert not tab.mode.isEnabled() and not tab.measure_btn.isEnabled()
        assert tab.stop_btn.isEnabled()
        tab.stop()
        assert pump(app, 30, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.mode.isEnabled() and tab.tap_factor.isEnabled()
    finally:
        tab.close()


class FakeWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        self.hum = hum_tab.HumTab()
        self.tabs.addTab(self.hum, hum_tab.OWNER)


def test_settings_round_trip(app, tmp_path):
    w, w2 = FakeWindow(), FakeWindow()
    try:
        names = {n for n, _, _ in settings_store._widgets(w.hum)}
        assert {"mode", "tap_channel", "tap_range", "tap_factor", "tap_holdoff",
                "tap_faxis"} <= names
        h = w.hum
        h.mode.setCurrentIndex(hum_tab.TAP)
        h.tap_channel.setCurrentIndex(1)
        h.tap_range.setCurrentIndex(3)
        h.tap_factor.setValue(8.5)
        h.tap_holdoff.setValue(1.2)
        h.tap_faxis.setCurrentIndex(1)
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        assert settings_store.load(w2, path) == []
        p = w2.hum
        assert p.mode.currentIndex() == hum_tab.TAP and p.pages.currentIndex() == hum_tab.TAP
        assert p.tap_channel.currentData() == [0, 1] and p.tap_range.currentData() == 0.8
        assert p.tap_factor.value() == 8.5 and p.tap_holdoff.value() == 1.2
        assert p.tap_faxis.currentIndex() == 1 and not p.tap.page.log_f
    finally:
        w.hum.close()
        w2.hum.close()


def test_sequence_keeps_hum_and_noise(app):
    import sequence_tab
    tab = hum_tab.HumTab()
    try:
        tab.mode.setCurrentIndex(hum_tab.TAP)
        fake = SimpleNamespace(_sim=True, _test_power=1.0, _restore=[])
        fake._set = lambda wdg, v: sequence_tab.SequenceTab._set(fake, wdg, v)
        sequence_tab.SequenceTab._configure(fake, "hum", tab)
        assert tab.mode.currentIndex() == 0 and tab.pages.currentIndex() == 0
        assert any(wdg is tab.mode for wdg, _ in fake._restore)
    finally:
        tab.close()


@pytest.fixture
def main_window(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    import tiepie_gui
    monkeypatch.setattr(tiepie_gui, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.No))
    wins = []

    def make():
        w = tiepie_gui.MainWindow()
        w._offer_save = lambda *a: True
        wins.append(w)
        return w
    yield make
    for w in wins:
        w.stop_all()
        pump(app, 10, lambda: not w._busy())
        w.close()
        w.deleteLater()
    app.processEvents()


def test_stop_all_and_leaving_the_tab_stop_the_tap_test(app, main_window):
    w = main_window()
    h = w.hum
    w.tabs.setCurrentWidget(h)
    h.mode.setCurrentIndex(hum_tab.TAP)
    h.simulate.setChecked(True)
    h.tap_arm_btn.click()
    assert h.is_running() and w._busy()
    w.stop_all()
    assert pump(app, 30, lambda: not h.is_running())
    pump(app, 0.2)
    assert h.status.text() == "Stopped"
    h.tap_arm_btn.click()
    assert h.is_running()
    w.tabs.setCurrentWidget(w.bode)                      # leaving the tab stops it
    assert pump(app, 30, lambda: not h.is_running())
