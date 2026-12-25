"""Dynamic headroom (THD vs power tab, IHF tone burst): headroom_analysis (timing, harmonic
fit, burst finding, droop, power at the threshold, supply time constant), the worker on the
simulated amplifier with a sagging supply (powers, headroom, τ, caps, a dead channel, Stop),
and the tab (mode switch, run, result, CSV, reference, settings, Sequence keeps the sweep).

Qt offscreen, Simulate only; settings and CSV files in a temporary folder; no HS3.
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

import headroom as hr                                                 # noqa: E402
import headroom_analysis as ha                                        # noqa: E402
import power_tab                                                      # noqa: E402
import settings_store                                                 # noqa: E402
import step_analysis as sa                                            # noqa: E402

FS = 97656.25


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
def test_timing():
    assert ha.period_s(0.02) == 0.5 and ha.period_s(0.05) == 0.5
    assert ha.period_s(0.1) == pytest.approx(1.0) and ha.period_s(0.2) == pytest.approx(2.0)
    assert 262144 / ha.awg_rate(0.02, 262144) == pytest.approx(0.503, abs=1e-3)
    assert 262144 / ha.awg_rate(0.2, 262144) == pytest.approx(2.013, abs=1e-3)
    # the record holds a period and a burst
    for b in (0.02, 0.05, 0.1, 0.2):
        fs = ha.scope_rate(b, 131072)
        assert 131072 / fs >= ha.period_s(b) + b
    assert ha.scope_rate(0.02, 131072) == FS
    assert ha.scope_rate(0.2, 131072) == FS / 2


def test_fit_harmonics_and_thd():
    t = np.arange(4000) / FS
    f = 1000.0
    x = 0.3 + 5 * np.sin(2 * np.pi * f * t) + 0.05 * np.sin(2 * np.pi * 3 * f * t + 1)
    a, dc = ha.fit_harmonics(x, FS, f)
    assert a[0] == pytest.approx(5, rel=1e-6) and a[2] == pytest.approx(0.05, rel=1e-4)
    assert dc == pytest.approx(0.3, abs=1e-6)
    assert ha.thd_pct(a) == pytest.approx(1.0, rel=1e-3)
    # harmonics above 0.45 fs are left out, not fitted
    a, _ = ha.fit_harmonics(x, FS, 5000.0)
    assert a[9] == 0


def _burst_record(burst_s, amp=5.0, t_start=0.3, sag=0.0, n=131072, f=1000.0, seed=0):
    fa = ha.awg_rate(burst_s, 262144)
    buf, ft, nb = sa.burst_buffer(262144, fa, f, burst_s, ha.QUIET_REL)
    tt = t_start + np.arange(n) / FS
    idx = (tt * fa).astype(int) % len(buf)
    u = buf[idx]
    # a sag that grows through each burst: the gain falls by `sag` at its end
    pos_in = idx / fa
    g = np.where(idx < nb, 1 - sag * pos_in / (nb / fa), 1.0)
    rng = np.random.default_rng(seed)
    return amp * g * u + rng.normal(0, 1e-3, n), ft, nb / fa


def test_find_burst_and_point():
    x, ft, b = _burst_record(0.02)
    i, j = ha.find_burst(x, FS, ft, b)
    assert j - i + 1 == 20
    d = ha.burst_point(x, FS, ft, b)
    assert d["v1"] == pytest.approx(5.0, rel=1e-3)
    assert d["thd"] < 0.05 and abs(d["droop"]) < 1e-3 and d["cycles"] == 20
    t, pos, neg = d["env"]
    assert t[i] == 0 and pos.max() == pytest.approx(5, rel=0.01)
    # a 5 % sag through the burst: the last cycles are about 3.5 % lower than the start
    x, ft, b = _burst_record(0.02, sag=0.05)
    d = ha.burst_point(x, FS, ft, b)
    assert 0.025 < d["droop"] < 0.05
    assert d["droop_pos"] == pytest.approx(d["droop"], abs=0.01)
    assert d["droop_neg"] == pytest.approx(d["droop"], abs=0.01)
    # longer bursts
    for burst in (0.05, 0.1):
        x, ft, b = _burst_record(burst)
        assert ha.burst_point(x, FS, ft, b)["cycles"] == pytest.approx(burst * 1000, abs=1)


def test_find_burst_none():
    t = np.arange(65536) / FS
    assert ha.find_burst(5 * np.sin(2 * np.pi * 1000 * t), FS, 1000.0, 0.02) is None
    # the only burst runs into the end of the record
    x, ft, b = _burst_record(0.02, t_start=0.3, n=int(0.21 * FS))
    assert ha.find_burst(x, FS, ft, b) is None
    # a burst of the wrong length is not taken for the one asked
    x, ft, b = _burst_record(0.05)
    assert ha.find_burst(x, FS, ft, 0.02) is None


def test_steady_point_clipped():
    t = np.arange(65536) / FS
    x = np.clip(6 * np.sin(2 * np.pi * 1000 * t), -5, 5)
    d = ha.steady_point(x, FS, 1000.0)
    assert d["thd"] > 3 and d["droop"] is None and d["cycles"] == 50


def _pt(vin, **chs):
    return dict(vin=vin, ch={int(k[2:]): dict(p=p, thd=thd) for k, (p, thd) in chs.items()})


def test_power_at_threshold():
    pts = [_pt(0.1, ch0=(1.0, 0.1)), _pt(0.2, ch0=(4.0, 0.5)), _pt(0.3, ch0=(8.0, 2.0)),
           _pt(0.4, ch0=(9.0, 8.0))]
    p = ha.power_at(pts, 0, 1.0)
    # log-log between (4 W, 0.5 %) and (8 W, 2 %): 1 % is halfway in log: √32 W
    assert p == pytest.approx(math.sqrt(32))
    assert ha.bracket(pts, 0, 1.0) == (0.2, 0.3)
    assert ha.crossed(pts, 0, 1.0) and not ha.crossed(pts, 0, 10.0)
    assert ha.power_at(pts, 0, 10.0) is None
    assert ha.power_at(pts[2:], 0, 1.0) is None          # no point below it
    assert ha.bracket(pts[2:], 0, 1.0) is None
    assert ha.power_at(list(reversed(pts)), 0, 1.0) == pytest.approx(p)   # order of drive


def test_supply_tau_and_headroom():
    ts = [0.02, 0.05, 0.1, 0.2]
    pc = 10.0
    ps = [pc + 3 * math.exp(-t / 0.08) for t in ts]
    tau, dp = ha.supply_tau(ts, ps, pc)
    assert tau == pytest.approx(0.08, rel=1e-6) and dp == pytest.approx(3, rel=1e-6)
    # too few bursts above the continuous power
    assert ha.supply_tau(ts[:2], ps[:2], pc) == (None, None)
    assert ha.supply_tau(ts, [pc] * 4, pc) == (None, None)
    assert ha.supply_tau(ts, [11, 12, 13, 14], pc) == (None, None)     # rising: no τ
    assert ha.headroom_db(20.0, 10.0) == pytest.approx(3.0103, abs=1e-4)
    assert ha.headroom_db(None, 10.0) is None
    assert ha.fmt_db(0.81) == "+0.8 dB" and ha.fmt_db(None) == "–"


# ------------------------------------------------------------------------ worker
def _cfg(**kw):
    c = dict(run=1, f=1000.0, channels=[0, 1], thr=1.0, lengths=True, load=8.0,
             max_power=15.0, gen_limit=12.0, simulate=True, probes=(1.0, 1.0), mode=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _run(cfg, stop_after=None):
    w = hr.HeadroomWorker(cfg)
    res, fail, status = [], [], []
    w.result.connect(res.append)
    w.failed.connect(fail.append)
    w.status.connect(status.append)
    if stop_after is not None:
        w.result.connect(lambda s: w.stop() if len(res) >= stop_after else None)
    w.run()
    return res, fail, status


@pytest.fixture(scope="module")
def full_run():
    return _run(_cfg())


def test_full_run(full_run):
    res, fail, status = full_run
    assert not fail and status[-1] == "Done"
    snap = res[-1]
    assert [st["key"] for st in snap["stages"]] == ["cont", 20, 50, 100, 200]
    assert all(st["done"] for st in snap["stages"])
    r = hr.summarize(snap)
    for ch in (0, 1):
        x = r[ch]
        p = [x["p_burst"][m] for m in ha.BURSTS_MS]
        assert p[0] > p[1] > p[2] > p[3] > x["p_cont"] > 0
        assert 0.4 < x["headroom_db"] < 1.5
        assert 0.04 < x["tau_s"] < 0.12           # the simulated supply: 80 ms
        assert x["droop"] is not None and x["droop"] > 0
        assert not x["capped"]
    # CH1 has the higher clip voltage
    assert r[0]["p_cont"] > r[1]["p_cont"]
    # 1 % THD near 0.8 of the clip voltage, which has sagged about 14 % (continuous)
    assert r[0]["p_cont"] == pytest.approx((0.8 * 13.5 * 0.86) ** 2 / 16, rel=0.2)
    # each crossing is bracketed within 0.25 dB (continuous) / 0.5 dB (bursts)
    for st, step in zip(snap["stages"], (0.25, 0.5, 0.5, 0.5, 0.5)):
        for ch in (0, 1):
            lo, hi = ha.bracket(st["points"], ch, 1.0)
            assert 20 * math.log10(hi / lo) <= step + 1e-6
    html = hr.summary_html(snap)
    assert "dynamic headroom" in html and "supply τ ≈" in html and "20 ms burst (IHF)" in html


def test_csv_rows(full_run):
    snap = full_run[0][-1]
    summ, pts = hr.csv_rows(snap)
    assert len(summ) == 2 and summ[0][0] == "CH1" and len(summ[0]) == len(hr.CSV_SUMMARY)
    assert summ[0][2] > summ[0][1]                     # 20 ms above continuous
    assert all(len(p) == len(hr.CSV_POINTS) for p in pts)
    assert {p[0] for p in pts} == {"continuous", "burst"}
    assert {p[1] for p in pts if p[0] == "burst"} == set(ha.BURSTS_MS)


def test_env_point(full_run):
    snap = full_run[0][-1]
    st = snap["stages"][1]
    pt = hr.env_point(st, 0, 1.0)
    assert pt["ch"][0]["thd"] >= 1.0
    assert all(p["vin"] >= pt["vin"] for p in st["points"] if p["ch"][0]["thd"] >= 1.0)
    assert hr.env_point(st, 0, 1000.0)["vin"] == max(p["vin"] for p in st["points"])


def test_ihf_only_one_channel():
    res, fail, status = _run(_cfg(lengths=False, channels=[1]))
    assert not fail and status[-1] == "Done"
    snap = res[-1]
    assert [st["key"] for st in snap["stages"]] == ["cont", 20]
    assert snap["channels"] == [1]
    r = hr.summarize(snap)[1]
    assert r["tau_s"] is None and r["headroom_db"] > 0
    assert "supply τ" not in hr.summary_html(snap)


def test_power_cap():
    """Max. output power below the clipping power: no crossing, the stages stop at it."""
    res, fail, status = _run(_cfg(max_power=2.0, lengths=False, channels=[0]))
    assert not fail
    snap = res[-1]
    for st, cap in zip(snap["stages"], (2.0, 4.0)):
        assert st["capped"] == {0: "power"}
        assert max(p["ch"][0]["p"] for p in st["points"]) <= cap * 1.1
        assert max(p["ch"][0]["p"] for p in st["points"]) > cap * 0.85
    html = hr.summary_html(snap)
    assert "not reached up to 2 W" in html and "not reached up to 4 W" in html


def test_generator_cap():
    res, fail, _ = _run(_cfg(gen_limit=0.3, lengths=False, channels=[0]))
    assert not fail
    snap = res[-1]
    assert snap["stages"][0]["capped"] == {0: "generator"}
    assert max(p["vin"] for st in snap["stages"] for p in st["points"]) <= 0.3 + 1e-9
    assert "generator limit came first" in hr.summary_html(snap)


def test_dead_channel(monkeypatch):
    monkeypatch.setattr(hr, "SIM", [hr.SIM[0], dict(gain=0.0, v0=12.5)])
    res, fail, status = _run(_cfg(lengths=False))
    assert not fail
    assert "Hardly any signal at CH2" in status[-1]
    snap = res[-1]
    assert snap["channels"] == [0] and snap["dead"] == [1]
    assert "CH2: no signal" in hr.summary_html(snap)


def test_stop():
    res, fail, status = _run(_cfg(), stop_after=3)
    assert not fail and status[-1] == "Stopped"
    assert len(res) == 3


def test_vin_cap():
    w = hr.HeadroomWorker(_cfg(max_power=8.0))
    w._live = [0, 1]
    w._gains = {0: 20.0, 1: 10.0}
    assert w._vin_cap(None) == 12.0
    assert w._vin_cap(1.0) == pytest.approx(math.sqrt(2 * 8 * 8) / 20)
    assert w._vin_cap(2.0) == pytest.approx(math.sqrt(2 * 8 * 16) / 20)
    w._cap_factor = 1.0
    assert w._drive_cap() == pytest.approx(math.sqrt(2 * 8 * 8) / 20)
    w.set_limits(max_power=2.0, gen_limit=0.1)
    w._adopt_limit()
    assert w._drive_cap() == pytest.approx(0.1)


def test_sim_supply_sags():
    """The simulated clip voltage sags with demand: a longer burst clips lower."""
    sim = hr.SimHeadroom(_cfg())
    fs = FS
    u = np.full(int(2 * fs), 1.0)
    s = sim._sag(u, fs)
    sigma = hr.SAG["sigma"]
    assert s[-1] == pytest.approx(sigma, rel=0.01)
    i_tau = int(hr.SAG["tau"] * fs)
    assert s[i_tau] == pytest.approx(sigma * (1 - math.exp(-1)), rel=0.05)


# ------------------------------------------------------------------------ tab
def test_tab_mode_switch(app):
    tab = power_tab.PowerTab()
    try:
        assert tab.mode.currentIndex() == 0
        assert not tab.sweep_box.isHidden() and tab.hr_box.isHidden()
        assert tab.pages.currentIndex() == 0 and tab.start_btn.text() == "Start sweep"
        tab.mode.setCurrentIndex(power_tab.HEADROOM)
        assert tab.sweep_box.isHidden() and not tab.hr_box.isHidden()
        assert tab.disp_box.isHidden()
        assert tab.pages.currentIndex() == 1 and tab.start_btn.text() == "Start"
        assert "bursts up to 30 W" in tab.limits.text()
        assert not tab.export_btn.isEnabled()
    finally:
        tab.close()


def test_tab_invalid_frequency(app, _sandbox):
    tab = power_tab.PowerTab()
    try:
        tab.mode.setCurrentIndex(power_tab.HEADROOM)
        tab.simulate.setChecked(True)
        tab.hr_freq.setText("100")
        tab.start()
        assert not tab.is_running() and "between 500 Hz and 5 kHz" in _sandbox[-1]
    finally:
        tab.close()


def test_tab_run_export_reference(app, tmp_path, monkeypatch):
    tab = power_tab.PowerTab()
    try:
        tab.mode.setCurrentIndex(power_tab.HEADROOM)
        tab.simulate.setChecked(True)
        tab.hr_lengths.setChecked(False)
        tab.start()
        assert not tab.mode.isEnabled() and not tab.hr_ref_btn.isEnabled()
        assert pump(app, 120, lambda: not tab.is_running())
        assert tab.status.text() == "Done"
        assert tab.export_btn.isEnabled() and tab.hr_ref_btn.isEnabled()
        text = tab.hr_page.result.text()
        assert "dynamic headroom" in text and "CH2" in text
        assert tab.hr_page.env_sel.count() == 1
        path = str(tmp_path / "hr.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.export_csv()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        i = rows.index(hr.CSV_SUMMARY)
        assert rows[i + 1][0] == "CH1" and float(rows[i + 1][1]) > 0
        assert float(rows[i + 1][2]) > float(rows[i + 1][1])
        assert hr.CSV_POINTS in rows
        assert any(r[:1] == ["# Dynamic headroom (IHF tone burst)"] for r in rows)
        # reference
        tab.hr_ref_btn.click()
        assert tab.hr_clear_ref_btn.isEnabled()
        assert "reference (1 % THD, 8 Ω, 9" in tab.hr_page.result.text()
        tab.hr_clear_ref_btn.click()
        assert "reference" not in tab.hr_page.result.text()
        # back to the sweep: its export has nothing yet
        tab.mode.setCurrentIndex(0)
        assert not tab.export_btn.isEnabled()
    finally:
        tab.close()


class FakeWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        self.power = power_tab.PowerTab()
        self.tabs.addTab(self.power, power_tab.OWNER)


def test_settings_round_trip(app, tmp_path):
    w, w2 = FakeWindow(), FakeWindow()
    try:
        names = {n for n, _, _ in settings_store._widgets(w.power)}
        assert {"mode", "hr_freq", "hr_thd", "hr_lengths"} <= names
        w.power.mode.setCurrentIndex(power_tab.HEADROOM)
        w.power.hr_freq.setText("2k")
        w.power.hr_thd.setCurrentIndex(1)
        w.power.hr_lengths.setChecked(False)
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        assert settings_store.load(w2, path) == []
        p = w2.power
        assert p.mode.currentIndex() == power_tab.HEADROOM and p.pages.currentIndex() == 1
        assert p.hr_freq.text() == "2k" and p.hr_thd.currentData() == 3.0
        assert not p.hr_lengths.isChecked()
    finally:
        w.power.close()
        w2.power.close()


def test_sequence_keeps_the_sweep(app):
    import sequence_tab
    tab = power_tab.PowerTab()
    try:
        tab.mode.setCurrentIndex(power_tab.HEADROOM)
        fake = SimpleNamespace(_sim=True, _test_power=1.0, _restore=[])
        fake._set = lambda wdg, v: sequence_tab.SequenceTab._set(fake, wdg, v)
        sequence_tab.SequenceTab._configure(fake, "thd_p", tab)
        assert tab.mode.currentIndex() == 0
        assert any(wdg is tab.mode for wdg, _ in fake._restore)
    finally:
        tab.close()
