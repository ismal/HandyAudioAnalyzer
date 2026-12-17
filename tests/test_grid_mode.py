"""Overload recovery with CH1 at the output-tube grid (step_tab.py, grid_block.py): the
checkbox, the probe and node checks, the grid analysis per burst, the plot, summary and CSV,
the settings round trip, and the normal recovery mode left as it was.

Qt offscreen, Simulate only; settings, QSettings and CSV files in a temporary folder; no HS3.
"""
import csv
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pyqtgraph as pg                                                # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import (QApplication, QMessageBox, QTabWidget,  # noqa: E402
                               QVBoxLayout, QWidget)

import hs3_common                                                     # noqa: E402
import settings_store                                                 # noqa: E402
import step_tab as st                                                 # noqa: E402

CLIP_W = st.SimStep.CH[1]["vmax"] ** 2 / 16          # CH2 clips at about 7.6 W into 8 Ω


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
    # the 1:10 probe on CH1 (Amplifier tab), restored after each test
    monkeypatch.setattr(hs3_common, "PROBE", [10.0, 1.0])
    return warnings


def pump(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    app.processEvents()
    return until()


def _cfg(**kw):
    c = dict(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[1], level=2.0,
             burst_ms=50, rec_freq=1000.0, max_power=7.5, load=8.0, overdrive=6,
             averages=1, load_note="8", repeat=False, grid=True, probes=(10.0, 1.0))
    c.update(kw)
    return SimpleNamespace(**c)


def _run(cfg, devcls=st.SimStep):
    w = st.StepWorker(cfg)
    dev = devcls(cfg)
    dev.should_stop = lambda: False
    res = []
    w.result.connect(res.append)
    w._recovery(dev)
    return res[-1], dev


# ----------------------------------------------------------------------- worker
def test_grid_mode_blocks_at_high_overdrive():
    r, _ = _run(_cfg(averages=2))
    g = r["grid"]
    m = g["metrics"]
    assert set(r["chans"]) == {1}                              # CH2's output only
    assert r["gain"] == pytest.approx(st.SimStep.CH[1]["gain"], rel=0.05)
    assert m["blocked"]
    assert m["bias"] == pytest.approx(st.SimStep.GRID["bias"], abs=0.3)
    assert m["tau"] == pytest.approx(st.SimStep.GRID["tau"], rel=0.1)
    assert not m["tau_at_max"]
    assert -1.0 < m["clamp"] < 1.5                             # conducts at about 0 V
    assert m["shift"] < -5.0 and 0 < m["shift_t"] < 0.03
    assert m["t_back"] is not None and 0.05 < m["t_back"] < 0.25
    # grid current from about GRID_ONSET × CH2's clipping input, in power ≈ that² × clipping
    assert m["onset_w"] == pytest.approx(CLIP_W * st.GRID_ONSET ** 2, rel=0.15)
    assert g["n"] == 2 and not g["clip"]
    assert len(g["dc"]) == len(r["chans"][1]["grid"]) == len(g["grid"])
    assert np.isnan(g["dc_plot"]).any() and np.isfinite(g["dc_plot"]).sum() > 100
    # the output analysis is still there
    assert r["chans"][1]["metrics"]["dip_db"] < -0.5


def test_grid_mode_no_grid_current_at_0db():
    r, _ = _run(_cfg(overdrive=0))
    m = r["grid"]["metrics"]
    assert not m["blocked"]
    assert m["tau"] is None and m["clamp"] is None
    assert m["pos_pk"] < -1.0                                  # peaks stay below the clamp


def test_grid_mode_refused_at_probe_x1_in_the_worker():
    with pytest.raises(RuntimeError, match="1:10 probe"):
        _run(_cfg(probes=(1.0, 1.0)))


def test_grid_mode_refused_on_a_plate(monkeypatch):
    """CH1 on a plate (+300 V): refused at the quiet tone, before the burst; the generator
    is turned down."""
    monkeypatch.setattr(st.SimStep, "GRID", dict(bias=300.0, clamp=1000.0, tau=0.05))
    cfg = _cfg()
    w = st.StepWorker(cfg)
    dev = st.SimStep(cfg)
    dev.should_stop = lambda: False
    res = []
    w.result.connect(res.append)
    with pytest.raises(RuntimeError, match="not a grid"):
        w._recovery(dev)
    assert not res
    assert dev.amp == 0.0 and dev.kind == "arb"
    assert dev.buf is not None and len(dev.buf) == st.REC_NBUF
    # never got to the burst buffer: the quiet tone was the last one loaded
    assert np.ptp(np.abs(dev.buf[:1000])) == pytest.approx(np.ptp(np.abs(dev.buf[-1000:])),
                                                          rel=0.05)


def test_grid_mode_refused_without_tone_at_the_grid(monkeypatch):
    class NoTone(st.SimStep):
        def _channel(self, ch, fs, n, t0):
            if ch == 0:
                return np.full(n, -40.0)
            return super()._channel(ch, fs, n, t0)
    with pytest.raises(RuntimeError, match="Hardly any tone at CH1"):
        _run(_cfg(), NoTone)


def test_normal_recovery_has_no_grid():
    r, _ = _run(_cfg(grid=False, channels=[0, 1], probes=(1.0, 1.0)))
    assert r["grid"] is None and set(r["chans"]) == {0, 1}
    # an older cfg without the grid fields still runs
    cfg = _cfg(channels=[0, 1])
    del cfg.grid, cfg.probes
    r, _ = _run(cfg)
    assert r["grid"] is None and set(r["chans"]) == {0, 1}


# ----------------------------------------------------------------------- tab
def _tab(grid=True):
    tab = st.StepTab()
    tab.mode.setCurrentIndex(2)
    tab.simulate.setChecked(True)
    tab.averages.setValue(1)
    tab.overdrive.setCurrentIndex(st.OVERDRIVES.index(6))
    tab.grid_mode.setChecked(grid)
    return tab


def _bottom_curves(tab):
    bot = tab.plots[2][1]
    return [it for p, it in tab.items if p is bot and isinstance(it, pg.PlotDataItem)]


def _bottom_lines(tab):
    bot = tab.plots[2][1]
    return [it for p, it in tab.items if p is bot and isinstance(it, pg.InfiniteLine)
            and it.angle == 0]


def test_tab_grid_run_plot_summary_and_csv(app, monkeypatch, tmp_path):
    tab = _tab()
    try:
        tab.start()
        assert tab.cfg.grid and tab.cfg.channels == [1]
        assert not tab.grid_mode.isEnabled()                   # disabled during the run
        assert pump(app, 90, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.grid_mode.isEnabled()
        r = tab.result
        assert r is not None and r["grid"]["metrics"]["blocked"], tab.status.text()
        m = r["grid"]["metrics"]
        # bottom: the grid's DC and its two peak envelopes, bias and clamp lines
        curves = _bottom_curves(tab)
        assert len(curves) == 3
        ys = [np.nanmedian(c.yData) for c in curves]
        assert any(abs(y - m["bias"]) < 5 for y in ys)
        lines = [ln.value() for ln in _bottom_lines(tab)]
        assert m["bias"] in lines and m["clamp"] in lines and 0.0 not in lines
        assert tab.plots[2][1].getAxis("left").labelText == "Grid (CH1)"
        assert "CH1 at the grid" in tab.key.text()
        text = tab.summary.text()
        for part in ("CH1 grid", "bias −40", "grid current", "clamp at", "shift ",
                     "τ ", "back within 10 % after", "grid current from about", "LF shift"):
            assert part.replace("−", "-") in text.replace("−", "-"), part
        assert tab.ycur_btns[0].isEnabled()                    # CH1's cursor: the grid plot
        monkeypatch.setattr(st.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(tmp_path / "g.csv"), "CSV")))
        tab.export_csv()
        rows = list(csv.reader((tmp_path / "g.csv").open(encoding="utf-8")))
        grid_row = next(r_ for r_ in rows if r_ and r_[0] == "# CH1 grid")
        for k in ("bias=", "blocked=True", "clamp=", "shift=", "tau=", "t_back=",
                  "onset_w=", "onset_gen="):
            assert any(c.startswith(k) for c in grid_row), k
        head = next(r_ for r_ in rows if r_ and r_[0] == "time_after_burst_s")
        assert head == ["time_after_burst_s", "CH2_gain_db", "CH2_lf_v", "CH1_grid_dc_v",
                        "CH1_grid_pos_v", "CH1_grid_neg_v"]
        body = rows[rows.index(head) + 1:]
        assert len(body) == len(r["grid"]["dc"])
        assert float(body[0][3]) == pytest.approx(m["bias"], abs=3)
    finally:
        tab.close()


def test_tab_refuses_grid_mode_at_probe_x1(app, monkeypatch, _sandbox):
    monkeypatch.setattr(hs3_common, "PROBE", [1.0, 1.0])
    tab = _tab()
    try:
        tab.start()
        assert tab.worker is None and not tab.is_running()
        assert _sandbox and "1:10 probe" in _sandbox[-1]
        # without the grid box the normal recovery starts at ×1
        tab.grid_mode.setChecked(False)
        tab.start()
        assert tab.worker is not None
        assert pump(app, 90, lambda: not tab.is_running())
    finally:
        tab.close()


def test_tab_refuses_a_plate(app, monkeypatch, _sandbox):
    monkeypatch.setattr(st.SimStep, "GRID", dict(bias=300.0, clamp=1000.0, tau=0.05))
    tab = _tab()
    try:
        tab.start()
        assert pump(app, 90, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.result is None
        assert tab.status.text().startswith("Error:") and "not a grid" in tab.status.text()
    finally:
        tab.close()


def test_tab_normal_recovery_unchanged(app):
    tab = _tab(grid=False)
    try:
        tab.start()
        assert tab.cfg.channels == [0, 1] and not tab.cfg.grid
        assert pump(app, 90, lambda: not tab.is_running())
        pump(app, 0.2)
        r = tab.result
        assert r is not None and r["grid"] is None and set(r["chans"]) == {0, 1}
        assert len(_bottom_curves(tab)) == 2                   # the LF shift per channel
        assert 0.0 in [ln.value() for ln in _bottom_lines(tab)]
        assert tab.plots[2][1].getAxis("left").labelText == "LF shift"
        assert "CH1 grid" not in tab.summary.text()
    finally:
        tab.close()


def test_grid_reference_beside_a_normal_result(app):
    """A grid result kept as a reference: its grid is drawn beside a grid result, and a
    normal result's LF-shift plot gets only its output curve (no volts-absolute grid)."""
    rg, _ = _run(_cfg())
    rn, _ = _run(_cfg(grid=False, channels=[0, 1]))
    tab = _tab()
    try:
        tab._on_result(rg)
        tab._store_ref(0)
        tab._on_result(dict(rg))
        assert len(_bottom_curves(tab)) == 3 + 1               # + the reference's grid DC
        tab._on_result(rn)
        assert len(_bottom_curves(tab)) == 2 + 1               # + the reference's CH2 shift
        assert "Ref 1" in tab.key.text()
    finally:
        tab.close()


def test_checkbox_visibility(app):
    tab = st.StepTab()
    try:
        for mode, shown in ((0, False), (1, False), (2, True)):
            tab.mode.setCurrentIndex(mode)
            assert tab.grid_mode.isHidden() is not shown
        tab.grid_mode.setChecked(True)
        assert tab.channel.isHidden()                          # CH2's output only
        tab.mode.setCurrentIndex(0)
        assert not tab.channel.isHidden()
        tab._set_running(True)
        assert not tab.grid_mode.isEnabled()
        tab._set_running(False)
        assert tab.grid_mode.isEnabled()
    finally:
        tab.close()


class FakeWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        self.step = st.StepTab()
        self.tabs.addTab(self.step, st.OWNER)


def test_settings_round_trip(app, tmp_path):
    w = FakeWindow()
    w2 = FakeWindow()
    try:
        assert ("grid_mode", w.step.grid_mode, "bool") in settings_store._widgets(w.step)
        w.step.mode.setCurrentIndex(2)
        w.step.grid_mode.setChecked(True)
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        assert not w2.step.grid_mode.isChecked()
        assert settings_store.load(w2, path) == []
        assert w2.step.grid_mode.isChecked() and w2.step.mode.currentIndex() == 2
        assert w2.step.channel.isHidden()
        w.step.grid_mode.setChecked(False)
        settings_store.save(w, path)
        settings_store.load(w2, path)
        assert not w2.step.grid_mode.isChecked()
    finally:
        w.step.close()
        w2.step.close()
