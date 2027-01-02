"""The three quick wins of the feature proposals (December 2026):

- Square wave: ζ shown as the least-damped closed-loop pole with its Q and decay time
  (step_analysis.pole_figures), in the Result box and the CSV;
- Oscillation check: the motorboating check (step_analysis.motorboating, 21.5 s at idle
  before the check) - the slow line, the envelope pumping, drift not counted, the worker,
  Result box, CSV, the option's visibility and the settings round trip;
- FFT tab: the H2 tile with min-hold, its reset and what is not counted (clipped).

Qt offscreen, Simulate only; settings, QSettings and CSV files in a temporary folder; no HS3.
"""
import csv
import dataclasses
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

import settings_store                                                 # noqa: E402
import step_analysis as sa                                            # noqa: E402
import step_tab as st                                                 # noqa: E402
import thd_tab                                                        # noqa: E402

FS = st.MB_FS
N = st.MB_N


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


# ----------------------------------------------------------------------- ζ relabel
def test_pole_figures():
    q, tau = sa.pole_figures(44e3, 0.2)
    assert q == pytest.approx(2.5)
    wn = 2 * math.pi * 44e3 / math.sqrt(1 - 0.04)
    assert tau == pytest.approx(1 / (0.2 * wn))
    # the decay of a damped sine with that ζ: its envelope falls by e in τ
    assert sa.pole_figures(None, 0.2) == (None, None)
    assert sa.pole_figures(44e3, None) == (None, None)
    assert sa.pole_figures(44e3, 1.2) == (None, None)


def test_square_summary_and_csv_name_the_pole(app, tmp_path, monkeypatch):
    tab = st.StepTab()
    try:
        tab.simulate.setChecked(True)
        tab.mode.setCurrentIndex(0)
        tab.start()
        assert pump(app, 120, lambda: not tab.is_running())
        text = tab.summary.text()
        assert "least-damped closed-loop pole ζ 0.20" in text and "Q 2.5" in text
        assert "decay τ" in text and "not its phase margin" in text
        path = str(tmp_path / "sq.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.export_csv()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        ch2 = next(r for r in rows if r[:1] == ["# CH2"])
        q = next(v for v in ch2 if v.startswith("q="))
        tau = next(v for v in ch2 if v.startswith("decay_tau_s="))
        assert float(q[2:]) == pytest.approx(2.5, rel=0.1)
        assert 5e-6 < float(tau.split("=")[1]) < 50e-6
    finally:
        tab.close()


# ----------------------------------------------------------------------- motorboating
def _idle(seed=1, drift=0.0):
    t = np.arange(N) / FS
    rng = np.random.default_rng(seed)
    return t, 0.02 + drift * t / t[-1] + rng.normal(0, 0.3e-3, N)


def test_motorboating_clean_output_is_ok():
    t, x = _idle()
    d = sa.motorboating(x + 1e-3 * math.sqrt(2) * np.sin(2 * np.pi * 100 * t), FS)
    assert d["verdict"] == "ok"
    assert d["line_v"] < 0.1e-3
    assert d["pump"] is not None and d["pump"] < 0.02
    assert d["seconds"] == pytest.approx(21.47, abs=0.01)


def test_motorboating_slow_line_found():
    t, x = _idle()
    d = sa.motorboating(x + 0.025 * math.sqrt(2) * np.sin(2 * np.pi * 2.7 * t), FS)
    assert d["verdict"] == "motorboating"
    assert d["line_v"] == pytest.approx(0.025, rel=0.03)
    assert d["line_f"] == pytest.approx(2.7, abs=0.05)
    d = sa.motorboating(x + 4e-3 * math.sqrt(2) * np.sin(2 * np.pi * 0.6 * t), FS)
    assert d["verdict"] == "note" and d["line_f"] == pytest.approx(0.6, abs=0.05)
    # above the band (25 Hz) is not a motorboating line
    d = sa.motorboating(x + 0.025 * math.sqrt(2) * np.sin(2 * np.pi * 25 * t), FS)
    assert d["line_v"] < 1e-3


@pytest.mark.parametrize("f", [0.5, 2.7, 7.0])
def test_motorboating_envelope_pumping(f):
    t, x = _idle()
    hum = 2e-3 * math.sqrt(2) * (1 + 0.3 * np.sin(2 * np.pi * f * t)) * np.sin(2 * np.pi * 100 * t)
    d = sa.motorboating(x + hum, FS)
    assert d["pump"] == pytest.approx(0.3, abs=0.03)
    assert d["pump_f"] == pytest.approx(f, abs=0.1)
    assert d["verdict"] == "motorboating"
    hum = 2e-3 * math.sqrt(2) * (1 + 0.1 * np.sin(2 * np.pi * f * t)) * np.sin(2 * np.pi * 100 * t)
    assert sa.motorboating(x + hum, FS)["verdict"] == "note"


def test_motorboating_drift_and_quiet_envelope():
    t, x = _idle(drift=0.05)                 # 50 mV of slow drift over the record
    d = sa.motorboating(x, FS)
    assert d["line_v"] < 1e-3 and d["verdict"] != "motorboating"
    quiet = 0.01 + np.random.default_rng(3).normal(0, 0.05e-3, N)
    d = sa.motorboating(quiet, FS)
    assert d["pump"] is None and d["verdict"] == "ok"


def _osc_cfg(**kw):
    c = dict(run=1, mode=1, simulate=True, gen_limit=12.0, channels=[0, 1], level=2.0,
             osc_freq=1000.0, max_power=7.5, load=8.0, averages=1, load_note="8",
             repeat=False, grid=False, probes=(1.0, 1.0), motorboat=True, freq=1000.0,
             rec_freq=1000.0, burst_ms=50, overdrive=6)
    c.update(kw)
    return SimpleNamespace(**c)


def _run_osc(cfg):
    w = st.StepWorker(cfg)
    res, fail, status = [], [], []
    w.result.connect(res.append)
    w.failed.connect(fail.append)
    w.status.connect(status.append)
    w.run()
    return res, fail, status


def test_oscillation_check_with_motorboating():
    res, fail, status = _run_osc(_osc_cfg())
    assert not fail
    mb = res[-1]["motorboat"]
    assert mb[0]["verdict"] == "ok"
    assert mb[1]["verdict"] == "motorboating"
    assert mb[1]["line_f"] == pytest.approx(st.SimStep.MOTORBOAT[1]["f"], abs=0.05)
    assert mb[1]["line_v"] == pytest.approx(st.SimStep.MOTORBOAT[1]["v"], rel=0.05)
    assert mb[1]["pump"] == pytest.approx(st.SimStep.MOTORBOAT[1]["pump"], abs=0.03)
    assert any("Motorboating check" in s for s in status)
    # the oscillation check itself is unchanged
    assert res[-1]["chans"][1]["driven"]["verdict"] == "oscillation"
    assert "least" not in st.motorboat_text(mb[0])
    assert "⚠ motorboating" in st.motorboat_text(mb[1])


def test_oscillation_check_without_motorboating():
    res, fail, status = _run_osc(_osc_cfg(motorboat=False))
    assert not fail and res[-1]["motorboat"] is None
    assert not any("Motorboating" in s for s in status)
    res, fail, _ = _run_osc(_osc_cfg(channels=[0]))
    assert set(res[-1]["motorboat"]) == {0}


def test_motorboat_text_cases():
    assert "exceeded the range" in st.motorboat_text(dict(clip=True))
    base = dict(clip=False, line_v=1e-4, line_f=3.0, pump=None, pump_f=None, verdict="ok")
    assert "too quiet to judge" in st.motorboat_text(base)
    assert st.motorboat_text(base).startswith("none")
    assert st.motorboat_text(dict(base, verdict="note", pump=0.07, pump_f=2.0)).startswith(
        "check")


def test_motorboat_option_in_the_tab(app, tmp_path, monkeypatch):
    tab = st.StepTab()
    try:
        for mode, shown in ((0, False), (1, True), (2, False)):
            tab.mode.setCurrentIndex(mode)
            assert tab.motorboat.isHidden() is not shown
        tab.simulate.setChecked(True)
        tab.mode.setCurrentIndex(1)
        tab.motorboat.setChecked(True)
        tab.start()
        assert tab.motorboat.isEnabled() is False
        assert pump(app, 120, lambda: not tab.is_running())
        text = tab.summary.text()
        assert "motorboating: none" in text and "⚠ motorboating</b>: line 25 mV" in text
        assert "21.5 s at idle" in text
        path = str(tmp_path / "osc.csv")
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (path, "")))
        tab.export_csv()
        rows = list(csv.reader(open(path, encoding="utf-8")))
        i = next(k for k, r in enumerate(rows) if r[:2] == ["channel", "motorboating_verdict"])
        assert rows[i + 1][:2] == ["CH1", "ok"] and rows[i + 2][:2] == ["CH2", "motorboating"]
        assert float(rows[i + 2][3]) == pytest.approx(2.7, abs=0.05)
        # without the option: no motorboating line
        tab.motorboat.setChecked(False)
        tab.start()
        assert pump(app, 120, lambda: not tab.is_running())
        assert "motorboating" not in tab.summary.text()
    finally:
        tab.close()


class FakeWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        self.step = st.StepTab()
        self.tabs.addTab(self.step, st.OWNER)


def test_motorboat_setting_round_trip(app, tmp_path):
    w, w2 = FakeWindow(), FakeWindow()
    try:
        assert ("motorboat", w.step.motorboat, "bool") in settings_store._widgets(w.step)
        w.step.mode.setCurrentIndex(1)
        w.step.motorboat.setChecked(True)
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        assert settings_store.load(w2, path) == []
        assert w2.step.motorboat.isChecked() and not w2.step.motorboat.isHidden()
    finally:
        w.step.close()
        w2.step.close()


# ----------------------------------------------------------------------- FFT H2 min-hold
def _with_h2(c, pct, clipped=False, upper=False):
    res = c["res"]
    hs = [dataclasses.replace(h, pct=pct, dbc=20 * math.log10(pct / 100),
                              upper_limit=upper) if h.order == 2 else h
          for h in res.harmonics]
    return dict(c, res=dataclasses.replace(res, harmonics=hs), clipped=clipped)


def test_fft_h2_tile_min_hold_and_reset(app):
    tab = thd_tab.ThdTab()
    try:
        tab.simulate.setChecked(True)
        tab.start()
        assert pump(app, 60, lambda: not tab.is_running())
        h = thd_tab.h2_of(tab.last["chans"][0]["res"])
        assert h is not None and h.pct == pytest.approx(1.0, rel=0.05)    # Simulate: 1 % H2
        assert float(tab.tiles["h2"][0].text().split()[0]) == pytest.approx(1.0, rel=0.05)
        assert "lowest 1.0" in tab.tiles["h2"][1].text()
        d = tab.last
        c0 = d["chans"][0]
        for pct, clipped, lowest in ((0.5, False, "0.5000"), (2.0, False, "0.5000"),
                                     (0.1, True, "0.5000"), (0.3, False, "0.3000")):
            tab._on_result(dict(d, chans=[_with_h2(c0, pct, clipped)], first=False))
            assert f"lowest {lowest}" in tab.tiles["h2"][1].text()
        assert tab.h2_min[0][0] == pytest.approx(0.3)
        assert "⚠" not in tab.tiles["h2"][0].text()
        tab._on_result(dict(d, chans=[_with_h2(c0, 0.9)], first=False))
        tab.h2_reset_btn.click()
        assert tab.h2_min[0][0] == pytest.approx(0.9)          # held again from the shown one
        assert "lowest 0.9000" in tab.tiles["h2"][1].text()
        # an upper limit is held as one
        tab._on_result(dict(d, chans=[_with_h2(c0, 0.01, upper=True)], first=False))
        assert "lowest &lt;" in tab.tiles["h2"][1].text()
        # a new Start holds from scratch
        tab.start()
        assert pump(app, 60, lambda: not tab.is_running())
        assert tab.h2_min[0][0] == pytest.approx(1.0, rel=0.05)
    finally:
        tab.close()


def test_h2_of_unavailable():
    res = SimpleNamespace(harmonics=[SimpleNamespace(order=2, available=False)])
    assert thd_tab.h2_of(res) is None
    assert thd_tab.h2_of(SimpleNamespace(harmonics=[])) is None
