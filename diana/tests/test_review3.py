"""Review 2026-12, third round (DPF3-4, DPF3-7): Distortion tab with every capture left
out, and the H1 phase in reference mode. FakeScope only (no hardware)."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from diana import runner as R
from diana.scope import FakeScope


def _run(s, n=10, seed=1):
    sc = FakeScope(seed=seed)
    r = R.Runner(sc)
    r.begin(s)
    for _ in range(n):
        sc.start()
        r.process(sc.fetch())
    return r


@pytest.mark.parametrize("s,word", [
    (R.AnaSettings(auto_range=False, range_v=0.2, gen_amp=1.0, N=4096), "clipped"),
    (R.AnaSettings(gen_on=False, N=4096), "harmonic"),
])
def test_dpf3_4_waiting_text_when_every_capture_is_left_out(s, word):
    """results() is None then, and the hint never reached the GUI ('measuring' for ever)."""
    r = _run(s)
    assert r.results() is None
    txt = r.waiting_text()
    assert txt.startswith("no usable capture yet") and word in txt


def test_dpf3_4_no_waiting_text_while_captures_are_used():
    r = _run(R.AnaSettings(N=4096), n=4)
    assert r.acc.n > 0 and r.waiting_text() == ""


def test_dpf3_4_tab_clears_old_results_and_reports_why(monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from diana import distortion_tab as dt
    t = dt.DistortionTab()
    try:
        t.tiles["thd"][0].setText("-93.1 dB")                # a previous run's numbers
        t.hints.setText("old hint")
        s = R.AnaSettings(auto_range=False, range_v=0.2, gen_amp=1.0, N=4096)
        monkeypatch.setattr(t, "read_settings", lambda: s)
        t.simulate.setChecked(True)
        t.start()
        assert t.tiles["thd"][0].text() == "–" and t.hints.text() == ""
        import time
        t0 = time.time()
        while "no usable capture" not in t.status.text() and time.time() - t0 < 30:
            app.processEvents()
            time.sleep(0.01)
        assert "clipped" in t.status.text()
    finally:
        t.shutdown()
        t.timer.stop()
        t.deleteLater()


def test_dpf3_7_reference_h1_phase_is_the_device_phase(tmp_path):
    """The H1 phase was the angle of the ~0 residual D1 (e.g. -90.00)."""
    r = _run(R.AnaSettings(reference=True, N=4096), n=8, seed=2)
    res = r.results()
    h1 = res["harmonics"][0]
    assert h1["phase_deg"] == pytest.approx(res["phase_deg"], abs=1e-9)
    assert math.isnan(h1["noise_db"])
    path = tmp_path / "ref.csv"
    R.export_csv(res, str(path), [])
    row = next(l for l in path.read_text(encoding="utf-8").splitlines() if l.startswith("1,"))
    assert abs(float(row.split(",")[6])) < 1.0
