"""Twenty-second review findings for the Feedback loop tab (FL22-1 … FL22-8).

FL22-1  frequencies where the two runs' loads hardly differ tell no Zs, and no margin.
FL22-2  a Cfb entered after the sweep: the shown T is converted to it.
FL22-3  live trim beyond the sweep's end keeps the drive of its last point.
FL22-4  a sweep that starts near the crossover tells no polarity.
FL22-5  the warnings on the transformer model's Zs are in the what-if as well.
FL22-6  HF margins above the model's own sweep are said to be an estimate.
FL22-7  a side cut off by the known Zs is "unknown", not "none".
FL22-8  after a notch the level does not overdrive the resonance beside it.

"Guard" tests pass before the fixes as well. Simulation only: nothing here opens the HS3.
"""
import csv
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

import test_fix21_loop as f21           # (first: it sets the paths)
from test_fix20_loop import _plain
import loop_gain as lg
import loop_tab

app, quick, tab = f21.app, f21.quick, f21.tab         # its fixtures
_points, _show, _load, M, F = f21._points, f21._show, f21._load, f21.M, f21.F


def _true(model, r, c, **net):
    f = np.geomspace(1, 2e6, 4000)
    return lg.margins(f, model.with_(r_load=r or None, c_load=c, **net).measured_t(f))


# ----------------------------------------------------------------------- FL22-1, FL22-7
@pytest.mark.parametrize("model", [M, M.with_(r_out=1.2), M.with_(l_leak=2e-6)])
def test_fl22_1_7_no_verdict_where_zs_is_not_known(tab, model):
    """8 Ω and 8 Ω ∥ 0.22 µF differ at HF only: what is not known is 'unknown', and no
    unstable load is passed as good."""
    for tr, tc in ((4.0, 0.0), (8.0, 1e-6), (0.0, 1e-7)):
        _show(tab, _points(model, (8.0, 0.0), seed=2), _points(model, (8.0, 0.22e-6)))
        after = _load(tab, tr or 1e6, tc)
        true = _true(model, tr or 1e6, tc)
        if tr != 8.0:                              # (a capacitor changes nothing at LF)
            assert after["lf"]["verdict"] == "unknown", (tr, tc)
            assert after["verdict"] in ("unknown", "poor") and after["stable"] is not True
        if true["hf"]["unstable"]:
            assert after["hf"]["verdict"] in ("poor", "unknown")


def test_fl22_1_guard_open_and_8_ohm_give_both_sides(tab):
    _show(tab, _points(M, (8.0, 0.0), seed=2), _points(M, (0.0, 0.0)))
    after, true = _load(tab, 4.0, 0.0), _true(M, 4.0, 0.0)
    for s in ("hf", "lf"):
        assert after[s]["verdict"] == true[s]["verdict"]
        assert after[s]["pm_deg"] == pytest.approx(true[s]["pm_deg"], abs=4)


# ----------------------------------------------------------------------- FL22-2
def test_fl22_2_a_cfb_soldered_in_after_the_sweep(tab, tmp_path):
    m = lg.LoopModel(feedback_db=24.0)
    _show(tab, _points(m, (8.0, 0.0), seed=2), _points(m, (0.0, 0.0)))
    tab.cfb.setValue(150)
    after = _load(tab, 8.0, 0.22e-6)
    true = _true(m, 8.0, 0.22e-6, cfb=150e-12)
    assert after["hf"]["pm_deg"] == pytest.approx(true["hf"]["pm_deg"], abs=4)
    assert "converted to the values entered now" in _plain(tab.whatif_text.text())
    p = tmp_path / "r.csv"
    assert tab.save_results(str(p))
    net = next(r for r in csv.reader(open(p, encoding="utf-8")) if r[:1] == ["# Feedback network"])
    assert "Cfb 0 pF during the sweep" in net[1] and "Cfb 150 pF" in net[1]


def test_fl22_2_guard_the_same_network_is_not_converted(tab):
    _show(tab, _points(M, (8.0, 0.0), seed=2), _points(M, (0.0, 0.0)))
    _load(tab, 4.0, 0.0)
    assert "converted to the values" not in _plain(tab.whatif_text.text())


# ----------------------------------------------------------------------- FL22-3
def _sim_run(tab, monkeypatch, until=None, **kw):
    """(f, output V pk) of every record of a run of the tab's worker."""
    seen = []

    class Dev(loop_tab.SimLoop):
        def acquire(self, fs, n):
            if self.running and self.amp > 0:
                seen.append((self.f, self.amp * self.kdiv() * abs(self.response(self.f)[1])))
            return super().acquire(fs, n)
    monkeypatch.setattr(loop_tab, "SimLoop", Dev)
    tab.start()
    end = time.monotonic() + 40
    app_ = QApplication.instance()
    while tab.is_running() and time.monotonic() < end:
        app_.processEvents()
        if until and until():
            tab.stop()
    app_.processEvents()
    return seen


def test_fl22_3_live_trim_above_the_sweep(tab, monkeypatch):
    """A sweep that ends at 100 kHz, below f180: the trim points above it were driven at Vx
    max, up to 9 times the target."""
    monkeypatch.setattr(loop_tab, "SIM_SETTLE", 0.0)
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
    tab.fstart.setText("20")
    tab.fstop.setText("100k")
    tab.vx_max.setValue(1.0)
    tab.vy_max.setValue(0.3)
    tab.vy_target.setValue(0.05)
    tab.mode.setCurrentIndex(0)
    _sim_run(tab, monkeypatch)
    assert tab.status.text().startswith("Done"), tab.status.text()
    tab.mode.setCurrentIndex(1)
    seen = _sim_run(tab, monkeypatch, until=lambda: tab.trim is not None)
    assert seen and max(v for _, v in seen) < 0.05 * math.sqrt(2) * 1.5


# ----------------------------------------------------------------------- FL22-4
@pytest.mark.parametrize("lo, told", [(60e3, True), (10e3, False), (1.0, False)])
def test_fl22_4_a_sweep_from_near_the_crossover_tells_no_polarity(lo, told):
    f = np.geomspace(lo, 2e6, 300)
    m = lg.margins(f, M.measured_t(f))
    assert (m["polarity"] == "unknown") == told and m["polarity"] != "positive"


# ----------------------------------------------------------------------- FL22-5, FL22-6
@pytest.mark.parametrize("top, estimate", [(50e3, True), (5e6, False)])
def test_fl22_5_6_what_the_model_is_worth(tab, top, estimate):
    import opt_model as om
    note = "Zs from the transformer model ⚠ the model does not fit well (3.0 dB, 15° rms): rough"
    tab.balance_tab = SimpleNamespace(
        opt_zs=lambda f, simulate=None: (om.source_z(f, om.SIM, 25.0, 4e3), note),
        opt_zs_top=lambda: top)
    _show(tab, _points(M, (8.0, 0.0)))
    tab.zs_src.setCurrentIndex(loop_tab.ZS_MODEL)
    _load(tab, 1e6, 0.0)
    text = _plain(tab.whatif_text.text())
    assert "does not fit well" in text
    assert ("The transformer model was measured up to" in text) == estimate


# ----------------------------------------------------------------------- FL22-8
class _Notch(lg.LoopModel):
    """The output transformer's dip at 104 kHz, and the peak at 148 kHz beside it."""
    notch = (104.2e3, 8.2, 148e3, 10.5)

    def forward(self, f):
        w = 1j * np.asarray(f, float)
        fz, qz, fp, qp = self.notch
        return (super().forward(f) * (1 + w / (fz * qz) + (w / fz) ** 2)
                / (1 + w / (fp * qp) + (w / fp) ** 2))


@pytest.mark.parametrize("ppd", [6, 12])
def test_fl22_8_the_resonance_beside_a_notch(ppd):
    """The level of the next point came from |T| in the notch: 6 … 10 times the target."""
    m, over = _Notch(), []
    dip = getattr(loop_tab, "dip_t", lambda points: None)
    first, up, _ = loop_tab.sweep_grid(1.7, 2e6, ppd)
    f = np.array([first, *up])
    pts = []
    for x, t in zip(f, m.measured_t(f)):
        if pts:
            by = max(abs(v) for v in (loop_tab._t_point(pts[-1]), dip(pts)) if v is not None)
            over.append(abs(t) / by)
        pts.append(dict(freq_hz=float(x), gain_db=20 * math.log10(abs(t)),
                        phase_deg=math.degrees(np.angle(-t))))
    assert max(over) < 5.0, max(over)


def test_fl22_8_guard_an_ordinary_loop_keeps_its_level():
    f = np.geomspace(1e3, 6e4, 24)
    pts = [dict(freq_hz=float(x), gain_db=20 * math.log10(abs(t)), phase_deg=0.0)
           for x, t in zip(f, M.measured_t(f))]
    dip = getattr(loop_tab, "dip_t", lambda points: None)
    assert dip(pts) is None
