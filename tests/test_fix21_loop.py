"""Twenty-first review findings for the Feedback loop tab (FL21-1 … FL21-7).

FL21-1  two load runs with another Rk, Rfb or Cfb are brought to one network before Zs.
FL21-2  two loads that differ by a capacitor only tell nothing at low frequencies.
FL21-3  the margin bounds say when a peak may lie outside the Bode sweep.
FL21-4  Save results works after a live-trim pass without margins.
FL21-5  figures of the sweep before are gone after a new sweep and after T from refs.
FL21-6  margins beyond the end of the speaker file are said to be an estimate.
FL21-7  What-if and Suggest Cfb do not judge a loop with the leads reversed.

"Guard" tests pass before the fixes as well. Simulation only: nothing here opens the HS3.
"""
import csv
import math
from types import SimpleNamespace

import numpy as np
import pytest

import test_fix18_loop as sim           # its simulated amplifier (first: it sets the paths)
from test_fix20_loop import _Setup, _plain
import loop_gain as lg
import loop_tab

app, quick = sim.app, sim.quick         # its fixtures

F = np.geomspace(1, 2e6, 700)
M = lg.LoopModel()
NET = dict(rk=M.rk, rfb=M.rfb, cfb=0.0)


def _points(model, load, noise=2e-3, seed=1, **net):
    """The points of a sweep of the model at load (R, C), as the tab stores them."""
    g = np.random.default_rng(seed)
    T = model.with_(r_load=load[0] or None, c_load=load[1]).measured_t(F)
    T = T * (1 + noise * (g.normal(size=len(F)) + 1j * g.normal(size=len(F))))
    return [dict(freq_hz=float(f), gain_db=20 * math.log10(abs(t)),
                 phase_deg=math.degrees(np.angle(t)), vx_pk=0.1, vy_pk=1.0, gen_pk=0.1,
                 load_r=load[0], load_c=load[1], simulate=True, wiring=loop_tab.OPEN_W,
                 **dict(NET, **net)) for f, t in zip(F, T)]


@pytest.fixture
def tab(app, monkeypatch, tmp_path):
    import settings_store
    monkeypatch.setattr(settings_store, "default_folder", lambda *a: str(tmp_path))
    monkeypatch.setattr(settings_store, "_documents", lambda *a: str(tmp_path))
    t = loop_tab.LoopTab()
    t.setup = _Setup()
    t.update_from_setup()
    t.simulate.setChecked(True)
    t.rk.setValue(M.rk)
    t.rfb.setValue(M.rfb)
    t.cfb.setValue(0.0)
    return t


def _show(t, pts, ref=None):
    if ref is not None:
        t.ref_slots[0].set_points(ref, "Ref 1")
        t.zs_src.setCurrentIndex(1)
    t.points = pts
    t.load_r.setValue(pts[0]["load_r"])
    t._analyse()


def _load(t, r, c):
    t.load_to.setCurrentIndex(loop_tab.LK_RC)
    t.r_new.setValue(r)
    t.c_new.setValue(c * 1e6)
    t.predict()
    return t.pred["compare"]["after"]


@pytest.mark.parametrize("cfb", [0.0, 100e-12])
def test_fl21_1_runs_with_another_cfb(tab, cfb):
    """Open run without Cfb, 8 Ω run with 100 pF (0: the guard): 8 Ω ∥ 0.22 µF was judged
    good while the amplifier is near oscillation."""
    m = M.with_(cfb=cfb)
    tab.cfb.setValue(cfb * 1e12)
    _show(tab, _points(m, (8.0, 0.0), seed=2, cfb=cfb), _points(M, (0.0, 0.0)))
    a = _load(tab, 8.0, 0.22e-6)
    true = lg.margins(F, m.with_(r_load=8.0, c_load=0.22e-6).measured_t(F))
    assert a["verdict"] == true["verdict"]
    assert a["hf"]["pm_deg"] == pytest.approx(true["hf"]["pm_deg"], abs=4)
    assert a["hf"]["gm_db"] == pytest.approx(true["hf"]["gm_db"], abs=1)
    assert ("converted to the values entered now" in _plain(tab.whatif_text.text())) == (cfb > 0)


@pytest.mark.parametrize("ref, zs_ok", [((8.0, 0.22e-6), False), ((0.0, 0.0), True)])
def test_fl21_2_loads_that_differ_by_a_capacitor(tab, ref, zs_ok):
    """Zs was noise divided by noise at low frequencies: LF margins of nonsense. The open and
    8 Ω pair (the guard) tells all."""
    _show(tab, _points(M, (8.0, 0.0), seed=2), _points(M, ref))
    a = _load(tab, 4.0, 0.0)
    known = np.isfinite(tab.pred["T"])
    f = tab.pred["f"]
    assert known[f > 50e3].all() and known[f < 100].all() == zs_ok
    true = M.with_(r_load=4.0).measured_t(f)
    err = 20 * np.log10(np.abs(tab.pred["T"] / true))[known]
    assert np.abs(err).max() < 1.0
    if not zs_ok:
        assert a["lf"]["ms_db"] is None and "one open and one at 8 Ω" in _plain(
            tab.whatif_text.text())
    # a capacitor across the load asked for: Suggest Cfb still judges
    tab.suggest_cfb()
    assert tab.search["rows"]


def test_fl21_2_a_large_capacitor_at_hf_is_known():
    """An open and an 8 Ω run tell 2.2 µF at 1 MHz, however far its admittance is off."""
    f = np.array([1e3, 1e5, 1e6])
    zs = 1.5 + 2j * np.pi * f * 12e-6
    z8, zo, z = (lg.load_z(f, *a) for a in ((8.0,), (), (8.0, 2.2e-6)))
    assert lg.zs_known(zs, z8, zo, [z, z8, zo]).all()
    z1 = lg.load_z(f, 8.0, 1e-7)
    assert list(lg.zs_known(zs, z8, z1, [zo])) == [False, True, True]
    assert lg.zs_known(zs, z8, z1, [z8, z1]).all()


@pytest.mark.parametrize("lo, hi, told", [(1, 2e6, False), (20, 20e3, True), (1, 1e5, True)])
def test_fl21_3_bounds_of_a_sweep_that_ends_before_the_peak(tab, lo, hi, told):
    f = np.geomspace(lo, hi, 200)
    T = M.with_(c_load=1e-7).measured_t(f)
    H = 10 * T / (1 + T)
    tab.bode_tab = SimpleNamespace(results=[
        dict(freq_hz=x, gain_db=20 * math.log10(abs(h)), phase_deg=math.degrees(np.angle(h)))
        for x, h in zip(f, H)])
    tab.bode_bounds()
    text = _plain(tab.bode_text.text())
    assert "PM ≥" in text and "Guaranteed" not in text
    assert ("hold only for peaks inside the sweep" in text) == told


def test_fl21_4_results_after_a_trim_pass_without_margins(tab, tmp_path):
    _show(tab, _points(M, (8.0, 0.0)))
    tab.trim = dict(n=3, points=[], margins=None)
    p = tmp_path / "r.csv"
    assert tab.save_results(str(p))
    rows = list(csv.reader(open(p, encoding="utf-8")))
    assert ["live trim margins", "too few valid points", ""] in rows


def test_fl21_5_t_from_refs_clears_the_old_figures(tab):
    _show(tab, _points(M, (8.0, 0.0)))
    tab.cfb_new.setValue(100)
    tab.predict()
    assert "Predicted" in tab.whatif_text.text()
    tab.big.setText("Live trim PM 60°")
    tab.big.show()
    f = np.geomspace(20, 1e5, 50)
    T = M.measured_t(f)
    src = iter([(f, 10 * np.ones(50, complex), "Bode Ref 1"), (f, 10 / (1 + T), "Bode Ref 2")])
    tab._bode_source = lambda i: next(src)
    tab.t_from_bode()
    assert tab.points[0]["kind"] == "bode"
    assert tab.big.isHidden() and tab.pred is None
    assert "Predicted" not in tab.whatif_text.text()


@pytest.mark.parametrize("top, told", [(20e3, True), (5e6, False)])
def test_fl21_6_a_speaker_file_that_ends_early(tab, top, told):
    _show(tab, _points(M, (8.0, 0.0), seed=2), _points(M, (0.0, 0.0)))
    tab._set_speaker([(float(x), complex(7.0, x * 2e-4)) for x in np.geomspace(1, top, 60)],
                     "a.zma", "a.zma")
    tab.predict()
    text = _plain(tab.whatif_text.text())
    assert "Predicted" in text and ("the HF margins are an estimate" in text) == told


def test_fl21_7_reversed_leads_are_not_judged(tab):
    pts = _points(M, (8.0, 0.0))
    for p in pts:
        p["phase_deg"] += 180.0
    _show(tab, pts)
    assert tab.margins["polarity"] == "positive"
    tab.cfb_new.setValue(100)
    tab.predict()
    tab.suggest_cfb()
    assert tab.pred is None and tab.search is None
    for w in (tab.whatif_text, tab.cfb_reason):
        assert "Swap the feedback leads" in _plain(w.text())
