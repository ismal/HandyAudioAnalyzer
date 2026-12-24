"""Twentieth review findings for the Feedback loop tab (FL20-1 … FL20-3).

FL20-1: what-ifs and Suggest Cfb with Zs from two runs of which one covers less of the band:
nothing is predicted, and no margin given, where Zs is not known (it was taken as 0 there).
FL20-2: an oscillation below 3 kHz at the low frequencies of a sweep, where a record holds
only a few mains periods, is told from hum by its frequency.
FL20-3: hum on CH2's lead that is off is "no signal", not "distorted / overloaded".

"Guard" tests pass before the fixes as well. Simulation only: nothing here opens the HS3.
"""
import math
import re
import time

import numpy as np
import pytest

import test_fix18_loop as sim           # its simulated amplifier (first: it sets the paths)
from test_fix18_loop import FOOT, OPEN, RMS, SERIES, run
from test_fix19_loop import buzz, off
import loop_gain as lg
import loop_tab

app, quick = sim.app, sim.quick         # its fixtures: a QApplication, no settling times


# --------------------------------------------------------------------------- #
# FL20-1
# --------------------------------------------------------------------------- #
class _Setup:
    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return 15.0

    def gen_limit_vpk(self):
        return 12.0

    def mains_hz(self):
        return 50.0

    def dut_name(self):
        return ""

    def dut_notes(self):
        return ""


def _sweep(app, t):
    t.start()
    t0 = time.time()
    while t.is_running():
        app.processEvents()
        time.sleep(0.002)
        assert time.time() - t0 < 60
    for _ in range(5):
        app.processEvents()
    assert t.status.text().startswith("Done"), t.status.text()


@pytest.fixture
def two_runs(app, monkeypatch, tmp_path):
    """A tab with the open-load run in Ref 1, swept to `stop`, and the 8 Ω run to 2 MHz shown;
    Zs from both, a what-if of 8 Ω ∥ 0.47 µF, with which this amplifier oscillates."""
    import settings_store
    monkeypatch.setattr(settings_store, "default_folder", lambda *a: str(tmp_path))
    monkeypatch.setattr(settings_store, "_documents", lambda *a: str(tmp_path))
    monkeypatch.setattr(loop_tab, "SimLoop", sim.make_dev(dict(seed=1)))

    def make(stop, start="20", c=0.47):
        t = loop_tab.LoopTab()
        t.setup = _Setup()
        t.update_from_setup()
        t.simulate.setChecked(True)
        t.ppd.setValue(12)
        t.fstart.setText(start)
        t.fstop.setText(stop)
        t.load_r.setValue(0.0)
        _sweep(app, t)
        t.ref_slots[0].store_btn.click()
        t.fstart.setText("20")
        t.fstop.setText("2M")
        t.load_r.setValue(8.0)
        _sweep(app, t)
        t.zs_src.setCurrentIndex(1)
        t.load_to.setCurrentIndex(loop_tab.LK_RC)
        t.r_new.setValue(8.0)
        t.c_new.setValue(c)
        t.predict()
        return t
    return make


def _plain(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


@pytest.mark.parametrize("stop, top", [("50k", 50e3), ("100k", 100e3)])
def test_fl20_1_nothing_is_predicted_where_zs_is_not_known(two_runs, stop, top):
    """Ref 1 to 50 kHz: 'good, PM 67°' for a load with which the amplifier oscillates."""
    t = two_runs(stop)
    p, a = t.pred, t.pred["compare"]["after"]
    known = np.isfinite(p["T"])
    assert p["f"][known].max() == pytest.approx(top, rel=0.1) and not known[p["f"] > top * 1.1].any()
    assert a["verdict"] not in ("good", "ok") and a["hf"]["ms_db"] is None
    text = _plain(t.whatif_text.text())
    assert "where Zs is known" in text and "same Start and Stop" in text
    x, _ = t.pred_mag.getData()
    assert len(x) and x.max() <= top * 1.1
    # Suggest Cfb judges no value either
    t.suggest_cfb()
    why = _plain(t.cfb_reason.text())
    assert "Zs is known up to" in why and "No proposal" in why
    # the correction for the opened loop leaves the sweep's own margins
    fc = t.margin_dict["hf"]["fc_hz"] if hasattr(t, "margin_dict") else None
    t.correct.setChecked(True)
    assert "not corrected outside that" in t._base_note
    if fc:
        assert t.margin_dict["hf"]["fc_hz"] == pytest.approx(fc, rel=0.05)


def test_fl20_1_guard_two_whole_runs(two_runs):
    t = two_runs("2M")
    a = t.pred["compare"]["after"]
    m = t._sim_model().with_(c_load=0.47e-6)
    f = np.geomspace(20, 2e6, 2000)
    true = lg.margins(f, m.measured_t(f))
    assert np.isfinite(t.pred["T"]).all() and a["stable"] is False is true["stable"]
    assert a["hf"]["fc_hz"] == pytest.approx(true["hf"]["fc_hz"], rel=0.03)
    assert a["hf"]["pm_deg"] == pytest.approx(true["hf"]["pm_deg"], abs=2.0)
    assert "Zs is known" not in _plain(t.whatif_text.text())
    t.correct.setChecked(True)
    assert "not corrected" not in t._base_note


def test_fl20_1_no_proposal_of_an_unstable_value():
    """Zs known to 190 kHz only: 14 of the 26 values cannot be judged, and of the others none is
    stable at every load. The least bad of them was proposed; with the whole band known it is
    270 pF, stable."""
    g = np.random.default_rng(2)
    f = np.geomspace(20, 2e6, 241)
    w = 1j * f
    p1, p2, fr, q = (g.uniform(*r) for r in ((20e3, 60e3), (250e3, 900e3), (150e3, 700e3), (0.6, 1.6)))
    zs = g.uniform(1, 4) + 2j * np.pi * f * g.uniform(3e-6, 25e-6)
    t = (w / (w + 3) / (1 + w / p1) / (1 + w / p2) / (1 + w / fr / q + (w / fr) ** 2)
         * 10 ** (g.uniform(12, 24) / 20))
    loads = [lg.Load(r=8.0), lg.Load(r=8.0, c=0.22e-6), lg.Load(r=8.0, c=1e-6), lg.OPEN]
    whole = lg.search_cfb(f, t, zs, 100.0, 10e3, 0.0, loads)
    assert whole["proposed"] == pytest.approx(270e-12) and whole["proposed_row"]["worst"]["stable"]
    part = lg.search_cfb(f, t, np.where(f <= 200e3, zs, np.nan), 100.0, 10e3, 0.0, loads)
    assert any(r["known"] for r in part["rows"]) and part["proposed"] is None
    assert "unstable at some load, and 14 of the 26 could not be judged" in part["reason"]


def test_fl20_1_no_common_band(two_runs):
    t = two_runs("200", start="100", c=0.1)
    t.fstart.setText("1k")
    zs, why = t._zs(np.geomspace(1e3, 2e6, 50))
    assert zs is None and "no valid points at the same frequencies" in why


def test_fl20_1_known_range():
    f = np.array([10.0, 20.0, 40.0, 80.0])
    assert lg.known_range(f, np.ones(4)) is None
    assert lg.known_range(f, [np.nan, 1, 1j, np.nan]) == (20.0, 40.0)
    assert all(math.isnan(v) for v in lg.known_range(f, np.full(4, np.nan)))


# --------------------------------------------------------------------------- #
# FL20-2
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(8))
def test_fl20_2_an_oscillation_below_3_khz_is_named(monkeypatch, seed):
    """20 or 50 mV rms at 300 … 2900 Hz from the 9th capture on: 'hum', and the sweep went on
    to 'Done'."""
    g = np.random.default_rng(700 + seed)
    fo, v = math.exp(g.uniform(math.log(300), math.log(2900))), float(g.choice([0.02, 0.05]))
    r = run(monkeypatch, fstart=100.0, fstop=200e3, seed=seed,
            osc=lambda n: (v if n > 8 else 0.0, fo))
    assert "scillat" in r.st and not r.st.startswith("Done")
    assert sim.after(r) <= 8


@pytest.mark.parametrize("wiring", [OPEN, SERIES, FOOT])
@pytest.mark.parametrize("mains, drift", [(50.0, 0.02), (60.0, -0.02), (50.0, 0.15)])
def test_fl20_2_guard_hum_and_buzz_are_no_oscillation(monkeypatch, wiring, mains, drift):
    for seed in range(3):
        tones = [(f * (mains + drift) / mains, 0.1 * v) for f, v in buzz(seed, mains)]
        r = run(monkeypatch, wiring=wiring, mains=mains, tones=tones, seed=seed, fstart=20.0,
                fstop=2e3)
        assert r.st.startswith("Done") and "scillat" not in r.st, r.st


def test_fl20_2_lone_line():
    fs, n = 20000.0, 2400                       # 0.12 s, 6 periods of 50 Hz
    w, t = np.hanning(n), np.arange(n) / fs

    def line(x):
        r = (x - x.mean()) * w
        return loop_tab._lone_line(r, w, fs, np.abs(np.fft.rfft(r)) ** 2, 50.0)
    g = np.random.default_rng(2)
    noise = g.normal(0, 1e-4, n)
    for f in (912.0, 1337.0, 2475.0):           # clear of k × 50 Hz by 0.25 bin and more
        assert line(0.02 * np.sin(2 * np.pi * f * t + 1) + noise) == pytest.approx(f, abs=0.3)
    for f in (900.0, 900.4, 2501.0):            # hum
        assert line(0.02 * np.sin(2 * np.pi * f * t + 1) + noise) == 0.0
    # two lines, or noise, are no single sine
    assert line(0.02 * np.sin(2 * np.pi * 912 * t) + 0.02 * np.sin(2 * np.pi * 918 * t) + noise) == 0.0
    assert line(g.normal(0, 0.01, n)) == 0.0


# --------------------------------------------------------------------------- #
# FL20-3
# --------------------------------------------------------------------------- #
def comb(seed, v):
    """Hum of 100 Hz and its harmonics up to 2 kHz, with some 50 Hz: [(Hz, V pk, phase)]."""
    g = np.random.default_rng(400 + seed)
    a = g.uniform(0.8, 1.8)
    return [(50.0, v * g.uniform(0.2, 1), g.uniform(0, 6.28))] + [
        (50.0 * k, v * (k / 2) ** -a * g.uniform(0.6, 1.2), g.uniform(0, 6.28))
        for k in range(2, 41, 2)]


@pytest.mark.parametrize("wiring", [OPEN, SERIES, FOOT])
@pytest.mark.parametrize("v", [0.05, 0.2, 0.4])
def test_fl20_3_hum_on_a_lead_that_is_off_is_no_signal(monkeypatch, wiring, v):
    """200 and 400 mV pk of hum that runs on between the captures: 'distorted (464 %
    residual) … overloaded or oscillating'."""
    for seed in range(4):
        r = run(monkeypatch, wiring=wiring, seed=seed, hook=off,
                slow=lambda t, b=comb(seed, v): sum(a * np.cos(2 * np.pi * 1.0003 * f * t + p)
                                                    for f, a, p in b))
        assert r.st.startswith("Error: ") and ("No signal of the generator found at CH2" in r.st
                                               or "ardly any" in r.st), r.st
        # the lead, or an amplifier that hums this much: which one is not known
        assert "ardly any" in r.st or ("not connected" in r.st and "itself hums" in r.st)
        assert "is distorted" not in r.st and "overloaded" not in r.st
        # and the generator is not raised on it
        assert max(row[1] for row in r.log) <= 1.05 * 0.3 * RMS
