"""B+ ripple map (Hum & noise tab) and B+ sag (THD vs power tab): bplus_analysis (the RC and
LC stage formulas and their inversion, a dried-out capacitor found from synthetic ripple, a
node below the noise, the rectifier's balance, more ripple than the node before, a stage
without values, the sag levels, the sine fit, the supply lines below the tone), the ripple
worker on the simulated supply (the AC coupling settling, the ranges), the modes in their
tabs (mode switch, the node table, recompute on a corrected C, the next row, CSV, the 1:10
probe refusal, the sag run to the THD limit or the generator limit, the reference, CSV,
the channel selector).

Qt offscreen, Simulate only; settings and CSV files in a temporary folder; no HS3.
"""
import csv
import math
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

import bplus                                                          # noqa: E402
import bplus_analysis as ba                                           # noqa: E402
import hs3_common                                                     # noqa: E402
import hum_tab                                                        # noqa: E402
import power_tab                                                      # noqa: E402
import settings_store                                                 # noqa: E402

FS, N = bplus.FS_RIP, bplus.N_RIP
MAINS = 50.02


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
    monkeypatch.setattr(bplus, "SIM_TIME", 0.0)
    old = hs3_common.probe_factors()
    yield warnings
    hs3_common.set_probe_factors(*old)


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
def _node(lines, dc, seed=1, noise=250e-6, tail=0.0):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    recs = []
    for _ in range(2):
        x = rng.normal(0, noise, N) + tail * np.exp(-t / 0.8)
        for k, v in lines.items():
            x += math.sqrt(2) * v * np.cos(2 * np.pi * k * MAINS * t + k)
        recs.append(x)
    return ba.analyze_node(recs, FS, dc, 50.0)


def _chain(c_screen=12.0, reservoir=None):
    """Reservoir, choke 10 H / 47 µF, RC 4.7k with C_working (47 µF marked), RC 22k / 22 µF."""
    lines = dict(reservoir or {1: 0.40, 2: 3.2, 4: 0.9})
    spec = [("Reservoir", ba.FIRST, 0, 47, 47, 432.0), ("Choke", ba.LC, 10.0, 47, 47, 418.0),
            ("Screen", ba.RC, 4700.0, 47, c_screen, 352.0),
            ("Input", ba.RC, 22000.0, 22, 22, 268.0)]
    nodes = []
    for i, (name, kind, val, c_mark, c_work, dc) in enumerate(spec):
        if i:
            lines = {k: v / ba.expected_atten(kind, k * MAINS, val, c_work)
                     for k, v in lines.items()}
        nodes.append(dict(name=name, kind=kind, value=val, c_uf=c_mark,
                          meas=_node(lines, dc, seed=i, tail=0.3)))
    return nodes


def test_stage_formulas_and_their_inversion():
    """RC: A = |1 + jωRC|, LC: |1 − ω²LC|; c_effective gives C back from A."""
    f = 100.0
    w = 2 * math.pi * f
    a = ba.expected_atten(ba.RC, f, 4700, 47)
    assert a == pytest.approx(abs(1 + 1j * w * 4700 * 47e-6))
    assert ba.c_effective(ba.RC, f, a, 4700) == pytest.approx(47)
    a = ba.expected_atten(ba.LC, f, 10.0, 47)
    assert a == pytest.approx(w * w * 10 * 47e-6 - 1)
    assert ba.c_effective(ba.LC, f, a, 10.0) == pytest.approx(47)
    assert ba.expected_atten(ba.RC, f, None, 47) is None
    assert ba.expected_atten(ba.OTHER, f, 4700, 47) is None
    assert ba.c_effective(ba.RC, f, 0.9, 4700) is None          # no attenuation: no C
    assert ba.ripple_k(ba.FULL) == 2 and ba.ripple_k(ba.HALF) == 1


def test_ripple_map_finds_a_dried_out_capacitor():
    """The chain: the choke stage reads its 47 µF, the RC stage whose 47 µF works as 12 µF
    is found (to check: 0.5 mV may come through the ground as well, review HB22-2), the last
    node (ripple below the noise) gets a lower bound and no verdict,
    the reservoir's rectifier halves are balanced (mains 12.5 % of 2 × mains)."""
    nodes = _chain()
    res = ba.ripple_map(nodes, ba.FULL, 50.0)
    assert res[0]["level"] == "ok" and "balanced" in res[0]["notes"][0]
    assert res[1]["level"] == "ok"
    assert res[1]["c_eff"] == pytest.approx(47, rel=0.02)
    assert res[1]["atten_db"] == pytest.approx(res[1]["expected_db"], abs=0.2)
    assert res[2]["level"] == "warn"
    assert res[2]["c_eff"] == pytest.approx(12, rel=0.03)
    assert "dried out" in res[2]["notes"][0] and "ground" in res[2]["notes"][0]
    assert res[3]["lower"] and res[3]["level"] is None
    assert res[3]["atten_db"] < res[3]["expected_db"]
    # the capacitor replaced: the same stage passes
    ok = ba.ripple_map(_chain(c_screen=47.0), ba.FULL, 50.0)
    assert ok[2]["level"] == "ok" and ok[2]["c_eff"] == pytest.approx(47, rel=0.03)
    # the ripple frequency follows the measured mains
    assert res[1]["f_r"] == pytest.approx(2 * MAINS, abs=0.01)


@pytest.mark.parametrize("f1,level", [(0.4, "ok"), (1.0, "warn"), (2.0, "bad")])
def test_rectifier_balance_at_the_reservoir(f1, level):
    """Mains / 2 × mains at the reservoir: 12.5 % balanced, 31 % warn, 62 % one half weak.
    A half-wave rectifier is not judged on it."""
    m = _node({1: f1, 2: 3.2}, 432.0)
    nodes = [dict(name="R", kind=ba.FIRST, value=None, c_uf=None, meas=m)]
    r = ba.ripple_map(nodes, ba.FULL, 50.0)[0]
    assert r["level"] == level
    if level == "bad":
        assert "weak or open" in r["notes"][0]
    assert ba.ripple_map(nodes, ba.HALF, 50.0)[0]["level"] is None


def test_reservoir_ripple_high_and_more_ripple_downstream():
    """Ripple over 5 % of B+ at the reservoir is a warning; a node with more ripple than the
    one before it is a fault."""
    m0 = _node({1: 0.2, 2: 30.0}, 400.0)                         # 7.5 %
    r = ba.ripple_map([dict(name="R", kind=ba.FIRST, meas=m0)], ba.FULL, 50.0)[0]
    assert r["level"] == "warn" and "% of B+" in r["notes"][0]
    m1 = _node({1: 0.01, 2: 0.5}, 380.0, seed=2)
    m2 = _node({1: 0.01, 2: 0.8}, 360.0, seed=3)
    res = ba.ripple_map([dict(name="A", kind=ba.FIRST, meas=m1),
                         dict(name="B", kind=ba.RC, value=4700, c_uf=47, meas=m2)],
                        ba.FULL, 50.0)
    assert res[1]["level"] == "bad" and res[1]["atten_db"] < 0
    assert "more ripple" in res[1]["notes"][0]


def test_stage_without_values():
    """Without R and C: under 6 dB is "hardly filters" (warn). More is OK for a node without
    a filter given; an RC stage gets no verdict, and the note asks for its values: a quarter
    of the capacitance can still give 30 dB (review HB19-2; it was OK). A stage whose node
    before is not measured gets no figure."""
    m1 = _node({2: 1.0}, 400.0, seed=4)
    for att, level in ((3.0, "warn"), (20.0, "ok")):
        m2 = _node({2: 10 ** (-att / 20)}, 390.0, seed=5)
        for kind in (ba.OTHER, ba.RC):
            r = ba.ripple_map([dict(name="A", kind=ba.FIRST, meas=m1),
                               dict(name="B", kind=kind, value=None, c_uf=None, meas=m2)],
                              ba.FULL, 50.0)[1]
            assert r["atten_db"] == pytest.approx(att, abs=0.1)
            want = None if kind == ba.RC and level == "ok" else level
            assert r["level"] == want, (att, kind)
            assert any("enter R and C" in t for t in r["notes"]) == (kind == ba.RC)
    r = ba.ripple_map([dict(name="A", kind=ba.FIRST, meas=None),
                       dict(name="B", kind=ba.RC, value=4700, c_uf=47, meas=m1)],
                      ba.FULL, 50.0)[1]
    assert r["atten_db"] is None and "not measured" in r["notes"][0]


@pytest.mark.parametrize("b_last,level", [(420.0, "ok"), (380.0, "ok"), (350.0, "warn"),
                                          (300.0, "bad")])
def test_sag_levels(b_last, level):
    idle = dict(b_plus=432.0, lines={2: 3.0})
    pts = [dict(p_w=1.0, b_plus=428.0, lines={2: 3.2}),
           dict(p_w=12.0, b_plus=b_last, lines={2: 5.0}, clipped=True)]
    s = ba.sag_summary(pts, idle)
    assert s["sag_pct"] == pytest.approx(100 * (432 - b_last) / 432)
    assert s["level"] == level and s["p_clip"] == 12.0 and s["ripple_last"] == 5.0
    assert ba.sag_summary([], idle)["sag_pct"] is None


def test_sine_fit_and_supply_lines_below_the_tone():
    """The sine fit returns the amplitude and the residual; the supply's ripple lines are
    read below the tone, so its 2 × f from the class-AB current does not count."""
    fs, n = bplus.FS_SAG, bplus.N_SAG
    t = np.arange(n) / fs
    x = 5.0 * np.sin(2 * np.pi * 1000 * t + 0.3) + 0.05 * np.sin(2 * np.pi * 3000 * t)
    amp, off, res = ba.sine_fit(x, fs, 1000.0)
    assert amp == pytest.approx(5.0, rel=1e-6)
    assert res == pytest.approx(0.05 / math.sqrt(2), rel=1e-3)
    z = 400 + math.sqrt(2) * (2.0 * np.cos(2 * np.pi * 2 * MAINS * t)
                              + 0.3 * np.cos(2 * np.pi * MAINS * t)
                              + 1.0 * np.cos(2 * np.pi * 2000 * t))
    sp = ba.supply_point(z, fs, 50.0, 1000.0)
    assert sp["b_plus"] == pytest.approx(400, abs=0.01)
    assert sp["lines"][2] == pytest.approx(2.0, rel=0.01)
    assert sp["lines"][1] == pytest.approx(0.3, rel=0.02)


# ------------------------------------------------------------------------ ripple map
def _hum(app):
    t = hum_tab.HumTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(hum_tab.RIPPLE)
    return t


def _measure(app, t):
    t.rip_measure_btn.click()
    assert pump(app, 30, lambda: not t.is_running())


def test_ripple_mode_switch(app):
    t = hum_tab.HumTab()
    t.mode.setCurrentIndex(hum_tab.RIPPLE)
    assert t.pages.currentWidget() is t.ripple.page
    assert not t.ripple.box.isHidden() and t.tap.box.isHidden()
    assert all(b.isHidden() for b in t.hum_boxes)
    assert not t.rip_measure_btn.isHidden() and t.measure_btn.isHidden()
    assert not t.export_btn.isEnabled()
    assert t.ripple.page.table.rowCount() == len(bplus.DEFAULT_NODES)
    t.mode.setCurrentIndex(hum_tab.HUM)
    assert t.ripple.box.isHidden() and t.rip_measure_btn.isHidden()
    assert t.pages.currentIndex() == hum_tab.HUM


def test_ripple_map_simulated(app, tmp_path, monkeypatch):
    """The four simulated nodes measured in turn (each selects the next): DC, ripple, the
    choke stage OK, the dried RC stage to check until its C is entered as the 12 µF it works
    as; the AC coupling settles and the ripple is read on a small range; CSV."""
    t = _hum(app)
    pg_ = t.ripple.page
    for r, (v, c) in enumerate((("", "47"), ("10", "47"), ("4.7k", "47"), ("22k", "22"))):
        pg_.table.item(r, bplus.C_VAL).setText(v)
        pg_.table.item(r, bplus.C_CAP).setText(c)
    for r in range(4):
        assert pg_.current_row() == r
        _measure(app, t)
        assert pg_.meas[r] is not None, t.status.text()
    assert pg_.meas[0]["dc"] == pytest.approx(432.0, abs=0.5)
    assert pg_.meas[1]["range"] <= 2.0 + 1e-9                      # settled, ranged down
    assert pg_.table.item(1, bplus.C_VERD).text() == "OK"
    assert pg_.table.item(2, bplus.C_VERD).text() == "check"
    assert float(pg_.table.item(2, bplus.C_CEFF).text().split()[0]) == pytest.approx(12, rel=0.03)
    assert pg_.table.item(3, bplus.C_ATT).text().startswith("≥")
    assert "Input stage" in t.status.text() and "below" in t.status.text()
    assert "dried out" in pg_.report.text()
    assert t.export_btn.isEnabled()
    pg_.table.item(2, bplus.C_CAP).setText("12")                   # recomputed at once
    assert pg_.table.item(2, bplus.C_VERD).text() == "OK"
    path = str(tmp_path / "rip.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (path, "")))
    t.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    i = next(i for i, r in enumerate(rows) if r and r[0] == "node")
    assert rows[i] == bplus.RIPPLE_CSV_HEADER
    assert len(rows) - i - 1 == 4 and rows[i + 3][0] == "Screens / driver"
    assert any("simulated" in r for r in rows[:i])
    # forget the values: nothing to export
    t.rip_clear_btn.click()
    assert not pg_.has_meas() and not t.export_btn.isEnabled()


def test_ripple_rows_and_rectifier(app):
    t = _hum(app)
    pg_ = t.ripple.page
    t.rip_add_btn.click()
    assert pg_.table.rowCount() == 5 and pg_.current_row() == 4
    t.rip_remove_btn.click()
    assert pg_.table.rowCount() == 4 and pg_.current_row() == 3
    pg_.table.selectRow(0)
    t.rip_rectifier.setCurrentIndex(ba.HALF)
    assert pg_.rectifier == ba.HALF
    _measure(app, t)
    assert "ripple" in t.status.text() and pg_.current_row() == 1


def test_ripple_needs_a_1_to_10_probe(app, _sandbox):
    """On the HS3 (not Simulate) with CH1's probe factor 1: refused before opening."""
    hs3_common.set_probe_factors(1.0, 1.0)
    t = _hum(app)
    t.simulate.setChecked(False)
    t.rip_measure_btn.click()
    assert not t.is_running() and t.ripple.worker is None
    assert "1:10 probe" in t.status.text() and "1:10" in _sandbox[-1]


def test_sim_supply_settles():
    """The simulated AC coupling starts at the node's DC and decays with SIM_TAU."""
    from types import SimpleNamespace
    s = bplus.SimSupply(SimpleNamespace(row=1))
    s.set_ac(True)
    x0 = s.capture()[0]
    x1 = s.capture()[0]
    assert abs(np.mean(x0)) > 50 and abs(np.mean(x1)) < abs(np.mean(x0)) / 100


# ------------------------------------------------------------------------ sag
def _power(app):
    t = power_tab.PowerTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(power_tab.SAG)
    return t


def _run_sag(app, t):
    t.start_btn.click()
    assert pump(app, 60, lambda: not t.is_running())


def test_sag_mode_switch(app):
    t = _power(app)
    assert t.pages.currentWidget() is t.sag.page
    assert not t.sag.box.isHidden() and t.sweep_box.isHidden() and t.hr_box.isHidden()
    assert not t.channel.isEnabled() and "1:10 probe" in t.wiring_label.text()
    assert t.start_btn.text() == "Start"
    t.mode.setCurrentIndex(power_tab.SWEEP)
    assert t.channel.isEnabled() and "1:10" not in t.wiring_label.text()
    assert t.sag.box.isHidden()


def test_sag_simulated(app, tmp_path, monkeypatch):
    """Idle B+, then rising levels until THD+N passes the limit: B+ falls, the ripple rises,
    the sag is 5–10 % (normal for a tube rectifier); the reference and CSV."""
    t = _power(app)
    t.sag_settle.setValue(0.5)
    _run_sag(app, t)
    assert t.status.text().startswith("Done"), t.status.text()
    idle, steps = bplus.SagPage.split(t.sag.last)
    assert idle["b_plus"] == pytest.approx(bplus.SimSag.B0, abs=0.5)
    assert len(steps) >= 5
    bs = [p["b_plus"] for p in steps]
    assert all(b2 < b1 for b1, b2 in zip(bs, bs[1:]))
    assert steps[-1]["lines"][2] > idle["lines"][2]
    s = ba.sag_summary(steps, idle)
    assert 5 < s["sag_pct"] < 10 and s["level"] == "ok"
    assert steps[-1]["clipped"] and "over the limit" in t.status.text()
    assert "Sag" in t.sag.page.result.text()
    assert t.sag.page.table.rowCount() == len(steps) + 1
    assert t.export_btn.isEnabled() and t.sag_ref_btn.isEnabled()
    t.sag_ref_btn.click()
    assert t.sag.ref is not None and "reference" in t.sag.page.result.text()
    path = str(tmp_path / "sag.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (path, "")))
    t.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    i = next(i for i, r in enumerate(rows) if r and r[0] == "kind")
    assert rows[i] == bplus.SAG_CSV_HEADER and rows[i + 1][0] == "idle"
    assert len(rows) - i - 1 == len(steps) + 1
    # the other modes' export is not offered for the sag
    t.mode.setCurrentIndex(power_tab.HEADROOM)
    assert not t.export_btn.isEnabled()


def test_sag_stops_at_the_generator_limit(app, monkeypatch):
    t = _power(app)
    monkeypatch.setattr(t, "_limits", lambda: (8.0, 15.0, 10.0, 0.2))   # 0.2 V pk: ~1 W
    t.sag_settle.setValue(0.5)
    _run_sag(app, t)
    assert "generator limit" in t.status.text()
    _, steps = bplus.SagPage.split(t.sag.last)
    assert steps[-1]["capped"] and not steps[-1]["clipped"]
    assert steps[-1]["p_w"] < 1.5


def test_sag_checks(app, _sandbox):
    """A tone outside 400 Hz … 5 kHz and an HS3 run without a 1:10 probe on CH2 are
    refused."""
    t = _power(app)
    t.sag_freq.setText("100")
    t.start_btn.click()
    assert not t.is_running() and "400 Hz" in _sandbox[-1]
    t.sag_freq.setText("1k")
    hs3_common.set_probe_factors(1.0, 1.0)
    t.simulate.setChecked(False)
    t.start_btn.click()
    assert not t.is_running() and "1:10 probe" in t.status.text()
