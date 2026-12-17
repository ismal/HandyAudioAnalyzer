"""Eleventh review, B+ ripple map (Hum & noise tab) and B+ sag (THD vs power tab):
BP11-1 (XC11-4) no signal at CH1 refused at the 50 mV probe, CH1 lost on the way stops the
run; BP11-2 (XC11-5) lowered limits taken during the hold, a Load change stops the run;
BP11-3 (XC11-7) the Simulate tag kept with each node and sag point; BP11-4 a lower bound
under 6 dB has no verdict; BP11-5 a sag run cut short has no verdict; BP11-6 a probe factor of
9.96 is a 1:10 probe; BP11-7 the texts point to the Amplifier tab's Probes and units; BP11-8 the
node table in the settings files and Reset; XC11-1 B+ sag starts on the HS3 with the guard.

Qt offscreen, Simulate (or a dummy worker) only; settings and CSV files in a temporary folder;
no HS3.
"""
import csv
import os
import sys
import time
import xml.etree.ElementTree as ET
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtCore import Qt, QThread, Signal                        # noqa: E402
from PySide6.QtWidgets import (QApplication, QFileDialog, QMessageBox,  # noqa: E402
                               QTabWidget, QVBoxLayout, QWidget)

import bplus                                                          # noqa: E402
import bplus_analysis as ba                                           # noqa: E402
import hs3_common                                                     # noqa: E402
import hum_tab                                                        # noqa: E402
import power_tab                                                      # noqa: E402
import settings_store                                                 # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def _cfg(**kw):
    c = dict(run=1, f=1000.0, steps=10, settle=0.5, load=8.0, max_power=15.0, max_thd=10.0,
             gen_limit=12.0, simulate=True, mains=50.0, open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


def _run(w):
    pts, st, fl = [], [], []
    w.point.connect(pts.append)
    w.status.connect(st.append)
    w.failed.connect(fl.append)
    w.run()                                  # in this thread: signals arrive at once
    return pts, st, fl


class _Dummy(QThread):
    """Stands in for a worker: ends at once, never opens the HS3."""
    point = Signal(object)
    result = Signal(object)
    status = Signal(str)
    failed = Signal(str)
    made = []

    def __init__(self, cfg, *a, **k):
        super().__init__()
        self.cfg = cfg
        _Dummy.made.append(self)

    def run(self):
        pass

    def stop(self):
        pass

    def set_limits(self, **kw):
        pass


# ------------------------------------------------------------------------ BP11-1 / XC11-4
def test_bp11_1_no_signal_at_ch1_is_refused_at_the_probe_level(monkeypatch):
    """CH1 not on the output while the generator drives the amplifier: the run stops after
    the one 50 mV pk probe level. It went 0.05 → 0.2 → 0.8 → 3.2 → 12 V pk, the simulated
    amplifier to 10.5 W against Max. 5 W, before "No signal at CH1"."""
    drive = []

    class DeadCH1(bplus.SimSag):
        def start_gen(self, kind, f, a):
            drive.append(a)
            return super().start_gen(kind, f, a)

        def set_amplitude(self, a):
            drive.append(a)
            super().set_amplitude(a)

        def capture(self, should_stop=None):
            x1, x2 = super().capture(should_stop)
            return [self.rng.normal(0, 0.3e-3, len(x1)), x2]

    monkeypatch.setattr(bplus, "SimSag", DeadCH1)
    pts, st, fl = _run(bplus.SagWorker(_cfg(max_power=5.0)))
    assert max(drive) == pytest.approx(bplus.GAIN_VIN)
    assert fl and fl[0].startswith("No signal at CH1") and "gain" in fl[0]
    assert [p["kind"] for p in pts] == ["idle"]


def test_bp11_1_ch1_lost_on_the_way_stops_without_a_point(monkeypatch):
    """CH1's clip falls off after a few levels: the run stops "No signal on CH1 (check the
    wiring)", the noise is not stored as a level (it read THD+N 10⁶ % at 0 W, ended "Done"
    and gave a green "stiff supply"), and the levels before get no verdict."""
    n = {"c": 0}

    class LeadOff(bplus.SimSag):
        def capture(self, should_stop=None):
            x1, x2 = super().capture(should_stop)
            n["c"] += 1
            if n["c"] > 9:
                t = np.arange(len(x1)) / self.fs
                x1 = self.rng.normal(0, 0.3e-3, len(x1)) + 0.02 * np.sin(2 * np.pi * 50 * t)
            return [x1, x2]

    monkeypatch.setattr(bplus, "SimSag", LeadOff)
    pts, st, fl = _run(bplus.SagWorker(_cfg()))
    assert fl and fl[0].startswith("No signal on CH1 (check the wiring)")
    idle, steps = bplus.SagPage.split(pts)
    assert steps and all(p["thdn_pct"] < 5 for p in steps)
    assert not any(s.startswith("Done") for s in st)
    s = ba.sag_summary(steps, idle)
    assert s["level"] is None and "no verdict" in s["text"]
    assert "stiff" not in bplus.sag_html(pts)


# ------------------------------------------------------------------------ BP11-2 / XC11-5
def test_bp11_2_lowered_generator_limit_applies_during_the_hold(app, monkeypatch):
    """The generator limit lowered to 0.05 V pk in the middle of a level's hold: the drive
    comes down within a poll, no capture runs above the new limit and every level stored
    after it is at most 0.05 V pk. The drive stayed at 0.31 V pk through the hold and a
    capture, and that point was stored."""
    monkeypatch.setattr(bplus, "SIM_TIME", 1.0)              # real waits: the hold polls
    state = {"lim": 12.0, "t": None}
    log = []

    class Logged(bplus.SimSag):
        def set_amplitude(self, a):
            super().set_amplitude(a)
            log.append(("set", a, state["lim"], time.monotonic()))

        def capture(self, should_stop=None):
            log.append(("capture", self.amp, state["lim"], time.monotonic()))
            return super().capture(should_stop)

    monkeypatch.setattr(bplus, "SimSag", Logged)
    w = bplus.SagWorker(_cfg(steps=6, settle=1.0))
    pts, holds, fl = [], [], []
    # in the worker thread, as emitted: the limit in force when each level is stored
    w.point.connect(lambda p: pts.append((p, state["lim"])), Qt.DirectConnection)
    w.status.connect(lambda t: holds.append(time.monotonic()) if "holding" in t else None,
                     Qt.DirectConnection)
    w.failed.connect(fl.append)
    mark = {}

    def until():
        if len(holds) >= 3 and "t3" not in mark:
            mark["t3"] = time.monotonic()
        if "t3" in mark and state["t"] is None and time.monotonic() - mark["t3"] > 0.3:
            state["lim"] = 0.05                            # mid-hold of the 3rd level
            state["t"] = time.monotonic()
            w.set_limits(gen_limit=0.05, max_power=15.0, max_thd=10.0, load=8.0)
        return w.isFinished()

    w.start()
    try:
        assert pump(app, 40, until)
    finally:
        w.stop()
        w.wait(5000)
    assert not fl and state["t"] is not None
    after = [e for e in log if e[3] >= state["t"]]
    assert after[0][0] == "set" and after[0][1] == pytest.approx(0.05)
    assert after[0][3] - state["t"] < 0.2                  # at once, not after the hold
    assert all(e[1] <= 0.05 + 1e-9 for e in after if e[0] == "capture")
    steps = [(p, lim) for p, lim in pts if p["kind"] == "step"]
    assert all(p["vin"] <= lim + 1e-9 for p, lim in steps)
    assert steps[-1][0]["capped"]


def test_bp11_2_load_change_stops_the_sag():
    """Load 8 → 4 Ω on the Amplifier tab mid-run (what PowerTab._push_limits sends): the run
    stops with a message. It went on with 8 Ω, a level shown as 7.9 W was 15.7 W into 4 Ω,
    and ended "Done". The same values pushed again change nothing."""
    w = bplus.SagWorker(_cfg(max_power=10.0, steps=8))
    pts = []

    def on_point(p):
        pts.append(p)
        if sum(q["kind"] == "step" for q in pts) == 2:
            w.set_limits(load=4.0, max_power=10.0, gen_limit=12.0, max_thd=10.0)

    w.point.connect(on_point)
    st, fl = [], []
    w.status.connect(st.append)
    w.failed.connect(fl.append)
    w.run()
    assert fl and "Load changed from 8 Ω to 4 Ω" in fl[0]
    assert sum(p["kind"] == "step" for p in pts) == 2 and w.cfg.load == 8.0
    assert not any(s.startswith("Done") for s in st)

    w = bplus.SagWorker(_cfg(max_power=10.0, steps=4))
    w.point.connect(lambda p: w.set_limits(load=8.0, max_power=10.0, gen_limit=12.0,
                                           max_thd=10.0))
    pts, st, fl = _run(w)
    assert not fl and st[-1].startswith("Done")


# ------------------------------------------------------------------------ BP11-3 / XC11-7
def test_bp11_3_simulate_tag_comes_from_the_nodes(app, tmp_path, monkeypatch):
    """Two nodes measured in Simulate, then Simulate unticked and the map exported: the CSV
    is still tagged simulated (it was not), each row says so, and the table and report mark
    the nodes. A node from the HS3 next to a simulated one gets no attenuation, and the CSV
    says the map is partly simulated."""
    t = hum_tab.HumTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(hum_tab.RIPPLE)
    pg_ = t.ripple.page
    for r in range(2):
        t.rip_measure_btn.click()
        assert pump(app, 30, lambda: not t.is_running() and pg_.meas[r] is not None)
    assert all(pg_.meas[r]["simulated"] for r in range(2))
    assert "(sim.)" in pg_.table.item(0, bplus.C_DC).text()
    assert "simulated" in pg_.report.text()
    assert pg_.res[1]["atten_db"] is not None
    t.simulate.setChecked(False)
    path = str(tmp_path / "rip.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (path, "")))
    t.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    i = next(i for i, r in enumerate(rows) if r and r[0] == "node")
    assert rows[i] == bplus.RIPPLE_CSV_HEADER and rows[i][-1] == "simulated"
    assert "simulated" in next(r for r in rows if r and r[0] == "# B+ ripple map")
    assert rows[i + 1][-1] == "yes" and rows[i + 2][-1] == "yes"
    # the second node as if measured on the HS3: no attenuation against a simulated node
    pg_.set_meas(1, dict(pg_.meas[1], simulated=False))
    assert pg_.res[1]["atten_db"] is None and pg_.res[1]["level"] is None
    assert any("Simulate" in note for note in pg_.res[1]["notes"])
    t.simulate.setChecked(True)                    # the box does not decide the tag
    t.export_csv()
    rows = list(csv.reader(open(path, encoding="utf-8")))
    head = next(r for r in rows if r and r[0] == "# B+ ripple map")
    assert "simulated" not in head and any(c.startswith("partly simulated") for c in head)


def test_bp11_3_sag_points_and_reference_carry_simulate():
    pts, st, fl = _run(bplus.SagWorker(_cfg(steps=4)))
    assert pts and all(p["simulated"] is True for p in pts)
    real = [dict(p, simulated=False) for p in pts]
    html = bplus.sag_html(real, ref=pts)
    assert "reference (simulated)" in html and "432.0 V (simulated)" not in html
    assert "(simulated)" in bplus.sag_html(pts).split("<br>")[0]


# ------------------------------------------------------------------------ BP11-4
def _m(v2, present, upper, dc):
    return dict(dc=dc, mains=50.0, mains_found=present, total=1e-4, hum=0, peak=0,
                lines={1: 0.0, 2: v2 if present else 0.0}, present={1: False, 2: present},
                upper={1: 1e-5, 2: v2 if present else upper})


@pytest.mark.parametrize("upper", [42e-6, 37e-6, 25e-6])
@pytest.mark.parametrize("kind,val,c", [(ba.RC, 22000, 22), (ba.RC, None, None),
                                        (ba.OTHER, None, None)])
def test_bp11_4_lower_bound_under_6_db_has_no_verdict(upper, kind, val, c):
    """Node before 40 µV, this node below the noise (at most 42 / 37 / 25 µV: −0.4, 0.7 and
    4.1 dB): no verdict, "too little left to judge". It was OK (green) with or without
    values, even for a negative bound."""
    nodes = [dict(name="Res", kind=ba.FIRST, meas=_m(3.2, True, None, 432)),
             dict(name="Screen", kind=ba.OTHER, meas=_m(40e-6, True, None, 352)),
             dict(name="Input", kind=kind, value=val, c_uf=c, meas=_m(0, False, upper, 268))]
    r = ba.ripple_map(nodes)[2]
    assert r["lower"] and r["atten_db"] < ba.MIN_ATTEN_DB
    assert r["level"] is None
    assert any("too little left to judge" in note for note in r["notes"])


def test_bp11_4_lower_bound_of_6_db_or_more_is_ok():
    nodes = [dict(name="Res", kind=ba.FIRST, meas=_m(3.2, True, None, 432)),
             dict(name="Screen", kind=ba.OTHER, meas=_m(400e-6, True, None, 352)),
             dict(name="Input", kind=ba.OTHER, meas=_m(0, False, 40e-6, 268))]
    r = ba.ripple_map(nodes)[2]
    assert r["lower"] and r["atten_db"] == pytest.approx(20.0) and r["level"] == "ok"


# ------------------------------------------------------------------------ BP11-5
def test_bp11_5_sag_cut_short_has_no_verdict():
    """Generator limit 0.2 V pk: the run ends at 0.96 W of Max. 15 W; the sag (2.3 %) is
    shown without a verdict. It read "stiff supply: a solid-state rectifier …" in green for
    a tube-rectifier supply that sags 6.9 % at full power. The full run keeps its verdict."""
    pts, st, fl = _run(bplus.SagWorker(_cfg(gen_limit=0.2)))
    assert "generator limit" in st[-1]
    idle, steps = bplus.SagPage.split(pts)
    s = ba.sag_summary(steps, idle)
    assert s["sag_pct"] is not None and s["sag_pct"] < ba.SAG_OK
    assert s["level"] is None and not s["full"] and "generator limit" in s["text"]
    html = bplus.sag_html(pts)
    assert "no verdict" in html and "stiff" not in html
    assert ba.LEVEL_COLORS["ok"] not in html
    pts, st, fl = _run(bplus.SagWorker(_cfg()))
    idle, steps = bplus.SagPage.split(pts)
    s = ba.sag_summary(steps, idle)
    assert s["full"] and s["level"] == "ok" and "normal for a tube rectifier" in s["text"]


def test_bp11_5_sag_summary_judges_only_near_max_power():
    idle = dict(b_plus=432.0, lines={2: 3.0})
    step = dict(b_plus=425.0, lines={2: 3.5}, max_power=15.0)
    assert ba.sag_summary([dict(step, p_w=2.0)], idle)["level"] is None
    assert "no verdict" in ba.sag_summary([dict(step, p_w=2.0)], idle)["text"]
    assert ba.sag_summary([dict(step, p_w=0.7 * 15.0)], idle)["level"] == "ok"
    assert ba.sag_summary([dict(step, p_w=2.0, clipped=True)], idle)["level"] == "ok"


# ------------------------------------------------------------------------ BP11-6
def test_bp11_6_a_measured_ratio_just_under_10_is_a_1_to_10_probe(app, monkeypatch, _sandbox):
    """Probe factor 9.96 (a 1:10 probe's measured ratio): both modes start (dummy workers,
    no HS3). It was refused with "B+ needs a 1:10 probe". 9 is still refused."""
    monkeypatch.setattr(bplus, "RippleWorker", _Dummy)
    monkeypatch.setattr(bplus, "SagWorker", _Dummy)
    _Dummy.made = []
    hs3_common.set_probe_factors(9.96, 9.96)
    h = hum_tab.HumTab()
    h.mode.setCurrentIndex(hum_tab.RIPPLE)
    h.simulate.setChecked(False)
    h.ripple.measure()
    p = power_tab.PowerTab()
    p.mode.setCurrentIndex(power_tab.SAG)
    p.simulate.setChecked(False)
    p.start()
    assert len(_Dummy.made) == 2 and not _sandbox
    pump(app, 5, lambda: not h.is_running() and not p.is_running())
    hs3_common.set_probe_factors(9.0, 9.0)
    h.ripple.measure()
    p.start()
    assert len(_Dummy.made) == 2 and len(_sandbox) == 2
    assert all("1:10 probe" in w for w in _sandbox)
    assert 9.0 < bplus.MIN_PROBE <= 9.96


# ------------------------------------------------------------------------ BP11-7
def test_bp11_7_texts_point_to_probes_and_units(app, _sandbox):
    """The wiring texts and the refusals name the Amplifier tab's "Probes and units" box,
    not "Settings → Probes", which does not exist."""
    with open(os.path.join(ROOT, "amp_tab.py"), encoding="utf-8") as fh:
        assert 'QGroupBox("Probes and units")' in fh.read()
    with open(os.path.join(ROOT, "bplus.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert src.count("Settings → Probes") == 1                 # the comment saying so
    assert "Probes and units" in bplus.SAG_WIRING
    hs3_common.set_probe_factors(1.0, 1.0)
    h = hum_tab.HumTab()
    h.mode.setCurrentIndex(hum_tab.RIPPLE)
    h.simulate.setChecked(False)
    h.ripple.measure()
    p = power_tab.PowerTab()
    p.mode.setCurrentIndex(power_tab.SAG)
    p.simulate.setChecked(False)
    p.start()
    assert len(_sandbox) == 2
    for msg in _sandbox:
        assert "Amplifier tab → Probes and units" in msg and "Settings" not in msg
    assert "Probes and units" in p.wiring_label.text()


# ------------------------------------------------------------------------ BP11-8
class FakeWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.tabs = QTabWidget(self)
        QVBoxLayout(self).addWidget(self.tabs)
        self.hum = hum_tab.HumTab()
        self.tabs.addTab(self.hum, hum_tab.OWNER)


def _rows(page):
    t = page.table
    return [(page.node_name(r), t.cellWidget(r, bplus.C_KIND).currentIndex(),
             t.item(r, bplus.C_VAL).text(), t.item(r, bplus.C_CAP).text())
            for r in range(t.rowCount())]


def _edit(page):
    t = page.table
    t.item(2, bplus.C_NAME).setText("Phase splitter")
    t.item(2, bplus.C_VAL).setText("4.7k")
    t.item(2, bplus.C_CAP).setText("47")
    t.cellWidget(3, bplus.C_KIND).setCurrentIndex(ba.LC)
    page.add_row("Driver", ba.OTHER)


def test_bp11_8_node_table_saved_loaded_and_reset(app, tmp_path):
    """Names, filters and R/L/C values survive Save and Open settings and go back to the four
    default nodes on Reset to defaults. They were lost on close and Reset left them."""
    w, w2 = FakeWindow(), FakeWindow()
    try:
        defaults = settings_store.snapshot(w)
        page = w.hum.ripple.page
        _edit(page)
        edited = _rows(page)
        assert edited[2] == ("Phase splitter", ba.RC, "4.7k", "47") and len(edited) == 5
        assert settings_store.snapshot(w) != defaults            # counts as a change
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        assert settings_store.load(w2, path) == []
        assert _rows(w2.hum.ripple.page) == edited
        assert w2.hum.ripple.page.table.item(2, bplus.C_CEFF) is not None
        settings_store.apply_snapshot(w, defaults)
        assert _rows(page) == [(n, k, "", "") for n, k in bplus.DEFAULT_NODES]
        assert settings_store.snapshot(w) == defaults
    finally:
        w.close()
        w2.close()


def test_bp11_8_old_settings_file_and_bad_value_keep_the_table(app, tmp_path):
    """A file saved before (no node table) still loads and leaves the table as it is; a value
    that is not a node list is ignored."""
    w, w2 = FakeWindow(), FakeWindow()
    try:
        path = str(tmp_path / "s.xml")
        settings_store.save(w, path)
        tree = ET.parse(path)
        for tab in tree.getroot().findall("tab"):
            for p in tab.findall("param"):
                if p.get("name") == "rip_nodes":
                    tab.remove(p)
        tree.write(path, encoding="utf-8", xml_declaration=True)
        page = w2.hum.ripple.page
        _edit(page)
        edited = _rows(page)
        assert settings_store.load(w2, path) == []
        assert _rows(page) == edited
        settings_store._set(w2.hum.rip_nodes, "text", "not a node list")
        assert _rows(page) == edited and w2.hum.rip_nodes.text() == page.rows_text()
    finally:
        w.close()
        w2.close()


def test_bp11_8_measured_nodes_keep_their_values(app):
    """Loading a table whose first row keeps its name keeps that node's measurement."""
    t = hum_tab.HumTab()
    t.simulate.setChecked(True)
    t.mode.setCurrentIndex(hum_tab.RIPPLE)
    page = t.ripple.page
    t.rip_measure_btn.click()
    assert pump(app, 30, lambda: not t.is_running() and page.meas[0] is not None)
    m0 = page.meas[0]
    text = ('[["Reservoir", 0, "", "47"], ["Choke", 2, "10", "47"], '
            '["Input", 1, "22k", "22"]]')
    assert page.set_rows_text(text)
    assert page.table.rowCount() == 3 and page.meas[0] is m0 and page.meas[1] is None
    assert t.rip_nodes.text() == page.rows_text()


# ------------------------------------------------------------------------ XC11-1
def test_xc11_1_sag_starts_on_the_hs3_with_the_guard(app, monkeypatch):
    """Simulate off, the window's DeviceGuard, a 1:10 probe on CH2 and a dummy worker (no
    HS3): Start takes the guard for the THD vs power tab and gives it back when the worker
    ends. It raised AttributeError ('PowerTab' has no 'OWNER') and nothing ran."""
    from scope_tab import DeviceGuard
    monkeypatch.setattr(bplus, "SagWorker", _Dummy)
    _Dummy.made = []
    hs3_common.set_probe_factors(1.0, 10.0)
    g = DeviceGuard()
    t = power_tab.PowerTab(g)
    t.mode.setCurrentIndex(power_tab.SAG)
    t.simulate.setChecked(False)
    assert power_tab.PowerTab.OWNER == power_tab.OWNER
    t.start()
    assert len(_Dummy.made) == 1 and t.worker is _Dummy.made[0]
    assert g.owner == power_tab.OWNER
    assert pump(app, 5, lambda: not t.is_running() and g.owner is None)


# ------------------------------------------------------------------------ follow-up
def test_b_plus_lead_off_mid_run_stops_without_a_point(monkeypatch):
    """The B+ probe comes off after a few levels: CH2 reads about 0 V. That was stored as a
    sag of nearly 100 % with "check the rectifier"; now the run stops with the reason, that
    level is not stored and the levels before stay."""
    n = {"c": 0}

    class LeadOff(bplus.SimSag):
        def capture(self, should_stop=None):
            x1, x2 = super().capture(should_stop)
            n["c"] += 1
            if n["c"] > 9:
                x2 = self.rng.normal(0, 5e-3, len(x2))
            return [x1, x2]

    monkeypatch.setattr(bplus, "SimSag", LeadOff)
    pts, st, fl = _run(bplus.SagWorker(_cfg()))
    assert fl and fl[0].startswith("No B+ at CH2"), fl
    idle, steps = bplus.SagPage.split(pts)
    assert steps
    b0 = idle["b_plus"]
    assert all(p["b_plus"] > bplus.B_LOST * b0 for p in steps)
    assert not any(s.startswith("Done") for s in st)


def test_b_plus_normal_sag_is_not_taken_for_a_lead_off():
    """A whole run on the simulated supply (sag well under 30 %) ends normally."""
    pts, st, fl = _run(bplus.SagWorker(_cfg()))
    assert not fl, fl
    idle, steps = bplus.SagPage.split(pts)
    assert len(steps) >= 3
    assert min(p["b_plus"] for p in steps) > bplus.B_LOST * idle["b_plus"]
