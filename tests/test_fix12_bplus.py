"""Twelfth review, B+ sag: a supply that fails under load (HT fuse, rectifier) takes the
output with it; the run names the supply, not the CH1 wiring (XC12-2). The single faults keep
their own messages. Simulation only (SimSag in this thread); the HS3 is never opened."""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication                            # noqa: E402

import bplus                                                          # noqa: E402
import hs3_common                                                     # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(bplus, "SIM_TIME", 0.0)
    old = hs3_common.probe_factors()
    yield
    hs3_common.set_probe_factors(*old)


def _cfg():
    return SimpleNamespace(run=1, f=1000.0, steps=10, settle=0.5, load=8.0, max_power=15.0,
                           max_thd=10.0, gen_limit=12.0, simulate=True, mains=50.0,
                           open_timeout=1.0)


def _run_with(monkeypatch, ch1_dead, ch2_dead, after=9):
    """SimSag whose CH1 and / or CH2 read only noise from the (after+1)th capture on."""
    n = {"c": 0}

    class Fault(bplus.SimSag):
        def capture(self, should_stop=None):
            x1, x2 = super().capture(should_stop)
            n["c"] += 1
            if n["c"] > after:
                if ch1_dead:
                    x1 = self.rng.normal(0, 2e-6, len(x1))
                if ch2_dead:
                    x2 = 0.5 + self.rng.normal(0, 5e-3, len(x2))
            return [x1, x2]

    monkeypatch.setattr(bplus, "SimSag", Fault)
    w = bplus.SagWorker(_cfg())
    pts, st, fl = [], [], []
    w.point.connect(pts.append)
    w.status.connect(st.append)
    w.failed.connect(fl.append)
    w.run()
    return pts, st, fl


def test_xc12_2_supply_failure_names_the_supply(monkeypatch):
    """Output and B+ gone together: was 'No signal on CH1 (check the wiring)'."""
    pts, st, fl = _run_with(monkeypatch, ch1_dead=True, ch2_dead=True)
    assert fl and fl[0].startswith("No output and no B+"), fl
    assert "HT fuse" in fl[0] and "check the wiring" not in fl[0]
    idle, steps = bplus.SagPage.split(pts)
    assert steps and all(p["b_plus"] > bplus.B_LOST * idle["b_plus"] for p in steps)
    assert not any(s.startswith("Done") for s in st)


def test_xc12_2_ch1_lead_off_alone_still_names_ch1(monkeypatch):
    pts, st, fl = _run_with(monkeypatch, ch1_dead=True, ch2_dead=False)
    assert fl and "CH1 reads" in fl[0] and not fl[0].startswith("No output"), fl


def test_xc12_2_b_plus_lead_off_alone_still_names_ch2(monkeypatch):
    pts, st, fl = _run_with(monkeypatch, ch1_dead=False, ch2_dead=True)
    assert fl and fl[0].startswith("No B+ at CH2"), fl
