"""Follow-ups to the seventh review's AMP7 fixes (eighth-review residuals):
AMP7-3 follow-up: the gain test's re-clamp converges for a gain that rises steeply as
the drive falls, and never emits an over-limit point if it cannot converge;
AMP7-2 follow-up: Max. output power lowered after the post-measurement retarget does
not drop the 1 W/limit point.

Synthetic measure_point models and Simulate only: the HS3 is never opened.
"""

import math
import os
import sys
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _gain_cfg(**kw):
    cfg = SimpleNamespace(freq=1000.0, level_rms=0.01, at_1w=False, load=8.0,
                          max_power=15.0, gen_limit=12.0, mains=50.0, simulate=True,
                          sim_gain=20.0, f_act=1000.0, resolution=16)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _measure_with_gain(gain_at):
    """Synthetic stereo measure_point: gain_at(amplitude V pk) -> voltage gain, both
    channels equal, no clipping."""
    def measure(dev, f, args, rng):
        g = gain_at(args.amplitude)
        db = 20.0 * math.log10(g)
        return dict(gain_db=db, gain2_db=db, phase_deg=0.0, phase2_deg=0.0,
                    clip_ch1=False, clip_ch2=False, freq_hz=f)
    return measure


def _run(w):
    steps, statuses = [], []
    w.step.connect(steps.append)
    w.status.connect(statuses.append)
    w.run()
    return steps, statuses


# --------------------------------------------------------------------------- #
# AMP7-3 follow-up
# --------------------------------------------------------------------------- #
def test_amp8_1_steep_rising_gain_clamp_converges_within_limit(monkeypatch):
    """Gain 20 * (0.1414 / pk) ** 0.9 (rises steeply as the drive falls): the old fixed
    8-step re-clamp left the small-signal branch emitting a 216 mW point under a 100 mW
    limit. The clamp must converge and never emit a point above the limit."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.1, at_1w=False, max_power=15.0)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    state = {"triggered": False, "calls": 0}

    def gain(pk):
        return 20.0 * (0.1414 / pk) ** 0.9

    def measure(dev, f, args, rng):
        state["calls"] += 1
        if state["calls"] > 60:
            raise AssertionError("the gain test did not terminate (AMP8-1)")
        if not state["triggered"] and abs(args.amplitude - 0.1 * math.sqrt(2)) < 1e-6:
            state["triggered"] = True
            w.set_limits(max_power=0.1)
        return _measure_with_gain(gain)(dev, f, args, rng)

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    steps, statuses = _run(w)
    assert state["triggered"]
    assert steps, "no result emitted"
    assert max(max(r["power"]) for r in steps) <= 0.1 * (1 + 1e-6)
    assert any("above the limit" in s for s in statuses), statuses


def test_amp8_1_unconvergeable_gain_stops_without_emitting_over_limit(monkeypatch):
    """A gain that rises faster than the drive falls (power grows as the drive is
    lowered): the clamp loop is bounded and stops with the limit message, emitting no
    over-limit point as a valid result."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.01, at_1w=False, max_power=15.0)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    pk0 = 0.01 * math.sqrt(2)
    state = {"triggered": False, "calls": 0}

    def gain(pk):
        return 20.0 * (pk0 / pk) ** 1.05

    def measure(dev, f, args, rng):
        state["calls"] += 1
        if state["calls"] > 30:
            raise AssertionError("the clamp loop is not bounded (AMP8-1)")
        if not state["triggered"] and abs(args.amplitude - pk0) < 1e-6:
            state["triggered"] = True
            w.set_limits(max_power=0.001)
        return _measure_with_gain(gain)(dev, f, args, rng)

    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point", measure)
    steps, statuses = _run(w)
    assert state["triggered"]
    assert steps == []
    assert statuses and "above the limit" in statuses[-1]
    assert "Done" not in statuses


# --------------------------------------------------------------------------- #
# AMP7-2 follow-up
# --------------------------------------------------------------------------- #
def test_amp8_2_lowered_limit_after_retarget_keeps_target_point(monkeypatch):
    """Max. output power lowered after the quarter-level point's post-measurement
    retarget and before the next loop-top _adopt: the new target drive is below the
    measured quarter drive while the measured power is within 1.05x the new limit. The
    target (60 mW) point must be emitted, not silently replaced by 'Done'."""
    import amp_tab
    cfg = _gain_cfg(level_rms=0.01, at_1w=True, max_power=15.0)
    w = amp_tab.GainWorker(cfg)
    monkeypatch.setattr(amp_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(amp_tab.bode_hs3, "measure_point",
                        _measure_with_gain(lambda pk: 20.0))
    state = {"lowered": False}
    orig_too_much = amp_tab.GainWorker._too_much

    def too_much(self, res):
        out = orig_too_much(self, res)
        if not state["lowered"] and res.get("label") == "¼ level":
            # after the _adopt inside _too_much (the post-measurement retarget) and
            # before the next loop-top _adopt
            state["lowered"] = True
            self.set_limits(max_power=0.06)
        return out

    monkeypatch.setattr(amp_tab.GainWorker, "_too_much", too_much)
    steps, statuses = _run(w)
    assert state["lowered"]
    assert steps
    assert all(max(r["power"]) <= 0.06 * 1.05 for r in steps)
    labels = [r["label"] for r in steps]
    assert "60 mW" in labels, labels
    hit = next(r for r in steps if r["label"] == "60 mW")
    assert max(hit["power"]) == pytest.approx(0.06, rel=2e-3)
    assert statuses[-1] in ("Done", "Stopped") or "limit" in statuses[-1]
