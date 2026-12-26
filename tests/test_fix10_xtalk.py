"""Tenth-review findings for the Crosstalk tab (BIC10-3, BIC10-7).

Simulation and fake generators only: nothing here opens the HS3.
"""
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import crosstalk_tab as ct  # noqa: E402
import sequence_tab  # noqa: E402
import settings_store  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No dialogs, and nothing written into the user's Documents."""
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(ct.QMessageBox, name, staticmethod(lambda *a, **k: None))


def wait_until(app, cond, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


def settle(app):
    for _ in range(30):
        app.processEvents()
        time.sleep(0.005)


class FakeSetup:
    def __init__(self, limit=12.0, max_power=100.0):
        self.limit = limit
        self.max_power = max_power

    def gen_limit_vpk(self):
        return self.limit

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return self.max_power

    def mains_hz(self):
        return 50.0


def _cfg(**kw):
    cfg = dict(freqs=[1e3], direction=0, power=1.0, max_power=1.5, load=8.0,
               gen_limit=12.0, averages=4, resolution=14, simulate=True, mode="transfer",
               mains=50.0, record_length=10000, periods=20, run=1)
    cfg.update(kw)
    return SimpleNamespace(**cfg)


class FakeGen:
    """Records every level written to the generator."""

    def __init__(self):
        self.amps = []

    def set_amplitude(self, a):
        self.amps.append(a)
        return a


# --------------------------------------------------------------------------- BIC10-3
def _peak_gain(f):
    """×20 mid band with a +6 dB peak at 15 kHz (feedback-loop peaking of a tube amp)."""
    g = 20.0 * abs(1 / ((1 + 8.0 / (1j * f)) * (1 + 1j * f / 50e3)))
    u = f / 15e3
    return g * abs(1 / (1 - u * u + 1j * u / 2.0))


class _Peaky(ct.SimCrosstalk):
    def amp_gain(self, f):
        if self.direction == 2:
            return 1.0
        return _peak_gain(f)


def test_bic10_3_adopt_power_scales_the_applied_level_never_raises():
    """At a +6 dB peak the point was re-levelled to 0.1 V pk; lowering the power from 1 W to
    0.9 W set the level from the 1 kHz gain (0.19 V pk): 3.3 W out. Now it is scaled."""
    c = _cfg(power=1.0, max_power=1.5)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": math.sqrt(2 * 1.0 * 8.0)}
    w._amp = 0.1                                   # re-levelled down at the peak (×40)
    w.set_max_power(0.9, 0.9)
    w._adopt_power(gen, state)
    assert c.power == pytest.approx(0.9)
    assert c.max_power == pytest.approx(0.9)
    assert state["target"] == pytest.approx(math.sqrt(2 * 0.9 * 8.0))
    assert gen.amps, "the generator was not lowered"
    assert max(gen.amps) <= 0.1 + 1e-12, gen.amps     # never raised (was 0.19 V pk)
    assert w._amp == pytest.approx(0.1 * math.sqrt(0.9))
    # the output at the peak follows the target down: 0.9 W, not 3.3 W
    assert (w._amp * 40.0) ** 2 / 2 / 8.0 == pytest.approx(0.9, rel=1e-9)


def test_bic10_3_adopt_power_keeps_a_level_the_generator_limit_already_held():
    """10 W asked, the generator limit gives 5 W at 1 kHz: a Max. output power lowered to
    6 W changes neither the target nor the applied level (the old code set the generator
    to its limit, at a gain peak twice the level re-levelled there)."""
    g = 20.0
    lim = math.sqrt(2 * 5.0 * 8.0) / g                 # 5 W at the 1 kHz gain
    c = _cfg(power=10.0, max_power=10.0, gen_limit=lim)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": g, "target": lim * g}
    w._amp = lim / 2                                  # a +6 dB peak, re-levelled
    w.set_max_power(6.0, 6.0)
    w._adopt_power(gen, state)
    assert c.power == pytest.approx(6.0)
    assert state["target"] == pytest.approx(lim * g)
    assert all(a <= lim / 2 + 1e-12 for a in gen.amps), gen.amps
    assert w._amp == pytest.approx(lim / 2)


def test_bic10_3_adopt_power_still_lowers_a_flat_amplifier():
    """The LIM6-10 case: flat gain, 4 W lowered to 2 W, the level falls by √2."""
    c = _cfg(power=4.0, max_power=100.0)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    vpk = math.sqrt(2 * 4.0 * 8.0) / 20.0
    state = {"gain": 20.0, "target": vpk * 20.0}
    w._amp = vpk
    w.set_max_power(2.0, 2.0)
    w._adopt_power(gen, state)
    assert w._amp == pytest.approx(vpk / math.sqrt(2))
    assert state["target"] == pytest.approx(math.sqrt(2 * 2.0 * 8.0))


def test_bic10_3_sweep_lowered_max_power_at_peak_does_not_raise_output(monkeypatch):
    """The reviewer's run: 1 W target, Max. 1.5 W, Max. lowered to 0.9 W while the 15 kHz
    peak is measured. Before the fix the next captures read 3.28 W (3.6 × the new Max.)."""
    log = []                                     # (f, generator V pk, output W, Max. W)
    hold = {}

    class Hooked(_Peaky):
        def acquire(self, fs, n):
            w = hold["w"]
            if 14e3 < self.f < 16e3:
                hold["n15"] = hold.get("n15", 0) + 1
                if hold["n15"] == 4 and "a_before" not in hold:
                    hold["a_before"] = self._a
                    w.set_max_power(0.9, 0.9)    # the GUI: box clamped to 0.9 W
            out = super().acquire(fs, n)
            log.append((self.f, self._a, self.amp ** 2 / 2 / 8.0, w.cfg.max_power))
            return out

    monkeypatch.setattr(ct, "SimCrosstalk", Hooked)
    c = _cfg(freqs=[1e3, 6e3, 12e3, 15e3, 20e3], averages=4)
    w = ct.CrosstalkWorker(c)
    hold["w"] = w
    msgs, failed, pts, levels = [], [], [], []
    w.status.connect(msgs.append)
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.level.connect(lambda v, g, p: levels.append((v, g, p)))
    w.run()
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    assert "a_before" in hold
    after = [e for e in log if e[3] == pytest.approx(0.9)]
    assert after, log
    # the generator only goes down at the peak after the change
    assert max(a for f, a, _, _ in after if 14e3 < f < 16e3) <= hold["a_before"] + 1e-12
    # at most the old point's level scaled down (its +6 % tolerance stays): far below the
    # 3.28 W before the fix and below the old Max. 1.5 W; then held at the new target
    worst = max(p for _, _, p, _ in after)
    assert worst <= 0.9 * 1.13, after[:6]
    assert pts[-1]["power"] == pytest.approx(0.9, rel=0.13)
    p15 = next(p for p in pts if 14e3 < p["freq"] < 16e3)
    assert p15["power"] <= 0.9 * ct.POWER_MARGIN
    # the level reported after the change is the 1 kHz reference at the new power, not the
    # level scaled at the peak × the 1 kHz gain (which read as 0.23 W: a generator limit)
    v, g, p = levels[-1]
    assert p == pytest.approx(0.9, rel=1e-6)
    assert v == pytest.approx(math.sqrt(2 * 0.9 * 8.0) / g, rel=1e-6)


def test_bic10_3_tab_lowered_max_power_at_peak_ends_clean(app, monkeypatch):
    """Through the GUI path (update_from_setup → set_max_power): the sweep follows the new
    Max. output power, never drives above the old level, and ends 'Done' with no false
    'generator limit' warning from the scaled level."""
    gate = threading.Event()
    hold = {"log": []}

    class Hooked(_Peaky):
        def acquire(self, fs, n):
            if 14e3 < self.f < 16e3:
                hold["n15"] = hold.get("n15", 0) + 1
                if hold["n15"] == 4 and "a_before" not in hold:
                    hold["a_before"] = self._a
                    hold["ask"] = True
                    gate.wait(10)                    # the GUI lowers Max. power now
            out = super().acquire(fs, n)
            if gate.is_set():
                hold["log"].append((self.f, self._a, self.amp ** 2 / 2 / 8.0))
            return out

    monkeypatch.setattr(ct, "SimCrosstalk", Hooked)
    tab = ct.CrosstalkTab()
    setup = FakeSetup(max_power=1.5)
    tab.setup = setup
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.power.setValue(1.0)
    tab.fstart.setText("6k")
    tab.fstop.setText("20k")
    tab.ppd.setValue(10)
    tab.averages.setValue(4)
    tab.start()
    try:
        assert wait_until(app, lambda: hold.get("ask"), 60)
        setup.max_power = 0.9
        tab.update_from_setup()
        assert tab.power.value() == pytest.approx(0.9)
    finally:
        gate.set()
    assert wait_until(app, lambda: not tab.is_running(), 60)
    settle(app)
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "generator limit" not in st.lower(), st
    assert tab.levels[0][2] == pytest.approx(0.9, rel=1e-6)
    assert max(a for f, a, _ in hold["log"] if 14e3 < f < 16e3) <= hold["a_before"] + 1e-12
    assert max(p for _, _, p in hold["log"]) <= 0.9 * 1.13
    tab.close()


# ------------------------------------------------- BIC10-3 verification (limit, then Max.)
def test_bic10_3_limit_then_power_does_not_scale_the_held_level_again():
    """×20 flat, 1 W (0.2 V pk at 1 kHz), the generator limit lowered to 0.1 V pk, then Max.
    output power lowered to 0.5 W: the target becomes the limit's 2 V pk, which the applied
    0.1 V pk already gives. The ratio of the stale 4 V pk target halved it to 0.05 V pk."""
    c = _cfg(power=1.0, max_power=1.5, gen_limit=0.1)    # limit already adopted
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": 20.0}
    w._amp = 0.1                                          # _adopt_limit lowered it
    w.set_max_power(0.5, 0.5)
    w._adopt_power(gen, state)
    assert c.power == pytest.approx(0.5)
    assert state["target"] == pytest.approx(2.0)
    assert gen.amps == [], gen.amps
    assert w._amp == pytest.approx(0.1)


def test_bic10_3_power_lowered_in_roll_off_keeps_a_limit_held_level():
    """In a roll-off (×10 here, ×20 at 1 kHz) the limit 0.3 V pk holds the point at 3 V pk;
    a target lowered from 4 to 3.6 V pk is still above it: the level stays at the limit."""
    c = _cfg(power=1.0, max_power=1.5, gen_limit=0.3)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": 10.0}
    w._amp = 0.3
    w.set_max_power(0.81, 0.81)
    w._adopt_power(gen, state)
    assert state["target"] == pytest.approx(3.6)
    assert gen.amps == [], gen.amps
    assert w._amp == pytest.approx(0.3)


def test_bic10_3_power_lowered_at_peak_with_limit_binding_at_1k():
    """Valid-case guard: at a ×40 peak the limit 0.15 V pk (binding at the 1 kHz gain only
    after the change) does not hold the point; the level must follow the new target exactly
    (an estimate from the 1 kHz gain × limit would leave 3.7 V pk for a 2.8 V pk target)."""
    c = _cfg(power=1.0, max_power=1.5, gen_limit=0.15)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": 40.0}
    w._amp = 0.1                                          # 4 V pk out at the peak
    w.set_max_power(0.49, 0.49)
    w._adopt_power(gen, state)
    assert state["target"] == pytest.approx(2.8)
    assert w._amp == pytest.approx(2.8 / 40.0)
    assert max(gen.amps) <= 0.1 + 1e-12


def test_bic10_3_power_lowered_at_top_of_tolerance_lands_on_target():
    """With the gain at this frequency known, a point left at +6 % of the old target goes
    to the new target, not 6 % above it; never raised."""
    c = _cfg(power=1.0, max_power=1.5)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": 20.0}
    w._amp = 0.212                                        # 4.24 V pk out
    w.set_max_power(0.9, 0.9)
    w._adopt_power(gen, state)
    new_target = math.sqrt(2 * 0.9 * 8.0)
    assert w._amp == pytest.approx(new_target / 20.0)
    assert (w._amp * 20.0) ** 2 / 2 / 8.0 == pytest.approx(0.9)


def test_bic10_3_sweep_limit_then_power_keeps_generator_at_limit(monkeypatch):
    """The verifier's run: ×20 flat, 1 W, the limit lowered to 0.1 V pk at 2 kHz, then Max.
    lowered to 0.5 W. The generator stays at 0.1 V pk (0.25 W); it dropped to 0.05 V pk for
    six captures before the re-level brought it back, using one of the point's re-levels."""
    hold = {}
    log = []

    class Hooked(ct.SimCrosstalk):
        def acquire(self, fs, n):
            w = hold["w"]
            if 1.9e3 < self.f < 2.1e3:
                hold["n"] = hold.get("n", 0) + 1
                if hold["n"] == 1:
                    w.set_gen_limit(0.1)
                if hold["n"] == 4:
                    w.set_max_power(0.5, 0.5)
            out = super().acquire(fs, n)
            log.append((self.f, self._a, self.amp ** 2 / 2 / 8.0))
            return out

    monkeypatch.setattr(ct, "SimCrosstalk", Hooked)
    c = _cfg(freqs=[1e3, 2e3, 4e3], averages=2)
    w = ct.CrosstalkWorker(c)
    hold["w"] = w
    msgs, failed, pts = [], [], []
    w.status.connect(msgs.append)
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    after = [a for f, a, _ in log if f > 1.5e3]
    assert after and min(after) == pytest.approx(0.1, rel=1e-4), after
    assert max(after) <= 0.1 + 1e-12, after
    p2 = next(p for p in pts if 1.9e3 < p["freq"] < 2.1e3)
    assert p2["power"] == pytest.approx(0.25, rel=0.02)
    assert p2["gen_vpk"] == pytest.approx(0.1)


def test_bic10_3_fallback_keeps_a_limit_held_level_before_the_first_capture():
    """Re-verification: no capture at the new frequency yet (g_pt None). ×20 flat, the
    limit 0.1 V pk already adopted, Max. lowered to 0.5 W: the stale 4 V pk target halved
    the level to 0.05 V pk (0.062 W). The level of the 2 V pk target at the highest gain
    seen (×20) is 0.1 V pk: kept."""
    c = _cfg(power=1.0, max_power=1.5, gen_limit=0.1)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": None, "g_hi": 20.0}
    w._amp = 0.1
    w.set_max_power(0.5, 0.5)
    w._adopt_power(gen, state)
    assert state["target"] == pytest.approx(2.0)
    assert gen.amps == [], gen.amps
    assert w._amp == pytest.approx(0.1)


def test_bic10_3_fallback_still_lowers_and_never_raises():
    """Valid case: flat ×20, no limit, 1 W lowered to 0.5 W before the first capture: the
    level falls by √2 (both bounds agree); at a level below the target's (the start level
    bounded by a higher gain seen earlier) it is never raised."""
    c = _cfg(power=1.0, max_power=1.5)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": None, "g_hi": 20.0}
    w._amp = 0.2
    w.set_max_power(0.5, 0.5)
    w._adopt_power(gen, state)
    assert w._amp == pytest.approx(0.2 / math.sqrt(2))
    c = _cfg(power=1.0, max_power=1.5)
    w = ct.CrosstalkWorker(c)
    gen = FakeGen()
    state = {"gain": 20.0, "target": 4.0, "g_pt": None, "g_hi": 40.0}
    w._amp = 0.1                                          # bounded by the ×40 seen before
    w.set_max_power(0.5, 0.5)
    w._adopt_power(gen, state)
    # ratio gives 0.0707, the ×40 bound 0.0707: lowered, never above 0.1
    assert w._amp == pytest.approx(0.1 / math.sqrt(2))
    assert max(gen.amps) <= 0.1 + 1e-12


def test_bic10_3_sweep_limit_then_power_in_settle_window(monkeypatch):
    """The verifier's s4 run: ×20 flat, 1 W, the limit lowered to 0.1 V pk at 2 kHz, then
    Max. lowered to 0.5 W while 4 kHz settles (before its first capture). The generator
    dropped to 0.05 V pk (0.062 W) for 3 captures; it stays at 0.1 V pk now."""
    hold = {}
    log = []

    class Hooked(ct.SimCrosstalk):
        def acquire(self, fs, n):
            w = hold["w"]
            if 1.9e3 < self.f < 2.1e3:
                hold["n"] = hold.get("n", 0) + 1
                if hold["n"] == 1:
                    w.set_gen_limit(0.1)
            out = super().acquire(fs, n)
            log.append((self.f, self._a, self.amp ** 2 / 2 / 8.0))
            return out

        def set_frequency(self, f):
            r = super().set_frequency(f)
            if 3.9e3 < f < 4.1e3:
                hold["w"].set_max_power(0.5, 0.5)    # adopted in the settle wait
            return r

    monkeypatch.setattr(ct, "SimCrosstalk", Hooked)
    c = _cfg(freqs=[1e3, 2e3, 4e3], averages=2)
    w = ct.CrosstalkWorker(c)
    hold["w"] = w
    msgs, failed, pts = [], [], []
    w.status.connect(msgs.append)
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    assert c.max_power == pytest.approx(0.5)
    at4 = [a for f, a, _ in log if f > 3.5e3]
    assert at4 and min(at4) == pytest.approx(0.1, rel=1e-4), at4
    assert max(at4) <= 0.1 + 1e-12, at4
    p4 = next(p for p in pts if 3.9e3 < p["freq"] < 4.1e3)
    assert p4["power"] == pytest.approx(0.25, rel=0.02)
    assert p4["low_cause"] is None


def _run_dip_sweep(monkeypatch, max_power, new_max, new_target):
    """×20 with a dip to ×10 at 2 kHz, 1 W; Max. output power lowered to new_max during the
    settle wait at 4 kHz, before any capture there. Returns (log, points, status, failed,
    cfg); log holds (freq, generator V pk, output W) per capture."""
    hold = {}
    log = []

    class Dip(ct.SimCrosstalk):
        def amp_gain(self, f):
            if self.direction == 2:
                return 1.0
            return 10.0 if abs(f - 2e3) < 1 else 20.0

        def set_frequency(self, f):
            r = super().set_frequency(f)
            if abs(f - 4e3) < 1 and not hold.get("done"):
                hold["done"] = True
                hold["w"].set_max_power(new_max, new_target)
            return r

        def acquire(self, fs, n):
            out = super().acquire(fs, n)
            log.append((self.f, self._a, self.amp ** 2 / 2 / 8.0))
            return out

    monkeypatch.setattr(ct, "SimCrosstalk", Dip)
    c = _cfg(freqs=[1e3, 2e3, 4e3, 8e3], averages=2, max_power=max_power)
    w = ct.CrosstalkWorker(c)
    hold["w"] = w
    msgs, failed, pts = [], [], []
    w.status.connect(msgs.append)
    w.failed.connect(failed.append)
    w.point.connect(pts.append)
    w.run()
    return log, pts, msgs, failed, c


def test_bic10_3_fallback_capped_at_new_max_after_a_dip(monkeypatch):
    """Verifier's s5: Max 1.5 W, 1 W, the 2 kHz dip re-levelled to 0.4 V pk; start_level
    let 4 kHz start at the Max-1.5 W level at ×20 (0.245 V pk), not the 1 W one. Max. then
    lowered to 0.5 W in the settle wait: the ratio fallback left 0.1732 V pk = 0.75 W for
    the first capture at a gain already seen. Capped at start_level's bound for the new
    Max. it is 0.1414 V pk = 0.50 W."""
    log, pts, msgs, failed, c = _run_dip_sweep(monkeypatch, 1.5, 0.5, 0.5)
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    assert c.max_power == pytest.approx(0.5)
    at4 = [(a, p) for f, a, p in log if 3.9e3 < f < 4.1e3]
    assert at4, log
    a_first, p_first = at4[0]
    assert a_first == pytest.approx(math.sqrt(2 * 0.5 * 8.0) / 20.0, rel=1e-3), at4
    assert p_first == pytest.approx(0.5, rel=0.01), at4
    assert max(p for f, _, p in log if f > 3.5e3) <= 0.5 * ct.POWER_MARGIN
    for f in (4e3, 8e3):
        p = next(p for p in pts if abs(p["freq"] - f) < 1)
        assert p["power"] == pytest.approx(0.5, rel=0.02)


def test_bic10_3_gain_of_the_previous_point_not_used_at_the_next(monkeypatch):
    """The gain measured at a point (g_pt) is reset before the next frequency: the ×10 dip
    at 2 kHz kept for 4 kHz (×20) set the level of the new target at half the gain there.
    Max 2 W, 1 W, Max. lowered to 0.5 W (target clamped by the worker) in the 4 kHz settle
    wait: the stale gain kept 0.283 V pk = 2 W (4× the new Max.) for the first capture."""
    log, pts, msgs, failed, c = _run_dip_sweep(monkeypatch, 2.0, 0.5, None)
    assert not failed, failed
    assert msgs[-1] == "Done", msgs
    assert c.power == pytest.approx(0.5)
    p2 = next(p for p in pts if abs(p["freq"] - 2e3) < 1)
    assert p2["power"] == pytest.approx(1.0, rel=0.02)      # the dip was re-levelled to 1 W
    at4 = [p for f, _, p in log if 3.9e3 < f < 4.1e3]
    assert at4, log
    assert at4[0] <= 0.5 * ct.POWER_MARGIN, at4
    assert max(p for f, _, p in log if f > 3.5e3) <= 0.5 * ct.POWER_MARGIN


# --------------------------------------------------------------------------- BIC10-7
def test_bic10_7_low_cause_unit():
    c = SimpleNamespace(gen_limit=12.0, max_power=1.5, load=8.0)
    # 0.8 V pk gave 0.312 W against a 1 W target (err 0.56): needs 1.43 V pk, generator
    # limit 12 V, Max. level at that gain 1.75 V pk: the re-levels ran out
    v1 = math.sqrt(2 * 0.312 * 8.0)
    err = v1 / math.sqrt(2 * 1.0 * 8.0)
    assert ct.low_cause(0.8, err, v1, c) == "tries"
    # the same point with a 1 V pk generator limit: the limit is below the 1.43 V pk
    # needed, but the generator stopped at 0.8 V pk, well under it: the re-levels ran out,
    # raising the limit would change nothing (BIC10-7 verification)
    c_lim = SimpleNamespace(gen_limit=1.0, max_power=1.5, load=8.0)
    assert ct.low_cause(0.8, err, v1, c_lim) == "tries"
    # with the generator at that limit, the limit held it
    assert ct.low_cause(1.0, err * 1.25, v1 * 1.25, c_lim) == "gen"
    # a readback rounded just below the limit still counts as at it
    assert ct.low_cause(0.995, err * 1.25, v1 * 1.25, c_lim) == "gen"
    # at the generator limit exactly (the "at a limit" break)
    assert ct.low_cause(1.0, 0.9, v1 * 1.25, c_lim) == "gen"
    # a target above Max. output power at the measured gain: the Max. cap held it
    c_max = SimpleNamespace(gen_limit=12.0, max_power=0.2, load=8.0)
    assert ct.low_cause(0.8, err, v1, c_max) == "max"
    # both caps below the need: the lower one held the generator
    c_both = SimpleNamespace(gen_limit=1.2, max_power=0.2, load=8.0)
    assert ct.low_cause(0.8, err, v1, c_both) == "max"
    # both caps above the generator level: neither held it
    c_both = SimpleNamespace(gen_limit=1.0, max_power=1.0, load=8.0)
    assert ct.low_cause(0.8, err, v1, c_both) == "tries"
    # the generator at the lower cap (the limit, 0.8 V pk; Max. gives 1.43 V pk)
    c_both = SimpleNamespace(gen_limit=0.8, max_power=1.0, load=8.0)
    assert ct.low_cause(0.8, err, v1, c_both) == "gen"
    # no Max. output power in the settings
    assert ct.low_cause(0.8, err, v1, SimpleNamespace(gen_limit=12.0, load=8.0)) == "tries"


class _HighPass40(ct.SimCrosstalk):
    """×20 with a 2nd-order high-pass at 40 Hz: the gain at 15 Hz is ×2.8."""

    def amp_gain(self, f):
        if self.direction == 2:
            return 1.0
        s = 1j * f / 40.0
        return 20.0 * abs(s * s / (1 + 1.4 * s + s * s))


def _run_tab(app, monkeypatch, limit):
    monkeypatch.setattr(ct, "SimCrosstalk", _HighPass40)
    tab = ct.CrosstalkTab()
    tab.setup = FakeSetup(limit=limit, max_power=100.0)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.power.setValue(1.0)
    tab.fstart.setText("15")
    tab.fstop.setText("1k")
    tab.ppd.setValue(3)
    tab.averages.setValue(2)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running(), 120)
    settle(app)
    return tab


def test_bic10_7_relevels_ran_out_not_blamed_on_generator_limit(app, monkeypatch):
    """The reviewer's run: 15 Hz ends at 0.31 W with the generator at 0.8 V pk of 12 V.
    The status blamed the generator limit; it names the re-levelling now."""
    tab = _run_tab(app, monkeypatch, 12.0)
    pts = tab.data[0]
    assert len(pts) == len(tab.cfg.freqs)
    p15 = pts[0]
    assert p15["power"] < 1.0 * 10 ** -0.1
    assert p15["gen_vpk"] < 2.0                      # far below the 12 V pk limit
    assert p15["low_cause"] == "tries"
    assert all(p["low_cause"] is None for p in pts[1:]), [p["low_cause"] for p in pts]
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "1 point(s) more than 1 dB below the power" in st, st
    assert "generator limit" not in st, st
    assert "re-levelling" in st, st
    # still a 'check' step in a sequence, and the sequence does not halt on it
    assert not sequence_tab.step_ok(st)
    assert not sequence_tab.step_halts(st)
    tab.close()


def test_bic10_7_generator_limit_still_named_when_it_held_the_point(app, monkeypatch):
    """With a 0.5 V pk limit the 15 Hz point needs 1.4 V pk: that one is the generator
    limit (the 1 kHz level of 0.2 V pk is well within it)."""
    tab = _run_tab(app, monkeypatch, 0.5)
    p15 = tab.data[0][0]
    assert p15["gen_vpk"] == pytest.approx(0.5, rel=1e-3)
    assert p15["low_cause"] == "gen"
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "more than 1 dB below the power (generator limit where the gain falls)" in st, st
    assert "re-levelling" not in st, st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)
    tab.close()


@pytest.mark.parametrize("limit", [1.0, 1.4])
def test_bic10_7_limit_below_the_need_but_not_reached_is_not_named(app, monkeypatch, limit):
    """The verifier's run: a 1.0 / 1.4 V pk limit is below the 1.43 V pk the 15 Hz point
    needs, but the re-levels stop at 0.8 V pk. The status told the user to raise the
    generator limit, which changes nothing; it names the re-levelling now."""
    tab = _run_tab(app, monkeypatch, limit)
    p15 = tab.data[0][0]
    assert p15["power"] < 1.0 * 10 ** -0.1
    assert p15["gen_vpk"] < limit * 0.9
    assert p15["low_cause"] == "tries"
    st = tab.status.text()
    assert st.startswith("Done"), st
    assert "generator limit" not in st, st
    assert "re-levelling" in st, st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)
    tab.close()


def test_bic10_7_flat_amplifier_has_no_low_points(app, monkeypatch):
    """No false warning: the default simulated amplifier is flat over 20 Hz - 20 kHz."""
    tab = ct.CrosstalkTab()
    tab.setup = FakeSetup()
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.power.setValue(1.0)
    tab.ppd.setValue(2)
    tab.averages.setValue(2)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running(), 120)
    settle(app)
    assert all(p["low_cause"] is None for p in tab.data[0])
    assert tab.status.text() == "Done", tab.status.text()
    tab.close()


def test_bic10_7_status_groups_low_points_by_cause(app):
    tab = ct.CrosstalkTab()
    tab.cfg = SimpleNamespace(direction=0, power=1.0)
    tab.levels = {0: (0.2, 20.0, 1.0)}
    tab.data[0] = [dict(clip=False, power=1.0, low_cause=None),
                   dict(clip=False, power=0.5, low_cause="tries"),
                   dict(clip=False, power=0.4, low_cause="tries"),
                   dict(clip=False, power=0.3, low_cause="gen"),
                   dict(clip=False, power=0.6, low_cause="max"),
                   dict(clip=False, power=0.7)]           # no cause recorded
    tab.status.setText("Done")
    tab._on_finished()
    st = tab.status.text()
    assert ("2 point(s) more than 1 dB below the power (generator limit where the gain "
            "falls)") in st, st
    assert "1 point(s) more than 1 dB below the power (held at Max. output power" in st, st
    assert "2 point(s) more than 1 dB below the power (the gain falls faster than the " \
           "re-levelling" in st, st
    assert not sequence_tab.step_ok(st) and not sequence_tab.step_halts(st)
    tab.close()
