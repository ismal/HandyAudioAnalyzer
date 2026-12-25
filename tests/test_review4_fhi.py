"""Fourth review, FHI4-2 … FHI4-10 (THD vs frequency, Hum & noise, IMD).
Simulation only: nothing here opens the HS3. Run: python -m pytest -q tests"""
import csv
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

import freq_tab  # noqa: E402
import hum_tab  # noqa: E402
import imd_tab  # noqa: E402
import power_tab  # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time."""
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)   # the IMD worker polls this
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(imd_tab, "time", clock)
    monkeypatch.setattr(hum_tab, "time", clock)


def _wait(app, running, timeout=180):
    t0 = time.time()
    while running() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
    assert not running(), "measurement did not finish"
    for _ in range(30):
        app.processEvents()


def _cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0, 1], power=1.0, level=1.0, p_start=0.1,
             ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536, load=8.0,
             max_power=15.0, max_thd=10.0, gen_limit=12.0, simulate=True, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _sim(cfg, seed=1):
    dev = power_tab.SimAmp(cfg)
    dev.rng = np.random.default_rng(seed)
    return dev


def _imd_cfg(**kw):
    c = dict(run=1, method="smpte", reference=False, power=1.0, load=8.0, gen_limit=12.0,
             averages=2, repeat=False, sweep=False, levels=[1.0], mains=50.0, simulate=True)
    c.update(kw)
    return SimpleNamespace(**c)


def _fixed_point(f, thd, lim, power=1.0):
    return dict(freq=f, chs=[0], vin=0.05, v1=[2.83, NAN], power=[power, NAN],
                thd=[thd, NAN], thdn=[thd * 2, NAN], h=[{2: NAN, 3: NAN}, {}],
                clip=[False, False], thd_limit=[lim, False], target=1.0, gen_limited=False)


# --------------------------------------------------------------------------- FHI4-2
def test_fhi4_2_half_level_capture_does_not_step_up(app, monkeypatch):
    """A gain step makes the gain read from the half-level capture unusable (clipped, or no
    fundamental): the old code then stepped up to 4x the half level. The first levelling
    step must never raise the drive from that capture."""
    cfg = _cfg(freqs=[997.0, 2000.0], power=1.0, max_thd=50.0)
    w = freq_tab.FreqSweepWorker(cfg)
    dev = _sim(cfg)
    amps = []
    orig_set = dev.set_amplitude

    def record(a):
        amps.append(a)
        return orig_set(a)

    dev.set_amplitude = record

    orig_measure = freq_tab.FreqSweepWorker._measure
    half_at = []

    def measure(self, dev, f, fs, rng, vin):
        p = orig_measure(self, dev, f, fs, rng, vin)
        if self._label and "half" in self._label[1]:
            half_at.append(len(amps))          # the half-level drive is already applied
            p = dict(p)
            p["v1"] = [NAN] * len(p["v1"])     # gain unreadable
            p["power"] = [9.0] * len(p["power"])   # but the measured power is over target
            p["thd"] = [0.1] * len(p["thd"])
            p["clip"] = [False] * len(p["clip"])
        return p

    monkeypatch.setattr(freq_tab.FreqSweepWorker, "_measure", measure)
    pts = []
    w.point.connect(pts.append)
    w._fixed_power(dev, dev.rates())
    assert half_at, "the half-level capture was not seen"
    k = half_at[0]
    assert k < len(amps), "no levelling step followed the half-level capture"
    assert amps[k] <= amps[k - 1] * 1.0001, (amps[k - 1], amps[k])
    assert all(max(p["power"]) <= cfg.max_power for p in pts)


# --------------------------------------------------------------------------- FHI4-3
class LevelDependentSim(imd_tab.SimImd):
    """Gain 4x lower below 60 mV: the 50 mV probe reads gain 5, the real gain is ~20. The
    old one-step level then applied 16x the target power."""
    THRESH = 0.06

    def __init__(self, cfg):
        super().__init__(cfg)
        self.calls = []

    def set_amplitude(self, a):
        self.calls.append(a)
        return super().set_amplitude(a)

    def acquire(self, fs, n):
        a = self.amp
        if a < self.THRESH:
            self.amp = a * 0.25
        try:
            return super().acquire(fs, n)
        finally:
            self.amp = a


def test_fhi4_3_imd_level_ramps_in_bounded_steps(app, monkeypatch):
    made = []

    def factory(cfg):
        dev = LevelDependentSim(cfg)
        made.append(dev)
        return dev

    monkeypatch.setattr(imd_tab, "SimImd", factory)
    w = imd_tab.ImdWorker(_imd_cfg(power=1.0, levels=[1.0], averages=2))
    out = {}
    w.result.connect(lambda d: out.setdefault("d", d))
    w.failed.connect(lambda s: out.setdefault("f", s))
    w.run()
    assert "f" not in out, out.get("f")
    dev = made[0]
    # every rise is at most MAX_STEP (4x); the probe was 50 mV
    prev = imd_tab.PROBE_VPK
    for a in dev.calls:
        assert a <= prev * imd_tab.MAX_STEP * 1.0001, (prev, a)
        prev = a
    # and the target power is reached, not over-driven
    d = out["d"]
    for ch in (0, 1):
        assert 0.6 < d["chans"][ch]["p_eq"] < 1.5, d["chans"][ch]["p_eq"]


# --------------------------------------------------------------------------- FHI4-4
class FakeHS3:
    """Hs3Backend-like: set_range takes tip volts and returns the tip range."""
    HW = [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]

    def __init__(self, channels, coupling_ac, timeout=15.0, should_stop=None, status=None):
        self.chs = list(channels)
        self.gen = SimpleNamespace()
        self.calls = []
        self.k = (10.0, 10.0)
        made.append(self)

    def rates(self):
        return {16: (195312.5, 131072)}

    def configure(self, bits, fs, n, fs_min=None):
        return fs, n

    def set_range(self, v, ch):
        self.calls.append((v, ch))
        hw = next(h for h in self.HW if h >= v / self.k[ch] * (1 - 1e-9))
        return hw * self.k[ch]

    def capture(self, should_stop=None):
        return [np.zeros(131072), np.zeros(131072)]

    def close(self):
        pass


made = []


def _hum_cfg(**kw):
    c = dict(channels=[0, 1], range=None, coupling_ac=True, mains=50.0, f_low=20.0,
             f_high=20e3, n_lines=10, divider=2, n_avg=1, load=8.0, ref_power=1.0,
             simulate=False, continuous=False, floor=True, open_timeout=1)
    c.update(kw)
    return SimpleNamespace(**c)


def _hum_run(cfg, monkeypatch):
    made.clear()
    monkeypatch.setattr(hum_tab, "Hs3Backend", FakeHS3)
    monkeypatch.setattr(hum_tab, "generator_off", lambda gen: None)
    monkeypatch.setattr(hum_tab, "probe_factors", lambda: (10.0, 10.0))
    w = hum_tab.HumWorker(cfg)
    out = {"floor": [], "result": [], "failed": []}
    w.floor.connect(out["floor"].append)
    w.result.connect(out["result"].append)
    w.failed.connect(out["failed"].append)
    w.run()
    assert not out["failed"], out["failed"]
    return made[0], out


def test_fhi4_4_hardware_ranges_are_scaled_by_the_probe(app, monkeypatch):
    """The Range combo and the floor ranges are hardware ranges: with x10 probes ±80 V must
    select the 80 V hardware range (800 V at the tip), not 8 V."""
    dev, out = _hum_run(_hum_cfg(floor=True), monkeypatch)
    assert out["floor"]
    for r in hum_tab.FLOOR_RANGES:
        for ch in (0, 1):
            assert (r * 10.0, ch) in dev.calls, (r, ch)
    data = out["floor"][0]
    rec = data[(0, 0.2 * 10.0)]
    assert rec["probe"] == 10.0 and rec["hw"] == 0.2
    rec = data[(1, hum_tab.FLOOR_RANGES[-1] * 10.0)]
    assert rec["probe"] == 10.0 and rec["hw"] == hum_tab.FLOOR_RANGES[-1]

    dev, out = _hum_run(_hum_cfg(floor=False, range=80.0), monkeypatch)
    assert out["result"]
    assert (800.0, 0) in dev.calls and (800.0, 1) in dev.calls


def test_fhi4_4_floor_from_another_probe_is_not_applied(app):
    tab = hum_tab.HumTab()
    res = SimpleNamespace(fs=195312.5, n_samples=131072, df=195312.5 / 131072,
                          f_low=20.0, f_high=20e3)
    base = dict(noise=1e-6, a_noise=1e-6, hum=0.0, f_low=20.0, f_high=20e3,
                fs=195312.5, n=131072, probe=1.0, hw=80.0)
    tab.floor_data[(0, 80.0)] = base
    fl, note = tab._floor_for(0, 80.0, res, probe=10.0)
    assert fl is None and "another probe factor" in note
    fl, note = tab._floor_for(0, 80.0, res, probe=1.0)
    assert fl is base and note == ""


# --------------------------------------------------------------------------- FHI4-5
def test_fhi4_5_sweep_csv_names_the_last_level(app, monkeypatch, tmp_path):
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.sweep.setChecked(True)
    tab.power.setValue(0.1)
    tab.sweep_to.setValue(0.4)
    tab.per_decade.setValue(2)
    tab.averages.setValue(1)
    tab.start()
    _wait(app, tab.is_running)
    assert tab.last is not None and tab.last.get("sweep"), tab.status.text()

    path = str(tmp_path / "imd_sweep.csv")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.save_csv()
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head = next(r for r in rows if r and r[0] == "# IMD")
    text = " ".join(head)
    assert "nan" not in text.lower(), text
    assert "last level: power" in text and "last level: generator" in text, text


# --------------------------------------------------------------------------- FHI4-6
def test_fhi4_6_method_and_mode_change_clears_the_result(app):
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.averages.setValue(2)
    tab.start()
    _wait(app, tab.is_running)
    assert tab.last is not None and tab.table.rowCount() > 0

    tab.mode.setCurrentIndex(1)                     # reference: the SMPTE result is gone
    assert tab.last is None and tab.table.rowCount() == 0
    assert not tab.save_btn.isEnabled() and tab.status.text().startswith("Settings changed")

    tab.mode.setCurrentIndex(0)
    tab.start()
    _wait(app, tab.is_running)
    assert tab.last is not None
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("multitone"))
    assert tab.last is None and tab.table.rowCount() == 0
    assert tab.full.getAxis("left").labelText == "dB re one tone"


# --------------------------------------------------------------------------- FHI4-7
def test_fhi4_7_reference_records_its_settings(app):
    tab = freq_tab.FreqTab()
    cfg = _cfg(power=1.0, n_harm=10, n_avg=2, bandwidth=80e3)
    tab.cfg, tab.mode_of_points, tab.points = cfg, 0, [
        _fixed_point(997.0, 0.1, False), _fixed_point(2e3, 0.2, False)]
    tab._toggle_reference()
    assert tab.ref_settings == dict(mode=0, power=1.0, level=1.0, n_harm=10, n_avg=2,
                                    bandwidth=80e3, load=8.0)       # (load: DS23-3)
    tab._redraw()
    key = tab.key.text()
    assert "reference (" in key and "1 W" in key and "H2–H10" in key
    assert "2 avg" in key and "band 80 kHz" in key

    tab.cfg = _cfg(power=5.0, n_harm=10, n_avg=2, bandwidth=80e3)
    tab._update_key()
    assert "reference from other settings" in tab.key.text(), tab.key.text()


# --------------------------------------------------------------------------- FHI4-8
def _summary_point(f, thd, lim):
    return dict(freq=f, chs=[0], v1=[2.83, NAN], power=[1.0, NAN], thd=[thd, NAN],
                thdn=[thd * 2, NAN], h=[{2: NAN, 3: NAN}, {}], clip=[False, False],
                thd_limit=[lim, False], target=1.0, gen_limited=False)


def test_fhi4_8_interpolated_thd_upper_limit_from_either_bracket(app):
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points = _cfg(), 0
    tab.points = [_summary_point(800.0, 0.05, False),
                  _summary_point(1600.0, 0.02, True)]
    tab._update_summary()
    text = tab.summary.text()
    assert "THD at 1 kHz: &lt; " in text or "THD at 1 kHz: < " in text, text


# --------------------------------------------------------------------------- FHI4-9
def test_fhi4_9_user_stopped_point_is_not_a_power_limit(app):
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points = _cfg(mode=1, level=1.0), 1
    tab.points = [
        dict(freq=1e3, pmax=[None, None], below=[None, None], chs=[0], reason="stopped",
             ramp=[], reached=[2.0, 0.0]),
        dict(freq=2e3, pmax=[None, None], below=[None, None], chs=[0],
             reason="power limit 15 W reached", ramp=[], reached=[15.0, 0.0])]
    tab._update_summary()
    text = tab.summary.text()
    assert "not reached at 1 frequencies" in text, text


# --------------------------------------------------------------------------- FHI4-10
def test_fhi4_10_theme_change_keeps_the_live_zoom(app):
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.start(False)
    _wait(app, tab.is_running)
    assert tab.last is not None
    tab._zoomed_once = True
    tab._on_result(tab.last, rezoom=False)          # what changeEvent does
    assert tab._zoomed_once is True
