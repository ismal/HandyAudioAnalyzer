"""Third review, FFT / hum / IMD findings (FFT-R3-1, IMD-R3-1, IMD-R3-2, HUM-R3-1, HUM-R3-2,
HUM-R3-3). Simulation only: nothing here opens the HS3. Run: python -m pytest -q tests"""

import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hum_analysis as ha  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMessageBox
    a = QApplication.instance() or QApplication([])
    msgs = []
    # a modal box would block the offscreen run: record it instead
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *x, **k: msgs.append(x[2])))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *x, **k: msgs.append(x[2])))
    a.msgs = msgs
    return a


def _wait(app, running, timeout=120):
    t0 = time.time()
    while running() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.01)
    assert not running(), "measurement did not finish"
    for _ in range(30):
        app.processEvents()


# --------------------------------------------------------------------------- FFT-R3-1
def _ext_cfg():
    import thd_tab
    tab = thd_tab.ThdTab()
    tab.source.setCurrentIndex(1)              # external signal, no fundamental hint
    tab.simulate.setChecked(True)
    return tab._read_settings(False)


@pytest.mark.parametrize("kind,f", [("Sine", 30.0), ("Sine", 50.0), ("Sine", 60.0),
                                    ("Sine", 8.0), ("Sine", 997.0)])
def test_fft_probe_finds_a_low_external_fundamental(app, monkeypatch, kind, f):
    """External source, no hint: a tone below ~95 Hz sits in the DC lobe at 3.125 MSa/s and
    a noise bin hundreds of kHz up was taken for the fundamental (30 Hz read 0.16-1.2 MHz)."""
    import thd_tab
    monkeypatch.setattr(thd_tab.time, "sleep", lambda s: None)
    cfg = _ext_cfg()
    for _ in range(3):
        dev = thd_tab.SimBackend(cfg)
        dev.kind, dev.f = kind, f
        w = thd_tab.ThdWorker(cfg)
        rng = [dev.set_range(8.0, ch) for ch in cfg.channels]
        f0, _ = w._probe(dev, dev.rates(), rng)
        assert f0 == pytest.approx(f, rel=0.01)


def test_fft_probe_refuses_pure_noise(app, monkeypatch):
    """No tone at all: 'no fundamental found' rather than a noise bin as the fundamental."""
    import thd_tab
    monkeypatch.setattr(thd_tab.time, "sleep", lambda s: None)
    cfg = _ext_cfg()
    dev = thd_tab.SimBackend(cfg)
    dev.amp = 0.0                                # only the simulated noise is left
    w = thd_tab.ThdWorker(cfg)
    rng = [dev.set_range(0.2, ch) for ch in cfg.channels]
    with pytest.raises(RuntimeError, match="Could not find a fundamental"):
        w._probe(dev, dev.rates(), rng)


# --------------------------------------------------------------------------- IMD-R3-1
def _imd_run(method, dead_left, reference=False):
    import imd_tab
    cfg = SimpleNamespace(run=1, method=method, reference=reference, power=1.0, load=8.0,
                          gen_limit=12.0, averages=8, repeat=False, sweep=False, levels=[1.0],
                          mains=50.0, simulate=True)
    w = imd_tab.ImdWorker(cfg)
    out = {}
    w.result.connect(lambda d: out.setdefault("d", d))
    w.failed.connect(lambda s: out.setdefault("f", s))
    w.run()
    assert "f" not in out, out.get("f")
    return out["d"]


@pytest.mark.parametrize("method", ["smpte", "ccif"])
def test_imd_dead_left_channel_does_not_corrupt_the_right(monkeypatch, method):
    """Stereo, CH1 dead: CH2 was aligned on CH1's (noise) tone phases, so its f2 collapsed
    (SMPTE: 0.02-0.1 W instead of ~0.8 W) and its result became an upper limit."""
    import imd_tab
    orig = imd_tab.SimImd.amplifier
    monkeypatch.setattr(imd_tab.SimImd, "amplifier",
                        staticmethod(lambda x, ch: orig(x, ch) * (0.0 if ch == 0 else 1.0)))
    d = _imd_run(method, dead_left=True)
    ch2 = d["chans"][1]
    main = ch2["res"][imd_tab.ia.MAIN[method]]
    # CH2 now sets the level alone (gain 18.5 instead of CH1's 20): a little above 1 W x 0.8
    assert 0.7 < ch2["p_eq"] < 1.2
    assert main[1], "CH2's IMD should be measured, not an upper limit"


def test_imd_reference_mode_still_uses_one_time_base():
    """Reference mode keeps CH1's timing for both channels (the input subtraction needs it)."""
    d = _imd_run("smpte", dead_left=False, reference=True)
    res = d["chans"][1]["res"]
    assert res["total"][0] < 0.2 and math.isfinite(res["total"][0])


# --------------------------------------------------------------------------- IMD-R3-2
class _Setup:
    def __init__(self, vpk):
        self.vpk = vpk

    def gen_limit_vpk(self):
        return self.vpk

    def load_ohm(self):
        return 8.0

    def max_power_w(self):
        return 15.0

    def mains_hz(self):
        return 50.0


@pytest.mark.parametrize("limit,warned", [(0.02, True), (12.0, False)])
def test_imd_generator_limit_warning_survives_done(app, limit, warned):
    """The 'Generator limit' warning was overwritten by 'Measuring…' / 'Done', so a run at
    0.01 W instead of 1 W ended 'Done' and the sequence marked the step passed."""
    import imd_tab
    tab = imd_tab.ImdTab()
    tab.setup = _Setup(limit)
    tab.simulate.setChecked(True)
    tab.power.setValue(1.0)
    tab.start()
    _wait(app, tab.is_running)
    s = tab.status.text()
    assert s.startswith("Done"), s
    assert ("⚠ generator limit" in s) == warned, s
    import sequence_tab
    assert sequence_tab.step_ok(s) == (not warned)


# --------------------------------------------------------------------------- HUM-R3-1
def test_hum_upper_limit_holds_for_undetected_lines():
    """A line up to ~2.5 x the noise in its lobe can go undetected: '< noise in lobe' was no
    upper limit (the true line exceeded it in most runs at 1.5 x). upper_vrms is."""
    fs, n = 195312.5, 131072
    rng = np.random.default_rng(11)
    x = ha.synth(fs, n, hum={2: 3e-3}, noise_rms=100e-6, rng=rng)
    fl = ha.analyze(x, fs).lines[2].floor_vrms
    absent = over_floor = over_upper = 0
    for mult in (1.5, 2.0):
        for _ in range(30):
            x = ha.synth(fs, n, hum={2: 3e-3, 3: mult * fl}, noise_rms=100e-6, rng=rng)
            ln = ha.analyze(x, fs).lines[2]
            if not ln.present:
                absent += 1
                assert ln.vrms == 0.0
                assert ln.upper_vrms >= math.sqrt(ha.LINE_FACTOR - 1) * ln.floor_vrms
                over_floor += mult * fl > ln.floor_vrms
                over_upper += mult * fl > ln.upper_vrms
    assert absent >= 15
    assert over_floor >= 15                   # the old '<' value was exceeded most of the time
    assert over_upper <= 1


def test_hum_upper_limit_of_a_present_line_is_its_value():
    fs, n = 195312.5, 131072
    x = ha.synth(fs, n, mains=50.0, rng=np.random.default_rng(4))
    r = ha.analyze(x, fs)
    pres = [ln for ln in r.lines if ln.present]
    assert pres and all(ln.upper_vrms == ln.vrms for ln in pres)


def test_hum_table_shows_the_upper_limit(app):
    import hum_tab
    from thd_tab import fmt_volt
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.n_lines.setValue(20)                 # the sim has no line at 7 x and above 8 x mains
    tab.start(False)
    _wait(app, tab._running)
    assert tab.status.text().startswith("Done"), tab.status.text()
    res = {x["ch"]: x["res"] for x in tab.last["chans"]}[0]
    absent = [i for i, ln in enumerate(res.lines) if not ln.present]
    assert absent
    for i in absent:
        assert tab.table.item(i, 2).text() == f"< {fmt_volt(res.lines[i].upper_vrms)}"


# --------------------------------------------------------------------------- HUM-R3-2
@pytest.mark.parametrize("f_high", ["15", "20.5"])
def test_hum_band_high_below_20_hz_does_not_crash(app, monkeypatch, f_high):
    """Band high <= ~21 Hz: np.percentile of an empty selection raised IndexError in _redraw
    and the status stayed 'Measuring…'."""
    import hum_tab
    errs = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: errs.append(a[1]))
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.f_low.setText("0")
    tab.f_high.setText(f_high)
    tab.start(False)
    _wait(app, tab._running)
    assert not errs, errs
    assert tab.status.text().startswith("Done"), tab.status.text()


# --------------------------------------------------------------------------- HUM-R3-3
def _hum_tab(app, resolution=0, f_low="20"):
    import hum_tab
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.channel.setCurrentIndex(0)
    tab.resolution.setCurrentIndex(resolution)
    tab.f_low.setText(f_low)
    return tab


def _measure(app, tab, floor=False):
    tab.start(False, floor=floor)
    _wait(app, tab._running, timeout=300)
    assert not app.msgs, app.msgs


def test_hum_floor_from_another_resolution_is_not_applied(app):
    """The stored floor matched by channel, range and band only: a floor taken at 1.5 Hz
    resolution was subtracted from a 0.75 Hz measurement. Now it is not, and the status says
    why (without ⚠: it is no problem with the measurement)."""
    tab = _hum_tab(app, resolution=0)
    _measure(app, tab, floor=True)
    assert tab.status.text() == "Instrument floor stored"
    assert "bin 1.49 Hz" in tab.floor_label.text()

    _measure(app, tab)                         # same resolution: the floor applies
    sub = tab.tiles["noise"][1].text()
    assert "HS3 floor" in sub and "not applied" not in sub, sub
    assert "not applied" not in tab.status.text()

    tab.resolution.setCurrentIndex(1)          # 0.75 Hz: another sample rate
    _measure(app, tab)
    sub = tab.tiles["noise"][1].text()
    assert "HS3 floor not applied" in sub, sub
    s = tab.status.text()
    assert "HS3 floor not applied: it was measured at another resolution" in s, s
    import sequence_tab
    assert sequence_tab.step_ok(s)


def test_hum_floor_with_band_low_zero_applies(app):
    """Band low 0: the floor stored the requested 0 Hz while results report the analysed
    edge (~13 Hz), so the floor never matched and silently did nothing."""
    tab = _hum_tab(app, resolution=0, f_low="0")
    _measure(app, tab, floor=True)
    _measure(app, tab)
    sub = tab.tiles["noise"][1].text()
    assert "HS3 floor" in sub and "not applied" not in sub, sub


def test_hum_floor_for_checks_record_length_and_band(app):
    import hum_tab
    tab = hum_tab.HumTab()
    res = SimpleNamespace(fs=195312.5, n_samples=131072, df=195312.5 / 131072,
                          f_low=20.0, f_high=20e3)
    base = dict(noise=1e-6, a_noise=1e-6, hum=0.0, f_low=20.0, f_high=20e3,
                fs=195312.5, n=131072)
    assert tab._floor_for(0, 0.2, res) == (None, "")
    tab.floor_data[(0, 0.2)] = dict(base)
    assert tab._floor_for(0, 0.2, res) == (base, "")
    tab.floor_data[(0, 0.2)] = dict(base, fs=97656.25)
    assert "another resolution" in tab._floor_for(0, 0.2, res)[1]
    tab.floor_data[(0, 0.2)] = dict(base, n=65536)
    assert "another resolution" in tab._floor_for(0, 0.2, res)[1]
    tab.floor_data[(0, 0.2)] = dict(base, f_high=10e3)
    fl, note = tab._floor_for(0, 0.2, res)
    assert fl is None and "another band" in note
