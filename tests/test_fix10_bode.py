"""Tenth review, Bode tab and main window: a loop-back calibration that does not read about
0 dB (a device left in the loop, an open lead, a probe factor that does not match the
cables) is not stored or loaded, while a genuine one - transfer and stereo, 12/14/16 bit,
1:1 and matching 1:10 probes, up to 2 MHz, Simulate - always is (BOD10-1); the latest-point
readout never prints "nan" (BOD10-5); a new sweep clears the nearest-point line (BOD10-8);
a settings file that cannot be read at start-up is named in the status bar (SH10-1).
Simulation and fakes only; the HS3 is never opened, no dialog is shown, settings,
calibrations and QSettings live in a temporary folder."""
import math
import os
import re
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                # noqa: E402
import pytest                                                     # noqa: E402
from PySide6.QtCore import QPointF, QSettings                     # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox           # noqa: E402

import bode_cal                                                   # noqa: E402
import settings_store                                             # noqa: E402
import tiepie_gui                                                 # noqa: E402
from hs3_common import HS3_FS_MAX, Aborted                        # noqa: E402

DIALOGS = []


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module", autouse=True)
def _redirect(tmp_path_factory):
    """Documents and QSettings in a temporary folder; no message box ever shown (the
    loop-back prompt of Measure calibration… is answered Ok)."""
    tmp = tmp_path_factory.mktemp("fix10bode")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings_store, "_documents", lambda: str(tmp))
    mp.setattr(tiepie_gui, "QSettings",
               lambda *a, **k: QSettings(str(tmp / "q.ini"), QSettings.IniFormat))

    def record(*a, **k):
        DIALOGS.append(a)
        return QMessageBox.Ok
    for name in ("warning", "critical", "information"):
        mp.setattr(QMessageBox, name, staticmethod(record))
    mp.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Ok))
    yield tmp
    mp.undo()


def pump(app, seconds, until):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    return until()


def finish(app, tab, seconds=120):
    assert pump(app, seconds, lambda: not tab.is_running() and not tab._calibrating)
    for _ in range(10):
        app.processEvents()
        time.sleep(0.002)


# ------------------------------------------------------------------ a fake real HS3
# What the generator reaches each input through (complex gain vs f), the real division of
# the cable / probe on each input, and the probe factors set on the Amplifier tab (the HS3
# multiplies its readings by them, as bode_hs3.HS3 does).
WIRING = {}


def _gen_rolloff(f):
    """The HS3 generator as measured (manual, Accuracy): −1.4 dB and −30° at 2 MHz."""
    return 10 ** (-1.4 / 20 * (f / 2e6) ** 2) * np.exp(-1j * math.radians(30.0) * f / 2e6)


def _mismatch(f):
    """CH2's front end against CH1's: the ~0.09 dB step and 0.3° bump near 12 kHz."""
    s = 1j * f / 12e3
    return 10 ** (0.09 / 20) * (1 + s / 1.03) / (1 + s)


class FakeHS3:
    """Stands in for bode_hs3.HS3 (never the real one)."""
    rate_grid = False

    def __init__(self, resolution=12, probe=True, probes=None):
        self.resolution = int(resolution)
        self.sample_rate_max = HS3_FS_MAX[self.resolution]
        self.k = tuple(probes) if probes is not None else (1.0, 1.0)
        self.rng = np.random.default_rng(1)
        self.f, self.amp, self.stereo = 1e3, 1.0, False
        self.rng_v = [8.0 * self.k[0], 8.0 * self.k[1]]
        self.should_stop = None
        self.last_timeout = False

    def set_generator_trigger(self, on):
        self.stereo = bool(on)

    def set_trigger_timeout(self, seconds):
        pass

    def ranges(self, ch):
        return [r * self.k[ch] for r in (0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80)]

    def set_range(self, ch, r):
        self.rng_v[ch] = min((x for x in self.ranges(ch) if x >= r), default=80 * self.k[ch])
        return self.rng_v[ch]

    def start_generator(self, f, a):
        self.f, self.amp = f, a
        return f

    def set_frequency(self, f):
        self.f = f
        return f

    def set_amplitude(self, a):
        self.amp = a
        return a

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        fs = min(fs, self.sample_rate_max)
        t = np.arange(n) / fs + (0.0 if self.stereo else self.rng.uniform(0, 1))
        w = 2 * np.pi * self.f * t
        out = []
        for ch in (0, 1):
            h = (WIRING["path"][ch](self.f) * _gen_rolloff(self.f)
                 / WIRING["divider"][ch])                       # volts at the HS3 input
            r_hw = self.rng_v[ch] / self.k[ch]
            x = self.amp * abs(h) * np.sin(w + np.angle(h)) + self.rng.normal(0, 2e-4, n)
            q = 2 * r_hw / 2 ** self.resolution
            out.append(np.clip(np.round(x / q) * q, -r_hw, r_hw) * self.k[ch])
        return fs, out[0], out[1]

    def close(self):
        pass


def wiring(ch1=lambda f: 1.0, ch2=lambda f: _mismatch(f), divider=(1.0, 1.0),
           probes=(1.0, 1.0)):
    WIRING.clear()
    WIRING.update(path=(ch1, ch2), divider=divider, probes=probes)


@pytest.fixture
def real(app, monkeypatch, tmp_path):
    """A Bode tab on the fake HS3 (Simulate off), no settle waits, calibrations saved to
    tmp_path."""
    monkeypatch.setattr(tiepie_gui.bode_hs3, "HS3", FakeHS3)
    monkeypatch.setattr(tiepie_gui, "wait", lambda seconds, should_stop=None: None)
    monkeypatch.setattr(tiepie_gui, "probe_factors", lambda: WIRING["probes"])
    tab = tiepie_gui.BodeTab()
    tab.cal.clear()
    tab.cal_folder = str(tmp_path)
    tab.simulate.setChecked(False)
    tab.spacing.setCurrentText(tiepie_gui.SPACING_ROUND)
    tab.points.setValue(2)
    DIALOGS.clear()
    yield tab
    if tab.is_running():
        tab.worker.stop()
        tab.worker.wait(10000)
    tab.close()


def calibrate(app, tab, mode, resolution, fstart, fstop):
    tab.mode.setCurrentText(tiepie_gui.MODE_STEREO if mode == "stereo"
                            else tiepie_gui.MODE_TRANSFER)
    tab.resolution.setCurrentText(str(resolution))
    tab.fstart.setText(fstart)
    tab.fstop.setText(fstop)
    tab.measure_calibration()
    assert tab.is_running(), tab.status.text()
    finish(app, tab)
    return tab.status.text()


# --------------------------------------------------------------------------- BOD10-1
X10 = (lambda f: 10.0 * _mismatch(f))                 # the ×10 amplifier left in the loop
OPEN = (lambda f: 0.0)                                  # CH2's lead of the T-piece not connected
INVERTING = (lambda f: -1.0 * _mismatch(f))            # an inverting unity-gain buffer


@pytest.mark.parametrize("case", ["dut_x10", "ch2_open", "probe_1_10_bare_tee", "inverting"])
def test_bod10_1_transfer_calibration_that_is_no_loop_back_is_refused(app, real, case,
                                                                       tmp_path):
    tab = real
    if case == "dut_x10":
        wiring(ch2=X10)
    elif case == "ch2_open":
        wiring(ch2=OPEN)
    elif case == "probe_1_10_bare_tee":                  # CH1 ×1 / CH2 ×10, no probe
        wiring(probes=(1.0, 10.0))
    else:
        wiring(ch2=INVERTING)
    st = calibrate(app, tab, "transfer", 12, "100", "10k")
    assert "Calibration not stored" in st, st
    assert "Calibration stored" not in st
    assert tab.cal.get("transfer") is None
    assert not os.path.exists(os.path.join(str(tmp_path), "bode_calibration_transfer.csv"))
    if case == "dut_x10":
        assert re.search(r"reads \+20\.\d dB", st) and "device with gain" in st
    elif case == "ch2_open":
        assert "Is CH2 connected to the generator" in st
    elif case == "probe_1_10_bare_tee":
        assert re.search(r"reads \+20\.\d dB", st) and "CH2's probe factor" in st
        assert "×10 for a direct" in st
    else:
        assert "phase CH2 − CH1" in st and "inverting" in st
    assert not DIALOGS


def test_bod10_1_refused_calibration_keeps_the_previous_one(app, real):
    tab = real
    wiring()
    st = calibrate(app, tab, "transfer", 12, "100", "10k")
    good = tab.cal.get("transfer")
    assert good is not None and "Calibration stored" in st
    wiring(ch2=X10)
    st = calibrate(app, tab, "transfer", 12, "100", "10k")
    assert "Calibration not stored" in st
    assert tab.cal.get("transfer") is good
    back = bode_cal.Calibration.load(tab._cal_path("transfer"))
    assert max(abs(p["gain_db"]) for p in back.points) < 0.2      # the file is the good one


def test_bod10_1_only_a_stored_calibration_is_shown_flat(app, real):
    """What the manual and the guide say (verifier issue on the wording): a stored
    calibration's sweep is shown corrected by itself, flat at 0 dB / 0°; a refused one is
    shown as measured, also when a previous calibration of that mode is kept."""
    tab = real
    wiring(ch2=lambda f: 1.2 * _mismatch(f))                       # +1.6 dB: still accepted
    st = calibrate(app, tab, "transfer", 12, "100", "10k")
    assert "Calibration stored" in st, st
    assert all(r.get("calibrated") and abs(r["gain_db"]) < 0.05 and abs(r["phase_deg"]) < 0.5
               for r in tab.results)
    f, g = tab.gain_curve.getData()
    assert len(g) == len(tab.results) and max(abs(x) for x in g) < 0.05
    wiring(ch2=X10)                                                # then the amplifier left in
    st = calibrate(app, tab, "transfer", 12, "100", "10k")
    assert "Calibration not stored" in st, st
    assert tab.cal.get("transfer") is not None                     # the previous one stays
    assert all(not r.get("calibrated") and 19.5 < r["gain_db"] < 20.5 for r in tab.results)
    f, g = tab.gain_curve.getData()
    assert len(g) == len(tab.results) and min(g) > 19.5


@pytest.mark.parametrize("case", ["ch2_open", "ch1_probe_x10_direct_cable", "dut_x10"])
def test_bod10_1_stereo_calibration_that_is_no_loop_back_is_refused(app, real, case):
    tab = real
    if case == "ch2_open":
        wiring(ch1=lambda f: 1.0, ch2=OPEN)
    elif case == "ch1_probe_x10_direct_cable":
        wiring(ch1=lambda f: 1.0, ch2=lambda f: 1.0, divider=(1.0, 10.0),
               probes=(10.0, 10.0))                      # only CH2 has a 1:10 probe
    else:
        wiring(ch1=lambda f: 10.0, ch2=lambda f: 9.0)
    tab.amplitude.setValue(0.5)
    st = calibrate(app, tab, "stereo", 12, "100", "10k")
    assert "Calibration not stored" in st, st
    assert tab.cal.get("stereo") is None
    if case == "ch2_open":
        assert "CH2 (against the set amplitude)" in st and "Is CH2 connected" in st
    elif case == "ch1_probe_x10_direct_cable":
        assert "CH1 (against the set amplitude) reads +20.0 dB" in st
        assert "CH1's probe factor" in st
    else:
        assert re.search(r"reads \+20\.\d dB", st) and "device with gain" in st


@pytest.mark.parametrize("mode,resolution,fstart,fstop,probes", [
    ("transfer", 12, "10", "2M", (1.0, 1.0)),
    ("transfer", 12, "10", "2M", (10.0, 10.0)),
    ("transfer", 14, "10", "2M", (1.0, 10.0)),            # through aliasing above 1.56 MHz
    ("transfer", 16, "10", "2M", (10.0, 10.0)),           # through aliasing above 97.7 kHz
    ("stereo", 12, "10", "2M", (1.0, 1.0)),
    ("stereo", 12, "10", "2M", (10.0, 10.0)),
    ("stereo", 14, "10", "1.5M", (1.0, 1.0)),
    ("stereo", 16, "10", "90k", (10.0, 1.0)),
])
def test_bod10_1_genuine_loop_back_is_stored(app, real, mode, resolution, fstart, fstop,
                                            probes, tmp_path):
    """The HS3's own loop-back (generator roll-off −1.4 dB / −30° at 2 MHz, the CH1/CH2
    front-end step) with 1:1 cables or 1:10 probes whose factors are set to match."""
    tab = real
    wiring(divider=probes, probes=probes)
    tab.amplitude.setValue(1.0)
    st = calibrate(app, tab, mode, resolution, fstart, fstop)
    assert "Calibration stored" in st, st
    cal = tab.cal.get(mode)
    assert cal is not None and cal.probes == probes and cal.resolution == resolution
    assert os.path.exists(os.path.join(str(tmp_path), f"bode_calibration_{mode}.csv"))
    assert bode_cal.loopback_problem(mode, cal.points) == ""


def test_bod10_1_loop_back_with_a_longer_ch2_cable_is_stored(app, real):
    """A CH2 lead 12 m longer than CH1's (60 ns: −43° at 2 MHz) is what the calibration is
    for, not a device left in the loop."""
    tab = real
    wiring(ch2=lambda f: _mismatch(f) * np.exp(-2j * np.pi * f * 60e-9))
    st = calibrate(app, tab, "transfer", 12, "10", "2M")
    assert "Calibration stored" in st, st
    assert min(p["phase_deg"] for p in tab.cal["transfer"].points) < -40


@pytest.mark.parametrize("mode,resolution,fstop", [
    ("transfer", 12, "2M"), ("transfer", 14, "2M"), ("transfer", 16, "2M"),
    ("stereo", 12, "2M"), ("stereo", 14, "1.5M"), ("stereo", 16, "90k")])
def test_bod10_1_simulate_calibration_is_a_loop_back_and_stored(app, mode, resolution,
                                                                fstop):
    """Simulate: the calibration sweep simulates the loop-back the prompt asks for (not the
    simulated device, which would read −40 dB at 1 MHz), so it is stored and reads flat."""
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab.simulate.setChecked(True)
        tab.points.setValue(2)
        st = calibrate(app, tab, mode, resolution, "10", fstop)
        assert "Calibration stored" in st, st
        cal = tab.cal.get(mode + "-sim")
        assert cal is not None and cal.simulated
        keys = ("gain_db", "gain2_db") if mode == "stereo" else ("gain_db",)
        assert max(abs(p[k]) for p in cal.points for k in keys) < 0.1
        if mode == "transfer":
            assert max(abs(p["phase_deg"]) for p in cal.points) < 1.0
    finally:
        tab.close()


def test_bod10_1_simulated_device_still_shows_after_a_simulated_calibration(app):
    """Before: the Simulate calibration measured the simulated 10 kHz low-pass and every
    later sweep read 0 dB flat."""
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab.simulate.setChecked(True)
        tab.points.setValue(2)
        calibrate(app, tab, "transfer", 12, "100", "100k")
        assert tab.cal.get("transfer-sim") is not None
        tab.start_sweep()
        finish(app, tab)
        top = tab.results[-1]
        assert top["calibrated"] and top["freq_hz"] == pytest.approx(1e5)
        assert top["gain_db"] == pytest.approx(-20.04, abs=0.2)       # the RC low-pass
    finally:
        tab.close()


def test_bod10_1_simulated_stereo_device_still_shows_after_a_simulated_calibration(app):
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab.simulate.setChecked(True)
        tab.points.setValue(2)
        tab.amplitude.setValue(0.5)
        calibrate(app, tab, "stereo", 12, "100", "10k")
        assert tab.cal.get("stereo-sim") is not None
        tab.start_sweep()
        finish(app, tab)
        f = 1e4
        r = [x for x in tab.results if x["freq_hz"] == pytest.approx(f)][0]
        assert r["calibrated"]
        # the simulated amplifier (bode_hs3.Simulated): CH1 a 10 kHz low-pass, CH2 0.9×
        # with a 2nd-order roll-off at 6 kHz - not flattened by the calibration
        s = 1j * f
        h1 = 1 / (1 + s / 10e3) * (s / 8.0) / (1 + s / 8.0)
        h2 = 0.9 * (s / 10.0) / (1 + s / 10.0) / (1 - (f / 6e3) ** 2 + s / 6e3)
        assert r["gain_db"] == pytest.approx(20 * math.log10(abs(h1)), abs=0.1)     # −3 dB
        assert r["gain2_db"] == pytest.approx(20 * math.log10(abs(h2)), abs=0.1)    # −8.6
    finally:
        tab.close()


def test_bod10_1_a_stored_bad_calibration_file_is_not_loaded(app, tmp_path):
    """A calibration saved before the fix with the DUT in the loop (+20 dB) is not applied at
    the next start; a genuine one is."""
    pts = [dict(freq_hz=f, gain_db=20.0, phase_deg=0.5, range_ch1=2.0, range_ch2=20.0)
           for f in (100.0, 1e3, 1e4)]
    bode_cal.Calibration("transfer", pts, 1.0, 12, probes=(1.0, 1.0)).save(
        str(tmp_path / "bode_calibration_transfer.csv"))
    good = [dict(freq_hz=f, gain_db=0.05, phase_deg=-0.1, gain2_db=-1.4 * (f / 2e6) ** 2,
                 phase2_deg=-30.0 * f / 2e6, range_ch1=2.0, range_ch2=2.0, fs=10e6)
            for f in (100.0, 1e4, 1e6, 2e6)]
    bode_cal.Calibration("stereo", good, 1.0, 12, probes=(1.0, 1.0)).save(
        str(tmp_path / "bode_calibration_stereo.csv"))
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab.cal_folder = str(tmp_path)
        tab._load_calibrations()
        assert "transfer" not in tab.cal
        assert "stereo" in tab.cal
        st = tab.status.text()
        assert "Ignored calibration file" in st and "+20.0 dB" in st
        assert "bode_calibration_transfer.csv" in st
        assert "replaces the file" in st and "Clear deletes it" in st
    finally:
        tab.close()


def _bad_transfer_file(folder):
    pts = [dict(freq_hz=f, gain_db=20.0, phase_deg=0.5, range_ch1=2.0, range_ch2=20.0)
           for f in (100.0, 1e3, 1e4)]
    path = os.path.join(str(folder), "bode_calibration_transfer.csv")
    bode_cal.Calibration("transfer", pts, 1.0, 12, probes=(1.0, 1.0)).save(path)
    return path


def test_bod10_1_clear_deletes_an_ignored_calibration_file(app, tmp_path, monkeypatch):
    """Verifier issue 2: the ignored file stays on disk; Clear must be able to delete it, or
    the 'Ignored' note comes back at every start."""
    path = _bad_transfer_file(tmp_path)
    monkeypatch.setattr(QMessageBox, "question",
                        staticmethod(lambda *a, **k: QMessageBox.Yes))
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab._ignored_cal.clear()
        tab.cal_folder = str(tmp_path)
        tab._load_calibrations()
        tab.simulate.setChecked(False)
        tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
        tab._update_cal_label()
        assert "transfer" not in tab.cal
        assert tab.cal_clear_btn.isEnabled()
        assert "bode_calibration_transfer.csv" in tab.cal_label.text()
        assert not tab.apply_cal.isEnabled()
        tab.clear_calibration()                       # answered Yes
        assert not os.path.exists(path)
        assert "Deleted the ignored calibration file" in tab.status.text()
        assert not tab.cal_clear_btn.isEnabled()
        assert "ignored" not in tab.cal_label.text()
        tab.status.setText("")
        tab._load_calibrations()                      # the next start: no note any more
        assert tab.status.text() == ""
    finally:
        tab.close()


def test_bod10_1_clear_of_an_ignored_file_can_be_cancelled(app, tmp_path, monkeypatch):
    path = _bad_transfer_file(tmp_path)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab._ignored_cal.clear()
        tab.cal_folder = str(tmp_path)
        tab._load_calibrations()
        tab.simulate.setChecked(False)
        tab.mode.setCurrentText(tiepie_gui.MODE_TRANSFER)
        tab.clear_calibration()
        assert os.path.exists(path)
        assert tab._ignored_cal.get("transfer") == path
    finally:
        tab.close()


def test_bod10_1_new_calibration_replaces_an_ignored_file(app, real, tmp_path):
    tab = real
    path = _bad_transfer_file(tmp_path)
    tab._ignored_cal.clear()
    tab._load_calibrations()
    assert tab._ignored_cal.get("transfer") == path
    wiring()
    st = calibrate(app, tab, "transfer", 12, "100", "10k")
    assert "Calibration stored" in st, st
    assert "transfer" not in tab._ignored_cal
    assert "ignored" not in tab.cal_label.text()
    tab.cal.clear()
    tab._load_calibrations()                          # the next start loads the new file
    assert "transfer" in tab.cal and "transfer" not in tab._ignored_cal


def _pts(mode, gains, phases=None, freqs=None, fs=None, gains2=None):
    freqs = freqs or [10.0 * 10 ** (i / 2) for i in range(len(gains))]
    out = []
    for i, f in enumerate(freqs):
        p = dict(freq_hz=f, gain_db=gains[i],
                 phase_deg=phases[i] if phases else 0.0, range_ch1=2.0, range_ch2=2.0)
        if fs is not None:
            p["fs"] = fs[i] if isinstance(fs, (list, tuple)) else fs
        if mode == "stereo":
            p["gain2_db"] = gains2[i] if gains2 else gains[i]
            p["phase2_deg"] = p["phase_deg"]
        out.append(p)
    return out


def test_bod10_1_loopback_problem_limits():
    lp = bode_cal.loopback_problem
    # transfer: the manual's 0.12 dB / 0.4°, and a 1:10 probe 20 % off its compensation
    assert lp("transfer", _pts("transfer", [0.12, -0.09, 0.0], [0.4, -0.3, 0.0])) == ""
    assert lp("transfer", _pts("transfer", [1.6, 1.6, 0.1], [9.0, 5.0, 0.0])) == ""
    assert lp("transfer", _pts("transfer", [2.9, 0.0])) == ""
    assert "reads +3.2 dB" in lp("transfer", _pts("transfer", [3.2, 0.0]))
    assert "reads -3.2 dB" in lp("transfer", _pts("transfer", [-3.2, 0.0]))
    assert "phase CH2 − CH1 reads +45°" in lp("transfer", _pts("transfer", [0.0, 0.0],
                                                                  [0.0, 45.0]))
    assert lp("transfer", _pts("transfer", [0.0, 0.0], [0.0, 359.5])) == ""   # = −0.5°
    # a long CH2 cable (100 ns more than CH1's): a delay, not judged above 100 kHz
    fd = [1e3, 1e4, 1e5, 1e6, 2e6]
    assert lp("transfer", _pts("transfer", [0.0] * 5, [-360 * f * 100e-9 for f in fd],
                               freqs=fd)) == ""
    assert "inverting" in lp("transfer", _pts("transfer", [0.0] * 5, [180.0] * 5, freqs=fd))
    assert "no valid value" in lp("transfer", _pts("transfer", [0.0, float("nan")]))
    # stereo at 12 bit: −1.4 dB at 2 MHz; up to 6 dB above 1 MHz, 3 dB below
    f = [100.0, 1e4, 9e5, 1.5e6, 2e6]
    assert lp("stereo", _pts("stereo", [0.0, -0.07, -0.3, -0.8, -1.4], freqs=f,
                             fs=[5e4, 5e6, 10e6, 10e6, 10e6])) == ""
    assert lp("stereo", _pts("stereo", [0.0, 0.0, 0.0, -5.5, 0.0], freqs=f,
                             fs=10e6)) == ""
    assert "CH1 (against the set amplitude) reads -3.5 dB at 900 kHz" in lp(
        "stereo", _pts("stereo", [0.0, 0.0, -3.5, 0.0, 0.0], freqs=f, fs=10e6))
    # 14/16 bit: margin close to half the sample rate (a quarter of fs and up)
    f16 = [100.0, 1e3, 3e4, 6e4, 9e4]
    assert lp("stereo", _pts("stereo", [0.0, 0.0, -0.4, -1.5, -3.9], freqs=f16,
                             fs=[5e4, 195312.5, 195312.5, 195312.5, 195312.5])) == ""
    assert "CH2" in lp("stereo", _pts("stereo", [0.0] * 5, freqs=f16, fs=195312.5,
                                      gains2=[0.0, -3.5, 0.0, 0.0, 0.0]))
    # stereo phase is the trigger delay: not judged
    assert lp("stereo", _pts("stereo", [0.0, 0.0], [0.0, -170.0])) == ""
    # several points out: counted, the worst one named
    msg = lp("transfer", _pts("transfer", [20.0, 19.99, 25.0, 0.0]))
    assert "+25.0 dB" in msg and "3 of 4 points" in msg
    # values read back from a file as text
    assert lp("transfer", [dict(freq_hz="100", gain_db="0.1", phase_deg="0.2"),
                           dict(freq_hz="1000", gain_db="0.0", phase_deg="0.1")]) == ""


# --------------------------------------------------------------------------- BOD10-5
def _point(**kw):
    p = dict(freq_hz=200.0, gain_db=0.5, phase_deg=-3.0, vin_pk=1.0, vout_pk=1.06,
             fs=1e5, range_ch1=2.0, range_ch2=2.0, captures=1, clip_ch1=False,
             clip_ch2=False, aliased=False)
    p.update(kw)
    return p


def test_bod10_5_readout_of_a_dead_ch1_point_has_no_nan(app):
    nan = float("nan")
    tab = tiepie_gui.BodeTab()
    try:
        tab._cfg = SimpleNamespace(simulate=True, mode="transfer")
        tab._on_point(_point(gain_db=nan, phase_deg=nan, vin_pk=1e-5, vout_pk=0.5,
                             range_ch1=0.2, dead_ch1=True))
        text = tab.readout.text().replace("\u00a0", " ")
        assert "nan" not in text.lower(), text
        assert "gain not valid" in text and "phase not valid" in text
        assert "no signal at CH1" in text
        tab._on_point(_point())                         # a valid point: values as before
        text = tab.readout.text().replace("\u00a0", " ")
        assert "gain +0.500 dB" in text and "phase -3.00°" in text
        assert "Vout 1.0600 V pk" in text
    finally:
        tab.close()


def test_bod10_5_readout_of_a_trigger_failed_stereo_point_has_no_nan(app):
    nan = float("nan")
    tab = tiepie_gui.BodeTab()
    try:
        tab._cfg = SimpleNamespace(simulate=True, mode="stereo")
        tab._on_point(_point(gain_db=nan, phase_deg=nan, gain2_db=nan, phase2_deg=nan,
                             vout_pk=nan, vout2_pk=nan, trigger_timeouts=4,
                             trigger_failed=True, captures=0))
        text = tab.readout.text().replace("\u00a0", " ")
        assert "nan" not in text.lower(), text
        assert "CH1 not valid" in text and "CH2 not valid" in text
        assert "Vout – / – V pk" in text
        # one channel valid: its values stay
        tab._on_point(_point(gain2_db=-0.25, phase2_deg=1.5, vout2_pk=0.97))
        text = tab.readout.text().replace("\u00a0", " ")
        assert "CH1 +0.500 dB  -3.00°" in text and "CH2 -0.250 dB  +1.50°" in text
        assert "Vout 1.0600 / 0.9700 V pk" in text
    finally:
        tab.close()


# --------------------------------------------------------------------------- BOD10-8
def test_bod10_8_new_sweep_clears_the_nearest_point_line(app):
    tab = tiepie_gui.BodeTab()
    try:
        tab.cal.clear()
        tab.simulate.setChecked(True)
        tab.fstart.setText("100")
        tab.fstop.setText("10k")
        tab.points.setValue(3)
        tab.resize(1200, 800)
        tab.show()
        app.processEvents()
        tab.start_sweep()
        finish(app, tab)
        vb = tab.gain_plot.getPlotItem().vb
        tab._on_mouse(tab.gain_plot, vb.mapViewToScene(QPointF(math.log10(1000), 0.0)))
        assert "Nearest point" in tab.cursor_info.text()
        tab.mode.setCurrentText(tiepie_gui.MODE_STEREO)
        tab.amplitude.setValue(0.5)
        tab.start_sweep()
        try:
            assert len(tab.results) <= 1
            assert "Nearest point" not in tab.cursor_info.text()
            assert tab._hover_text == ""
        finally:
            finish(app, tab)
    finally:
        tab.close()


def test_bod10_8_cursor_values_stay_on_the_line(app):
    tab = tiepie_gui.BodeTab()
    try:
        tab.simulate.setChecked(True)
        tab.fstart.setText("100")
        tab.fstop.setText("1k")
        tab.points.setValue(2)
        tab._set_cursor_text("f1 1 kHz")
        tab._show_hover("Nearest point: 1 kHz")
        tab.start_sweep()
        try:
            assert tab.cursor_info.text() == "f1 1 kHz"
        finally:
            finish(app, tab)
    finally:
        tab.close()


# --------------------------------------------------------------------------- SH10-1
@pytest.fixture
def win(app):
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    DIALOGS.clear()
    yield w
    w.stop_all()
    w.close()
    w.deleteLater()
    app.processEvents()


def test_sh10_1_unreadable_settings_at_start_are_named_in_the_status_bar(app, win,
                                                                         tmp_path):
    path = str(tmp_path / "amp_EL84.xml")
    with open(path, "wb") as fh:
        fh.write(b"<?xml version='1.0'?>\n<HandyAudioAnalyzer><tab name='Amplifier'>")
    win.qsettings.setValue("settings_file", path)
    win.restore_last_settings()
    msg = win.statusBar().currentMessage()
    assert "amp_EL84.xml" in msg and "could not be read" in msg, msg
    assert "defaults are used" in msg
    assert "default settings" in win.windowTitle()
    assert not DIALOGS                                  # still no dialog at start-up


def test_sh10_1_readable_settings_at_start_give_no_such_message(app, win, tmp_path):
    path = str(tmp_path / "ok.xml")
    win.amp.gen_limit.setValue(1.0)
    assert win._write(path)
    win.statusBar().clearMessage()
    win.amp.gen_limit.setValue(12.0)
    win.restore_last_settings()
    assert "could not be read" not in win.statusBar().currentMessage()
    assert "ok.xml" in win.windowTitle()
    assert win.amp.gen_limit.value() == pytest.approx(1.0)


def test_sh10_1_start_up_warning_is_cleared_by_a_good_load(app, win, tmp_path):
    """Verifier issue 0: after a failed start-up restore, loading (or saving) a good file
    removes the 'defaults are used' warning, which is no longer true."""
    good = str(tmp_path / "good.xml")
    win.amp.gen_limit.setValue(1.0)
    assert win._write(good)
    bad = str(tmp_path / "amp.xml")
    with open(bad, "wb") as fh:
        fh.write(b"<?xml version='1.0'?>\n<HandyAudioAnalyzer><tab name='Amplifier'>")
    win.qsettings.setValue("settings_file", bad)
    win.restore_last_settings()
    assert "could not be read" in win.statusBar().currentMessage()
    assert win.load_settings_file(good)
    assert "could not be read" not in win.statusBar().currentMessage()
    assert "good.xml" in win.windowTitle()
    assert win.amp.gen_limit.value() == pytest.approx(1.0)


def test_sh10_1_start_up_warning_is_cleared_by_a_save(app, win, tmp_path):
    bad = str(tmp_path / "amp.xml")
    with open(bad, "wb") as fh:
        fh.write(b"not xml")
    win.qsettings.setValue("settings_file", bad)
    win.restore_last_settings()
    assert "could not be read" in win.statusBar().currentMessage()
    assert win._write(str(tmp_path / "new.xml"))
    assert "could not be read" not in win.statusBar().currentMessage()


def test_sh10_1_a_later_message_is_not_cleared_by_a_load(app, win, tmp_path):
    """Only the start-up warning is removed, not another message shown since."""
    good = str(tmp_path / "good.xml")
    assert win._write(good)
    bad = str(tmp_path / "amp.xml")
    with open(bad, "wb") as fh:
        fh.write(b"not xml")
    win.qsettings.setValue("settings_file", bad)
    win.restore_last_settings()
    win.statusBar().showMessage("Stop all: nothing was running (the generator is off).")
    assert win.load_settings_file(good)
    assert win.statusBar().currentMessage().startswith("Stop all")


def test_sh10_1_open_settings_still_shows_the_dialog(app, win, tmp_path):
    path = str(tmp_path / "bad.xml")
    with open(path, "wb") as fh:
        fh.write(b"not xml")
    assert win.load_settings_file(path) is False
    assert len(DIALOGS) == 1 and "bad.xml" in DIALOGS[0][2]


def test_readout_sits_under_the_plots_in_one_row(app):
    """The last point's values are one row under the plots (below the nearest-point line),
    not a column in the left panel; the point's warnings right after the frequency (review
    UI18-1), the whole row in the tooltip."""
    tab = tiepie_gui.BodeTab()
    try:
        assert tab.readout.parentWidget() is tab.cursor_info.parentWidget()   # right side
        h = tab.readout.height()
        tab._cfg = SimpleNamespace(simulate=True, mode="transfer")
        tab._on_point(_point())
        first, *rest = tab.readout.text().split("\n")
        assert first.startswith("Last point:") and not rest
        assert "gain\u00a0+0.500\u00a0dB" in first and "range\u00a02\u00a0/\u00a02\u00a0V" in first
        tab._on_point(_point(clip_ch1=True))
        text = tab.readout.text()
        assert "\n" not in text
        assert text.index("⚠ clipped: CH1") < text.index("gain")
        assert "⚠ clipped: CH1" in tab.readout.toolTip()
        assert tab.readout.height() == h                  # fixed: the plots keep their height
    finally:
        tab.close()
