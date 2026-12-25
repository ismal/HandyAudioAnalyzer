"""Second review, FFT / hum / IMD findings (FFT-1, FFT-2, HUM-1, IMD-1, IMD-2, IMD-3).
Simulation only: nothing here opens the HS3. Run: python -m pytest -q tests diana/tests"""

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
import hum_analysis as ha  # noqa: E402
import imd_analysis as ia  # noqa: E402
import thd_analysis as ta  # noqa: E402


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


# --------------------------------------------------------------------------- FFT-1
def test_fft_mains_with_no_harmonic_in_band():
    """A 15 kHz tone with a 20 kHz bandwidth has no harmonic in the band: the mains search
    used to read the harmonic loop's leftover rel_sigma and crash (UnboundLocalError)."""
    fs, n = 195312.5, 65536
    t = np.arange(n) / fs
    rng = np.random.default_rng(3)
    x = (math.sqrt(2) * np.sin(2 * np.pi * 15003.7 * t) + 50e-6 * rng.standard_normal(n)
         + math.sqrt(2) * 2e-3 * np.sin(2 * np.pi * 100.02 * t))      # hum at 2 x 50 Hz
    r = ta.analyze(x, fs, bandwidth=20000, f_low=20, mains=50.0)
    assert math.isnan(r.thd_ratio)
    assert r.mains_found and r.mains == pytest.approx(50.01, abs=0.02)
    r0 = ta.analyze(x, fs, bandwidth=20000, f_low=20)
    assert r0.thdn_ratio == pytest.approx(r.thdn_ratio)


def test_fft_mains_scatter_is_a_full_lobe(monkeypatch):
    """The mains lines get the scatter of a full lobe, not that of the last harmonic (which
    may be a lobe cut at Nyquist)."""
    seen = []
    orig = ta._mains_lines

    def spy(*a, **k):
        seen.append(a[8])
        return orig(*a, **k)

    monkeypatch.setattr(ta, "_mains_lines", spy)
    fs, n = 97656.25, 32768
    L = ta.lobe_halfwidth("bh7") + 1
    f0 = (n // 2 - 5) * fs / n / 5         # H5 5 bins below Nyquist: its lobe is cut there
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f0 * t) + 1e-3 * np.sin(2 * np.pi * 5 * f0 * t) \
        + 1e-5 * np.random.default_rng(1).standard_normal(n)
    r = ta.analyze(x, fs, mains=50.0)
    assert r.harmonics[3].available and not r.harmonics[4].available      # H5 last, cut
    full = ta.lobe_rel_sigma("bh7", n, 2 * L + 1, 1)
    assert ta.lobe_rel_sigma("bh7", n, L + 6, 1) > 1.05 * full
    assert seen and seen[0] == pytest.approx(full)


def test_fft_tab_15k_with_20k_bandwidth(app):
    import thd_tab
    tab = thd_tab.ThdTab()
    tab.simulate.setChecked(True)
    tab.freq.setText("15k")
    tab.bandwidth.setText("20k")
    tab.start(False)
    _wait(app, tab._running)
    assert not app.msgs, app.msgs
    assert "Error" not in tab.status.text()
    assert math.isnan(tab.last["chans"][0]["res"].thd_ratio)


# --------------------------------------------------------------------------- FFT-2
def test_fft_tab_generator_minimum_is_1_hz(app):
    import thd_tab
    tab = thd_tab.ThdTab()
    tab.source.setCurrentIndex(0)
    tab.band_low.setText("")                 # the 20 Hz edge would refuse these anyway
    for f in ("0.1", "0.5"):
        tab.freq.setText(f)
        with pytest.raises(ValueError, match="between 1 Hz and 2 MHz"):
            tab._read_settings(False)
    tab.freq.setText("1")
    tab._read_settings(False)


# --------------------------------------------------------------------------- HUM-1
@pytest.mark.parametrize("kind", ["zeros", "quantised"])
def test_hum_flat_or_quantised_record(kind):
    """Lobes and neighbours of exactly zero power: the mains search took a NaN centroid
    with infinite SNR as found, and lobe_at(NaN) raised ValueError."""
    n = 131072
    if kind == "zeros":
        x = np.zeros(n)
    else:                                    # 0.09 LSB of noise: a few ±1 LSB samples
        x = np.round(0.09 * np.random.default_rng(2).standard_normal(n)) * 1e-3
    r = ha.analyze([x, x], 195312.5)
    assert not r.mains_found and r.mains == 50.0
    for v in (r.hum_rms, r.noise_rms, r.total_rms, r.a_rms):
        assert math.isfinite(v)
    assert r.hum_rms == 0.0 and not any(ln.present for ln in r.lines)


def test_hum_still_found_on_a_normal_record():
    fs, n = 195312.5, 524288
    x = ha.synth(fs, n, mains=50.03, rng=np.random.default_rng(5))
    r = ha.analyze([x], fs)
    assert r.mains_found and r.mains == pytest.approx(50.03, abs=0.01)


def test_hum_floor_at_finest_resolution(app):
    """Simulate, 0.37 Hz resolution, instrument floor: used to fail on the ±8 V range."""
    import hum_tab
    tab = hum_tab.HumTab()
    tab.simulate.setChecked(True)
    tab.n_avg.setValue(1)
    tab.resolution.setCurrentIndex(2)
    tab.start(False, floor=True)
    _wait(app, tab._running, timeout=300)
    assert not app.msgs, app.msgs
    assert tab.status.text() == "Instrument floor stored"


# --------------------------------------------------------------------------- IMD-1
def _smpte_with_upper_limits():
    comps = ia.components("smpte", 60.0, 7000.0)
    labs = [c[0] for c in comps]
    v = {lab: 1e-9 for lab in labs}
    v["f1"], v["f2"] = 4.0, 1.0
    v["f2−f1"] = v["f2+f1"] = 0.00105                    # d2 = 0.21 %, measured
    mean = np.array([v[lab] for lab in labs])
    se = np.full(len(labs), 1e-9)
    for i, lab in enumerate(labs):                        # d3 … d5 in the noise
        if lab.startswith("f2") and "·f1" in lab:
            se[i] = 3e-5
    return comps, mean, se


def test_imd_total_with_upper_limit_orders_is_an_upper_limit():
    comps, mean, se = _smpte_with_upper_limits()
    mags, ok = ia.magnitudes(mean, se)
    r = ia.results("smpte", comps, mags, ok)
    assert r["d2"] == (pytest.approx(0.0021), True)
    assert not any(r[k][1] for k in ("d3", "d4", "d5"))
    # the sums hold the upper limits of d3 … d5: they are upper limits themselves
    assert not r["total"][1] and not r["arith"][1]
    assert r["arith"][0] == pytest.approx(0.0021 + 3 * 0.00018)
    # every order measured: the sums are measured
    mags2, ok2 = ia.magnitudes(mean, np.full(len(mean), 1e-12))
    r2 = ia.results("smpte", comps, mags2, ok2)
    assert r2["total"][1] and r2["arith"][1]


def test_ccif_total_with_an_upper_limit_is_an_upper_limit():
    comps = ia.components("ccif", 19000.0, 20000.0)
    labs = [c[0] for c in comps]
    mean = np.array([0.5, 0.5] + [1e-3] * (len(labs) - 2))
    se = np.full(len(labs), 1e-6)
    se[labs.index("3f1−2f2")] = 1e-3                     # d5 in the noise
    mags, ok = ia.magnitudes(mean, se)
    r = ia.results("ccif", comps, mags, ok)
    assert r["d2"][1] and r["d3"][1] and not r["d5"][1]
    assert not r["total"][1]
    se[labs.index("3f1−2f2")] = 1e-6
    mags, ok = ia.magnitudes(mean, se)
    assert ia.results("ccif", comps, mags, ok)["total"][1]


def test_imd_tab_shows_and_exports_the_total_as_upper_limit(app, monkeypatch, tmp_path):
    """Reference mode, an amplifier with pure 2nd-order distortion: only d2 is real; the
    table shows the total and the arithmetic sum with '<', the CSV says 'upper limit'."""
    import imd_tab
    from PySide6.QtWidgets import QFileDialog

    def amp(x, ch):
        y = 20.0 * x
        return y + 0.004 * y * y / 12.0

    monkeypatch.setattr(imd_tab.SimImd, "amplifier", staticmethod(amp))
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.mode.setCurrentIndex(1)                           # reference
    tab.power.setValue(1.0)
    tab.averages.setValue(4)
    tab.start()
    _wait(app, tab.is_running)
    res = tab.last["chans"][1]["res"]
    assert res["d2"][1]
    assert not all(res[k][1] for k in ("d3", "d4", "d5"))
    assert not res["total"][1] and not res["arith"][1]
    rows = {tab.table.item(i, 0).text(): tab.table.item(i, 1).text()
            for i in range(tab.table.rowCount()) if tab.table.item(i, 0)}
    assert rows["Total (rms)"].startswith("< ")
    assert rows["Arithmetic sum"].startswith("< ")
    assert not rows["d2  f2 ± f1"].startswith("<")
    # tone rows: the unit with the value, not in the row label
    tones = {k: v for k, v in rows.items() if k.startswith(("f1 = ", "f2 = "))}
    assert len(tones) == 2
    assert all(k.endswith(" Hz") and v.endswith(" V pk") for k, v in tones.items()), tones
    path = str(tmp_path / "imd.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (path, "")))
    tab.save_csv()
    with open(path, encoding="utf-8") as fh:
        lines = list(csv.reader(fh))
    total = [ln for ln in lines if len(ln) == 6 and ln[0] == "output CH2" and ln[1] == "total"]
    assert total and total[0][4:] == ["upper limit", "no"]      # (the input did not clip)


# --------------------------------------------------------------------------- IMD-2
def test_imd_hs3_setup_failure_releases_the_instrument(monkeypatch):
    """A driver write after the device is open fails: the half-built ImdHS3 closes itself
    (the worker never gets it to close). No hardware: bode_hs3.HS3.__init__ is faked."""
    import bode_hs3
    import imd_tab

    class Gen:
        def __setattr__(self, k, v):
            if k == "frequency_mode":
                raise RuntimeError("driver refuses")
            object.__setattr__(self, k, v)

        def stop(self):
            pass

    def fake_init(self, resolution=12, probe=True):
        self.lt = SimpleNamespace(ST_ARBITRARY=1, FM_SAMPLERATE=2)
        self.gen, self.scp, self.serial = Gen(), SimpleNamespace(is_running=False), None

    closed = []
    monkeypatch.setattr(bode_hs3.HS3, "__init__", fake_init)
    monkeypatch.setattr(bode_hs3.HS3, "close", lambda self: closed.append(self.gen))
    with pytest.raises(RuntimeError, match="driver refuses"):
        imd_tab.ImdHS3()
    assert len(closed) == 1 and isinstance(closed[0], Gen)


# --------------------------------------------------------------------------- IMD-3
def test_ccif_d2_marked_on_the_full_plot(app):
    import imd_tab
    tab = imd_tab.ImdTab()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("ccif"))
    tab.power.setValue(0.1)
    tab.averages.setValue(2)
    tab.start()
    _wait(app, tab.is_running)
    r = tab.last
    f21 = r["f2"] - r["f1"]
    for ch in (0, 1):
        x, y = tab.fmarks[ch].getData()
        assert len(x) == 1 and 10 ** x[0] == pytest.approx(f21)
        assert y[0] == pytest.approx(ia.db(r["chans"][ch]["mags"][2] / r["chans"][ch]["ref_amp"]))
        zx = tab.marks[ch].getData()[0]
        assert len(zx) == 4 and all(abs(f - f21) > 1 for f in zx)      # zoom unchanged


def test_imd_noise_products_rarely_read_measured():
    """F(2, 2(n-1)) threshold: ~0.135 % of pure-noise products measured (3 SE gave 1.6 % at 4)."""
    rng = np.random.default_rng(12)
    for n in (2, 4, 8):
        z = rng.normal(size=(200_000, n)) + 1j * rng.normal(size=(200_000, n))
        m = z.mean(axis=1)
        se = np.sqrt(np.sum(np.abs(z - m[:, None]) ** 2, axis=1) / (n - 1) / n)
        _, ok = ia.magnitudes(m, se, n)
        assert 0.0007 < ok.mean() < 0.0025, (n, ok.mean())
