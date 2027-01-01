"""Tenth review fixes, IMD tab:
HIS10-2  the captured output peak (the tones together, as an equivalent sine) is compared
         with Max. output power: with more gain at f1 than at f2 the drive is held where the
         peak reaches it, and a peak that stays above it stops the run; flat and compressing
         amplifiers at the target power are not touched.
HIS10-3  a channel without signal (stereo) reads "no signal", stays out of the sweep's stop
         test and gives "Hardly any signal at CHn"; a dead CH1 in Reference mode stops.
DSP10-2  DIN's f1 (and CCIF's difference tone) clear of the 50 Hz mains harmonics.
HIS10-9  a previous worker's queued signals do not touch a new run (AMP9-7's pattern).
Simulation / synthetic data / fake workers only: nothing here opens the HS3, writes into
Documents or the registry.
"""
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
QtCore = pytest.importorskip("PySide6.QtCore")

import imd_analysis as ia  # noqa: E402
import imd_tab  # noqa: E402
import settings_store  # noqa: E402

BIN = imd_tab.FS / imd_tab.N_REC            # 0.745 Hz
LOAD = 8.0


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))


def wait_until(app, cond, timeout=30.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond()


def pump(app, seconds, cond=None):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents()
        if cond is not None and cond():
            return True
        time.sleep(0.005)
    app.processEvents()
    return cond() if cond is not None else True


def fast_time(monkeypatch):
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime,
                            monotonic=time.monotonic)
    monkeypatch.setattr(imd_tab, "time", clock)


class FakeSetup:
    def __init__(self, limit=12.0, max_power=100.0, load=LOAD, mains=50.0):
        self.limit, self.max_power, self.load, self.mains = limit, max_power, load, mains

    def gen_limit_vpk(self):
        return self.limit

    def load_ohm(self):
        return self.load

    def max_power_w(self):
        return self.max_power

    def mains_hz(self):
        return self.mains


def _cfg(**kw):
    c = dict(run=1, method="smpte", reference=False, power=0.1, max_power=15.0, load=LOAD,
             gen_limit=12.0, averages=2, repeat=False, sweep=False, levels=None,
             mains=50.0, simulate=True)
    c.update(kw)
    if c["levels"] is None:
        c["levels"] = [c["power"]]
    return SimpleNamespace(**c)


def _run_worker(cfg):
    w = imd_tab.ImdWorker(cfg)
    out = dict(res=[], lv=[], st=[], failed=[], w=w)
    w.result.connect(out["res"].append)
    w.level.connect(lambda a, g, p: out["lv"].append((a, g, p)))
    w.status.connect(out["st"].append)
    w.failed.connect(out["failed"].append)
    w.run()
    return out


def _sim(monkeypatch, amplifier=None, lf_boost=1.0, boost_only_long=False, post=None):
    """SimImd with another amplifier: `amplifier(x, ch)`, an extra gain below 1 kHz
    (lf_boost; with boost_only_long only in the long, averaged captures) and a function
    post(ch_outputs, n) applied to what the scope reads."""
    base = imd_tab.SimImd

    class Sim(base):
        def load(self, buf):
            super().load(buf)
            spec = np.fft.rfft(np.asarray(buf, float))
            f = np.fft.rfftfreq(len(buf), 1 / self.fa)
            spec[f < 1000.0] *= lf_boost
            self.boosted = np.fft.irfft(spec, len(buf))
            self.flat = np.asarray(buf, float)

        def acquire(self, fs, n):
            self.buf = (self.boosted if (not boost_only_long or n == imd_tab.N_REC)
                        else self.flat)
            fs, a, b = super().acquire(fs, n)
            if post is not None:
                a, b = post([a, b], n)
            return fs, a, b

    if amplifier is not None:
        Sim.amplifier = staticmethod(amplifier)
    monkeypatch.setattr(imd_tab, "SimImd", Sim)
    return Sim


def _linear(gain=20.0, gain2=None):
    return lambda x, ch: (gain if ch == 0 or gain2 is None else gain2) * x


def _peak_w(r, ch):
    """The output's two-tone peak (|V(f1)| + |V(f2)|) as an equivalent-sine power."""
    m = r["chans"][ch]["raw_mean"]
    return (abs(m[0]) + abs(m[1])) ** 2 / 2 / LOAD


# --------------------------------------------------------------------------- HIS10-2
def test_his10_2_peak_equivalent_of_a_flat_two_tone_is_the_level():
    """A flat amplifier: |V(f1)| + |V(f2)| is the gain × the generator peak, the level the
    tab sets; multitone: the tones' rms × crest is the same."""
    _, _, _, ratio = ia.METHODS["smpte"]
    buf, a1, a2 = ia.two_tone_buffer(5, 117, ratio, 4096)
    assert ia.peak_equivalent([3.0 * a1, 3.0 * a2]) == pytest.approx(3.0)
    counts = ia.multitone_plan(imd_tab.FA, imd_tab.N_BUF)
    _, a_tone, crest = ia.multitone_buffer(counts, imd_tab.N_BUF)
    assert ia.peak_equivalent([2.0 * a_tone] * len(counts), crest) == pytest.approx(2.0)


@pytest.mark.parametrize("method", ["smpte", "din"])
def test_his10_2_more_gain_at_f1_is_held_at_max_output_power(monkeypatch, method):
    """The reviewer's case: +6 dB at f1, target = Max. output power = 1.5 W. The output
    peaked at 4.86 W equivalent sine (3.2 ×) and the run ended 'Done' at '1.5 W'."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _linear(), lf_boost=2.0)
    out = _run_worker(_cfg(method=method, power=1.5, max_power=1.5, averages=2))
    assert not out["failed"], out["failed"]
    r = out["res"][-1]
    peak = _peak_w(r, 0)
    assert peak <= 1.5 * 1.05, peak                    # was 4.86 W
    assert peak == pytest.approx(1.5, rel=0.05)
    pt = r["point"]
    assert pt["power_capped"] and not pt["at_limit"], pt
    assert pt["p_peak"][0] == pytest.approx(peak, rel=0.05)
    assert out["lv"][-1][2] < 0.6                       # the level label: f2's, held back


def test_his10_2_peak_checked_on_every_capture(monkeypatch):
    """The gain captures see a flat amplifier; the averaged captures see +6 dB at f1 (a
    control turned meanwhile): the capture's peak is compared with Max. output power and
    the result is measured again at a lower drive."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _linear(), lf_boost=2.0, boost_only_long=True)
    out = _run_worker(_cfg(power=1.5, max_power=1.5, averages=2))
    assert not out["failed"], out["failed"]
    r = out["res"][-1]
    assert _peak_w(r, 0) <= 1.5 * imd_tab.POWER_MARGIN, _peak_w(r, 0)
    assert r["point"]["power_capped"]


def test_his10_2_peak_that_stays_above_stops_the_run(monkeypatch):
    """An output that does not follow the drive (11 V pk two-tone whatever the generator):
    re-levelled POWER_TRIES times, then the run stops with the reason."""
    fast_time(monkeypatch)

    def post(outs, n):
        if n != imd_tab.N_REC:
            return outs
        t = np.arange(n) / imd_tab.FS
        y = 8.8 * np.cos(2 * np.pi * 59.6 * t) + 2.2 * np.cos(2 * np.pi * 6997.6 * t)
        return [y, y]

    _sim(monkeypatch, _linear(), post=post)
    out = _run_worker(_cfg(power=1.0, max_power=1.0, averages=2))
    assert out["failed"], out["st"]
    assert "above the max. output power" in out["failed"][0], out["failed"]
    assert not out["res"]


@pytest.mark.parametrize("method", ["smpte", "din", "ccif", "multitone"])
def test_his10_2_flat_amplifier_at_max_power_is_not_held(monkeypatch, method):
    """A linear flat amplifier at target = Max. output power: the tones together peak at
    exactly the target (the two-tone peak is the sum of the tones), nothing is held."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _linear())
    out = _run_worker(_cfg(method=method, power=3.0, max_power=3.0, averages=2))
    assert not out["failed"], out["failed"]
    pt = out["res"][-1]["point"]
    assert not pt["power_capped"] and not pt["at_limit"], pt
    assert out["lv"][-1][2] == pytest.approx(3.0, rel=0.01)
    assert out["st"][-1] == "Done"


@pytest.mark.parametrize("method", ["smpte", "ccif"])
def test_his10_2_compressing_amplifier_at_max_power_is_not_held(monkeypatch, method):
    """The simulated tube amplifier (soft clipping at about 9 W) at 5 W and 7 W = Max.
    output power: compression lowers f2 more than the peak, but well within the margin."""
    fast_time(monkeypatch)
    for p in (5.0, 7.0):
        out = _run_worker(_cfg(method=method, power=p, max_power=p, averages=2))
        assert not out["failed"], out["failed"]
        pt = out["res"][-1]["point"]
        assert not pt["power_capped"], (p, pt)


def test_his10_2_tab_warns_power_limit(app, monkeypatch):
    """The tab ends with the power-limit warning (not 'generator limit'), so a sequence
    marks the step 'check'."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _linear(), lf_boost=2.0)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup(max_power=1.5)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.mode.setCurrentIndex(0)
    tab.power.setValue(1.5)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running())
    pump(app, 0.1)
    st = tab.status.text()
    assert tab.last is not None, st
    assert "⚠ power limit" in st and "generator limit" not in st, st
    tab.close()


def test_his10_2_power_limit_names_the_cause_neutrally(app, monkeypatch):
    """Verifier of HIS10-2: the simulated amplifier (flat, soft clipping at about 9 W) at
    target = Max. output power = 8 W: compression near clipping, not a gain difference
    between the tones, holds the level. The warning must not claim 'the gain differs'. Since
    SH24-2 the climb ends where the output stops following, before the peak cap."""
    fast_time(monkeypatch)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup(max_power=8.0)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.mode.setCurrentIndex(0)
    tab.power.setValue(8.0)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running(), timeout=60.0)
    pump(app, 0.1)
    st = tab.status.text()
    assert tab.last is not None, st
    assert tab.last["point"]["compressed"], st
    assert "⚠ the amplifier compresses" in st and "generator limit" not in st, st
    assert "gain differs" not in st, st
    tab.close()


def _status_history(app, monkeypatch, max_power, gen_limit, power=8.0):
    fast_time(monkeypatch)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup(max_power=max_power, limit=gen_limit)
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.mode.setCurrentIndex(0)
    tab.power.setValue(power)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    hist = []
    orig = tab.status.setText
    monkeypatch.setattr(tab.status, "setText", lambda t: (hist.append(t), orig(t)))
    tab.start()
    assert wait_until(app, lambda: not tab.is_running(), timeout=60.0)
    pump(app, 0.1)
    return tab, hist


def test_his10_2_measuring_status_names_the_power_limit(app, monkeypatch):
    """Verifier of HIS10-2: while a run held by the peak cap measured (1.3 of 12 V pk), the
    status read 'Generator limit: 6.66 W instead of 8 W. Measuring…'. It now names the
    power limit or (SH24-2) the amplifier, and never the generator limit."""
    tab, hist = _status_history(app, monkeypatch, max_power=8.0, gen_limit=12.0)
    assert tab.last["point"]["power_capped"] or tab.last["point"]["compressed"], hist
    assert tab.level[0] < 0.5 * 12.0
    measuring = [t for t in hist if t.endswith("Measuring…") and " instead of " in t]
    assert measuring, hist
    assert all(t.startswith(("Power limit: the tones together peak at the max. output "
                             "power", "The amplifier compresses: ")) for t in measuring), measuring
    assert not any("enerator limit" in t for t in hist), hist
    tab.close()


def test_his10_2_measuring_status_keeps_the_generator_limit(app, monkeypatch):
    """The real generator-limit case still reads 'Generator limit … Measuring…' (a low
    generator limit, Max. output power far above the target)."""
    tab, hist = _status_history(app, monkeypatch, max_power=100.0, gen_limit=0.3)
    assert not tab.last["point"]["power_capped"], hist
    measuring = [t for t in hist if t.endswith("Measuring…") and " instead of " in t]
    assert measuring, hist
    assert all(t.startswith("Generator limit: ") for t in measuring), measuring
    assert not any("Power limit" in t for t in hist), hist
    assert "⚠ generator limit" in hist[-1], hist[-1]
    tab.close()


def test_his10_2_sweep_ends_at_the_power_limit(monkeypatch):
    """A sweep with +6 dB at f1 ends once the tones together reach Max. output power,
    instead of driving the peak to 3 × it at the next levels."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _linear(), lf_boost=2.0)
    out = _run_worker(_cfg(power=0.1, max_power=1.5, sweep=True,
                           levels=[0.1, 0.4, 1.0, 1.5]))
    assert not out["failed"], out["failed"]
    assert all(_peak_w(r, 0) <= 1.5 * imd_tab.POWER_MARGIN for r in out["res"])
    assert "power limit" in out["st"][-1], out["st"][-1]
    assert "gain differs" not in out["st"][-1], out["st"][-1]
    assert out["res"][-1]["point"]["power_capped"]


# --------------------------------------------------------------------------- HIS10-3
def _dead_ch2(x, ch):
    return 20.0 * x if ch == 0 else 0.0 * x


def test_his10_3_stereo_dead_channel_reads_no_signal(app, monkeypatch):
    """Right output lead off: CH2 read '< 1113 %' and the run 'Done'. Now it is flagged,
    the table says 'no signal', and the status names the channel."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _dead_ch2)
    tab = imd_tab.ImdTab()
    tab.setup = FakeSetup()
    tab.update_from_setup()
    tab.simulate.setChecked(True)
    tab.method.setCurrentIndex(imd_tab.METHOD_KEYS.index("smpte"))
    tab.mode.setCurrentIndex(0)
    tab.power.setValue(1.0)
    tab.averages.setValue(2)
    tab.repeat.setChecked(False)
    tab.sweep.setChecked(False)
    tab.start()
    assert wait_until(app, lambda: not tab.is_running())
    pump(app, 0.1)
    st = tab.status.text()
    assert tab.last is not None, st
    assert tab.last["dead"] == [1]
    assert "Hardly any signal at CH2" in st and "⚠" in st, st
    assert "1 W equivalent sine" in st, st                 # the detail line is kept
    col2 = [tab.table.item(i, 2).text() for i in range(tab.table.rowCount())
            if tab.table.item(i, 2) is not None]
    assert "no signal" in col2, col2
    col1 = [tab.table.item(i, 1).text() for i in range(tab.table.rowCount())
            if tab.table.item(i, 1) is not None]
    assert "no signal" not in col1
    import sequence_tab
    assert not sequence_tab.step_ok(st)
    tab.close()


def test_his10_3_sweep_not_ended_by_a_dead_channel(monkeypatch):
    """A power sweep ended at its first level 'past clipping' on CH2's noise. It now runs
    on CH1 and names CH2."""
    fast_time(monkeypatch)
    _sim(monkeypatch, _dead_ch2)
    out = _run_worker(_cfg(power=0.1, max_power=100.0, sweep=True,
                           levels=[0.1, 0.3, 1.0]))
    assert not out["failed"], out["failed"]
    assert len(out["res"]) == 3, out["st"]
    assert all(r["point"]["dead"] == [1] for r in out["res"])
    assert "past clipping" not in out["st"][-1]
    assert "Hardly any signal at CH2" in out["st"][-1], out["st"][-1]


@pytest.mark.parametrize("method", ["ccif", "multitone"])
def test_his10_3_dead_channel_other_methods(monkeypatch, method):
    fast_time(monkeypatch)
    _sim(monkeypatch, _dead_ch2)
    out = _run_worker(_cfg(method=method, power=0.5))
    assert not out["failed"], out["failed"]
    assert out["res"][-1]["dead"] == [1]
    assert "Hardly any signal at CH2" in out["st"][-1]


def _ch1_off(outs, n):
    rng = np.random.default_rng()
    return [rng.normal(0, 0.3e-3, n), outs[1]]


def test_his10_3_reference_dead_ch1_stops(monkeypatch):
    """Reference mode, CH1 (generator) lead off: the gain was CH2 ÷ noise (65 000) and the
    result labelled 1 W. Now the run stops before driving anything."""
    fast_time(monkeypatch)
    _sim(monkeypatch, post=_ch1_off)
    out = _run_worker(_cfg(reference=True, power=1.0))
    assert out["failed"] and "Hardly any signal at CH1" in out["failed"][0], out
    assert not out["res"] and not out["lv"]


def test_his10_3_reference_ch1_lost_during_the_run_stops(monkeypatch):
    """The CH1 lead comes off during the averaged captures: no result from CH2 ÷ noise."""
    fast_time(monkeypatch)
    _sim(monkeypatch, post=lambda outs, n: _ch1_off(outs, n) if n == imd_tab.N_REC else outs)
    out = _run_worker(_cfg(reference=True, power=1.0))
    assert out["failed"] and "Hardly any signal at CH1" in out["failed"][0], out
    assert not out["res"]


@pytest.mark.parametrize("amp", [
    _linear(20.0, 0.6),          # right channel 30 dB quieter, but alive
    _linear(0.15),               # a low-gain device (both channels)
])
def test_his10_3_valid_quiet_channels_are_not_flagged(monkeypatch, amp):
    fast_time(monkeypatch)
    _sim(monkeypatch, amp)
    out = _run_worker(_cfg(power=0.001))
    assert not out["failed"], out["failed"]
    assert out["res"][-1]["dead"] == []
    assert out["st"][-1] == "Done"


def test_his10_3_reference_and_clipping_are_not_flagged(monkeypatch):
    """Reference mode with CH1 on the generator, and a sweep into clipping (f2 crushed):
    no channel is called dead."""
    fast_time(monkeypatch)
    out = _run_worker(_cfg(reference=True, power=1.0))
    assert not out["failed"], out["failed"]
    assert out["res"][-1]["dead"] == []
    out = _run_worker(_cfg(power=1.0, max_power=100.0, sweep=True,
                           levels=[1.0, 4.0, 10.0, 20.0]))
    assert not out["failed"], out["failed"]
    assert all(r["dead"] == [] for r in out["res"]), [r["dead"] for r in out["res"]]


# --------------------------------------------------------------------------- DSP10-2
def _gap(f, mains, orders=4):
    return min(abs(n * f - mains * round(n * f / mains)) for n in range(1, orders + 1))


def test_dsp10_2_din_f1_clear_of_50hz_mains():
    old = ia.plan(250.0, 8000.0, imd_tab.FA, imd_tab.N_BUF)
    c1, c2, f1, f2 = ia.plan(250.0, 8000.0, imd_tab.FA, imd_tab.N_BUF, mains=50.0)
    assert _gap(old[2], 50.0) < 1 * BIN                     # 250.34 Hz: 0.45 bin
    assert _gap(f1, 50.0) >= 6 * BIN, f1
    assert f1 == pytest.approx(214.577, abs=1e-3)           # the nearest count that clears
    assert (c2, f2) == (old[1], old[3])                      # f2 unchanged: 7998.94 Hz
    # 60 Hz mains: DIN is clear as it is (10.3 Hz)
    assert ia.plan(250.0, 8000.0, imd_tab.FA, imd_tab.N_BUF, mains=60.0) == old


def test_dsp10_2_ccif_difference_tone_clear_of_50hz_mains():
    old = ia.plan(19000.0, 20000.0, imd_tab.FA, imd_tab.N_BUF)
    c1, c2, f1, f2 = ia.plan(19000.0, 20000.0, imd_tab.FA, imd_tab.N_BUF, mains=50.0)
    assert _gap(old[3] - old[2], 50.0, 2) < 2 * BIN          # 1001.36 Hz: 1.8 bins
    assert _gap(f2 - f1, 50.0, 2) >= 6 * BIN, f2 - f1
    assert (c1, f1) == (old[0], old[2])                      # f1 unchanged
    assert f2 == pytest.approx(19991.398, abs=1e-3)
    assert ia.plan(19000.0, 20000.0, imd_tab.FA, imd_tab.N_BUF, mains=60.0) == old


def test_dsp10_2_smpte_unchanged():
    assert ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF, mains=50.0)[2] == pytest.approx(
        59.605, abs=1e-3)
    assert ia.plan(60.0, 7000.0, imd_tab.FA, imd_tab.N_BUF, mains=60.0)[2] == pytest.approx(
        71.526, abs=1e-3)
    for key in ("smpte", "din", "ccif"):
        _, f1, f2, _ = ia.METHODS[key]
        assert ia.plan(f1, f2, imd_tab.FA, imd_tab.N_BUF, mains=None) == ia.plan(
            f1, f2, imd_tab.FA, imd_tab.N_BUF), key


def _figures(method, f1, f2, ratio, hum, captures=8, seed=3):
    """Averaged figures of a distortion-free amplifier with hum lines (not locked to the
    tones, random phase per capture), through the tab's chain."""
    fs, n = imd_tab.FS, imd_tab.N_REC
    t = np.arange(n) / fs
    w = ia.bh4(n)
    rng = np.random.default_rng(seed)
    comps = ia.components(method, f1, f2)
    freqs = [a * f1 + b * f2 for _, a, b in comps]
    caps = []
    for _ in range(captures):
        p1, p2 = rng.uniform(0, 2 * np.pi, 2)
        x = ratio * 2.0 * np.cos(2 * np.pi * f1 * t + p1) + 2.0 * np.cos(2 * np.pi * f2 * t + p2)
        for fh, ah in hum:
            x = x + ah * np.cos(2 * np.pi * fh * t + rng.uniform(0, 2 * np.pi))
        caps.append(ia.phasors(x, fs, freqs, w))
    m, se = ia.average(ia.align(caps, comps))
    mags, ok = ia.magnitudes(m, se, captures)
    return ia.results(method, comps, mags, ok)


def test_dsp10_2_din_hum_stays_out_of_the_products():
    """1 mV of hum at 250 / 500 / 750 Hz and 0.5 mV supply sidebands at f2 ± 250 Hz: at
    f1 = 250.34 Hz 2·f1, 3·f1 and d2 read about 0.01 % / 0.05 %; at 214.58 Hz nothing."""
    _, _, f1o, f2o = ia.plan(250.0, 8000.0, imd_tab.FA, imd_tab.N_BUF)
    _, _, f1, f2 = ia.plan(250.0, 8000.0, imd_tab.FA, imd_tab.N_BUF, mains=50.0)
    hum = [(250.0, 1e-3), (500.0, 1e-3), (750.0, 1e-3), (f2o - 250.0, 0.5e-3),
           (f2o + 250.0, 0.5e-3)]
    old, new = _figures("din", f1o, f2o, 4.0, hum), _figures("din", f1, f2, 4.0, hum)
    assert old["2f1"][0] > 3e-5 and old["d2"][0] > 2e-4, (old["2f1"], old["d2"])
    for key in ("d2", "d3", "total", "2f1", "3f1"):
        assert new[key][0] < 0.1 * old[key][0] or new[key][0] < 5e-6, (key, new[key], old[key])
    assert new["2f1"][0] < 1e-6 and new["d2"][0] < 1e-5, (new["2f1"], new["d2"])


def test_dsp10_2_ccif_hum_stays_out_of_the_difference_tone():
    """1 mV of hum at 1 kHz (20 × 50 Hz) sat 1.36 Hz from the 1001.36 Hz d2 product."""
    _, _, f1o, f2o = ia.plan(19000.0, 20000.0, imd_tab.FA, imd_tab.N_BUF)
    _, _, f1, f2 = ia.plan(19000.0, 20000.0, imd_tab.FA, imd_tab.N_BUF, mains=50.0)
    hum = [(1000.0, 1e-3), (2000.0, 0.5e-3)]
    old, new = _figures("ccif", f1o, f2o, 1.0, hum), _figures("ccif", f1, f2, 1.0, hum)
    assert old["d2"][0] > 5e-5, old["d2"]
    assert new["d2"][0] < 0.05 * old["d2"][0], (new["d2"], old["d2"])


@pytest.mark.parametrize("method,f1_want,f2_want", [
    ("din", 214.577, 7998.943), ("ccif", 19001.961, 19991.398)])
def test_dsp10_2_worker_plays_the_cleared_tones(monkeypatch, method, f1_want, f2_want):
    fast_time(monkeypatch)
    out = _run_worker(_cfg(method=method, power=0.1, mains=50.0))
    assert not out["failed"], out["failed"]
    r = out["res"][-1]
    assert r["f1"] == pytest.approx(f1_want, abs=1e-3)
    assert r["f2"] == pytest.approx(f2_want, abs=1e-3)


# --------------------------------------------------------------------------- HIS10-9
def test_his10_9_previous_workers_signals_do_not_touch_a_new_run(app, monkeypatch):
    """The previous run's `finished` (and its last status, progress and error), still
    queued when Start made a new worker, released the new run's HS3 guard, enabled its
    controls and overwrote its status. They must be dropped. Fake workers: nothing is
    opened."""
    from PySide6.QtCore import QThread, Signal
    from scope_tab import DeviceGuard
    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical",
                        staticmethod(lambda *a, **k: errors.append(a[2])))
    gate = threading.Event()

    class FakeWorker(QThread):
        level = Signal(float, float, float)
        held = Signal(bool)
        result = Signal(object)
        progress = Signal(int, int)
        status = Signal(str)
        failed = Signal(str)
        made = []

        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.first = not FakeWorker.made
            FakeWorker.made.append(self)

        def stop(self):
            gate.set()

        def set_gen_limit(self, *a):
            pass

        def set_limits(self, **k):
            pass

        def run(self):
            if self.first:
                self.status.emit("old run done")
                self.progress.emit(7, 9)
                self.failed.emit("old run failed")
            else:
                gate.wait(10)
                self.status.emit("new run done")

    monkeypatch.setattr(imd_tab, "ImdWorker", FakeWorker)
    guard = DeviceGuard()
    tab = imd_tab.ImdTab(busy=guard)
    try:
        tab.simulate.setChecked(False)          # takes the guard (fake worker: no HS3)
        tab.start()
        w1 = tab.worker
        assert w1.wait(5000)
        assert not tab.is_running()             # its signals are still queued
        tab.start()
        w2 = tab.worker
        assert w2 is not w1 and w2.isRunning()
        pump(app, 0.3)                          # deliver the old run's signals
        assert guard.owner == imd_tab.OWNER, "the new run's HS3 guard was released"
        assert not tab.start_btn.isEnabled() and tab.stop_btn.isEnabled()
        assert tab.status.text() not in ("old run done", "Error: old run failed")
        assert errors == []
        assert tab.progress.value() != 7
        gate.set()
        assert w2.wait(5000)
        assert pump(app, 2.0, lambda: guard.owner is None)
        assert tab.start_btn.isEnabled()
        assert tab.status.text() == "new run done"   # the current worker's signals pass
    finally:
        gate.set()
        for w in FakeWorker.made:
            w.wait(5000)
        tab.close()
