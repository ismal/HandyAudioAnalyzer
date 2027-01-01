"""Tenth review (2026-12) fixes for Square & stability (step_tab.py):

HIS10-1  Square wave: the Output level is the output's peak at the edges (square_metrics'
         edge_pp / 2, without overshoot), not the late-plateau median: with LF tilt (40 Hz,
         f_L 10 Hz) the output after each edge was 1.77x the level, and the Max. output
         power check judged the median too. The gain shown is the midband one (jump).
         Above 1 kHz ringing is not taken for that peak (fix-verifier note).
HIS10-4  Overload recovery, CH1 + CH2: a channel with hardly any signal is named and left
         out (summary, key, CSV, final status), not reported as severe grid blocking.
HIS10-5  Square wave: the first capture of each (re)started average autoranges, so a limit
         raised mid-run (followed at the round start) is not captured on the old ranges.
HIS10-7  Oscillation check: the per-record power check judges the tone (sine fit), not the
         raw peak an oscillation rides on; a raw peak above PEAK_MARGIN still stops.
HIS10-8  Oscillation check: the residual plot is centred in the record and spans up to
         2.5 cycles (a whole record at 100 Hz, not half of one).
HIS10-9  Square & stability: a previous worker's queued signals (finished, failed, status,
         progress) do not touch a new run (the AMP9-7 pattern).

Simulation and fake workers only: nothing here opens the HS3, writes settings or files.
"""
import csv
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                             # noqa: E402
import pytest                                                  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox        # noqa: E402

import step_analysis as sa                                     # noqa: E402
import step_tab as st                                          # noqa: E402

GAIN = st.SimStep.CH[0]["gain"]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    import settings_store
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))


def pump(app, seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.005)
    app.processEvents()
    return until()


def _sq_cfg(**kw):
    c = dict(run=1, mode=0, simulate=True, gen_limit=12.0, level=2.0, channels=[0],
             freq=40.0, averages=1, repeat=False, load=8.0, max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _osc_cfg(**kw):
    c = dict(run=1, mode=1, simulate=True, gen_limit=12.0, level=2.0, channels=[0, 1],
             osc_freq=1000.0, freq=1000.0, averages=1, repeat=False, load=8.0,
             max_power=15.0, load_note="8")
    c.update(kw)
    return SimpleNamespace(**c)


def _rec_cfg(**kw):
    c = dict(run=1, mode=2, simulate=True, gen_limit=12.0, channels=[0, 1], level=2.0,
             burst_ms=50, rec_freq=1000.0, max_power=15.0, load=8.0, overdrive=6,
             averages=1, load_note="8", repeat=False)
    c.update(kw)
    return SimpleNamespace(**c)


def _tilt_sim(f_l):
    """SimStep whose CH1 has an output transformer at f_L and no overshoot (f0 200 kHz,
    ζ 1: the peak is the plateau's own level at the edge), as in the reviewer's repro."""
    class Sim(st.SimStep):
        CH = [dict(p) for p in st.SimStep.CH]
    Sim.CH[0].update(f_l=f_l, f0=200e3, zeta=1.0)
    Sim.CH[1].update(f_l=f_l)
    return Sim


def _worker(devcls, cfg):
    w = st.StepWorker(cfg)
    dev = devcls(cfg)
    dev.should_stop = lambda: False
    res = []
    w.result.connect(res.append)
    return w, dev, res


def _tilted_square(f, f_l, fs, edge_peak, n=131072):
    """A periodic square through a first-order high-pass at f_l, scaled so its peak right
    after the edges is edge_peak (no overshoot)."""
    h = lambda fr: sa.amp_response(fr, f_l=f_l, f0=200e3, zeta=1.0)   # noqa: E731
    x = sa.periodic_square(h, f, fs, n)
    return x * edge_peak / float(np.max(np.abs(x)))


# --------------------------------------------------------------------------- HIS10-1
@pytest.mark.parametrize("f,f_l", [(40.0, 10.0), (40.0, 20.0), (100.0, 20.0)])
def test_his10_1_output_level_is_the_peak_at_the_edges(f, f_l):
    """The reviewer's case: 2 V pk at 40 Hz through f_L 10 Hz gave 3.5 V pk after each
    edge (1.77x), at f_L 20 Hz 6.2 V (3.1x). Now the peak at the edges meets the level."""
    w, dev, res = _worker(_tilt_sim(f_l), _sq_cfg(freq=f, level=2.0))
    w._square(dev)
    r = res[-1]
    y = r["chans"][0]["y"]
    peak = float(np.max(np.abs(y - np.mean(y))))
    # (the simulator's soft clipping at 12 V takes about 1 % off 2 V)
    assert peak == pytest.approx(2.0, rel=0.04)
    m = r["chans"][0]["metrics"]
    assert m["edge_pp"] / 2 == pytest.approx(2.0, rel=0.04)
    # the gain shown is the midband one, not lowered by the tilt
    assert r["gain"] == pytest.approx(GAIN, rel=0.03)
    assert r["gain_peak"] > 1.2 * r["gain"]
    assert r["amp"] * r["gain_peak"] == pytest.approx(2.0, rel=1e-6)


def test_his10_1_at_1khz_unchanged():
    """No tilt to speak of: level, gain and the shown amplitude as before."""
    w, dev, res = _worker(st.SimStep, _sq_cfg(freq=1000.0, channels=[0, 1], averages=2))
    w._square(dev)
    r = res[-1]
    assert r["gain"] == pytest.approx(GAIN, rel=0.03)
    assert r["gain_peak"] == pytest.approx(r["gain"], rel=0.02)
    m = r["chans"][0]["metrics"]
    assert m["pp"] / 2 == pytest.approx(2.0, rel=0.05)
    assert m["edge_pp"] / 2 == pytest.approx(2.0, rel=0.05)


def test_his10_1_level_at_the_power_limit_with_tilt_does_not_stop():
    """Level at its maximum sqrt(P·R) at 40 Hz with f_L 15 Hz: the edge peak is set to it,
    so the power check passes (no false stop), and the peak power is the limit."""
    max_p, load = 1.0, 8.0
    vmax = math.sqrt(max_p * load)
    w, dev, res = _worker(_tilt_sim(15.0), _sq_cfg(level=vmax, max_power=max_p, load=load))
    w._square(dev)
    y = res[-1]["chans"][0]["y"]
    peak = float(np.max(np.abs(y - np.mean(y))))
    assert peak ** 2 / load <= st.POWER_MARGIN * max_p
    assert peak == pytest.approx(vmax, rel=0.05)


def test_his10_1_power_check_judges_the_peak_at_the_edges():
    """A tilted square whose output after the edges is 1.3x Max. output power (in V pk²/R)
    stops; the late-plateau median (pp/2) is well below the limit and passed it."""
    f, f_l, fs, load, max_p = 40.0, 15.0, 1.31072e6, 8.0, 1.0
    x = _tilted_square(f, f_l, fs, math.sqrt(1.3 * max_p * load))
    t0, p = sa.period_fit(sa.edges(x))
    m = sa.square_metrics(sa.fold(x, t0, p, sa.fold_bins(p)), p / fs)
    assert (m["pp"] / 2) ** 2 / load < max_p                  # what the old check judged
    w = st.StepWorker(_sq_cfg(load=load, max_power=max_p))
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._check_square_power([x, x], fs, max_p)
    # at the limit itself it passes
    x = _tilted_square(f, f_l, fs, math.sqrt(max_p * load))
    w._check_square_power([x, x], fs, max_p)


def test_his10_1_wrong_gain_still_stops():
    """A halved gain drives twice the level: the check on the edge peak still stops. (The
    gain read on the way up is the wrong one too: review SQ21-1.)"""
    w, dev, res = _worker(_tilt_sim(10.0), _sq_cfg(level=2.0, max_power=0.6))
    orig = w._check_gain
    w._check_gain = lambda amps, probe=None: orig(amps, probe) / 2
    w._climb = lambda dev, gain, *a, **k: gain
    with pytest.raises(RuntimeError, match="above the power limit"):
        w._square(dev)
    assert not res


def test_his10_1_square_levels():
    fs = 1.31072e6
    # tilt: the peak is the edge level, the midband amplitude half the step
    x = _tilted_square(40.0, 10.0, fs, 2.0)
    mid, pk = st.StepWorker._square_levels(x, fs)
    assert pk == pytest.approx(2.0, rel=0.02)
    tilt = math.tanh(math.pi * 10.0 / 40.0 / 2)
    assert mid == pytest.approx(2.0 * (1 + math.exp(-1 / (2 * 40.0) * 2 * math.pi * 10.0)) / 2,
                                rel=0.03)
    assert mid < pk and 0 < tilt < 1
    assert st.StepWorker._square_amp(x, fs) == pk
    # no tilt: both the same
    x = np.where(np.arange(131072) % 32768 < 16384, 1.0, -1.0)
    mid, pk = st.StepWorker._square_levels(x, 1e6)
    assert mid == pytest.approx(1.0, rel=1e-3) and pk == pytest.approx(1.0, rel=1e-3)
    # f_L 6x the square-wave frequency: the plateau cannot be extrapolated; the peak is
    # still finite and positive, no midband value (the drive never comes from it)
    x = _tilted_square(51.0, 320.0, fs, 3.5)
    mid, pk = st.StepWorker._square_levels(x, fs)
    assert mid is None
    assert np.isfinite(pk) and pk == pytest.approx(3.5, rel=0.05)


def test_his10_1_fast_decay_shows_peak_gain(app):
    """f_L above 6 f: the midband step is unknown; the gain shown is the peak one, and the
    level is still met at the spikes (never driven from a near-zero step)."""
    w, dev, res = _worker(_tilt_sim(320.0), _sq_cfg(freq=51.0, level=2.0))
    lv = []
    w.level.connect(lambda a, g: lv.append((a, g)))
    w._square(dev)
    r = res[-1]
    assert r["gain"] == r["gain_peak"]
    assert all(np.isfinite(v) for v in lv[-1])
    y = r["chans"][0]["y"]
    assert float(np.max(np.abs(y - np.mean(y)))) <= 2.0 * 1.1


def test_his10_1_level_signal_shows_the_midband_gain(app):
    w, dev, res = _worker(_tilt_sim(10.0), _sq_cfg(level=2.0))
    lv = []
    w.level.connect(lambda a, g: lv.append((a, g)))
    w._square(dev)
    assert lv and all(g == pytest.approx(GAIN, rel=0.03) for _a, g in lv)
    tab = st.StepTab()
    try:
        tab.cfg = w.cfg
        tab._run = 1
        tab._on_level(1, *lv[-1])
        assert tab.level_label.text().startswith(f"Midband gain {lv[-1][1]:.3g} ·")
    finally:
        tab.close()


def test_his10_1_summary_and_csv(app, monkeypatch, tmp_path):
    w, dev, res = _worker(_tilt_sim(10.0), _sq_cfg(level=2.0))
    w._square(dev)
    tab = st.StepTab()
    try:
        tab.mode.setCurrentIndex(0)
        tab._on_result(res[-1])
        text = tab.summary.text()
        m = res[-1]["chans"][0]["metrics"]
        assert f"CH1</b> &nbsp;{st.fmt_v(m['edge_pp'] / 2)} pk" in text
        assert f"midband {st.fmt_v(m['jump'] / 2)} pk" in text
        monkeypatch.setattr(st.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(tmp_path / "sq.csv"), "CSV")))
        tab.export_csv()
        rows = list(csv.reader((tmp_path / "sq.csv").open(encoding="utf-8")))
        head = next(r for r in rows if r and r[0] == "# Square wave")
        assert any(c.startswith("peak gain ") for c in head)
        ch1 = next(r for r in rows if r and r[0] == "# CH1")
        assert any(c.startswith("jump=") for c in ch1)
        assert any(c.startswith("edge_pp=") for c in ch1)
    finally:
        tab.close()


def test_his10_1_no_midband_note_without_tilt(app):
    w, dev, res = _worker(st.SimStep, _sq_cfg(freq=1000.0))
    w._square(dev)
    tab = st.StepTab()
    try:
        tab._on_result(res[-1])
        assert "midband" not in tab.summary.text()
    finally:
        tab.close()


def _ring_sim(f0, zeta, f_l=3.0):
    """SimStep whose CH1 rings at f0 (a capacitive load), its LF corner at f_l."""
    class Sim(st.SimStep):
        CH = [dict(p) for p in st.SimStep.CH]
    Sim.CH[0].update(f0=f0, zeta=zeta, f_l=f_l)
    return Sim


@pytest.mark.parametrize("f,f0,zeta", [(10000.0, 50e3, 0.2), (10000.0, 50e3, 0.3),
                                       (10000.0, 30e3, 0.5), (5000.0, 30e3, 0.2)])
def test_his10_1_ringing_10khz_square_meets_the_level(app, f, f0, zeta):
    """Fix-verifier note on HIS10-1: above 1 kHz the plateau's highest level after the
    overshoot window held ringing not yet decayed, and the 10 kHz square into a capacitive
    load - the classic stability test - ran at a midband output of 1.33 … 1.67 V pk for a
    2 V level (50 kHz ζ 0.2: the generator at 0.066 V for 0.1). The Result box showed
    '1.99 V pk (midband 1.33 V pk)' without any LF tilt."""
    w, dev, res = _worker(_ring_sim(f0, zeta), _sq_cfg(freq=f, level=2.0))
    w._square(dev)
    r = res[-1]
    # the simulator's midband output: the drive times its gain (its soft clipping at 12 V
    # takes about 1 % off 2 V)
    assert r["amp"] * GAIN == pytest.approx(2.0, rel=0.04)
    tab = st.StepTab()
    try:
        tab.mode.setCurrentIndex(0)
        tab._on_result(r)
        assert "midband" not in tab.summary.text()
    finally:
        tab.close()


def test_his10_1_no_midband_note_above_tilt_max_f(app):
    """Above TILT_MAX_F no tilt is measured and jump is the late median pp, not a midband
    step: the grey '(midband …)' note is not shown even where edge_pp is above pp (2 kHz with
    an f_L of 200 Hz: edge_pp from the plateau extended back to the edge)."""
    w, dev, res = _worker(_tilt_sim(200.0), _sq_cfg(freq=2000.0, level=2.0))
    w._square(dev)
    r = res[-1]
    m = r["chans"][0]["metrics"]
    assert m["tilt"] is None
    assert m["edge_pp"] > 1.1 * m["jump"]           # the note would have been shown
    tab = st.StepTab()
    try:
        tab.mode.setCurrentIndex(0)
        tab._on_result(r)
        text = tab.summary.text()
        assert f"CH1</b> &nbsp;{st.fmt_v(m['edge_pp'] / 2)} pk" in text
        assert "midband" not in text
    finally:
        tab.close()


@pytest.mark.parametrize("f0,zeta,warn", [(4e3, 1.5, True), (5e3, 1.5, True),
                                           (8e3, 0.7, False), (6e3, 1.5, False),
                                           (70e3, 0.5, False)])
def test_dsp10_1_unsettled_slow_edge_is_said(app, f0, zeta, warn):
    """Fix-verifier note on DSP10-1: below a bandwidth of about twice the square-wave
    frequency the edge never settles and the tilt reads negative by up to tens of % (1 kHz
    through 4 kHz ζ 1.5: −40 %) without a warning. The Result box now says so; a slow edge
    that settles (8 kHz ζ 0.7, 6 kHz ζ 1.5) and a normal one get no such line."""
    w, dev, res = _worker(_ring_sim(f0, zeta), _sq_cfg(freq=1000.0, level=2.0))
    w._square(dev)
    r = res[-1]
    m = r["chans"][0]["metrics"]
    tab = st.StepTab()
    try:
        tab.mode.setCurrentIndex(0)
        tab._on_result(r)
        text = tab.summary.text()
        assert ("has not settled within the half period" in text) is warn
        if warn:
            assert m["tilt"] < -2
        else:
            assert m["tilt"] > -1
    finally:
        tab.close()


@pytest.mark.parametrize("f0,zeta", [(4e3, 1.5), (5e3, 1.5)])
def test_his10_1_unsettled_slow_edge_shows_no_midband_gain(app, f0, zeta):
    """Fix-verifier note on HIS10-1: behind an edge that has not settled (a negative tilt),
    the step extrapolated to the edge is far below the gain. 1 kHz through 4 kHz ζ 1.5 (gain
    20) showed 'Midband gain 14.6', r['gain'] and the CSV 14.62, and '(midband 1.54 V pk)'
    next to 1.99 V pk. The gain shown is now the peak gain, and no midband note."""
    w, dev, res = _worker(_ring_sim(f0, zeta), _sq_cfg(freq=1000.0, level=2.0))
    lv = []
    w.level.connect(lambda a, g: lv.append((a, g)))
    w._square(dev)
    r = res[-1]
    m = r["chans"][0]["metrics"]
    assert m["tilt"] < st.SLOW_TILT and m["jump"] < 0.97 * m["edge_pp"]
    assert r["gain"] == r["gain_peak"]
    assert r["gain"] == pytest.approx(GAIN, rel=0.07)
    assert lv and all(g == pytest.approx(GAIN, rel=0.07) for _a, g in lv)
    tab = st.StepTab()
    try:
        tab.mode.setCurrentIndex(0)
        tab._on_result(r)
        text = tab.summary.text()
        assert "has not settled within the half period" in text
        assert "midband" not in text
    finally:
        tab.close()


@pytest.mark.parametrize("f_h", [1500.0, 2000.0])
def test_his10_1_square_levels_negative_tilt_midband_is_the_peak(f_h):
    """1 kHz through a 1st-order 1.5 kHz roll-off: jump 1.38 for a real ptp of 1.97."""
    fs = 1.31072e6
    h = lambda fr: 1 / (1 + 1j * np.asarray(fr, float) / f_h)   # noqa: E731
    x = sa.periodic_square(h, 1000.0, fs, 131072)
    m = sa.square_metrics(*(lambda tp: (sa.fold(x, tp[0], tp[1], sa.fold_bins(tp[1])),
                                        tp[1] / fs))(sa.period_fit(sa.edges(x))))
    assert m["tilt"] < 0 and m["jump"] < 0.97 * m["edge_pp"]
    mid, pk = st.StepWorker._square_levels(x, fs)
    # the midband is the peak (the late plateau), not the step extrapolated to the edge
    assert mid == pk
    assert 2 * pk == pytest.approx(float(np.ptp(x)), rel=0.05)
    assert 2 * pk > 1.3 * m["jump"] if f_h == 1500.0 else 2 * pk > m["jump"]


def test_his10_1_small_positive_tilt_keeps_the_midband_gain():
    """Guard: a settled edge with LF tilt keeps its midband amplitude."""
    fs = 1.31072e6
    x = _tilted_square(100.0, 5.0, fs, 2.0)
    mid, pk = st.StepWorker._square_levels(x, fs)
    assert mid is not None and mid < pk


def _shelf(a, fz, fc=60e3, gain=1.0):
    """An LF shelf boost (HF gain 1, DC gain a, corner fz) behind a fast edge (fc)."""
    return lambda fr: gain * (1j * np.asarray(fr, float) + a * fz) \
        / (1j * np.asarray(fr, float) + fz) / (1 + 1j * np.asarray(fr, float) / fc)


@pytest.mark.parametrize("f,a,fz", [(40.0, 1.2, 20.0), (40.0, 1.5, 20.0), (100.0, 1.2, 50.0)])
def test_res10_lf_boost_behind_a_fast_edge_keeps_the_midband(f, a, fz):
    """Review-10 residual: a rising plateau behind a fast, settled edge is a real LF boost
    (a bass shelf); every negative tilt was taken for an unsettled edge, and the peak (the
    late plateau) read the midband 9 % (a 1.2) … 24 % (a 1.5) high."""
    fs = min(10e6, 131072 * f / 4)
    x = sa.periodic_square(_shelf(a, fz), f, fs, 131072)
    mid, pk, midband = st.StepWorker._square_readings(x, fs)
    assert mid == pytest.approx(1.0, rel=0.01)                 # jump / 2: HF gain 1
    assert pk > 1.08 and midband
    assert st.StepWorker._square_levels(x, fs) == (mid, pk)


@pytest.mark.parametrize("f_h", [1500.0, 2000.0])
def test_res10_unsettled_edge_is_not_called_midband(f_h):
    """Guard: behind a slow edge the negative tilt still gives the peak, flagged as such."""
    fs = 1.31072e6
    h = lambda fr: 1 / (1 + 1j * np.asarray(fr, float) / f_h)   # noqa: E731
    x = sa.periodic_square(h, 1000.0, fs, 131072)
    mid, pk, midband = st.StepWorker._square_readings(x, fs)
    assert mid == pk and not midband


def _shelf_sim(a, fz):
    class Sim(st.SimStep):
        def _channel(self, ch, fs, n, t0):
            if self.kind != "Square":
                return super()._channel(ch, fs, n, t0)
            p = self.CH[ch]
            y = self.amp * sa.periodic_square(_shelf(a, fz, 70e3, p["gain"]), self.f, fs, n, t0)
            return p["vmax"] * np.tanh(y / p["vmax"])
    return Sim


def test_res10_lf_boost_level_line_summary_and_gain(app):
    """The shelf at 40 Hz through the worker: the gain shown is the midband (HF) gain, the
    level line says 'Midband gain', and the Result box shows the midband note without the
    unsettled-edge warning."""
    w, dev, res = _worker(_shelf_sim(1.2, 20.0), _sq_cfg(freq=40.0, level=2.0))
    lv = []
    w.level.connect(lambda a, g: lv.append((a, g)))
    w._square(dev)
    r = res[-1]
    m = r["chans"][0]["metrics"]
    assert m["tilt"] < st.SLOW_TILT
    assert r["gain"] == pytest.approx(GAIN, rel=0.02)
    assert r["gain_peak"] > 1.07 * GAIN
    tab = st.StepTab()
    try:
        tab.cfg = w.cfg
        tab._run = 1
        tab._on_level(1, *lv[-1])
        assert tab.level_label.text().startswith("Midband gain ")
        tab.mode.setCurrentIndex(0)
        tab._on_result(r)
        text = tab.summary.text()
        assert "midband" in text and "has not settled" not in text
    finally:
        tab.close()


@pytest.mark.parametrize("sim,freq", [(lambda: _ring_sim(4e3, 1.5), 1000.0),
                                      (lambda: _tilt_sim(200.0), 2000.0)])
def test_res10_level_line_says_gain_when_not_the_midband(app, sim, freq):
    """Review-10 residual: an unsettled edge (the value is the peak gain) and a square above
    TILT_MAX_F (no tilt measured) read 'Midband gain' on the level line; now 'Gain'."""
    w, dev, res = _worker(sim(), _sq_cfg(freq=freq, level=2.0))
    lv = []
    w.level.connect(lambda a, g: lv.append((a, g)))
    w._square(dev)
    tab = st.StepTab()
    try:
        tab.cfg = w.cfg
        tab._run = 1
        tab._on_level(1, *lv[-1])
        assert tab.level_label.text().startswith(f"Gain {lv[-1][1]:.3g} ·")
    finally:
        tab.close()


# --------------------------------------------------------------------------- HIS10-4
class DeadCH1(st.SimStep):
    """CH1's lead is off: nothing but the scope's noise."""
    def _channel(self, ch, fs, n, t0):
        if ch == 0:
            return np.zeros(n)
        return super()._channel(ch, fs, n, t0)


def test_his10_4_recovery_dead_channel_is_no_signal():
    """The reviewer's repro: CH1 lead off read dips of -14 … -19 dB at random times."""
    w, dev, res = _worker(DeadCH1, _rec_cfg())
    w._recovery(dev)
    r = res[-1]
    assert r["dead"] == [0]
    d0, d1 = r["chans"][0], r["chans"][1]
    assert d0["no_signal"] and d0["metrics"] is None
    assert not d1["no_signal"] and d1["metrics"] is not None and d1["n"] == 1
    # the live channel is measured as before (the simulated CH2 blocks by a few dB)
    assert -6 < d1["metrics"]["dip_db"] < -0.5
    assert r["gain"] == pytest.approx(st.SimStep.CH[1]["gain"], rel=0.05)


def test_his10_4_recovery_both_live():
    w, dev, res = _worker(st.SimStep, _rec_cfg())
    w._recovery(dev)
    r = res[-1]
    assert r["dead"] == []
    for d in r["chans"].values():
        assert not d["no_signal"] and d["metrics"] is not None


def test_his10_4_final_status_warns(monkeypatch):
    monkeypatch.setattr(st, "SimStep", DeadCH1)
    w = st.StepWorker(_rec_cfg())
    stt, fail = [], []
    w.status.connect(stt.append)
    w.failed.connect(fail.append)
    w.run()
    assert not fail
    assert stt[-1] == "Done · ⚠ Hardly any signal at CH1 (check the wiring)"


def test_his10_4_summary_plot_refs_and_csv(app, monkeypatch, tmp_path):
    w, dev, res = _worker(DeadCH1, _rec_cfg())
    w._recovery(dev)
    r = res[-1]
    tab = st.StepTab()
    try:
        tab.mode.setCurrentIndex(2)
        tab._on_result(r)
        text = tab.summary.text()
        ch1, ch2 = text.split("CH2")
        assert "no signal" in ch1 and "dip" not in ch1
        assert "dip" in ch2 and "no signal" not in ch2
        # a stored reference with the dead channel draws as well (beside a new result)
        tab._store_ref(0)
        tab._on_result(dict(r))
        assert "Ref 1" in tab.key.text()
        monkeypatch.setattr(st.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(tmp_path / "rec.csv"), "CSV")))
        tab.export_csv()
        rows = (tmp_path / "rec.csv").read_text(encoding="utf-8").splitlines()
        assert "# CH1,no signal" in rows
        assert any(row.startswith("# CH2,burst_w=") for row in rows)
        assert "time_after_burst_s,CH2_gain_db,CH2_lf_v" in rows
    finally:
        tab.close()


# --------------------------------------------------------------------------- HIS10-5
def test_his10_5_raised_limit_mid_average_is_autoranged():
    """The reviewer's repro: limit 0.05 V pk raised to 12 V during the averaging; the
    restarted average was captured on the old ranges, every capture clipped."""
    cfg = _sq_cfg(freq=1000.0, gen_limit=0.05, level=4.0, channels=[0, 1], averages=4)
    w, dev, res = _worker(st.SimStep, cfg)
    w.progress.connect(lambda i, n: w.set_gen_limit(12.0) if i == 1 else None)
    w._square(dev)
    r = res[-1]
    assert r["amp"] * r["gain_peak"] == pytest.approx(4.0, rel=1e-6)
    for d in r["chans"].values():
        assert not d["clip"]
        assert d["range"] >= 4.0
    # (CH1 4 V less the simulator's soft clipping at 12 V)
    assert r["chans"][0]["metrics"]["edge_pp"] / 2 == pytest.approx(4.0, rel=0.05)


def test_his10_5_lowered_level_mid_average_ranges_follow():
    """A limit lowered mid-average: the restarted average is captured on ranges for the
    new, lower level, not on the coarse ones of the old level."""
    cfg = _sq_cfg(freq=1000.0, level=4.0, channels=[0], averages=3)
    w, dev, res = _worker(st.SimStep, cfg)
    w.progress.connect(lambda i, n: w.set_gen_limit(0.02) if i == 1 else None)
    w._square(dev)
    r = res[-1]
    assert r["amp"] == pytest.approx(0.02)
    assert r["chans"][0]["range"] <= 0.8           # 0.4 V pk output; was 4 V


def test_his10_5_steady_run_takes_no_extra_capture():
    """Ranges already right: the averaging's first capture autoranges without a re-take."""
    w, dev, res = _worker(st.SimStep, _sq_cfg(freq=1000.0, averages=3, channels=[0, 1]))
    n = {"acq": 0, "on": False}
    w.status.connect(lambda s: n.__setitem__("on", n["on"] or "measuring" in s))
    orig = dev.acquire
    dev.acquire = lambda fs, k: (n.__setitem__("acq", n["acq"] + n["on"]), orig(fs, k))[1]
    w._square(dev)
    assert res
    assert n["acq"] == 3                       # the averaging: one capture per average


# --------------------------------------------------------------------------- HIS10-7
def _osc_sim(osc):
    class Osc(st.SimStep):
        CH = [dict(p) for p in st.SimStep.CH]
    Osc.CH[1]["osc"] = osc
    return Osc


@pytest.mark.parametrize("osc", [2.5, 3.0])
def test_his10_7_strong_oscillation_is_reported_not_a_power_stop(osc):
    """The reviewer's repro: 1.5 W, 8 Ω, level 3.46 V pk, 2.5 / 3 V of 1.25 MHz on CH2's
    peaks stopped the run as 'above the power limit … check the gain'."""
    maxp, load = 1.5, 8.0
    cfg = _osc_cfg(level=math.sqrt(maxp * load), max_power=maxp, load=load)
    w, dev, res = _worker(_osc_sim(osc), cfg)
    w._oscillation(dev)
    assert res[-1]["chans"][1]["driven"]["verdict"] == "oscillation"


def test_his10_7_record_check_on_the_tone():
    fs, f, load, max_p = 10e6, 1000.0, 8.0, 1.0
    t = np.arange(st.N_REC) / fs
    w = st.StepWorker(_osc_cfg(channels=[0], max_power=max_p, load=load))

    def sine(p):
        return math.sqrt(2 * p * load) * np.sin(2 * np.pi * f * t + 0.3)
    w._check_power([sine(1.05), np.zeros(st.N_REC)], max_power=max_p, fs=fs, f=f)
    with pytest.raises(RuntimeError, match="check the gain"):
        w._check_power([sine(1.2), np.zeros(st.N_REC)], max_power=max_p, fs=fs, f=f)
    # a 1.25 MHz burst on the peaks: raw peak 1.6x the power, the tone at the limit
    x = sine(1.0)
    burst = np.clip((x / x.max() - 0.8) / 0.2, 0, 1) * 0.3 * x.max() \
        * np.sin(2 * np.pi * 1.25e6 * t)
    assert (np.max(np.abs(x + burst))) ** 2 / 2 / load > 1.5 * max_p
    w._check_power([x + burst, np.zeros(st.N_REC)], max_power=max_p, fs=fs, f=f)
    # a raw peak above PEAK_MARGIN times the power still stops, naming the oscillation
    burst = np.clip((x / x.max() - 0.8) / 0.2, 0, 1) * 0.6 * x.max() \
        * np.sin(2 * np.pi * 1.25e6 * t)
    with pytest.raises(RuntimeError, match="oscillation on the peaks"):
        w._check_power([x + burst, np.zeros(st.N_REC)], max_power=max_p, fs=fs, f=f)


@pytest.mark.parametrize("phase", [0.0, 0.7, 1.6, 2.5])
def test_his10_7_record_shorter_than_a_period(phase):
    """20 Hz: a 13 ms record holds a quarter period; the fit over it still judges the tone
    (and is never above the raw peak)."""
    fs, f, load, max_p = 10e6, 20.0, 8.0, 1.0
    t = np.arange(st.N_REC) / fs
    w = st.StepWorker(_osc_cfg(channels=[0], max_power=max_p, load=load))
    x = math.sqrt(2 * 1.2 * load) * np.sin(2 * np.pi * f * t + phase)
    if np.max(np.abs(x)) ** 2 / 2 / load > st.POWER_MARGIN * max_p:
        with pytest.raises(RuntimeError, match="above the power limit"):
            w._check_power([x], max_power=max_p, fs=fs, f=f)
    x = math.sqrt(2 * 1.0 * load) * np.sin(2 * np.pi * f * t + phase)
    w._check_power([x], max_power=max_p, fs=fs, f=f)


def test_his10_7_without_the_tone_the_raw_check_stays():
    """_check_power(xs) without the tone (as before): the raw peak with POWER_MARGIN."""
    w = st.StepWorker(_osc_cfg(channels=[0], max_power=1.0))
    with pytest.raises(RuntimeError, match="check the gain"):
        w._check_power(xs=[np.full(8, math.sqrt(1.2 * 2 * 8.0))])


# --------------------------------------------------------------------------- HIS10-8
def test_his10_8_residual_spans_a_whole_record_at_100hz():
    """At 100 Hz the slice from the middle held half a record: 0.66 cycle."""
    w, dev, res = _worker(st.SimStep, _osc_cfg(osc_freq=100.0, channels=[0]))
    w._oscillation(dev)
    d = res[-1]["chans"][0]
    assert len(d["residual"]) == st.N_REC and len(d["signal"]) == st.N_REC


def test_his10_8_residual_slice_is_centred():
    w, dev, res = _worker(st.SimStep, _osc_cfg(channels=[0]))
    recs = []
    orig = w._capture

    def cap(*a, **k):
        out = orig(*a, **k)
        recs.append(np.asarray(out[1][0], np.float32))
        return out
    w._capture = cap
    w._oscillation(dev)
    r = res[-1]
    sig = r["chans"][0]["signal"]
    n = int(round(2.5 * r["fs"] / r["f"]))
    assert len(sig) == n
    i0 = (st.N_REC - n) // 2
    assert any(np.array_equal(sig, x[i0:i0 + n]) for x in recs)


# --------------------------------------------------------------------------- HIS10-9
def _fake_worker_class(first_run, later_run):
    from PySide6.QtCore import QThread, Signal
    made = []
    gate = threading.Event()

    class Fake(QThread):
        status = Signal(str)
        progress = Signal(int, int)
        level = Signal(float, float)
        result = Signal(dict)
        failed = Signal(str)

        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.first = not made
            made.append(self)

        def stop(self):
            gate.set()

        def set_gen_limit(self, *a):
            pass

        def set_setup(self, **k):
            pass

        def set_level(self, *a):
            pass

        def run(self):
            (first_run if self.first else later_run)(self)
    Fake.made, Fake.gate = made, gate
    return Fake


def test_his10_9_previous_workers_signals_do_not_touch_a_new_run(app, monkeypatch):
    from scope_tab import DeviceGuard
    errors = []
    monkeypatch.setattr(QMessageBox, "critical",
                        staticmethod(lambda *a, **k: errors.append(a[2])))

    def old(w):
        w.status.emit("old run done")
        w.progress.emit(7, 9)
        w.failed.emit("old run failed")

    def new(w):
        w.gate.wait(10)
        w.status.emit("new run done")

    Fake = _fake_worker_class(old, new)
    monkeypatch.setattr(st, "StepWorker", Fake)
    guard = DeviceGuard()
    tab = st.StepTab(busy=guard)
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
        assert guard.owner == st.OWNER, "the new run's HS3 guard was released"
        assert not tab.start_btn.isEnabled() and tab.stop_btn.isEnabled()
        assert tab.status.text() not in ("old run done", "Error: old run failed")
        assert errors == []
        assert tab.progress.value() != 7
        Fake.gate.set()
        assert w2.wait(5000)
        assert pump(app, 2.0, lambda: guard.owner is None)
        assert tab.start_btn.isEnabled()
        assert tab.status.text() == "new run done"
    finally:
        Fake.gate.set()
        for w in Fake.made:
            w.wait(5000)
        tab.close()


def test_his10_9_simulated_run_still_reports(app):
    tab = st.StepTab()
    try:
        tab.simulate.setChecked(True)
        tab.averages.setValue(2)
        tab.start()
        assert pump(app, 60, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.status.text() == "Done"
        assert tab.progress.value() == 2 and tab.progress.maximum() == 2
        assert tab.result is not None and tab.start_btn.isEnabled()
        tab.start()                              # a second run on the same tab
        assert pump(app, 60, lambda: not tab.is_running())
        pump(app, 0.2)
        assert tab.status.text() == "Done" and tab.start_btn.isEnabled()
    finally:
        tab.close()


def test_his10_9_direct_calls_are_not_stale(app):
    from scope_tab import DeviceGuard
    guard = DeviceGuard()
    tab = st.StepTab(busy=guard)
    try:
        assert not tab._stale_sender()
        guard.acquire(st.OWNER)
        tab._holding = True
        tab._on_status("x")
        assert tab.status.text() == "x"
        tab._on_finished()
        assert guard.owner is None
    finally:
        tab.close()
