"""Ninth review (2026-12), THD vs power / THD vs frequency findings FFT9-2 ... FFT9-5.
Simulation only: nothing here opens the HS3."""
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                   # noqa: E402
import pytest                                        # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox   # noqa: E402

import freq_tab                                      # noqa: E402
import power_tab                                     # noqa: E402
import settings_store                                # noqa: E402
import thd_tab                                       # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time."""
    clock = SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic, time=time.time,
                            strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)
    monkeypatch.setattr(thd_tab, "time", clock)
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(thd_tab, "wait", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch, tmp_path):
    out = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    return out


def _cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0, 1], power=1.0, level=3.0,
             p_start=0.01, ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536,
             load=8.0, max_power=15.0, max_thd=10.0, gen_limit=12.0, simulate=True,
             open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


class SeededAmp(power_tab.SimAmp):
    """The simulated amplifier with a fixed noise seed; records the highest generator
    amplitude it was given (V pk)."""
    peak = 0.0

    def __init__(self, cfg):
        super().__init__(cfg)
        self.rng = np.random.default_rng(1)

    def start_gen(self, kind, f, amplitude):
        type(self).peak = max(type(self).peak, amplitude)
        return super().start_gen(kind, f, amplitude)

    def set_amplitude(self, a):
        type(self).peak = max(type(self).peak, a)
        return super().set_amplitude(a)


class DeadAmp(SeededAmp):
    """The channels in DEAD read noise only (output lead off, channel dead) at test
    frequencies from DEAD_F up, once the generator is above LEVEL V pk."""
    DEAD = (0,)
    DEAD_F = 0.0
    LEVEL = 0.0

    def capture(self, should_stop=None):
        xs = super().capture(should_stop)
        if self.f >= self.DEAD_F and self.amp >= self.LEVEL:
            xs = [self.rng.normal(0, 0.3e-3, len(x)) if ch in self.DEAD else x
                  for x, ch in zip(xs, self.chs)]
        return xs


def _dead(dead=(0,), dead_f=0.0, level=0.0):
    return type("Dead", (DeadAmp,), dict(DEAD=tuple(dead), DEAD_F=dead_f, LEVEL=level,
                                          peak=0.0))


class HardCapAmp(SeededAmp):
    """An output stage at its end with the THD still low: the output never rises above
    what CAP V pk at the input gives (~2 W, THD 2-3 %), however far the drive goes."""
    CAP = 0.3

    def capture(self, should_stop=None):
        amp = self.amp
        self.amp = min(amp, self.CAP)
        try:
            return super().capture(should_stop)
        finally:
            self.amp = amp


def _run(worker, monkeypatch, amp_cls=SeededAmp):
    monkeypatch.setattr(power_tab, "SimAmp", amp_cls)
    monkeypatch.setattr(freq_tab, "SimAmp", amp_cls)
    amp_cls.peak = 0.0
    pts, st = [], []
    worker.point.connect(pts.append)
    worker.status.connect(st.append)
    worker.failed.connect(lambda m: st.append("FAIL " + m))
    worker.run()                                    # synchronously, in this thread
    return pts, st


# --------------------------------------------------------------------------- FFT9-2
def test_fft9_2_dead_channels_helper():
    p = dict(v1=[1.0, 0.02])
    assert power_tab.dead_channels(p, [0, 1]) == []          # 34 dB down: still a signal
    p = dict(v1=[1.0, 0.005])
    assert power_tab.dead_channels(p, [0, 1]) == [1]
    p = dict(v1=[0.004, 0.005])                              # both dead, nothing to compare
    assert power_tab.dead_channels(p, [0, 1]) == []
    assert power_tab.dead_channels(p, [0, 1], expect=1.0) == [0, 1]
    assert power_tab.dead_channels(dict(v1=[0.5, float("nan")]), [0], expect=0.6) == []
    nan = float("nan")                                       # unreadable is not dead
    assert power_tab.dead_channels(dict(v1=[nan, nan]), [0, 1], expect=1.0) == []
    assert power_tab.no_signal_reason([0, 1]) == "No signal on CH1 and CH2 (check the wiring)"


def test_fft9_2_power_ramp_dead_channel_ends_with_no_signal(app, monkeypatch):
    """CH1 lead off from the start: the ramp read its noise as THD ~200 % at ~1e-11 W and
    every frequency ended "THD limit 10 % reached". Now it ends at the probe with "No
    signal on CH1", nothing is plotted for it and the generator stays at the probe level."""
    amp = _dead((0,))
    cfg = _cfg(freqs=[997.0, 43.0], bandwidth=20e3)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, amp)
    assert [r for _, r in w.reasons] == ["No signal on CH1 (check the wiring)"] * 2, st
    assert pts == []
    assert st[-1].startswith("Done — 997 Hz: ⚠ No signal on CH1 (check the wiring)"), st[-1]
    assert amp.peak <= power_tab.PROBE_VRMS * math.sqrt(2) * 1.001


def test_fft9_2_channel_dying_mid_ramp_is_left_out(app, monkeypatch):
    """CH1 goes dead part-way up the ramp (above 0.1 V pk from the generator): the ramp
    ends with "No signal on CH1"; that step keeps CH2 only, and the tab neither tabulates
    nor plots a CH1 value for it (was THD > 100 % at ~1e-11 W, "THD limit reached")."""
    cfg = _cfg(bandwidth=20e3)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, _dead((0,), level=0.1))
    assert w.reasons[0][1] == "No signal on CH1 (check the wiring)", st
    *good, last = pts
    assert good and all(p["chs"] == [0, 1] for p in good)
    assert last["chs"] == [1] and math.isnan(last["power"][0]) and math.isnan(last["thd"][0])
    assert last["ramp_end"] == w.reasons[0][1]
    assert last["power"][1] > 0.05 and last["thd"][1] < 10
    assert all(p["thd"][0] < 10 for p in good)

    tab = power_tab.PowerTab()
    tab.cfg = cfg
    for p in pts:
        tab._on_point(p)
    rows = [tab.table.item(r, 1).text() for r in range(tab.table.rowCount())]
    assert rows.count("CH1") == len(good) and rows.count("CH2") == len(pts)
    cells = [tab.table.item(r, c).text() for r in range(tab.table.rowCount())
             for c in range(tab.table.columnCount())]
    assert not any(t == "nan" or "nan " in t for t in cells), cells
    xs, ys = tab.curves[(997.0, 0, "thd")].getData()
    assert len(xs) == len(good) and np.all(np.isfinite(ys))
    summary = [tab.summary.item(r, c).text() for r in range(tab.summary.rowCount())
               for c in range(tab.summary.columnCount())]
    assert not any("nan" in t for t in summary), summary


@pytest.mark.parametrize("dead,text", [((0, 1), "CH1 and CH2"), ((0,), "CH1")])
def test_fft9_2_fixed_power_dead_output_is_no_signal(app, monkeypatch, dead, text):
    """Outputs read nothing from 500 Hz up: the 1 kHz point was plotted at THD ~180 % and
    the run ended "THD above the 10 % limit: lower the power" (wrong advice)."""
    cfg = _cfg(mode=0, freqs=[100.0, 200.0, 1000.0], power=1.0)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, _dead(dead, dead_f=500.0))
    assert st[-1] == f"Done — ⚠ 1 kHz: No signal on {text} (check the wiring)", st[-1]
    assert [p["freq"] for p in pts] == [100.0, 200.0]
    assert "lower the power" not in st[-1]


def test_fft9_2_fixed_power_dead_from_the_first_frequency(app, monkeypatch):
    """CH2 dead from the start: the gain probe of the first frequency says so, nothing is
    plotted and the generator stays at the probe level."""
    amp = _dead((1,))
    cfg = _cfg(mode=0, freqs=[997.0, 2000.0], power=1.0)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, amp)
    assert st[-1] == "Done — ⚠ 997 Hz: No signal on CH2 (check the wiring)", st[-1]
    assert pts == []
    assert amp.peak <= power_tab.PROBE_VRMS * math.sqrt(2) * 1.001


def test_fft9_2_power_bandwidth_dead_channel(app, monkeypatch):
    """Power bandwidth with CH1 dead from 500 Hz up: the ramp ended "THD limit 10 %" on
    CH1's noise and the Result box said the level was "not reached". Now the point says
    No signal on CH1, the final status warns and the Result box says so instead."""
    cfg = _cfg(mode=1, freqs=[100.0, 200.0, 1000.0], level=3.0, p_start=0.1, ppd=8)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, _dead((0,), dead_f=500.0))
    assert len(pts) == 3, st
    lo, mid, hi = pts
    assert lo["pmax"][0] and mid["pmax"][0]
    assert hi["reason"] == "No signal on CH1 (check the wiring)"
    assert hi["no_signal"] == [0] and hi["pmax"] == [None, None]
    assert st[-1] == "Done — ⚠ 3 frequencies, 1 kHz: No signal on CH1 (check the wiring)"

    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    text = tab.summary.text()
    assert "no signal on CH1 at 1 frequencies (1 kHz)" in text, text
    assert "not reached" not in text, text


def test_fft9_2_quieter_channel_is_not_dead(app, monkeypatch):
    """A channel 20 dB below the other is a weak channel, not a dead one: the ramp runs
    on to the THD limit as before."""
    class Weak(SeededAmp):
        def capture(self, should_stop=None):
            xs = super().capture(should_stop)
            return [x * (0.1 if ch == 1 else 1.0) for x, ch in zip(xs, self.chs)]

    cfg = _cfg(bandwidth=20e3)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, Weak)
    assert w.reasons[0][1] == "THD limit 10 % reached", st
    assert all(p["chs"] == [0, 1] for p in pts)


# --------------------------------------------------------------------------- FFT9-3
def _expanding(a0, depth=0.3):
    class Expanding(SeededAmp):
        """The gain rises with the level (by up to 1 / (1 - depth))."""
        def capture(self, should_stop=None):
            amp = self.amp
            self.amp = amp * (1 - depth * math.exp(-amp / a0))
            try:
                return super().capture(should_stop)
            finally:
                self.amp = amp
    return Expanding


def test_fft9_3_gain_slope_spans_a_real_drive_step():
    """The gain trend is read over at least 1.1x of drive: a short re-aim right after an
    approach step (+1.3 % drive) showed a rise of 0.15 % and was taken for a flat gain."""
    assert power_tab.gain_slope([(1.0, 10.0)]) == 0.0
    assert power_tab.gain_slope([(1.0, 10.0), (1.05, 10.1)]) == 0.0
    assert power_tab.gain_slope([(1.0, 10.0), (2.0, 11.0), (2.03, 11.01)]) == pytest.approx(
        math.log(1.101) / math.log(2.03))
    assert power_tab.gain_slope([(1.0, 10.0), (2.0, 9.0)]) < 0           # compressing


@pytest.mark.parametrize("a0,max_power,ppd", [(0.2, 0.3, 2), (0.2, 1.0, 2), (0.5, 1.0, 2),
                                              (0.2, 1.0, 3)])
def test_fft9_3_expanding_gain_never_more_than_5_percent_above_the_limit(
        app, monkeypatch, a0, max_power, ppd):
    """A gain that rises with the level put the point aimed at Max. output power up to
    13 % above it (2 steps / decade), against the manual's "never more than 5 %"."""
    cfg = _cfg(max_power=max_power, ppd=ppd, bandwidth=20e3, p_start=0.01)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, _expanding(a0))
    assert w.reasons[0][1] == f"power limit {power_tab.fmt_w(max_power)} reached", st
    top = max(max(p["power"]) for p in pts)
    assert power_tab.LIMIT_NEAR * max_power <= top <= 1.05 * max_power, top


# --------------------------------------------------------------------------- FFT9-4
def test_fft9_4_final_status_gives_the_powers_run_at(app, monkeypatch):
    """Max. output power lowered a little (1 -> 0.99 W) after the first point: the run goes
    on at 0.99 W and the final status said only "3 frequencies at 990 mW"; it now gives
    the range, as the CSV header and the reference key do."""
    cfg = _cfg(mode=0, freqs=[997.0, 2000.0, 4000.0], power=1.0, max_thd=50.0)
    w = freq_tab.FreqSweepWorker(cfg)
    w.point.connect(lambda p: w.set_limits(max_power=0.99))
    pts, st = _run(w, monkeypatch)
    assert len(pts) == 3, st
    assert cfg.run_powers == (0.99, 1.0)
    assert st[-1] == "Done — 3 frequencies at 990 mW–1 W", st[-1]
    assert freq_tab.fmt_run_powers(1.0, 1.0, fmt=power_tab.fmt_w) == "1 W"
    assert freq_tab.fmt_run_powers(0.2, 0.2) == "0.2 W"            # CSV / key unchanged


# --------------------------------------------------------------------------- FFT9-5
def test_fft9_5_output_that_no_longer_follows_stops_the_ramp(app, monkeypatch):
    """Output stage at its end with THD at 2-3 %: the ramp drove the generator from 0.385
    to 12 V pk at a flat 2 W. Now two steps that raise the power by less than a tenth of
    what was asked end it."""
    cfg = _cfg(bandwidth=20e3)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, HardCapAmp)
    reason = w.reasons[0][1]
    assert reason.startswith("output no longer follows the drive at 2"), (reason, st)
    assert HardCapAmp.peak < 1.0                   # V pk (was 12, the generator limit)
    assert pts[-1]["ramp_end"] == reason
    assert max(p["thd"][0] for p in pts) < 5


def test_fft9_5_power_bandwidth_says_why_the_level_was_not_reached(app, monkeypatch):
    cfg = _cfg(mode=1, freqs=[997.0], level=10.0, p_start=0.1, ppd=8)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, HardCapAmp)
    assert pts[0]["reason"].startswith("output no longer follows the drive"), st
    assert st[-1].startswith("Done — ⚠ 1 frequencies, 997 Hz: output no longer follows")
    assert HardCapAmp.peak < 1.0
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    assert "the output no longer followed the drive" in tab.summary.text()


@pytest.mark.parametrize("p_start", [1e-4, 0.01])
def test_fft9_5_compression_and_noise_do_not_stop_the_ramp(app, monkeypatch, p_start):
    """The normal soft-clipping amplifier from the noise floor up runs to its THD limit."""
    cfg = _cfg(bandwidth=20e3, p_start=p_start, ppd=6)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch)
    assert w.reasons[0][1] == "THD limit 10 % reached", st
