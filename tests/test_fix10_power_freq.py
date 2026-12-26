"""Tenth review (2026-12), THD vs power / THD vs frequency findings FFT10-1 ... FFT10-4.
Simulation only: nothing here opens the HS3."""
import html
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                   # noqa: E402
import pytest                                        # noqa: E402
from PySide6.QtCore import QPointF                   # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox   # noqa: E402

import freq_tab                                      # noqa: E402
import power_tab                                     # noqa: E402
import sequence_tab                                  # noqa: E402
import settings_store                                # noqa: E402
import thd_tab                                       # noqa: E402

NAN = float("nan")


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


class ParamAmp(SeededAmp):
    """A varied amplifier (as the ninth review's fuzz): gain, channel imbalance, soft
    clipping at VMAX, gain rising with the level (depth / a0), a gain falling above FC,
    H2 and noise."""
    P = dict(gain=20.0, imb=1.0, vmax=9.0, depth=0.0, a0=0.2, fc=1e9, h2=0.0, noise=1e-4)

    def capture(self, should_stop=None):
        P = self.P
        t = np.arange(self.n) / self.fs
        x = self.amp * np.sin(2 * np.pi * self.f * t + self.rng.uniform(0, 6.3))
        out = []
        for ch in self.chs:
            g = P["gain"] * (P["imb"] if ch == 1 else 1.0) / math.sqrt(1 + (self.f / P["fc"]) ** 2)
            g *= 1 - P["depth"] * math.exp(-self.amp / P["a0"])
            y = P["vmax"] * np.tanh(g * x / P["vmax"])
            y = y + P["h2"] * y * y / P["vmax"]
            y = y - y.mean() + self.rng.normal(0, P["noise"], self.n)
            r = self.range[ch]
            q = 2 * r / 2 ** self.bits
            out.append(np.clip(np.round(y / q) * q, -r, r - q))
        return out


def _param(**kw):
    return type("Param", (ParamAmp,), dict(P=dict(ParamAmp.P, **kw), peak=0.0))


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


def _last_measuring(st):
    return [m for m in st if m.endswith("measuring…")][-1]


# --------------------------------------------------------------------------- FFT10-1
@pytest.mark.parametrize("where,amp,freqs,end,step", [
    # the gain probe of the first frequency
    ("probe", _dead((1,)), [997.0, 2000.0], "997 Hz: No signal on CH2", "gain at a small"),
    # the half-level capture of a later frequency
    ("half", _dead((0,), dead_f=500.0), [100.0, 200.0, 1000.0], "1 kHz: No signal on CH1",
     "gain at half the level"),
    # a levelling step (dead above 0.1 V pk from the generator)
    ("levelling", _dead((0,), level=0.1), [997.0, 2000.0], "997 Hz: No signal on CH1",
     "levelling to 1 W"),
])
def test_fft10_1_fixed_power_no_signal_warns_so_the_sequence_checks_it(
        app, monkeypatch, where, amp, freqs, end, step):
    """THD at fixed power ended "Done — 997 Hz: No signal on CH2 (check the wiring)" with
    no '⚠' and none of the sequence's keywords: the sequence step was recorded ✓ done with
    no result. All three no-signal returns now carry '⚠', so step_ok marks it 'check'."""
    cfg = _cfg(mode=0, freqs=freqs, power=1.0)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, amp)
    assert st[-1] == f"Done — ⚠ {end} (check the wiring)", st[-1]
    assert step in _last_measuring(st), st[-4:]
    assert sequence_tab.step_ok(st[-1]) is False
    assert "lower the power" not in st[-1]


def test_fft10_1_every_no_signal_end_carries_a_warning(app, monkeypatch):
    """Contract C3 on the other two modes (control): THD vs power and Power bandwidth
    already put '⚠' on a ramp ended by a channel without signal."""
    w = power_tab.PowerSweepWorker(_cfg(bandwidth=20e3))
    _, st = _run(w, monkeypatch, _dead((0,)))
    assert "⚠ No signal on CH1" in st[-1] and sequence_tab.step_ok(st[-1]) is False
    w = freq_tab.FreqSweepWorker(_cfg(mode=1, freqs=[997.0], p_start=0.1, ppd=8))
    _, st = _run(w, monkeypatch, _dead((0,)))
    assert st[-1].startswith("Done — ⚠ ") and "No signal on CH1" in st[-1], st[-1]
    assert sequence_tab.step_ok(st[-1]) is False


# --------------------------------------------------------------------------- FFT10-2
def test_fft10_2_other_channel_at_max_thd_is_named(app, monkeypatch):
    """THD level 5 % = Max. THD 5 %, stereo: CH2 passes 5 % at 3.94 W (of 15 W, 0.45 V pk
    of 12) and ends the ramp with CH1 at 4.3 %. The Result box blamed the "power or
    generator limit" for CH1; it now names CH2 at Max. THD."""
    cfg = _cfg(mode=1, freqs=[997.0, 5000.0], level=5.0, max_thd=5.0, p_start=0.1, ppd=8)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch)
    assert [p["reason"] for p in pts] == ["THD limit 5 % reached"] * 2, st
    assert all(p["pmax"][0] is None and p["pmax"][1] for p in pts)
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    text = tab.summary.text()
    assert "5 % not reached at 2 frequencies" in text, text
    assert "CH2 reached Max. THD first" in text, text
    assert "power or generator limit" not in text, text


class SmallRanges(SeededAmp):
    """An HS3 whose top input range is 8 V: the output clips the input before the THD
    level (on the bench an output beyond ±80 V)."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.ranges = [0.2, 0.4, 0.8, 2, 4, 8]


def test_fft10_2_clipped_input_warns_and_is_named(app, monkeypatch):
    """A ramp ended by "an input clipped" gave a plain "Done — 1 frequencies" and the
    Result box blamed the power or generator limit."""
    cfg = _cfg(mode=1, freqs=[997.0], level=10.0, max_thd=30.0, p_start=0.1, ppd=8)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, SmallRanges)
    assert pts[0]["reason"].startswith("an input clipped"), st
    assert st[-1].startswith("Done — ⚠ 1 frequencies, 997 Hz: an input clipped"), st[-1]
    assert sequence_tab.step_ok(st[-1]) is False
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    text = tab.summary.text()
    assert "not reached at 1 frequencies (up to" in text and ": an input clipped)" in text, text
    assert "power or generator limit" not in text, text


def test_fft10_2_miss_cause_per_reason():
    def pt(reason, chs=(0, 1), last=None):
        return dict(reason=reason, chs=list(chs),
                    ramp=[dict(thd=last)] if last is not None else [])
    mc = freq_tab.miss_cause
    assert mc(pt("THD limit 5 % reached", last=[4.3, 5.03]), 0) == "CH2 reached Max. THD first"
    assert mc(pt("THD limit 5 % reached", last=[5.2, 4.1]), 1) == "CH1 reached Max. THD first"
    assert mc(pt("THD limit 5 % reached", last=[5.2, NAN]), 1) == "CH1 reached Max. THD first"
    assert mc(pt("THD limit 5 % reached"), 0) == "the other channel reached Max. THD first"
    assert mc(pt("THD limit 5 % reached", chs=(0,), last=[5.2, NAN]), 0) == "Max. THD reached"
    assert mc(pt("power limit 15 W reached"), 0) == "power limit"
    assert mc(pt("power limit: reached only 7 W"), 0) == "power limit"
    assert mc(pt("generator limit 12 V pk reached"), 0) == "generator limit"
    assert mc(pt("output no longer follows the drive at 2 W"), 0) == \
        "the output no longer followed the drive"
    assert mc(pt("an input clipped (output above the HS3 range)"), 0) == "an input clipped"
    assert mc(pt("no THD at 30 kHz: …"), 0) == "no harmonic in the band"
    assert mc(pt("load changed from 8 Ω to 4 Ω (Amplifier tab): sweep stopped"), 0) == \
        "load changed"


def test_fft10_2_mixed_reasons_are_all_listed(app):
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points = _cfg(mode=1, level=1.0), 1
    tab.points = [
        dict(freq=1e3, pmax=[None, None], below=[None, None], chs=[0], reason="stopped",
             ramp=[], reached=[2.0, 0.0], above=[2.0, None]),
        dict(freq=2e3, pmax=[None, None], below=[None, None], chs=[0],
             reason="power limit 15 W reached", ramp=[], reached=[15.0, 0.0],
             above=[15.0, None]),
        dict(freq=4e3, pmax=[None, None], below=[None, None], chs=[0],
             reason="generator limit 12 V pk reached", ramp=[], reached=[9.0, 0.0],
             above=[9.0, None])]
    tab._update_summary()
    text = tab.summary.text()
    assert "not reached at 2 frequencies (up to 15 W: power limit, generator limit)" in text, text


# --------------------------------------------------------------------------- FFT10-3
@pytest.mark.parametrize("power,peak", [(3.0, 0.7), (5.0, 1.3), (10.0, 3.5)])
def test_fft10_3_fixed_power_output_that_no_longer_follows(app, monkeypatch, power, peak):
    """Output stuck at ~2 W with THD at 2-3 %, set to 5 W: the levelling drove the generator
    1.83 -> 5.75 -> 12 V pk over three frequencies (each starting from the last drive). Now
    two steps that raise the power by less than a tenth of what was asked end the levelling
    of that frequency, the next one starts from the last drive that still raised the output,
    and the status and Result box say so."""
    cfg = _cfg(mode=0, freqs=[997.0, 2000.0, 4000.0], power=power)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, HardCapAmp)
    assert len(pts) == 3, st
    assert HardCapAmp.peak < peak, HardCapAmp.peak                 # V pk (was up to 12)
    assert all(p["no_follow"] and p["off_target"] for p in pts)
    # the drive no longer creeps up from one frequency to the next (3 W: 0.66 -> 0.84 V pk)
    assert max(p["vin"] for p in pts[1:]) <= pts[0]["vin"] * 1.001
    assert all(1.8 < max(p["power"]) < 2.2 and max(p["thd"]) < 5 for p in pts)
    assert st[-1].startswith("Done — ⚠ 3 frequencies at ")
    assert st[-1].endswith("output no longer followed the drive at 3 of them"), st[-1]
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 0, pts
    tab._update_summary()
    text = tab.summary.text()
    assert "output no longer followed the drive at 3 frequencies (997 Hz 2" in text, text


@pytest.mark.parametrize("name,amp,power,max_thd,freqs", [
    ("tube amp, small power", SeededAmp, 0.001, 10.0, [20.0, 1000.0, 20000.0]),
    ("tube amp, 1 W", SeededAmp, 1.0, 10.0, [20.0, 1000.0, 20000.0]),
    ("tube amp near clipping", SeededAmp, 8.0, 10.0, [100.0, 1000.0, 10000.0]),
    ("tube amp past clipping, Max. THD 30 %", SeededAmp, 12.0, 30.0, [1000.0, 5000.0]),
    ("gain falling with frequency", _param(fc=4e3), 5.0, 10.0, [1000.0, 10000.0, 20000.0]),
    ("noise at low power", _param(gain=3.0, noise=5e-3), 0.001, 10.0, [100.0, 1000.0]),
    ("expanding gain", _param(depth=0.3, a0=0.2), 1.0, 10.0, [1000.0, 4000.0]),
    ("one channel 20 dB down", _param(imb=0.1), 1.0, 10.0, [1000.0, 4000.0]),
    ("hard compression", _param(vmax=4.0, h2=0.1), 1.5, 30.0, [1000.0, 4000.0]),
])
def test_fft10_3_valid_runs_are_not_flagged(app, monkeypatch, name, amp, power, max_thd,
                                            freqs):
    """Compressing amplifiers, a gain falling with frequency, noise at low power, an
    expanding gain and a weak channel: the levelling is not cut short and nothing says the
    output no longer followed (as the ninth review's fuzz for FFT9-5)."""
    cfg = _cfg(mode=0, freqs=freqs, power=power, max_thd=max_thd)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, amp)
    assert pts and not any(p.get("no_follow") for p in pts), (name, st[-1])
    assert "no longer follow" not in st[-1] and "No signal" not in st[-1], (name, st[-1])
    assert not st[-1].startswith("FAIL"), st[-1]


# --------------------------------------------------------------------------- FFT10-4
def _power_point(thd, lim, h, thdn=0.06):
    return dict(freq=997.0, vin=0.01, v1=[0.1, NAN], power=[0.00125, NAN],
                thd=[thd, NAN], thdn=[thdn, NAN], h=[h, {}], clip=[False, False],
                range=[0.8, 0.0], chs=[0], thd_limit=[lim, False], n_avail=[9, 0],
                f_high=[80e3, NAN])


def test_fft10_4_power_table_shows_no_nan(app):
    """A harmonic under the noise is NaN in the point: the H2 % / H3 % cells read "nan"
    (48 of 48 rows for a clean amplifier from 1 mW), and an upper-limit THD had no '<'."""
    tab = power_tab.PowerTab()
    tab.cfg = _cfg()
    tab._on_point(_power_point(0.0554, True, {2: NAN, 3: NAN}))
    tab._on_point(_power_point(NAN, False, {}, thdn=NAN))           # no harmonic in band
    tab._on_point(_power_point(0.5, False, {2: 0.4, 3: 0.1}))
    rows = [[tab.table.item(r, c).text() for c in range(tab.table.columnCount())]
            for r in range(tab.table.rowCount())]
    assert not any("nan" in t for row in rows for t in row), rows
    assert rows[0][5:10] == ["< 0.0554", "0.06", "–", "–", "–"], rows[0]
    assert rows[1][5:10] == ["–", "–", "–", "–", "–"], rows[1]
    assert rows[2][5:10] == ["0.5", "0.06", "0.4", "0.1", "+12.0"], rows[2]


def test_fft10_4_power_table_real_ramp_has_no_nan(app, monkeypatch):
    """The reviewer's case: a clean amplifier ramped from 1 mW."""
    class Clean(SeededAmp):
        def capture(self, should_stop=None):
            t = np.arange(self.n) / self.fs
            x = self.amp * np.sin(2 * np.pi * self.f * t + self.rng.uniform(0, 6.3))
            out = []
            for ch in self.chs:
                y = 14.0 * np.tanh(20 * x / 14.0) + self.rng.normal(0, 1e-3, self.n)
                r = self.range[ch]
                q = 2 * r / 2 ** self.bits
                out.append(np.clip(np.round(y / q) * q, -r, r - q))
            return out

    cfg = _cfg(p_start=0.001, max_power=0.05, bandwidth=20e3)
    w = power_tab.PowerSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, Clean)
    tab = power_tab.PowerTab()
    tab.cfg = cfg
    for p in pts:
        tab._on_point(p)
    cells = [tab.table.item(r, c).text() for r in range(tab.table.rowCount())
             for c in range(tab.table.columnCount())]
    assert cells and not any("nan" in t for t in cells), cells[:22]
    assert any(t.startswith("< ") for t in cells)                 # upper-limit THD marked


def test_fft10_4_fixed_power_hover_shows_no_nan(app):
    """THD vs frequency at 12 kHz with a 20 kHz band has no THD and no H2 / H3: the
    readout said "THD nan % … H2 nan % H3 nan %"."""
    tab = freq_tab.FreqTab()
    tab.resize(1200, 800)
    tab.show()
    app.processEvents()
    tab.cfg, tab.mode_of_points = _cfg(mode=0, bandwidth=20e3, power=0.05), 0

    def pt(f, thd, lim, h):
        return dict(freq=f, vin=0.01, v1=[0.63, NAN], power=[0.0499, NAN], thd=[thd, NAN],
                    thdn=[0.0155, NAN], h=[h, {}], clip=[False, False], chs=[0],
                    thd_limit=[lim, False], n_avail=[0 if thd != thd else 9, 0],
                    f_high=[20e3, NAN], target=0.05, gen_limited=False)
    tab.points = [pt(997.0, 0.01, True, {2: NAN, 3: NAN}), pt(12000.0, NAN, False, {})]
    tab._redraw()
    app.processEvents()
    vb = tab.plot.getPlotItem().vb
    texts = []
    for p in tab.points:
        tab._on_mouse(vb.mapViewToScene(QPointF(math.log10(p["freq"]), -2.0)))
        texts.append(html.unescape(tab.key.text()))
    tab.hide()
    assert not any("nan" in t for t in texts), texts
    assert "THD < 0.01 % THD+N 0.0155 % H2 – H3 –" in texts[0], texts[0]
    assert "THD – THD+N 0.0155 % H2 – H3 –" in texts[1], texts[1]
    assert power_tab.fmt_pct(NAN) == "–" and power_tab.fmt_pct(0.0123, True) == "< 0.0123 %"


# ------------------------------------------------------- verifier follow-up (FFT10-3 / 4)
@pytest.mark.parametrize("power,freqs", [
    (15.0, [997.0, 2000.0, 4000.0]),           # the default Max. output power
    (30.0, [997.0, 2000.0, 4000.0]),           # was 12 V pk = the generator limit
    (40.0, [997.0, 2000.0, 50.0]),             # was 7.24 V pk at 50 Hz
])
def test_fft10_3_stuck_output_far_below_the_set_power(app, monkeypatch, power, freqs):
    """Output stuck at 2 W, set to 15-40 W: one x16 step from below the cap to above it
    still counted as following, the next two x16 steps took the generator to 6 V pk, and
    at 30 W to the 12 V pk generator limit, where the point was labelled 'generator limit'
    only. After a step that gave under half the rise asked for, the next asks at most 2x
    the power, and a confirming step at the generator limit still flags the point."""
    cfg = _cfg(mode=0, freqs=freqs, power=power, max_power=power)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, HardCapAmp)
    assert len(pts) == 3, st
    assert HardCapAmp.peak < 2.5, HardCapAmp.peak             # V pk (was 6, 12, 12)
    assert all(p["no_follow"] and not p["gen_limited"] for p in pts), \
        [(p["no_follow"], p["gen_limited"]) for p in pts]
    assert "generator limit" not in st[-1], st[-1]
    assert st[-1].endswith("output no longer followed the drive at 3 of them"), st[-1]


def test_fft10_3_confirming_step_at_the_generator_limit_is_flagged(app, monkeypatch):
    """The step that confirms a stuck output is clamped at the generator limit (1.5 V pk):
    it ended the levelling as 'generator limit' with no_follow unset, so the next
    frequency needed two stuck steps again."""
    cfg = _cfg(mode=0, freqs=[997.0, 2000.0], power=30.0, max_power=30.0, gen_limit=1.5)
    w = freq_tab.FreqSweepWorker(cfg)
    pts, st = _run(w, monkeypatch, HardCapAmp)
    assert len(pts) == 2, st
    assert pts[0]["no_follow"] and pts[0]["gen_limited"], pts[0]
    assert "output no longer followed the drive at 2 of them" in st[-1], st[-1]
    assert HardCapAmp.peak <= 1.5 * (1 + 1e-9)


def test_fft10_4_status_line_shows_no_nan(app, monkeypatch):
    """At 12 kHz with a 20 kHz band there is no THD: the status line read
    "levelling to 50 mW, step 1: CH1 49.9 mW THD nan %, …" at every step, in both modes
    and in the THD vs power worker's own line."""
    w = freq_tab.FreqSweepWorker(_cfg(mode=0, freqs=[997.0, 12000.0], power=0.05,
                                      bandwidth=20e3))
    _, st = _run(w, monkeypatch)
    assert not any("nan" in s for s in st), [s for s in st if "nan" in s][:3]
    assert any(s.startswith("12 kHz (2 of 2), levelling") and "THD –, CH2" in s for s in st)
    assert any(s.startswith("12 kHz: CH1 ") and s.endswith("THD –") for s in st)   # power_tab
    assert any(s.startswith("997 Hz") and "THD 0.0" in s for s in st)              # control
    w = freq_tab.FreqSweepWorker(_cfg(mode=1, freqs=[12000.0], level=1.0, p_start=0.1,
                                      ppd=8, bandwidth=20e3))
    _, st = _run(w, monkeypatch)
    assert not any("nan" in s for s in st), [s for s in st if "nan" in s][:3]


def test_fft10_4_power_bandwidth_step_status(app):
    """Power bandwidth's step line: the highest THD of the channels that have one, '<' for
    an upper limit, '–' for none."""
    w = freq_tab.FreqSweepWorker(_cfg(mode=1))
    w._ramp = []
    st = []
    w.status.connect(st.append)
    p = dict(freq=997.0, power=[0.5, 0.4], chs=[0, 1], thd=[NAN, 0.0123],
             thd_limit=[False, True])
    w._on_step(p)
    w._on_step(dict(p, thd=[NAN, NAN]))
    w._on_step(dict(p, thd=[0.2, 0.0123]))
    assert st == ["997 Hz: 500 mW, THD < 0.0123 %", "997 Hz: 500 mW, THD –",
                  "997 Hz: 500 mW, THD 0.2 %"], st
