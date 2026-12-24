"""Twentieth review, Hum & noise tab and B+ sag (HB20-1 … HB20-9).

HB20-1  tap test: a pencil that bounces gives two thumps, no ringing or slow part.
HB20-2  B+ sag: hum does not end the run (THD of the harmonics decides), and distortion of a
        small signal is no full power: no verdict then.
HB20-3  crackle hunter, one channel logged: nothing says "in this channel only".
HB20-4  pulses of a record that began late are still pulses.
HB20-5  tap test: Range is the HS3's own, at the tip times the probe.
HB20-6  tap test: the tail of a decaying rattle that flickers is no crackle.
HB20-7  B+ ripple map: Expected follows the mains frequency.
HB20-8  B+ sag: a negative supply's sag has the same sign in the table, the result and the CSV.
HB20-9  B+ sag: the first level is that of the THD vs power sweep, 10 mV rms, with 1 mV before
        it; the drive goes up in small steps, so a gain read too low cannot overshoot.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import csv
import json
import math
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox               # noqa: E402

import bplus                                                          # noqa: E402
import bplus_analysis as ba                                           # noqa: E402
import crackle                                                        # noqa: E402
import crackle_analysis as ca                                         # noqa: E402
import power_tab                                                      # noqa: E402
import settings_store                                                 # noqa: E402
import tap_analysis as ta                                             # noqa: E402
import tap_test                                                       # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import theme
    for name in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    monkeypatch.setattr(theme, "QSettings",
                        lambda *a, **k: QSettings(str(tmp_path / "q.ini"), QSettings.IniFormat))
    for m, name in ((bplus, "SIM_TIME"), (crackle, "SIM_TIME"), (tap_test, "SIM_WAIT_MAX")):
        monkeypatch.setattr(m, name, 0.0)


# --------------------------------------------------------------------------- #
# HB20-1, HB20-6: the tap's decay and its bursts
# --------------------------------------------------------------------------- #
FS, N = ta.FS, ta.N_REC
PRE = int(round(ta.PRE_S * FS))
T = (np.arange(N) - PRE) / FS


def _band(x, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return np.fft.irfft(X * ((f > lo) & (f < hi)), len(x))


def _blow(g, t0, a):
    """One touch of the pencil: a damped thump of 40-160 Hz and a click of a ms or two."""
    u, on = T - t0, T >= t0
    y, n = np.zeros(N), np.zeros(N)
    f, z = g.uniform(40, 160), g.uniform(0.15, 0.5)
    y[on] = np.exp(-2 * np.pi * f * z * u[on]) * np.sin(2 * np.pi * f * u[on])
    n[on] = g.normal(0, 1, on.sum()) * np.exp(-u[on] / g.uniform(0.8e-3, 2.5e-3))
    return a * (y + g.uniform(0.1, 0.5) * _band(n, 200, 8000))


def _tap(kind, seed):
    g = np.random.default_rng(1000 + seed)
    hum = 0 if g.random() < 0.33 else 10 ** g.uniform(-4, -2.7)
    noise = 10 ** g.uniform(-4.3, -3.6)

    def rec(y):
        x = y + g.normal(0, noise, N)
        for k, v in ((1, 0.5), (2, 1), (3, 0.2), (4, 0.3)):
            x = x + math.sqrt(2) * hum * v * np.sin(2 * np.pi * 50.02 * k * T + g.uniform(0, 6.28))
        return x
    level, pk = ta.idle_noise(rec(0), FS)
    a = ta.trigger_level(level, pk, 5.0) * 10 ** g.uniform(0.3, 1.2)
    y, u = _blow(g, 0, a), np.maximum(T, 0)
    if kind == "bounce":
        y = y + _blow(g, g.uniform(0.05, 0.4), g.uniform(0.2, 0.8) * a)
    elif kind == "early bounce":
        y = y + _blow(g, g.uniform(0.025, 0.05), g.uniform(0.2, 0.8) * a)
    elif kind == "ring":
        y = y + (a * g.uniform(0.4, 2) * (T > 0) * 10 ** (-u / g.uniform(0.1, 0.8))
                 * np.sin(2 * np.pi * 10 ** g.uniform(2.7, 3.8) * u))
    elif kind == "rattle":
        y = y + (a * g.uniform(0.4, 1) * (T > 0) * 10 ** (-u / g.uniform(0.15, 0.5))
                 * _band(g.normal(0, 2, N), 500, 6000))
    elif kind == "crackle":
        for d in np.sort(g.uniform(0.01, 0.4, int(g.integers(5, 10)))):
            y = y + _blow(g, d, a * g.uniform(0.4, 1.2))
    return ta.analyze(rec(y), FS, PRE, level)["kind"]


@pytest.mark.parametrize("kind, want, least", [
    ("single", "quiet", 40),            # guard
    ("bounce", "quiet", 36),            # was 4 … 20 of 40: "ring" or "slow" of a healthy tube
    ("early bounce", "quiet", 39),      # "rings at 46 Hz for 70 ms": three periods
    ("ring", "ring", 40),               # guard
    ("rattle", "slow", 34),             # was 12 of 40: "crackle"
    ("crackle", "crackle", 36)])        # guard
def test_hb20_1_6_kinds_of_tap(kind, want, least):
    got = [_tap(kind, s) for s in range(40)]
    assert got.count(want) >= least, {k: got.count(k) for k in set(got)}


def test_hb20_1_the_longest_run():
    on = np.array([1, 2, 3, 10, 11, 12, 13, 30])
    assert ta._longest_run(on, 1) == (10, 13)
    assert ta._longest_run(on, 7) == (1, 13)
    assert ta._longest_run(on, 100) == (1, 30)
    assert ta._longest_run(np.array([5]), 3) == (5, 5)


# --------------------------------------------------------------------------- #
# HB20-5
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("probe", [1.0, 10.0, 100.0])
def test_hb20_5_tap_range_is_the_converters(monkeypatch, probe):
    """±8 V with a ×10 probe set the HS3 to ±0.8 V: ±8 V at the tip, clipped by a tap."""
    asked = []

    class Probe(tap_test.SimTap):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.k = [probe, probe]

        def set_range(self, v, ch):
            asked.append(v / probe)
            return super().set_range(v, ch)
    monkeypatch.setattr(tap_test, "SimTap", Probe)
    w = tap_test.TapWorker(SimpleNamespace(
        simulate=True, channels=[0], range=8.0, factor=5.0, run=1, open_timeout=1.0,
        mains=50.0, coupling_ac=True))
    w.tap.connect(lambda *a: w.stop())
    t0 = time.monotonic()
    monkeypatch.setattr(w, "isInterruptionRequested", lambda: time.monotonic() - t0 > 20)
    w.run()
    assert asked and asked[0] == 8.0


# --------------------------------------------------------------------------- #
# HB20-3, HB20-4: the crackle hunter
# --------------------------------------------------------------------------- #
CFS, CN = crackle.FS, crackle.N


class _Pulses:
    """Hum and 100.04 Hz pulses (a rectifier) in CH1 and maybe CH2; `late`: {record: s} by
    which that record began later than the time given for it; `pops`: times of own crackles."""

    def __init__(self, cfg):
        self.c, self.t, self.i = cfg, 0.0, 0
        self.g = np.random.default_rng(cfg.seed)

    def configure(self, bits, fs, n, fs_min=None):
        self.fs, self.n = fs, n
        return fs, n

    def set_range(self, v, ch):
        return 0.8

    def elapsed(self):
        return self.t

    def close(self):
        pass

    def capture(self, should_stop=None):
        t = self.t + self.c.late.get(self.i, 0.0) + self.g.normal(0, 1e-4) + np.arange(self.n) / self.fs
        self.i += 1
        out = []
        for ch in self.c.channels:
            x = (self.g.normal(0, 1.5e-4, self.n) + 2.8e-3 * np.sin(2 * np.pi * 50.02 * t)
                 + 1e-3 * np.sin(2 * np.pi * 100.04 * t + 1))
            if ch in self.c.pulses:
                q = np.mod(t, 1 / 100.04)
                x = x + 6e-3 * np.exp(-q / 1.2e-4) * np.sin(2 * np.pi * 8e3 * q)
            for p in self.c.pops:
                u = np.maximum(t - p, 0)
                x = x + 0.02 * (t > p) * np.exp(-u / 1.5e-4) * np.sin(2 * np.pi * 6e3 * u)
            q = 1.6 / 65536
            out.append(np.round(x / q) * q)
        self.t += self.n / self.fs + 0.02 + abs(self.g.normal(0, 0.002))
        return out


def _log(monkeypatch, late=None, channels=(0, 1), pulses=(0,), pops=(), duration=8.0):
    monkeypatch.setattr(crackle, "SimCrackle", _Pulses)
    w = crackle.CrackleWorker(SimpleNamespace(
        simulate=True, channels=list(channels), range=0.8, duration=duration, factor=8.0, mains=50.0,
        run=1, open_timeout=1.0, seed=0, late=late or {}, pulses=pulses, pops=pops))
    rec, fail = [], []
    w.record.connect(rec.append)
    w.failed.connect(fail.append)
    w.run()
    assert not fail and rec
    s = ca.summarize(rec, [e for r in rec for e in r["events"]], list(channels))
    return s, ca.verdict(s, list(channels))


@pytest.mark.parametrize("late", [0.0, 2e-3, 4e-3])
def test_hb20_4_pulses_of_a_late_record_are_pulses(monkeypatch, late):
    """2 or 4 ms late: its 60-odd pulses were CH1's own crackle, 'a part in this channel'."""
    s, v = _log(monkeypatch, {6: late})
    c = s["ch"][0]
    assert c["n_pulse"] > 500 and c["n_only"] <= 2 and s["n_both"] == 0
    assert not any("CH1" in t and "crackles" in t for _, t in v)


def test_hb20_4_guard_a_crackle_between_the_pulses_is_none(monkeypatch):
    g = np.random.default_rng(4)
    pops = tuple(np.sort(g.uniform(0.5, 7.5, 10)))
    s, _ = _log(monkeypatch, pulses=(), pops=pops)
    assert s["ch"][0]["n_pulse"] == 0 and s["n_both"] >= 7


@pytest.mark.parametrize("ch", [0, 1])
def test_hb20_3_one_channel_logged_blames_no_part(monkeypatch, tmp_path, ch):
    """A crackle that both channels share, seen with one of them logged, was 'in this channel
    only: a part in it'."""
    pops = tuple(np.linspace(0.5, 7.4, 8))
    s, v = _log(monkeypatch, channels=(ch,), pulses=(), pops=pops)
    text = " ".join(t for _, t in v)
    assert f"CH{ch + 1} crackles" in text and "log CH1 + CH2 to tell which" in text
    assert "only" not in text and [lv for lv, t in v if "crackles" in t] == ["warn"]
    # guard: with both logged, the shared one is named
    s2, v2 = _log(monkeypatch, pulses=(), pops=pops)
    assert s2["n_both"] >= 6 and "log CH1 + CH2" not in " ".join(t for _, t in v2)


def test_hb20_3_the_csv_does_not_say_only_this_channel(monkeypatch, tmp_path):
    for chs, blank in (((0,), True), ((0, 1), False)):
        s, _ = _log(monkeypatch, channels=chs, pulses=(), pops=(1.0, 2.0, 3.0), duration=3.5)
        monkeypatch.setattr(ca, "summarize", lambda *a, _s=s, **k: _s)
        page = SimpleNamespace(channels=list(chs), records=[], events=[], more=None)
        p = tmp_path / "c.csv"
        crackle.write_csv(str(p), page)
        row = next(r for r in csv.reader(open(p, encoding="utf-8")) if r[:2] == ["CH1", "events"])
        assert row[3] == "only this channel" and (row[4] == "") == blank
        monkeypatch.undo()


# --------------------------------------------------------------------------- #
# HB20-2, HB20-8, HB20-9: B+ sag
# --------------------------------------------------------------------------- #
class _Amp(bplus.SimSag):
    """Gain, limit (V pk), hum (V rms), crossover notch (V pk) and sag of cfg.m; no noise to
    speak of. Remembers the largest power it gave."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.m, self.top, self.levels, self.powers = cfg.m, 0.0, [], []
        self.rng = np.random.default_rng(1)

    def set_amplitude(self, a):
        super().set_amplitude(a)
        self.levels.append(a)

    def start_gen(self, kind, f, amplitude):
        self.levels.append(amplitude)
        return super().start_gen(kind, f, amplitude)

    def capture(self, should_stop=None):
        m, t = self.m, np.arange(self.n) / self.fs
        v = min(m["gain"] * self.amp, m["top"])
        b = 330.0 * (1 - m["sag"] * v / m["top"])
        x = m["gain"] * self.amp * np.sin(2 * np.pi * self.f * t)
        if m["notch"]:
            x = (np.sign(x) * np.maximum(np.abs(x) - m["notch"], 0)
                 + m["inside"] * np.clip(x, -m["notch"], m["notch"]))
        y = np.clip(x, -m["top"], m["top"])
        if self.amp > 0:
            self.powers.append(float(np.max(np.abs(y))) ** 2 / 16)
            self.top = max(self.top, self.powers[-1])
        for k, q in ((1, 0.4), (2, 1.0), (3, 0.15)):
            y = y + math.sqrt(2) * m["hum"] * q * np.sin(2 * np.pi * 50.02 * k * t + k)
        y = y + self.rng.normal(0, 1e-4, self.n)
        z = b + 3 * np.sin(2 * np.pi * 100.04 * t) + self.rng.normal(0, 3e-3, self.n)
        out = []
        for ch, q in ((0, y), (1, z)):
            r = self.r[ch]
            out.append(np.clip(np.round(q / (r / 32768)) * (r / 32768), -r, r))
        return out


def _sag(monkeypatch, thd=10.0, power=5.0, **m):
    monkeypatch.setattr(bplus, "SimSag", _Amp)
    monkeypatch.setattr(bplus, "_wait", lambda *a, **k: None)
    cfg = SimpleNamespace(run=1, f=1000.0, steps=10, settle=0.5, load=8.0, max_power=power,
                          max_thd=thd, gen_limit=12.0, simulate=True, mains=50.0, open_timeout=1.0,
                          m=dict(dict(gain=12.0, top=math.sqrt(2 * 5.2 * 8), hum=0.002, notch=0.0,
                                      inside=0.3, sag=0.2), **m))
    w = bplus.SagWorker(cfg)
    pts, st, fail = [], [], []
    w.point.connect(pts.append)
    w.status.connect(st.append)
    w.failed.connect(fail.append)
    w.run()
    assert not fail, fail
    idle, steps = bplus.SagPage.split(pts)
    return SimpleNamespace(steps=steps, st=st, s=ba.sag_summary(steps, idle), dev=w._dev, idle=idle)


@pytest.mark.parametrize("thd", [10.0, 3.0])
@pytest.mark.parametrize("hum", [0.002, 0.02, 0.08])
def test_hb20_2_hum_does_not_end_the_run(monkeypatch, thd, hum):
    """20 mV of hum is 10 % THD+N of 0.2 V: the run ended there, 'Done', sag 1 %, 'stiff'."""
    r = _sag(monkeypatch, thd=thd, hum=hum)
    assert r.s["full"] and r.s["sag_pct"] == pytest.approx(20.0, abs=1.5)
    assert r.steps[-1]["p_w"] > 3.5
    assert all(p["thd_pct"] <= p["thdn_pct"] * 1.001 for p in r.steps)


@pytest.mark.parametrize("thd, notch", [(3.0, 0.1), (5.0, 0.25), (5.0, 0.4), (10.0, 0.6)])
def test_hb20_2_distortion_of_a_small_signal_is_no_full_power(monkeypatch, thd, notch):
    """A crossover notch. With 0.25 and 0.6 V the first gain is read in it, the first level is
    higher than the second, and the second's lower gain is no clipping."""
    r = _sag(monkeypatch, thd=thd, notch=notch)
    assert r.steps[-1]["clipped"] and not r.steps[-1]["compressed"] and r.steps[-1]["p_w"] < 1.0
    assert not r.s["full"] and "no verdict" in r.s["text"] and "crossover distortion" in r.s["text"]


def test_hb20_2_guard_real_clipping_is_full_power(monkeypatch):
    # clips far below Max. output power: still the full power of this amplifier
    r = _sag(monkeypatch, power=15.0, top=math.sqrt(2 * 2.5 * 8))
    last = r.steps[-1]
    assert last["clipped"] and last["compressed"] and last["p_w"] < 0.25 * 15 and r.s["full"]
    assert "Done: THD " in r.st[-1] and "over the limit" in r.st[-1]


def test_hb20_2_harmonics_only():
    fs, n, f = 97656.25, 65536, 1000.0
    t = np.arange(n) / fs
    x = (np.sin(2 * np.pi * f * t) + 0.03 * np.sin(4 * np.pi * f * t + 1)
         + 0.04 * np.cos(6 * np.pi * f * t))
    want = 0.05 / math.sqrt(2)
    assert ba.harmonic_rms(x, fs, f) == pytest.approx(want, rel=1e-6)
    hum = 0.2 * np.sin(2 * np.pi * 50.02 * t) + 0.3 * np.sin(2 * np.pi * 100.04 * t) + 0.5
    assert ba.harmonic_rms(x + hum, fs, f) == pytest.approx(want, rel=0.01)


def test_hb20_9_the_first_level_is_1_mv_then_10(monkeypatch):
    """50 mV pk into an amplifier with 35 mV input sensitivity: 3x Max. output power."""
    assert bplus.GAIN_VIN == pytest.approx(power_tab.PROBE_VRMS * math.sqrt(2))
    r = _sag(monkeypatch, gain=250.0, power=5.0)
    assert r.dev.levels[0] == pytest.approx(0.001414, rel=1e-3)
    assert r.dev.top < 1.15 * 5.0 and r.s["full"]
    # a power amplifier: the gain is read at 10 mV rms, as the THD vs power sweep
    r = _sag(monkeypatch)
    assert r.dev.levels[1] == pytest.approx(0.01414, rel=1e-3)


@pytest.mark.parametrize("gain", [1000.0, 2200.0])
def test_hb20_9_an_input_for_5_mv(monkeypatch, gain):
    """A guitar amplifier: 10 mV rms is 4x full power, before anything was measured."""
    r = _sag(monkeypatch, gain=gain, power=5.0, top=math.sqrt(2 * 15 * 8))
    assert r.dev.powers[0] < 0.2 * 5.0 and r.dev.top < 1.1 * 5.0
    assert r.steps[0]["p_w"] == pytest.approx(0.05, rel=0.1) and len(r.steps) == 10


@pytest.mark.parametrize("inside", [0.15, 0.08, 0.04])
@pytest.mark.parametrize("notch", [0.2, 0.3, 0.5, 1.0])
def test_hb20_9_a_gain_read_in_the_crossover_notch(monkeypatch, notch, inside):
    """Output tubes almost cut off at idle: the gain at 10 mV is a tenth of the real one, and
    the first level, planned at 0.05 W, was 7 to 14 W with Max. output power at 5 W."""
    r = _sag(monkeypatch, gain=20.0, notch=notch, inside=inside, top=math.sqrt(2 * 15 * 8))
    n = r.dev.levels.index(r.steps[0]["vin"]) + 1
    assert max(r.dev.powers[:n + 1]) < 0.1 * 5.0 and r.dev.top < 1.1 * 5.0


def test_hb20_9_a_lead_that_comes_off_on_the_way_up(monkeypatch):
    # CH1 off after the first two readings: no level is driven higher to make up for it
    cap = _Amp.capture

    def off(self, should_stop=None):
        x1, x2 = cap(self, should_stop)
        return [x1 * (len(self.powers) < 2) + 1e-5, x2]
    monkeypatch.setattr(_Amp, "capture", off)
    monkeypatch.setattr(bplus, "SimSag", _Amp)
    with pytest.raises(AssertionError, match="CH1"):
        _sag(monkeypatch, gain=2.0)
    monkeypatch.setattr(_Amp, "capture", cap)


def test_hb20_2_the_text_names_the_power_it_was_read_at():
    """A verdict from a stage that has more gain in class A: read at 12 % of the power."""
    idle = dict(b_plus=400.0, lines={1: 0.1, 2: 1.0})
    last = dict(b_plus=372.0, p_w=0.6, lines={1: 0.1, 2: 1.0}, clipped=True, compressed=True,
                max_power=5.0)
    s = ba.sag_summary([last], idle)
    assert s["full"] and s["level"] == "ok"
    assert "Read at 12 % of Max. output power" in s["text"] and "raise Max. THD" in s["text"]
    s = ba.sag_summary([dict(last, p_w=4.0)], idle)                 # guard
    assert s["level"] == "ok" and "Read at" not in s["text"]
    s = ba.sag_summary([dict(last, compressed=False)], idle)
    assert "no verdict" in s["text"] and "Max. output power is set far above" in s["text"]


def test_hb20_8_a_negative_supply(monkeypatch, tmp_path):
    def p(kind, b, w):
        return dict(kind=kind, b_plus=b, p_w=w, v_rms=1.0, vin=0.1,
                    thdn_pct=None if kind == "idle" else 11.0,
                    thd_pct=None if kind == "idle" else 10.5, clipped=kind != "idle",
                    compressed=True, capped=False, max_power=15.0, lines={1: 0.1, 2: 0.2},
                    present={1: True, 2: True}, run=1, simulated=True)
    page = bplus.SagPage()
    for q in (p("idle", -60.0, 0.0), p("step", -54.0, 15.0)):
        page.add_point(q)
    col = bplus.SAG_COLS.index("Sag")
    assert page.table.item(1, col).text().startswith("10.0")       # was "-10.0 %"
    assert ba.sag_pct(-60.0, -54.0) == pytest.approx(10.0) == ba.sag_pct(60.0, 54.0)
    assert ba.sag_pct(-60.0, -66.0) == pytest.approx(-10.0)
    assert page.table.item(1, bplus.SAG_COLS.index("THD")).text() == "10.50 %"
    assert page.table.columnCount() == len(bplus.SAG_COLS)


# --------------------------------------------------------------------------- #
# HB20-7
# --------------------------------------------------------------------------- #
def test_hb20_7_expected_follows_the_mains(app, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings
    import tiepie_gui
    if hasattr(tiepie_gui, "QSettings"):
        monkeypatch.setattr(tiepie_gui, "QSettings", lambda *a, **k: QSettings(
            str(tmp_path / "q.ini"), QSettings.IniFormat))
    w = tiepie_gui.MainWindow()
    w._offer_save = lambda *a: True
    page = w.hum.ripple.page
    page.set_rows_text(json.dumps([["Res", 0, "", "47"], ["choke", 2, "10", "47"],
                                   ["RC", 1, "4.7k", "47"]]))

    def want(f):
        q = 2 * math.pi * 2 * f
        return [20 * math.log10(abs(1 - q * q * 10 * 47e-6)),
                20 * math.log10(math.hypot(1, q * 4700 * 47e-6))]
    for i, f in ((1, 60.0), (0, 50.0), (1, 60.0)):
        w.amp.mains.setCurrentIndex(i)
        app.processEvents()
        assert w.amp.mains_hz() == f
        got = [float(page.table.item(r, bplus.C_EXP).text().split()[0]) for r in (1, 2)]
        assert got == pytest.approx(want(f), abs=0.06)
