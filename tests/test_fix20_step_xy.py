"""Twentieth review: Square & stability, XY transfer and the drive test (SQ20-1 … SQ20-4,
OD20-1).

SQ20-1  square wave: ringing that the amplifier clips is no tilt and no higher level.
SQ20-2  XY transfer: below 200 Hz a crossover kink is said to be uncertain, found or not.
SQ20-3  overload recovery: two bursts of 20 ms in a record are found at 4 … 5 kHz as well.
SQ20-4  a Load changed during a capture does not stop the run by the old load's power.
OD20-1  drive test: a record's power is that of the drive it was taken with, also when the
        generator limit is lowered meanwhile.

Simulated devices only, no HS3. "Guard" cases passed before the change too.
"""
import math
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                    # noqa: E402
import pytest                                                         # noqa: E402
from PySide6.QtWidgets import QApplication                            # noqa: E402

import drive_mode as dm                                               # noqa: E402
import step_analysis as sa                                            # noqa: E402
import step_tab                                                       # noqa: E402
import test_drive_mode as tdm                                         # noqa: E402
import xy_tab                                                         # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


# --------------------------------------------------------------------------- #
# SQ20-1
# --------------------------------------------------------------------------- #
N = 10000                                   # one averaged period


def _ringing(f0, z, limit, kind, f, noise=3e-4):
    """One period (edges at 10 and 60 %) of a ±1 square wave through a resonance f0, ζ z,
    then limited at `limit` × the plateau: hard, or with a knee."""
    t = np.arange(N) / (N * f)
    w0, tau, s = 2 * np.pi * f0, t % (0.5 / f), np.zeros(N)
    wd = w0 * math.sqrt(1 - z * z)
    for k in range(6):
        u = tau + k * 0.5 / f
        s += ((-1) ** k * -2 * np.exp(-z * w0 * u)
              * (np.cos(wd * u) + z / math.sqrt(1 - z * z) * np.sin(wd * u)))
    y = np.where(t < 0.5 / f, 1, -1) * (1 + s)
    y = (np.clip(y, -limit, limit) if kind == "hard"
         else y / (1 + np.abs(y / limit) ** 6) ** (1 / 6))
    return np.roll(y, N // 10) + np.random.default_rng(1).normal(0, noise, N)


def test_sq20_1_clipped_ringing_is_no_tilt():
    """30 kHz, ζ 0.05, clipped at 1.2 × the plateau: tilt 99.9 %, level 1.20 for 1.00, no
    overshoot; 20 kHz with a knee: tilt −4.9 %."""
    for case in ((30e3, 0.05, 1.2, "hard", 1e3), (20e3, 0.08, 1.4, "knee", 1e3)):
        m = sa.square_metrics(_ringing(*case), 1 / case[4])
        assert abs(m["tilt"]) < 1.5 and m["edge_pp"] == pytest.approx(m["pp"], rel=0.02), case
        assert math.isfinite(m["overshoot"]) and 8 < m["overshoot"] < 60


def test_sq20_1_random_clipped_rings():
    # 14 of these 90 were more than 5 % wrong in level or tilt
    bad = 0
    for i in range(90):
        g = np.random.default_rng([5, i])
        case = (10 ** g.uniform(4.05, 5.0), g.uniform(0.03, 0.35), g.uniform(1.03, 1.85),
                ("hard", "knee")[i % 2], (1e3, 500.0, 200.0)[i % 3])
        m = sa.square_metrics(_ringing(*case), 1 / case[4])
        bad += abs(m["edge_pp"] / m["pp"] - 1) > 0.05 or abs(m["tilt"] or 0) > 5
    assert bad <= 2


@pytest.mark.parametrize("f0, z, up, down, kind", [
    (13003, 0.046, 1.79, 1.41, "knee"), (12978, 0.042, 1.55, 1.64, "knee"),
    (12952, 0.057, 1.39, 1.78, "hard"), (17184, 0.053, 1.60, 1.70, "hard"),
    (15706, 0.122, 1.34, 1.67, "knee")])
def test_sq20_1_a_ring_clipped_differently_up_and_down(f0, z, up, down, kind):
    """The output limits at another level each way: tilt 13 … 100 %, the level 22 … 39 % too
    high, and with it a stop for a power that was not there."""
    m = sa.square_metrics(np.maximum(_ringing(f0, z, up, kind, 1e3), -down), 1e-3)
    assert m["edge_pp"] / 2 == pytest.approx(1.0, abs=0.04) and abs(m["tilt"]) < 1.5


@pytest.mark.parametrize("fl", [3.0, 10.0, 30.0, 80.0])
@pytest.mark.parametrize("ring", [None, (30e3, 0.1), (8e3, 0.2)])
def test_sq20_1_guard_a_real_tilt_is_still_measured(fl, ring):
    """An LF roll-off of one pole at fl, with and without ringing on it, at 200 Hz."""
    f = 200.0
    y = _ringing(*ring, 10.0, "hard", f, 0.0) if ring else np.roll(
        np.where(np.arange(N) < N // 2, 1.0, -1.0), N // 10)
    q = np.fft.rfftfreq(N, 1 / (N * f))
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(q > 0, 1 / (1 - 1j * fl / np.maximum(q, 1e-9)), 0)
    y = np.fft.irfft(np.fft.rfft(y) * h, N) + np.random.default_rng(1).normal(0, 3e-4, N)
    m = sa.square_metrics(y, 1 / f)
    want = 100 * math.tanh(np.pi * fl * 0.5 / f)          # settled: the plateau about its mean
    assert m["tilt"] == pytest.approx(want, abs=max(0.3, 0.03 * want))


# --------------------------------------------------------------------------- #
# SQ20-2
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("f, told", [(20.0, True), (50.0, True), (150.0, True), (200.0, False),
                                     (1000.0, False)])
@pytest.mark.parametrize("kink", [True, False])
def test_sq20_2_a_kink_below_200_hz_is_uncertain(f, told, kink):
    x = np.linspace(-1, 1, 401)
    m = dict(kink=kink, g_zero=0.8 if kink else 1.0, g_pos=1.0, g_neg=1.0, kind_pos="linear",
             kind_neg="linear", peak_pos=4.0, peak_neg=-4.0, dev_pos=0.0, dev_neg=0.0,
             dev_rms=0.0, gain=x[-1], phase=0.0, inverted=False)
    tab = xy_tab.XYTab()
    tab._summary(dict(mode=1, f=f, power=1.0, round=1, chans={0: dict(m=m, clip=False)}))
    text = tab.summary.text()
    assert ("uncertain below about 200 Hz" in text) == told
    assert ("⚠ crossover kink" in text) == kink
    tab.deleteLater()


# --------------------------------------------------------------------------- #
# SQ20-3
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("f", [1000.0, 4000.0, 5000.0])
@pytest.mark.parametrize("od", [0, 6])
def test_sq20_3_two_short_bursts_are_always_found(f, od):
    """20 ms bursts every 0.67 s in a record of two periods, at every start: 7 … 30 % of the
    starts at 4 and 5 kHz found none ('no burst found')."""
    fs, n, per = step_tab.REC_FS, step_tab.N_REC, step_tab.REC_NBUF / step_tab.REC_FA
    quiet = 10 ** (-(20 + od) / 20)
    for start in np.linspace(0, per, 25)[:-1]:
        t = start + np.arange(n) / fs
        y = 9 * np.where(t % per < 0.02, 1.0, quiet) * np.sin(2 * np.pi * f * t)
        if od:
            y = np.clip(y, -4.5, 4.5)
        at, amp, _ = sa.envelope(y, fs, f)
        assert len(sa.burst_ends(at, amp)) >= 1, start


# --------------------------------------------------------------------------- #
# SQ20-4
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["square", "xy"])
@pytest.mark.parametrize("at", [1, 2, 3, 4])
def test_sq20_4_a_load_changed_during_a_capture(monkeypatch, mode, at):
    """8 Ω → 2 Ω in the at-th capture of a run at its power limit: the record at the old level
    counted as 4 × the power, 'above the limit'."""
    monkeypatch.setattr(step_tab.time, "sleep", lambda s: None)
    mod, base, cls = ((step_tab, "SimStep", step_tab.StepWorker) if mode == "square"
                      else (xy_tab, "SimXY", xy_tab.XYWorker))
    n = [0]
    run = {}

    class Dev(getattr(mod, base)):
        def acquire(self, *a):
            out = super().acquire(*a)
            n[0] += 1
            if n[0] == at:
                run["w"].set_setup(load=2.0, max_power=10.0, **(
                    {"level": math.sqrt(20)} if mode == "square" else {"power": 5.0}))
            return out
    monkeypatch.setattr(mod, base, Dev)
    w = run["w"] = cls(SimpleNamespace(
        run=1, mode=0 if mode == "square" else 1, freq=1000.0, osc_freq=1000, rec_freq=1000,
        level=8.94, power=9.9, burst_ms=50, overdrive=6, averages=2, repeat=False, load_note="",
        channels=[0] if mode == "square" else [0, 1], load=8.0, max_power=10.0, gen_limit=10.0,
        simulate=True, grid=False, probes=(1.0, 1.0), motorboat=False))
    st, fail = [], []
    w.status.connect(st.append)
    w.failed.connect(fail.append)
    w.run()
    assert not fail, fail
    assert n[0] < at or any(s.startswith("Done") for s in st)


# --------------------------------------------------------------------------- #
# OD20-1
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("step", [1, 3, 6])
@pytest.mark.parametrize("gain", [0.0, None])
def test_od20_1_the_power_is_that_of_the_record(monkeypatch, step, gain):
    """The limit halved during the record of a step: it was listed with the drive after it, a
    quarter of its power, a hump in the current curves."""
    drive, half = [], {}
    old = dm.SimPushPull.acquire
    old_step = dm.DriveWorker._step

    def acquire(self, fs, n):
        out = old(self, fs, n)
        drive.append(self.amp)
        if half.get("n") == step and "done" not in half and self.kind == "Sine":
            half["done"] = True
            half["w"].set_gen_limit(self.amp / 2)
        return out

    def one(self, dev, *a):
        half.update(w=self)
        r = old_step(self, dev, *a)
        half["n"] = half.get("n", 0) + 1
        points.append((r[0]["vgen"], drive[-1], r[0]["power"], r[0]["d1"]))
        return r
    points = []
    monkeypatch.setattr(dm.SimPushPull, "acquire", acquire)
    monkeypatch.setattr(dm.DriveWorker, "_step", one)
    import drive_analysis as da
    model = da.PushPullModel(load=8.0, **dm.SIM)
    o = tdm._run(tdm._cfg(turns=0.0 if gain is None else 25.0,
                          gain=model.gain() if gain is None else 0.0))
    assert not o["failed"] and half.get("done")
    for shown, true, _, _ in points:
        assert shown == pytest.approx(true, rel=1e-6)
    # at one power one current: no hump
    p = sorted((q[2], q[3]) for q in points[1:])
    assert all(b[1] >= a[1] * 0.97 for a, b in zip(p, p[1:]))
