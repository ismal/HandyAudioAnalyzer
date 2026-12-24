"""Nineteenth review (2026-12), THD vs power / THD vs frequency: DS19-1 (H3 must lie in the
THD+N band for the THD limit), DS19-2 (mains hum in the harmonics at low test frequencies),
DS19-3 ('< start' where the output fell as THD passed the level), DS19-4 (guide).
Simulators only: nothing here opens the HS3."""
import csv
import math
import os
import re
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                                       # noqa: E402
import pytest                                            # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox   # noqa: E402

import freq_tab                                          # noqa: E402
import power_tab                                         # noqa: E402
import settings_store                                    # noqa: E402
from si_units import parse_freq                          # noqa: E402

NAN = float("nan")


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    """No settling waits, no simulated capture time."""
    clock = SimpleNamespace(sleep=lambda s: None, strftime=time.strftime)
    monkeypatch.setattr(power_tab, "time", clock)
    monkeypatch.setattr(power_tab, "wait", lambda *a, **k: None)
    monkeypatch.setattr(freq_tab, "wait", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def dialogs(monkeypatch, tmp_path):
    out = []
    for name in ("warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: out.append(a[2])))
    monkeypatch.setattr(settings_store, "_documents", lambda: str(tmp_path))
    monkeypatch.setattr(settings_store, "default_folder", lambda: str(tmp_path))
    return out


@pytest.fixture
def no_run(monkeypatch):
    """Start goes as far as starting the worker, which does not run."""
    started = []
    for w in (power_tab.PowerSweepWorker, freq_tab.FreqSweepWorker):
        monkeypatch.setattr(w, "start", lambda self: started.append(self.cfg))
        monkeypatch.setattr(w, "isRunning", lambda self: False)
    return started


def _cfg(**kw):
    c = dict(run=1, mode=0, freqs=[997.0], channels=[0], power=1.0, level=1.0, p_start=0.1,
             ppd=6, n_harm=10, n_avg=1, bandwidth=80e3, record_length=65536, load=8.0,
             max_power=15.0, max_thd=10.0, gen_limit=12.0, mains=50.0, simulate=True,
             open_timeout=1.0)
    c.update(kw)
    return SimpleNamespace(**c)


class Amp(power_tab.SimAmp):
    """Gain 20, the shape of `out` (x: undistorted output, V), hum in V rms per mains line."""
    hum, mains = {}, 50.0

    def __init__(self, cfg):
        super().__init__(cfg)
        self.rng = np.random.default_rng(1)

    def out(self, x):
        return x

    def capture(self, should_stop=None):
        t = np.arange(self.n) / self.fs
        x = 20 * self.amp * np.sin(2 * np.pi * self.f * t + self.rng.uniform(0, 6.3))
        y = self.out(x)
        y = y - y.mean() + self.rng.normal(0, 1e-4, self.n)
        for k, a in self.hum.items():
            y = y + a * math.sqrt(2) * np.cos(2 * np.pi * k * self.mains * t + k)
        res = []
        for ch in self.chs:
            r = self.range[ch]
            q = 2 * r / 2 ** self.bits
            res.append(np.clip(np.round(y / q) * q, -r, r - q))
        return res


class PushPull(Amp):
    """Balanced push-pull amplifier: symmetrical clipping, odd harmonics only."""
    def out(self, x):
        return 12 * np.tanh(x / 12)


class Clean(Amp):
    """0.1 % H2 and 0.05 % H3 at any level: THD 0.1118 %."""
    THD = 100 * math.hypot(1e-3, 5e-4)

    def out(self, x):
        a = 20 * self.amp
        s = x / a
        return a * (s + 1e-3 * (2 * s ** 2 - 1) + 5e-4 * (3 * s - 4 * s ** 3))


class Blocking(Amp):
    """Grid blocking: driven beyond 1.15 x its clipping level the output falls to `drop`."""
    drop = 0.6

    def out(self, x):
        if 20 * self.amp < 11 * 1.15:
            return 11 * np.tanh(x / 11)
        v = 11 * self.drop
        return np.clip(x, -v, v)


def _run(worker, amp, cfg):
    w = worker(cfg)
    pts = []
    w.point.connect(pts.append)
    dev = amp(cfg)
    if cfg.mode == 1:
        w._power_bandwidth(dev, dev.rates())
    elif worker is freq_tab.FreqSweepWorker:
        w._fixed_power(dev, dev.rates())
    else:
        w._sweep(dev, dev.rates(), 0, cfg.freqs[0])
    return pts


def _measure(amp, cfg, f, power=0.1):
    """One THD measurement at f and this power, without the levelling."""
    w, dev = freq_tab.FreqSweepWorker(cfg), amp(cfg)
    fs = w._acquisition(dev, dev.rates(), f)
    vin = math.sqrt(power * cfg.load) / 20
    dev.f, dev.amp = f, vin * math.sqrt(2)
    return w._measure(dev, f, fs, [dev.set_range(2.0, ch) for ch in cfg.channels], vin)


def _pts(rows):
    return [dict(freq=997.0, power=[p, NAN], thd=[t, NAN], chs=[0]) for p, t in rows]


# --------------------------------------------------------------------------- #
# DS19-1: the THD limit needs H3 in the THD+N band
# --------------------------------------------------------------------------- #
def test_ds19_1_start_refuses_a_frequency_with_h2_only(app, dialogs, no_run):
    """'997, 10k' with the default 20 kHz band ran: the 10 kHz ramp of a push-pull amplifier
    showed 0.06 % THD at a true 23 % and ended only at the power limit."""
    tab = power_tab.PowerTab()
    tab.simulate.setChecked(True)
    tab.freqs.setText("997, 10k")
    tab.start()
    assert not no_run and len(dialogs) == 1
    assert "'THD+N band high' to 30 kHz" in dialogs[0] and "10 kHz" in dialogs[0]
    tab.bandwidth.setText("30k")
    tab.start()
    assert len(no_run) == 1 and len(dialogs) == 1


@pytest.mark.parametrize("f", [6.7e3, 7777.0, 9999.0, 13.34e3, 19.99e3])
def test_ds19_1_band_named_in_the_message_is_enough(f):
    """The band as shown (rounded) can be typed in: not refused a second time."""
    with pytest.raises(ValueError, match="THD\\+N band high") as e:
        power_tab.check_band([997.0, f], 20e3)
    band = parse_freq(re.search(r"band high' to ([\d.]+ k?Hz)", str(e.value))[1])
    power_tab.check_band([997.0, f], band)
    assert 3 * f <= band <= 3.05 * f


def test_ds19_1_push_pull_amplifier_stops_at_the_thd_limit(app):
    """Guard (passes before the fix): with the band the message names, the ramp of an
    amplifier with odd harmonics only ends on Max. THD."""
    pts = _run(power_tab.PowerSweepWorker, PushPull, _cfg(freqs=[10e3], bandwidth=30e3))
    assert pts[-1]["ramp_end"].startswith("THD limit")
    assert pts[-2]["thd"][0] < 10 < pts[-1]["thd"][0]


def test_ds19_1_default_sweeps_start(app, dialogs, no_run):
    """Guard: no default run of either tab is refused, nor the frequencies its hint names."""
    p = power_tab.PowerTab()
    p.simulate.setChecked(True)
    p.start()
    p.freqs.setText("997, 43, 23")
    p.start()
    f = freq_tab.FreqTab()
    f.simulate.setChecked(True)
    for mode in (0, 1):
        f.mode.setCurrentIndex(mode)
        f.start()
    assert not dialogs and len(no_run) == 4


def test_ds19_1_power_bandwidth_needs_h3_at_every_frequency(app, dialogs, no_run):
    """Stop 40 kHz with the default 80 kHz band: above 26.7 kHz the power at 1 % came from H2
    alone (1.25 W instead of about 0.4 W on the simulated amplifier)."""
    tab = freq_tab.FreqTab()
    tab.simulate.setChecked(True)
    tab.mode.setCurrentIndex(1)
    tab.fstop.setText("40k")
    tab.start()
    assert not no_run and "'THD+N band high' to 120 kHz" in dialogs[-1]
    tab.bandwidth.setText("120k")
    tab.start()
    assert len(no_run) == 1 and len(dialogs) == 1


def test_ds19_1_nudge_keeps_h3_in_the_band():
    """A point just below a third of the band is not nudged above it (as FHI6-2 for H2)."""
    f = freq_tab.freq_grid(199.5, 2000.0, 1, 50.0, band=600.0)[0]
    assert 3 * f <= 600.0 + 1e-6


def test_ds19_1_fixed_power_marks_points_with_h2_only(app, monkeypatch, tmp_path):
    """997 Hz has H2 ... H10, 8 kHz H2 only, 12 kHz nothing in a 20 kHz band."""
    cfg = _cfg(freqs=[997.0, 8e3, 12e3], bandwidth=20e3)
    tab = freq_tab.FreqTab()
    tab.cfg = cfg
    tab.points = _run(freq_tab.FreqSweepWorker, PushPull, cfg)
    tab._redraw()
    text = tab.summary.text()
    assert "H2 only (▲) at 1 frequencies from 8 kHz" in text and "to 24 kHz" in text
    assert "▲ THD of H2 only" in tab.key.text()
    assert [freq_tab.thd_note(p, 0) for p in tab.points] == ["", " (H2 only)", ""]
    thd = tab.curves[0]                                     # first quantity: THD
    assert list(thd.opts["symbol"]) == ["o", "t1"]
    path = str(tmp_path / "f.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.export_csv()
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    i = next(j for j, r in enumerate(rows) if r and r[0] == "freq_hz")
    col = rows[i].index("harmonics_in_thd")
    assert [r[col] for r in rows[i + 1:]] == ["H2-H10", "H2", ""]


def test_ds19_1_no_mark_with_the_default_band(app):
    """Guard: 20 kHz with the 80 kHz band has H2 ... H4, no mark."""
    cfg = _cfg(freqs=[997.0, 20e3])
    tab = freq_tab.FreqTab()
    tab.cfg = cfg
    tab.points = _run(freq_tab.FreqSweepWorker, PushPull, cfg)
    tab._redraw()
    assert "H2 only" not in tab.summary.text() + tab.key.text()


# --------------------------------------------------------------------------- #
# DS19-2: mains hum in the harmonics at low test frequencies
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_ds19_2_default_grid_keeps_hum_out_of_thd(app, monkeypatch, mains):
    """0.1 W and 5 mV hum: THD read 0.57 % (50 Hz mains, 20.4 Hz) and 0.59 % (60 Hz mains,
    63 Hz) at a true 0.112 %. The mains is 0.03 Hz off nominal."""
    monkeypatch.setattr(Clean, "hum", {1: 2e-3, 2: 5e-3, 3: 0.75e-3, 4: 1.5e-3, 6: 0.5e-3})
    monkeypatch.setattr(Clean, "mains", mains + 0.03)
    grid = [f for f in freq_tab.freq_grid(20.0, 20e3, 6, mains, band=80e3) if f < 100]
    got = [_measure(Clean, _cfg(mains=mains), f)["thd"][0] for f in grid]
    assert len(got) == 5
    assert max(got) < 1.05 * Clean.THD and min(got) > 0.98 * Clean.THD, list(zip(grid, got))


@pytest.mark.parametrize("mains", [50.0, 60.0])
@pytest.mark.parametrize("ppd", [3, 6, 10, 20])
def test_ds19_2_grid_stays_in_its_limits(mains, ppd):
    """Guard: at most 4 % from the even spacing, rising, inside the range, and unchanged
    where no mains line can meet a harmonic."""
    grid = freq_tab.freq_grid(20.0, 20e3, ppd, mains, band=80e3)
    plain = np.geomspace(20.0, 20e3, len(grid))
    assert max(abs(a / b - 1) for a, b in zip(grid, plain)) <= 0.04 + 1e-9
    assert all(b > a for a, b in zip(grid, grid[1:]))
    assert grid[0] >= 20.0 and grid[-1] <= 20e3
    for f, g in zip(plain, grid):
        if f > 400:
            base = freq_tab.avoid_mains(float(f), mains, hi=20e3)
            assert g == pytest.approx(base, rel=1e-12)


def test_ds19_2_both_tabs_give_the_mains_to_the_sweep(app, no_run):
    """The narrower sums beside a mains line need the mains frequency of the Amplifier tab."""
    for tab in (power_tab.PowerTab(), freq_tab.FreqTab()):
        tab.simulate.setChecked(True)
        tab.setup = SimpleNamespace(load_ohm=lambda: 8.0, max_power_w=lambda: 15.0,
                                    max_thd_pct=lambda: 10.0, gen_limit_vpk=lambda: 12.0,
                                    mains_hz=lambda: 60.0)
        tab.start()
    assert [c.mains for c in no_run] == [60.0, 60.0]


def test_ds19_2_point_with_hum_is_marked(app, monkeypatch, tmp_path):
    """52 Hz on 50 Hz mains: H2 lies 4 Hz from 100 Hz, too close for a 1.3 s record. The point
    is marked in the Result box, the readout and the CSV; without hum it is not."""
    cfg = _cfg(freqs=[52.0])
    clean = _measure(Clean, cfg, 52.0)
    monkeypatch.setattr(Clean, "hum", {2: 5e-3})
    p = _measure(Clean, cfg, 52.0)
    assert p["thd"][0] > 1.05 * Clean.THD and p["hum"][0]
    assert not clean["hum"][0] and clean["thd"][0] == pytest.approx(Clean.THD, rel=0.02)
    tab = freq_tab.FreqTab()
    tab.cfg, tab.points = cfg, [p]
    tab._redraw()
    assert "may include hum: at 52 Hz" in tab.summary.text()
    assert freq_tab.thd_note(p, 0) == " (may include hum)"
    path = str(tmp_path / "f.csv")
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (path, "")))
    tab.export_csv()
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r]
    assert rows[-2][-1] == "may_include_hum" and rows[-1][-1] == "yes"
    tab.points = [clean]
    tab._redraw()
    assert "include hum" not in tab.summary.text()


def test_ds19_2_thd_plus_n_and_the_level_stay(app, monkeypatch):
    """Guard: THD+N still holds the hum, and nothing of the fundamental's skirt."""
    p = _measure(Clean, _cfg(), 62.0)
    assert p["thdn"][0] == pytest.approx(Clean.THD, rel=0.02)
    monkeypatch.setattr(Clean, "hum", {2: 5e-3})
    p = _measure(Clean, _cfg(), 62.0)
    want = math.hypot(Clean.THD, 100 * 5e-3 / p["v1"][0])
    assert p["thdn"][0] == pytest.approx(want, rel=0.02)
    assert p["power"][0] == pytest.approx(0.1, rel=0.01)


def test_ds19_2_thd_at_20_hz_is_in_the_result_box(app):
    """The first point may lie up to 4 % above 20 Hz (20.8 Hz with 60 Hz mains): the Result
    box gave no 'THD at 20 Hz' then."""
    tab = freq_tab.FreqTab()
    tab.cfg = _cfg(mains=60.0)
    tab.points = [dict(freq=f, chs=[0], power=[1.0, NAN], thd=[0.1, NAN], thdn=[0.2, NAN],
                       h=[{}, {}], clip=[False, False], thd_limit=[False, False])
                  for f in (freq_tab.freq_grid(20.0, 20e3, 6, 60.0, band=80e3)[0], 1e3, 20e3)]
    tab._update_summary()
    assert "THD at 20 Hz: 0.1 %" in tab.summary.text()


# --------------------------------------------------------------------------- #
# DS19-3: the output falls at the step where THD passes the level
# --------------------------------------------------------------------------- #
def test_ds19_3_power_at_thd_when_the_output_falls():
    pts = _pts([(1.0, 0.5), (4.15, 5.4), (5.74, 8.0), (4.17, 28.9)])
    assert power_tab.power_at_thd(pts, 0, 10.0) == 5.74       # was None
    assert 1.0 < power_tab.power_at_thd(pts, 0, 1.0) < 4.15   # guard: interpolated as before


@pytest.mark.parametrize("drop", [0.7, 0.5])
def test_ds19_3_summary_shows_the_last_power_below_the_level(app, monkeypatch, drop):
    """An amplifier that blocks when overdriven: 'P at 10 %' read '< start'."""
    monkeypatch.setattr(Blocking, "drop", drop)
    tab = power_tab.PowerTab()
    pts = _run(power_tab.PowerSweepWorker, Blocking, _cfg(p_start=0.1))
    assert pts[-1]["power"][0] < pts[-2]["power"][0] and pts[-1]["thd"][0] > 10
    for p in pts:
        tab._on_point(p)
    assert tab.summary.item(0, 5).text() == power_tab.fmt_w(pts[-2]["power"][0])


def test_ds19_3_start_only_when_no_point_is_below_the_level(app):
    """'< start' where THD is above the level at every point (guard); an amplifier with 1.4 %
    of hum at 10 mW that is below 1 % at full power never reached 1 %: '> 8 W'."""
    tab = power_tab.PowerTab()

    def cells(rows):
        tab.points = _pts(rows)
        tab._fill_summary()
        return [tab.summary.item(0, j).text() for j in range(2, 6)]

    assert cells([(0.01, 1.4), (1.0, 2.0), (8.0, 4.0)])[0] == "< start"
    assert cells([(0.01, 1.4), (0.1, 0.5), (8.0, 0.8)])[0] == "> 8 W"
    assert cells([(0.01, NAN), (0.1, NAN)]) == ["–"] * 4


def test_ds19_3_power_bandwidth(app):
    """The Result box said '10 % not reached' though THD had passed it at every frequency."""
    cfg = _cfg(mode=1, freqs=[600.0, 997.0, 1500.0], level=10.0)
    pts = _run(freq_tab.FreqSweepWorker, Blocking, cfg)
    for p in pts:
        last, below = p["ramp"][-1], p["ramp"][-2]
        assert last["power"][0] < below["power"][0]
        assert p["pmax"][0] == below["power"][0] and p["below"][0] is None
    tab = freq_tab.FreqTab()
    tab.cfg, tab.mode_of_points, tab.points = cfg, 1, pts
    tab._update_summary()
    assert "not reached" not in tab.summary.text() and "at 1 kHz" in tab.summary.text()


# --------------------------------------------------------------------------- #
# DS19-4: the testing guide
# --------------------------------------------------------------------------- #
def test_ds19_4_guide_names_the_band():
    path = os.path.join(ROOT, "docs", "AMPLIFIER_TESTING_GUIDE.md")
    with open(path, encoding="utf-8") as fh:
        text = " ".join(fh.read().split())
    assert "H3 above 20 kHz is not measured" not in text
    assert "Harmonics above *THD+N band high* (default 80 kHz) are not measured" in text
