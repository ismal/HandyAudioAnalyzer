"""
Bias & balance, "Output stage under drive": the worker, the simulated push-pull pair and the
page of plots. The analysis is in drive_analysis.py.

Wiring as the Bias mode: CH1 and CH2 across an unbypassed sense resistor (1–10 Ω) in each
output tube's cathode, DC coupled, 1:1; the generator drives the amplifier input; the dummy
load on the secondary. The run reads the idle currents (generator off), then steps the sine
up in power (log steps from the start power) until Max. output power, the generator limit,
or the output stops following the drive (clipping). Each step settles, captures 65 536
samples at 16 bit and folds them onto one period. Live trim repeats one step until Stop.

Power: from the difference current and the transformer's turns ratio when known (it follows
compression), else from the amplifier gain; the limit is judged on the larger of the two.
"""

import math
import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout,
                               QWidget)

import drive_analysis as da
from hs3_common import Aborted, driver_error, no_test_signal
from power_tab import LogAxis
from step_tab import SimStep, StepHS3, StepWorker
from thd_tab import CH_COLORS

FREQS = (40.0, 1000.0, 10000.0)
N_REC = 65536
FS_LOW = 97656.25          # 16 bit, up to 2 kHz: 0.67 s records
FS_HIGH = 195312.5         # 16 bit, 10 kHz: 0.34 s records (19.5 samples a period)
SETTLE_S = 1.0             # after a level change: coupling capacitors, bias shift
CATHODE_MAX_V = 2.5        # idle reading above this: not a 1–10 Ω sense resistor
START_VPK = 0.005          # first drive without a known gain
MAX_STEP = 2.0             # the drive rises at most 2× (6 dB) a step …
MAX_STEP_LOW = 4.0         # … or 4× (12 dB) while below a tenth of the start power
LIMIT_TRIES = 3            # steps aimed at Max. output power (past the last grid step)
LIMIT_NEAR = 0.95          # stop once a step is this close to Max. output power
LIMIT_AIM = 0.97           # the last step aims this far below it
FOLLOW_FRAC = 0.1          # the difference current rising less than 10 % of the drive (dB) …
FOLLOW_COUNT = 2           # … twice in a row: clipping, or a bypassed cathode resistor
IDLE_MIN_A = 1e-3           # a cathode with a mean current below this: lead off, or amplifier off
MIN_AC_A = 0.2e-3          # below 0.2 mA of AC per tube the phase is not judged
NO_AC_VPK = 0.05           # from 50 mV pk drive on, a difference current below MIN_AC_A is
                           # no AC current at all (bypassed cathode resistors)
MAX_STEPS = 40
LIVE_LOW = 0.9             # Live trim: a reading from 0.9× …
LIVE_HIGH = 1.1            # … to 1.1× the Live-trim power is at it; above, the drive is
                           # lowered to it (review OS11-1)
DRIVE_PLOT = ["H2 / H3 of the difference current", "Conduction angle", "Phase error"]

# the simulated pair: tube B with 16 % less K at about the same idle current (its gm mismatch
# shows only under drive), a little phase error, a 25 : 1 transformer
SIM = dict(idle=(0.0352, 0.0360), g0=10.0, k_ratio_b=0.8, phase_deg=1.5, grid_gain=30.0,
           v_clip=28.0, bias_shift=0.0015, turns=25.0)


class SimPushPull(SimStep):
    """Two output tubes (drive_analysis.PushPullModel) read across the sense resistors,
    with 100 Hz ripple, the HS3's noise, ranges and quantisation (SimStep.acquire)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.model = da.PushPullModel(load=cfg.load, **SIM)

    def _channel(self, ch, fs, n, t0):
        t = t0 + np.arange(n) / fs
        amp = self.amp if self.kind == "Sine" else 0.0
        i = self.model.currents(amp, self.f, t)[ch]
        mains = self.cfg.mains
        v = i * self.cfg.r_ohm[ch] + (1.5e-3, 2.2e-3)[ch] * np.sin(2 * np.pi * 2 * mains * t)
        return v / self.cfg.probes[ch]


def first_drive(c, p=None):
    """The first generator level: for the power p (default the start power) from the gain,
    never above the level the gain gives for Max. output power × LIMIT_AIM, else START_VPK.
    Live trim passes the lower of the start power and the Live-trim power (review OS11-1)."""
    p = c.p_start if p is None else p
    if c.gain:
        p = min(p, c.max_power * LIMIT_AIM)
        v = math.sqrt(2 * p * c.load) / c.gain
    else:
        v = START_VPK
    return min(v, c.gen_limit)


def targets(p_start, max_power, ppd):
    """Log-spaced power steps from p_start up to Max. output power."""
    out = []
    k = 0
    while True:
        p = p_start * 10 ** (k / ppd)
        if p > max_power * LIMIT_NEAR:
            break
        out.append(p)
        k += 1
    return out


class LoadChanged(Aborted):
    """Load changed on the Amplifier tab during the run."""


class DriveWorker(StepWorker):
    idle = Signal(dict)
    point = Signal(dict)

    def __init__(self, cfg):
        super().__init__(cfg)
        self._p_per_v2 = None        # the last step's power (limit) per generator V pk²

    def _check_pending(self, pending):
        """As StepWorker, but a changed Load ends the run, as in the other power runs: the
        steps before it keep the power into the old load, and the next was aimed with it, up
        to twice Max. output power (review OD22-2)."""
        load = pending.pop("load", None)
        old = self.cfg.load
        if load is not None and old and abs(load - old) > 1e-9 * max(1.0, abs(old), abs(load)):
            raise LoadChanged(f"load changed from {old:g} Ω to {load:g} Ω (Amplifier tab): "
                              "measurement stopped, start again")

    def _drive_cap(self):
        """The highest drive allowed now: the generator limit, and the level for Max. output
        power from the gain and from the last step's power per drive². A Max. output power
        lowered on the Amplifier tab then lowers the drive at once inside a settle or
        capture, not only after the step (review OS11-3). The steps aim at most at
        LIMIT_AIM × Max. output power, so the cap does not bite on them otherwise."""
        c = self.cfg
        caps = [getattr(c, "gen_limit", None)]
        p_max = getattr(c, "max_power", None)
        if p_max is not None and p_max > 0:
            if c.gain and c.load:
                caps.append(math.sqrt(2 * p_max * c.load) / c.gain)
            if self._p_per_v2:
                caps.append(math.sqrt(p_max / self._p_per_v2))
        caps = [x for x in caps if x is not None]
        return min(caps) if caps else None

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            dev = SimPushPull(c) if c.simulate else StepHS3(probe=False)   # own probe factors
            no_test_signal(dev)                 # the idle currents are read first (R24-11)
            dev.should_stop, dev.amp_cap = self._stopping, self._cap_now
            fs_max = dev.set_resolution(16)
            fs = min(fs_max, FS_HIGH if c.f > 2000 else FS_LOW)
            f = da.coherent_freq(c.f, fs, N_REC)
            rng = [dev.set_range(ch, 8) for ch in (0, 1)]
            # ---- idle: generator off
            self.status.emit("Reading the idle currents…")
            fs_a, xs, clip = self._capture(dev, fs, N_REC, rng)
            v = [xs[ch] * c.probes[ch] for ch in (0, 1)]
            for ch in (0, 1):
                dc = float(np.mean(v[ch]))
                if clip[ch] or abs(dc) > CATHODE_MAX_V:
                    raise RuntimeError(
                        f"CH{ch + 1} reads {dc:.3g} V at idle: not across a 1–10 Ω sense "
                        f"resistor (a cathode-bias resistor, or the wrong node). This mode "
                        f"needs fixed bias with an unbypassed sense resistor in each output "
                        f"tube's cathode.")
                if dc / c.r_ohm[ch] < IDLE_MIN_A:
                    raise RuntimeError(
                        f"CH{ch + 1}: hardly any idle current ({dc * 1e3:.2f} mV across "
                        f"{c.r_ohm[ch]:g} Ω). Is the amplifier on and CH{ch + 1} across the "
                        f"cathode resistor?")
            idle = da.idle_reading(v[0], v[1], c.r_ohm[0], c.r_ohm[1])
            idle.update(run=c.run, fs=fs_a, f=f)
            self.idle.emit(idle)
            if c.live_w:
                self._run_live(dev, c, f, fs, rng, idle)
            else:
                self._run_steps(dev, c, f, fs, rng, idle)
        except LoadChanged as e:
            self.status.emit(f"Done — ⚠ {e}")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                try:
                    if self._driven:
                        self._tone_off(dev)
                except Exception:
                    pass
                dev.close()

    # ---------------------------------------------------------------- one step
    def _drive(self, dev, f, amp):
        if self._driven is None:
            f_act = dev.standard("Sine", f, amp)      # the tone starts at a low level
            self._driven = amp
            return f_act or f
        self._set_amp(dev, amp)
        return None

    def _step(self, dev, c, f, fs, rng, idle, amp):
        """Set the drive, settle, capture and analyse. Returns (metrics, amp now); the
        metrics' vgen is the drive of the record. A generator limit lowered while it was taken
        lowers the drive after it: with that one its power was up to 4x too low, a false hump
        in the current curves (review OD20-1)."""
        self._settle(SETTLE_S, dev)
        fs_a, xs, clip = self._capture(dev, fs, N_REC, rng)
        now = self._sync_after_capture(dev, amp)
        amp = self._captured if self._captured is not None else amp
        va, vb = (xs[ch] * c.probes[ch] for ch in (0, 1))
        m = da.step_metrics(va, vb, fs_a, f, c.r_ohm[0], c.r_ohm[1], idle,
                            turns=c.turns or None, load=c.load)
        shown, lim = da.power(m, c.gain, amp, c.load)
        if lim and amp:
            self._p_per_v2 = lim / amp ** 2
        # a Max. output power lowered during the last record: lower the drive now; the
        # reading keeps the drive it was taken at (review OS11-3)
        self._adopt_limit()
        cap = self._drive_cap()
        if cap is not None and self._driven is not None and self._driven > cap:
            self._set_amp(dev, cap)
        m.update(run=c.run, vgen=amp, power=shown, power_limit=lim,
                 p_gain=da.power_gain(c.gain, amp, c.load), clip=list(clip),
                 range=[rng[ch] * c.probes[ch] for ch in (0, 1)], t=time.time())
        if any(clip):
            raise RuntimeError("An input clipped on its largest range: the sense resistors "
                               "carry more than the HS3 can read. Check the wiring.")
        for ch, key, at_idle in ((0, "mean_a", "i_a"), (1, "mean_b", "i_b")):
            # as the idle reading: with one lead off the difference current halves, the power
            # known from it alone reads a quarter, and the drive went on to 3.3 times Max.
            # output power (review OD23-1). A tube's mean current does not fall to 0 under drive
            if m[key] < IDLE_MIN_A:
                raise RuntimeError(
                    f"CH{ch + 1}: no cathode current any more ({da.fmt_ma(m[key])}, "
                    f"{da.fmt_ma(idle[at_idle])} at idle). Is its lead off? The output power is not "
                    "known without it, so the run stopped.")
        if min(m["ac_a"], m["ac_b"]) > MIN_AC_A and da.in_phase(m):
            raise RuntimeError(
                f"The two AC currents are in phase ({m['rel_phase_deg']:.0f}° apart), not in "
                f"antiphase: one shared cathode resistor read twice, or a probe on the wrong "
                f"tube. Each output tube needs its own sense resistor.")
        return m, now

    def _next_amp(self, c, amp, m, goal):
        lim = m["power_limit"]
        top = MAX_STEP_LOW if lim is None or lim < 0.1 * c.p_start else MAX_STEP
        if lim is None or lim <= 0:
            scale = top
        else:
            scale = min(top, max(1.0, math.sqrt(goal / lim)))
        new = amp * scale
        if c.gain:                 # never above the level the gain gives for the limit
            new = min(new, math.sqrt(2 * c.max_power * LIMIT_AIM * c.load) / c.gain)
        return min(new, c.gen_limit)

    # ---------------------------------------------------------------- the steps
    def _run_steps(self, dev, c, f, fs, rng, idle):
        self._adopt_limit()
        amp = first_drive(c)
        f_act = self._drive(dev, f, amp)
        if f_act:
            f = f_act
        prev = None
        stuck = 0
        aimed = 0
        done = None
        for i in range(MAX_STEPS):
            if self._stop:
                raise Aborted
            self.status.emit(f"Step {i + 1}: generator {amp * 1e3:.1f} mV pk…")
            m, amp = self._step(dev, c, f, fs, rng, idle, amp)
            m["step"] = i
            self.point.emit(m)
            self._adopt_limit()
            lim = m["power_limit"]
            if lim is not None and lim >= LIMIT_NEAR * c.max_power:
                done = f"Reached Max. output power ({c.max_power:g} W)."
                break
            used = m["vgen"]                # the drive of this record; amp: the drive now
            if prev is not None and used > prev["vgen"] * 1.05 and prev["d1"] > 0:
                asked = 20 * math.log10(used / prev["vgen"])
                got = 20 * math.log10(max(m["d1"], 1e-12) / prev["d1"])
                # no AC current to speak of at a drive any power amplifier answers counts
                # as not following too (noise alone can rise from step to step)
                dead = m["d1"] < MIN_AC_A and used >= NO_AC_VPK
                stuck = stuck + 1 if got < FOLLOW_FRAC * asked or dead else 0
                if stuck >= FOLLOW_COUNT:
                    done = ("The difference current no longer rises with the drive: the "
                            "amplifier clips (or the cathode resistors are bypassed, so the "
                            "AC goes through the capacitor).")
                    break
            if amp >= c.gen_limit * 0.999:
                done = f"Reached the generator limit ({c.gen_limit:g} V pk)."
                break
            prev = m
            # the next grid step well above this one (not a sliver above an undershoot)
            grid = [p for p in targets(c.p_start, c.max_power, c.ppd)
                    if lim is None or p > lim * 10 ** (0.5 / c.ppd)]
            if grid:
                goal = grid[0]
            else:
                aimed += 1
                if aimed > LIMIT_TRIES:
                    done = (f"Stopped at {da.fmt_w(lim)}: the output compresses below Max. "
                            f"output power ({c.max_power:g} W).")
                    break
                goal = c.max_power * LIMIT_AIM
            amp = self._next_amp(c, used, m, goal)
            self._drive(dev, f, amp)
        else:
            done = f"{MAX_STEPS} steps."
        self.status.emit("Done: " + done)

    # ---------------------------------------------------------------- live trim
    def _run_live(self, dev, c, f, fs, rng, idle):
        self._adopt_limit()
        goal = min(c.live_w, c.max_power * LIMIT_AIM)
        # never above the Live-trim power: a start power left high is not driven first
        # (review OS11-1)
        amp = first_drive(c, min(c.p_start, goal))
        f_act = self._drive(dev, f, amp)
        if f_act:
            f = f_act
        reached = False
        n = 0
        while not self._stop:
            m, amp = self._step(dev, c, f, fs, rng, idle, amp)
            self._adopt_limit()
            goal = min(c.live_w, c.max_power * LIMIT_AIM)
            lim = m["power_limit"]
            if not reached:
                m["step"] = n
                self.point.emit(m)
                n += 1
                if lim is not None and lim > LIVE_HIGH * goal:
                    # above the Live-trim power: lower the drive to it (review OS11-1)
                    amp = min(m["vgen"] * math.sqrt(goal / lim), c.gen_limit)
                    self._drive(dev, f, amp)
                    self.status.emit(f"Live trim: going to {da.fmt_w(goal)}…")
                    continue
                if lim is not None and lim >= LIVE_LOW * goal or amp >= c.gen_limit * 0.999:
                    reached = True
                else:
                    amp = self._next_amp(c, m["vgen"], m, goal)
                    self._drive(dev, f, amp)
                    self.status.emit(f"Live trim: going to {da.fmt_w(goal)}…")
                    continue
            m["live"] = True
            self.point.emit(m)
            self.status.emit(f"Live trim at {da.fmt_w(m['power'])}: trim the AC balance for "
                             f"minimum H2 (Stop to end)")
            # above Max. output power (lowered on the Amplifier tab) or well above the
            # Live-trim power: back to it (review OS11-1)
            if lim is not None and (lim > c.max_power or lim > LIVE_HIGH * goal):
                amp = min(m["vgen"] * math.sqrt(goal / lim), c.gen_limit)
                self._drive(dev, f, amp)
        self.status.emit("Stopped")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def _fmt_axis_w(p):
    return da.fmt_w(p)


class DrivePage(QWidget):
    """The plots of the mode: one period of both currents per step, the mean currents, the
    imbalance and a chosen quantity against power, and the large live-trim readout."""

    def __init__(self):
        super().__init__()
        self.big = QLabel("")
        self.big.setTextFormat(Qt.RichText)
        self.big.setAlignment(Qt.AlignCenter)
        f = QFont()
        f.setPointSize(13)
        self.big.setFont(f)
        self.big.setVisible(False)
        self.period = pg.PlotWidget()
        self.period.setLabel("bottom", "Phase", units="°")
        self.period.setLabel("left", "Cathode current", units="A")
        self.mean = self._power_plot("Mean current", "A")
        self.imbal = self._power_plot("Imbalance", "%")
        self.extra = self._power_plot("", "")
        self.choice = QComboBox()
        self.choice.addItems(DRIVE_PLOT)
        self.choice.setToolTip("What the bottom-right plot shows against power.")
        for p in (self.period, self.mean, self.imbal, self.extra):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(60)
            p.addLegend(offset=(8, 8))
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(self.period, 0, 0)
        grid.addWidget(self.mean, 0, 1)
        grid.addWidget(self.imbal, 1, 0)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Show"))
        row.addWidget(self.choice, 1)
        right.addLayout(row)
        right.addWidget(self.extra, 1)
        grid.addLayout(right, 1, 1)
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.big)
        v.addLayout(grid, 1)

    @staticmethod
    def _power_plot(label, units):
        p = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", _fmt_axis_w)})
        p.setLogMode(x=True, y=False)
        p.setLabel("bottom", "Output power")
        if label:
            p.setLabel("left", label, units=units)
        return p

    def clear(self):
        for p in (self.period, self.mean, self.imbal, self.extra):
            p.clear()

    def draw(self, points, idle, live=None, h2_min=None):
        """Redraw from the steps (dicts of drive_analysis.step_metrics + power) and the idle
        reading; live: the last live-trim reading (big readout), or None."""
        self.clear()
        col_a, col_b = CH_COLORS[0], CH_COLORS[1]
        pts = [p for p in points if p.get("power")]
        # one period per step, the newest strongest (the live-trim reading last)
        shown = pts[-8:] + ([live] if live is not None else [])
        for k, p in enumerate(shown):
            alpha = int(80 + 175 * (k + 1) / len(shown))
            x = np.arange(len(p["cycle_a"])) * 360.0 / len(p["cycle_a"])
            last = k == len(shown) - 1
            ca = pg.mkColor(col_a)
            ca.setAlpha(alpha)
            cb = pg.mkColor(col_b)
            cb.setAlpha(alpha)
            self.period.plot(x, p["cycle_a"], pen=pg.mkPen(ca, width=2 if last else 1),
                             name=f"A (CH1) {da.fmt_w(p['power'])}" if last else None)
            self.period.plot(x, p["cycle_b"], pen=pg.mkPen(cb, width=2 if last else 1),
                             name=f"B (CH2) {da.fmt_w(p['power'])}" if last else None)
        if idle:
            for key, col in (("i_a", col_a), ("i_b", col_b)):
                self.period.addItem(pg.InfiniteLine(idle[key], angle=0, pen=pg.mkPen(
                    col, style=Qt.DashLine)))
        if not pts:
            self.big.setVisible(live is not None)
            if live is not None:
                self.big.setText(live_html(live, idle, h2_min))
            return
        pw = np.array([p["power"] for p in pts])
        order = np.argsort(pw)
        pw = pw[order]

        def series(key):
            return np.array([pts[i][key] for i in order], float)

        sym = dict(symbol="o", symbolSize=5)
        self.mean.plot(pw, series("mean_a"), pen=pg.mkPen(col_a, width=2),
                       symbolBrush=col_a, name="A (CH1)", **sym)
        self.mean.plot(pw, series("mean_b"), pen=pg.mkPen(col_b, width=2),
                       symbolBrush=col_b, name="B (CH2)", **sym)
        if idle:
            for key, col in (("i_a", col_a), ("i_b", col_b)):
                self.mean.addItem(pg.InfiniteLine(idle[key], angle=0, pen=pg.mkPen(
                    col, style=Qt.DashLine)))
        self.imbal.plot(pw, series("ac_balance_pct"), pen=pg.mkPen("#2ca02c", width=2),
                        symbolBrush="#2ca02c", name="AC balance B/A − 1", **sym)
        self.imbal.plot(pw, series("dc_diff_pct"), pen=pg.mkPen("#9467bd", width=2),
                        symbolBrush="#9467bd", name="DC difference A − B", **sym)
        self.imbal.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen("#7f7f7f")))
        which = self.choice.currentIndex()
        if which == 0:
            self.extra.setLabel("left", "Difference current", units="%")
            self.extra.plot(pw, series("h2_pct"), pen=pg.mkPen("#d62728", width=2),
                            symbolBrush="#d62728", name="H2", **sym)
            self.extra.plot(pw, series("h3_pct"), pen=pg.mkPen("#ff7f0e", width=2),
                            symbolBrush="#ff7f0e", name="H3", **sym)
        elif which == 1:
            self.extra.setLabel("left", "Conduction angle", units="°")
            self.extra.plot(pw, series("cond_a"), pen=pg.mkPen(col_a, width=2),
                            symbolBrush=col_a, name="A (CH1)", **sym)
            self.extra.plot(pw, series("cond_b"), pen=pg.mkPen(col_b, width=2),
                            symbolBrush=col_b, name="B (CH2)", **sym)
            lim, kind = da.class_a_limit(pts)
            if kind == "limit":
                self.extra.addItem(pg.InfiniteLine(math.log10(lim), angle=90, pen=pg.mkPen(
                    "#7f7f7f", style=Qt.DashLine), label="class A",
                    labelOpts=dict(position=0.1, color="#7f7f7f")))
        else:
            self.extra.setLabel("left", "Phase error", units="°")
            self.extra.plot(pw, series("phase_err_deg"), pen=pg.mkPen("#17becf", width=2),
                            symbolBrush="#17becf", name="180° − |∠ B/A|", **sym)
        self.big.setVisible(live is not None)
        if live is not None:
            self.big.setText(live_html(live, idle, h2_min))


def live_html(m, idle, h2_min=None):
    """The large live-trim readout: H2 of the difference current (with the lowest reading
    of this trim), DC imbalance, AC balance."""
    low = f" (lowest {h2_min:.2f} %)" if h2_min is not None else ""
    cells = [
        (f"H2 of i_d{low}", f"{m['h2_pct']:.2f} %", "#d62728"),
        ("DC imbalance A − B", da.fmt_ma(m["dc_diff"]), "#9467bd"),
        ("AC balance B/A − 1", f"{m['ac_balance_pct']:+.1f} %", "#2ca02c"),
    ]
    tds = "".join(f"<td align='center' style='padding:10px'><span style='color:{col}; "
                  f"font-size:24pt; font-weight:bold'>{val}</span><br>{name}</td>"
                  for name, val, col in cells)
    return (f"<table width='100%'><tr>{tds}</tr></table>"
            f"<span style='color:#666666'>at {da.fmt_w(m['power'])} · means "
            f"{da.fmt_ma(m['mean_a'])} / {da.fmt_ma(m['mean_b'])} (idle "
            f"{da.fmt_ma(idle['i_a'])} / {da.fmt_ma(idle['i_b'])})</span>")


def summary_html(points, idle, cfg, notes=()):
    """The Result box."""
    if not idle:
        return ""
    lines = [f"Idle: A (CH1) {da.fmt_ma(idle['i_a'])}, B (CH2) {da.fmt_ma(idle['i_b'])} "
             f"(difference {da.fmt_ma(idle['i_a'] - idle['i_b'])})"]
    pts = sorted([p for p in points if p.get("power") and not p.get("live")],
                 key=lambda p: p["power"])
    if pts:
        top = pts[-1]
        lines.append(f"At {da.fmt_w(top['power'])}: means {da.fmt_ma(top['mean_a'])} / "
                     f"{da.fmt_ma(top['mean_b'])}, AC balance {top['ac_balance_pct']:+.1f} %, "
                     f"phase error {top['phase_err_deg']:.1f}°, H2(i_d) {top['h2_pct']:.2f} %, "
                     f"peaks {da.fmt_ma(top['peak_a'])} / {da.fmt_ma(top['peak_b'])}")
        colour = {"warn": "#cc0000", "ok": "#2ca02c", "info": None}
        for level, text in da.verdict(pts, idle):
            col = colour[level]
            mark = "⚠ " if level == "warn" else ""
            lines.append(f"<b style='color:{col}'>{mark}{text}</b>" if col else text)
    if cfg is not None:
        src = ("power from the difference current and the turns ratio "
               f"{cfg.turns:g} : 1" if cfg.turns else
               f"power from the gain ×{cfg.gain:.3g} (too high near clipping)")
        lines.append(f"<span style='color:#666666'>{src}; "
                     f"{cfg.f_shown}; the currents include the screen current</span>")
    for n in notes:
        lines.append(f"<span style='color:#666666'>{n}</span>")
    return "<br>".join(lines)


CSV_COLUMNS = ["step", "vgen_pk_v", "power_w", "power_limit_w", "power_from_gain_w",
               "power_from_currents_w", "mean_a_a", "mean_b_a", "shift_a_pct", "shift_b_pct",
               "dc_diff_a", "ac_a_pk_a", "ac_b_pk_a", "ac_balance_pct", "phase_error_deg",
               "h2_diff_pct", "h3_diff_pct", "conduction_a_deg", "conduction_b_deg",
               "peak_a_a", "peak_b_a", "live"]


def csv_rows(points, idle, cfg):
    rows = []
    if idle:
        rows.append(["# idle", "i_a_a", idle["i_a"], "i_b_a", idle["i_b"]])
    if cfg is not None:
        rows.append(["# setup", "freq_hz", cfg.f, "sense_a_ohm", cfg.r_ohm[0], "sense_b_ohm",
                     cfg.r_ohm[1], "load_ohm", cfg.load, "gain", cfg.gain or "",
                     "turns", cfg.turns or ""])
    rows.append(CSV_COLUMNS)
    for p in points:
        rows.append([p.get("step", ""), p["vgen"], p["power"], p["power_limit"],
                     p["p_gain"] if p["p_gain"] is not None else "",
                     p["p_ct"] if p["p_ct"] is not None else "",
                     p["mean_a"], p["mean_b"], p["shift_a_pct"], p["shift_b_pct"],
                     p["dc_diff"], p["ac_a"], p["ac_b"], p["ac_balance_pct"],
                     p["phase_err_deg"], p["h2_pct"], p["h3_pct"], p["cond_a"], p["cond_b"],
                     p["peak_a"], p["peak_b"], "yes" if p.get("live") else "no"])
    return rows


