"""
Square & stability tab: square-wave response, a wideband check for ultrasonic / parasitic
oscillation, and tone-burst overload recovery (grid blocking). Analysis in step_analysis.py.

Wiring as for the gain test: generator to both amplifier inputs (T-piece), each output on its
load to CH1 / CH2, DC coupled. For the capacitive-load test put a capacitor (0.1 … 2.2 µF)
across the load resistor; two reference slots overlay earlier results for comparison, and
Y- / X-cursors (plot_cursors) measure on any of the plots.

  Square wave        the generator's square wave (edges < 0.1 µs) at 40 Hz … 10 kHz; every period
                     of a record is folded into one and averaged. Rise / fall time, overshoot,
                     ringing frequency and damping (ζ), LF tilt with its equivalent corner.
  Oscillation check  12 bit at 10 MSa/s: the input idle (generator at 0 V), then with a sine at
                     the output level (records covering 16 periods of it, at most 32). Lines in
                     20 kHz … 5 MHz that are not harmonics of the tone are flagged; the
                     band-passed residual shows where in the cycle it happens.
  Overload recovery  the generator in arbitrary mode (520.8 kSa/s, 0.503 s buffer): a burst of
                     the tone overdriving the amplifier (0 … +20 dB above the power limit of the
                     Amplifier tab), then the tone at −20 dB re that limit. The gain after the
                     burst against the small-signal gain shows grid blocking: a dip that takes
                     tens to hundreds of ms to recover. With "CH1 at the output-tube grid" CH1
                     (1:10 probe, DC coupled) shows the grid itself: bias, grid current and the
                     clamp, the shift after the burst and its time constant (grid_block.py).
"""

import array
import csv
import html
import math
import os
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSize, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QStackedWidget, QStyle, QVBoxLayout, QWidget,
)

import bode_hs3
import grid_block as gb
import step_analysis as sa
import theme
from dut_info import dut_rows
from hs3_common import (HS3_FS_MAX, OFF_TRIES, Aborted, driver_error, no_test_signal,
                        probe_factors, ramp_down, wait)
from power_tab import CHANNEL_CHOICES, LogAxis, fmt_w
from si_units import fmt_freq, parse_freq
from thd_tab import CH_COLORS, HS3_RANGES
from plot_cursors import (CLICK_HINT, CursorSet, CursorViewBox, FreqXCursor, XCursor, YCursor,
                          fmt_dbv, fmt_db, fmt_pct, fmt_volt)
from ref_slot import ChannelRefSlot

OWNER = "Square & stability"
MODES = ["Square wave", "Oscillation check", "Overload recovery"]
N_REC = 131072
PROBE_VPK = 0.05          # generator peak for the gain measurement
PROBE_GAIN = 100.0        # … lower where a gain up to this could pass Max. output power (R24-02);
PROBE_SHARE = 0.25        # where it still gives more, down to this share of that power,
PROBE_TRIES = 4           # this often at most
CLIP_FRACTION = 0.99
POWER_MARGIN = 1.1        # Square / XY: measured output power allowed over the limit (gain error)
PEAK_MARGIN = 2.0         # Oscillation check: raw sample peak's power allowed over it (HIS10-7)
MID_MIN = 0.05            # Square: a midband step below this part of the peak is not trusted
SLOW_TILT = -2.0          # Square: a tilt (%) below this behind an edge slower than
SLOW_RISE = 0.1           # this part of the half period: the edge has not settled
REC_FA = 50e6 / 96        # generator sample rate for the burst: 0.503 s buffer
REC_NBUF = 262144
REC_FS = 97656.25         # scope (16 bit): 1.34 s record, always one whole burst + recovery
REC_BITS = 16
QUIET_DB = -20.0          # quiet tone re the power limit
OVERDRIVES = (0, 6, 12, 20)
RERANGE_MAX = 3            # a round whose captures clip is measured again on the next range, at
                           # most this many times (review SQ22-2)
CLIMB = 2.0              # _climb(): the drive goes up at most x this between two gain readings,
CLIMB_TRIES = 40         # (readings in all, also of a limit raised during the climb)
CLIMB_LAST = 1.3         # and x this in the last steps to the level,
CLIMB_TOL = 0.01         # until the output is this near to the one wanted (x2, x3 … later);
CLIMB_SLOPE = 0.04       # a step at least this large tells how steeply the output rises;
CLIMB_FLAT = 0.7         # an output that rises by less than this share of the drive's dB clips
CLIMB_LOWER = 0.9        # a level this far below the one climbed to has a gain of its own
CLIMB_TRIM = 1.02        # a gain this much above the probe's is shown instead of it
CHANGED = 1.1            # another output than this at the same drive, or one that fell so much
CHANGED_SLOPE = 2.5      # steeper than the drive: not the same amplifier, volume or load
BURSTS_MS = (20, 50, 100)
GRID_PROBE_MIN = 10.0     # CH1 at the grid: probe factor needed (−40 V ± 50 V, 1 MΩ input)
GRID_NOISE = 0.02         # simulated grid: V rms of noise (as tests/test_grid_block.py)
GRID_ONSET = 1.1          # simulated grid: the grid reaches its clamp at this × CH2's clipping
GAIN_PERIODS = 10        # oscillation check: periods in the gain capture
OSC_PERIODS = 16         # periods of the tone covered by the driven records
OSC_MAX_RECORDS = 32     # … with at most this many records (20 Hz: 8 periods)
MB_FS = 195312.5 / 32    # motorboating check: 16 bit at 6.1 kSa/s …
MB_N = 131072            # … 131 072 samples = 21.5 s at idle
MB_RANGE_N = 8192        # a 1.3 s record first, to set the ranges
REF_COLOR = "#7f7f7f"


def _fmt_3g(v, units):
    """v with 3 digits in the largest of the units ((factor, name), …, largest first) in which
    it still reads 1 or more once rounded: 0.99996 V is 1 V, not 1e+03 mV (review OD19-3)."""
    for k, name in units:
        s = f"{v / k:.3g}"
        if abs(float(s)) >= 1 or (k, name) == units[-1]:
            return f"{f'{v / k:.0f}' if abs(float(s)) >= 1000 else s} {name}"


def fmt_t(s):
    return "–" if s is None else _fmt_3g(s, ((1, "s"), (1e-3, "ms"), (1e-6, "µs")))


def fmt_v(v):
    return _fmt_3g(v, ((1, "V"), (1e-3, "mV")))


def unsettled_edge(m, half_s):
    """A slow edge (square_metrics m, half period half_s): no rise / fall time, or their
    mean above SLOW_RISE of the half period. With a negative tilt the edge has then not
    settled; behind a faster edge a rising plateau is a real LF boost."""
    rises = [v for v in (m.get("rise"), m.get("fall")) if v]
    return not rises or float(np.mean(rises)) > SLOW_RISE * half_s


def motorboat_text(mb):
    """One line of the motorboating check's result for the Result box."""
    if mb.get("clip"):
        return ("<b style='color:#cc0000'>⚠ motorboating</b>: the idle output exceeded the "
                "range (a large slow swing)")
    if mb["verdict"] == "no signal":                 # review OS11-5
        return ("<b style='color:#cc0000'>no signal</b> (hardly any at the gain "
                "measurement: no verdict; check the wiring)")
    line = (f"{fmt_v(mb['line_v'])} at {fmt_freq(mb['line_f'])}" if mb["line_f"] else "–")
    if mb["pump"] is None:
        pump = "envelope too quiet to judge pumping"
    else:
        pump = f"envelope pumping {mb['pump'] * 100:.1f} % at {fmt_freq(mb['pump_f'])}"
    if mb["verdict"] == "motorboating":
        return f"<b style='color:#cc0000'>⚠ motorboating</b>: line {line}, {pump}"
    if mb["verdict"] == "note":
        return f"check: line {line}, {pump}"
    return f"none (largest line {line}, {pump})"


def grid_probe_problem(k1):
    """Why CH1 (probe factor k1) cannot measure at an output-tube grid, or None."""
    if k1 >= GRID_PROBE_MIN:
        return None
    return (f"CH1 at the output-tube grid needs a 1:10 probe, with CH1 probe / divider on "
            f"the Amplifier tab set to 10 (it is {k1:g}). The grid sits at about −40 V and "
            "swings ±50 V in the burst: beyond the HS3's ±80 V range on a straight cable, "
            "and the HS3's 1 MΩ input alone would load the grid leak; the probe makes it "
            "10 MΩ.")


def burst_too_short(burst_ms, f):
    return (f"A {burst_ms:g} ms burst is too short for a {fmt_freq(f)} tone: the envelope is "
            f"followed in {sa.ENV_CYCLES}-cycle windows ({sa.ENV_CYCLES / f * 1e3:.3g} ms), "
            f"so the burst needs at least {sa.min_burst(f) * 1e3:.3g} ms. Use a longer burst "
            "or a higher tone.")


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
class StepHS3(bode_hs3.HS3):
    """bode_hs3.HS3 (both channels, DC, block mode) with the generator in sine, square or
    arbitrary mode."""
    amp_cap = None              # set by the worker: callable, the highest drive allowed now

    def __init__(self, probe=True, probes=None):
        # probes: the run's snapshot of the probe factors, as the grid check saw them
        super().__init__(12, probe, probes)

    def set_resolution(self, bits):
        self.scp.resolution = bits
        return float(self.sample_rate_max)

    def _stop_gen(self):
        """The tone before is stopped, read back. One that does not stop ends the measurement
        (closing the instrument tries the switch-off again): it was set up and started anew
        while it still played (review R27-02)."""
        def running():
            try:
                return bool(self.gen.is_running)
            except Exception:
                return True
        if not running():
            return
        ramp_down(self.gen)                       # no click when the tone stops
        for k in range(OFF_TRIES):
            if k:
                time.sleep(0.02)
            try:
                self.gen.stop()
            except Exception:
                pass
            if not running():
                return
        raise RuntimeError("The generator did not stop before the next tone: measurement "
                           "ended.")

    def standard(self, kind, f, amplitude):
        lt, g = self.lt, self.gen
        self._stop_gen()
        g.signal_type = lt.ST_SQUARE if kind == "Square" else lt.ST_SINE
        g.frequency_mode = lt.FM_SIGNALFREQUENCY
        g.frequency = f
        if kind == "Square":
            g.symmetry = 0.5
        return self._go(amplitude)

    def _go(self, amplitude):
        """Start the generator set up above, unless Stop came meanwhile: the tone before is
        ramped down first and a waveform is uploaded, and the check before the call did not
        see a Stop during that (review R25-01), nor a limit lowered during it: the start is
        at most at amp_cap(), and the settle after it finds the drive above the limit and
        lowers what the worker takes for it as well (review R27-02)."""
        g = self.gen
        cap = self.amp_cap() if self.amp_cap is not None else None
        g.amplitude = amplitude if cap is None else min(amplitude, cap)
        g.offset = 0
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        g.output_enable = True
        g.start()
        return float(g.frequency)

    def arbitrary(self, buf, fa, amplitude):
        lt, g = self.lt, self.gen
        self._stop_gen()
        g.signal_type = lt.ST_ARBITRARY
        g.frequency_mode = lt.FM_SAMPLERATE
        g.frequency = fa
        g.set_data(array.array("f", np.asarray(buf, dtype=np.float32)))
        return self._go(amplitude)


class SimStep:
    """Simulated stereo tube amplifier: an output transformer (first-order high-pass), an HF
    resonance with the load (CH2 lightly damped, as with a capacitive load), soft clipping, grid
    blocking after overload (gain drop recovering with a time constant), and on CH2 a parasitic
    oscillation at 1.25 MHz on the positive peaks of a driven sine. With cfg.grid (Overload
    recovery, CH1 at the grid) CH1 is the grid of CH2's output tube (grid_block.sim_grid):
    it reaches its clamp a little above CH2's clipping, so the higher overdrives block."""

    CH = [dict(gain=20.0, vmax=12.0, f_l=3.0, f0=70e3, zeta=0.5, block=0.6, tau=0.08, osc=0.0),
          dict(gain=18.5, vmax=11.0, f_l=5.0, f0=45e3, zeta=0.2, block=1.5, tau=0.2, osc=0.12)]
    GRID = dict(bias=-40.0, clamp=0.0, tau=0.05)
    # at idle before any tone (the motorboating check): CH2 motorboats at 2.7 Hz (25 mV rms)
    # with its 100 Hz hum pumping 30 %; CH1 has a steady 1 mV of hum
    MOTORBOAT = [dict(v=0.0, f=2.7, hum=1e-3, pump=0.0),
                 dict(v=0.025, f=2.7, hum=2e-3, pump=0.3)]

    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng()
        self.grid = bool(getattr(cfg, "grid", False))
        # CH1 at the grid: its ranges in volts at the probe tip, as on the HS3 (StepHS3)
        self.k = (float(cfg.probes[0]) if self.grid else 1.0, 1.0)
        self.rng_v = [8.0 * self.k[0], 8.0]
        self.bits = 12
        self.kind, self.f, self.amp = None, 1000.0, 0.0
        self.buf, self.fa = None, REC_FA
        self.should_stop = None

    @property
    def sample_rate_max(self):
        return HS3_FS_MAX[self.bits]

    def set_resolution(self, bits):
        self.bits = bits
        return HS3_FS_MAX[bits]

    def ranges(self, ch):
        return [x * self.k[ch] for x in HS3_RANGES]

    def set_range(self, ch, r):
        rs = self.ranges(ch)
        self.rng_v[ch] = min([x for x in rs if x >= r * 0.9999] or rs[-1:])
        return self.rng_v[ch]

    def standard(self, kind, f, amplitude):
        self.kind, self.f, self.amp = kind, f, amplitude
        return f

    def arbitrary(self, buf, fa, amplitude):
        buf = np.asarray(buf, float)
        self.buf = buf / max(float(np.max(np.abs(buf))), 1e-12)    # as the HS3: peak 1
        self.kind, self.fa, self.amp = "arb", fa, amplitude
        return fa

    def set_amplitude(self, a):
        self.amp = a
        return a

    def _channel(self, ch, fs, n, t0):
        p = self.CH[ch]
        t = t0 + np.arange(n) / fs
        if self.kind is None and not self.grid:             # idle before any tone
            mb = self.MOTORBOAT[ch]
            w = 2 * np.pi * mb["f"] * t
            return (mb["v"] * math.sqrt(2) * np.sin(w) + mb["hum"] * math.sqrt(2)
                    * (1 + mb["pump"] * np.sin(w)) * np.sin(2 * np.pi * 100.0 * t))
        if self.kind == "Square":
            h = lambda fr: sa.amp_response(fr, p["f_l"], p["f0"], p["zeta"], p["gain"])  # noqa
            y = self.amp * sa.periodic_square(h, self.f, fs, n, t0)
            return p["vmax"] * np.tanh(y / p["vmax"])
        if self.kind == "Sine":
            y = p["vmax"] * np.tanh(p["gain"] * self.amp * np.sin(2 * np.pi * self.f * t)
                                    / p["vmax"])
            if p["osc"]:
                env = np.clip((y / p["vmax"] - 0.05) / 0.2, 0, 1)
                y = y + p["osc"] * env * np.sin(2 * np.pi * 1.25e6 * t + 1.0)
            return y + 3e-4 * np.sin(2 * np.pi * 1.0e6 * t)       # RF pickup
        if self.kind == "arb":
            n_pre = int(0.6 * fs)
            tt = t0 - n_pre / fs + np.arange(n + n_pre) / fs
            nb = len(self.buf)
            u = self.amp * self.buf[(tt * self.fa).astype(np.int64) % nb]
            if self.grid and ch == 0:
                q = self.CH[1]                     # the grid of CH2's output tube
                # the driver's gain: the grid swing reaches the clamp at GRID_ONSET × the
                # input that clips CH2
                k = abs(self.GRID["clamp"] - self.GRID["bias"]) * q["gain"] / q["vmax"] \
                    / GRID_ONSET
                y = gb.sim_grid(u, fs, k=k, **self.GRID)[n_pre:]
                return y + self.rng.normal(0, GRID_NOISE, n)
            drive = np.abs(p["gain"] * u) / p["vmax"]
            exc = np.maximum(0.0, drive - 1.0)
            alpha = math.exp(-1 / (fs * p["tau"]))
            beta = p["block"] * (1 - alpha)
            b = np.empty_like(exc)
            acc = 0.0
            for i, e in enumerate(exc.tolist()):            # grid-blocking charge
                acc = acc * alpha + beta * e
                b[i] = acc
            y = p["vmax"] * np.tanh(p["gain"] * u / (1 + b) / p["vmax"]) + 0.3 * b
            return y[n_pre:]
        return np.zeros(n)

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        fs = min(fs, self.sample_rate_max)
        time.sleep(min(n / fs, 0.1))
        t0 = self.rng.uniform(0, 1.0)
        out = []
        for ch in (0, 1):
            y = self._channel(ch, fs, n, t0) + self.rng.normal(0, 0.3e-3, n)
            r = self.rng_v[ch]
            q = 2 * r / 2 ** self.bits
            out.append(np.clip(np.round(y / q) * q, -r, r - q))
        return fs, out[0], out[1]

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def yes_no(flag):
    return "yes" if flag else "no"


class StepWorker(QThread):
    status = Signal(str)
    progress = Signal(int, int)
    level = Signal(float, float)               # generator V pk, gain
    result = Signal(dict)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._lock = threading.Lock()
        self._pending = {}
        self._driven = None
        self._captured = None       # … and during the last record (review OD20-1)
        self._limited = None             # (output V pk, level) when the generator limit cut it
        self._dead = []                  # channels with hardly any signal (HIS9-1, XY5-1)
        self._burst_gain = None          # Overload recovery bursts: the gain (HIS9-3)
        self._gain_shown = None          # Square: the midband gain shown (HIS10-1)
        self._power_share = 1.0          # Square: _level_cap (TS19-3)
        # _climb, _follow_up: the last drive read, the largest gain of the run, the slope and
        # the output there
        self._climbed = 0.0, 0.0, None, 0.0
        self._seen = None                # (drive, output V pk at it: a function) of the last round
        self._goal = None                # what the level was last set for
        self._changed = False            # the amplifier's gain has changed during the run
        self._stage = None               # Overload recovery: _stage_od (SQ21-4)

    def stop(self):
        self._stop = True

    def _push(self, **kw):
        """Leave a value for the worker thread to adopt (thread-safe)."""
        with self._lock:
            for k, v in kw.items():
                if v is not None:
                    self._pending[k] = float(v)

    def set_gen_limit(self, lim):
        """The Amplifier tab's generator limit changed while the run continues: adopt it
        before the next amplitude decision / capture and lower the drive if it is above."""
        self._push(gen_limit=lim)

    def set_level(self, level):
        """The tab's output level was clamped (power limit changed) mid-run."""
        self._push(level=level)

    def set_setup(self, load=None, max_power=None, power=None, level=None):
        """Load / power limit / target power changed on the Amplifier tab mid-run."""
        self._push(load=load, max_power=max_power, power=power, level=level)

    def set_load(self, load):
        self._push(load=load)

    def set_max_power(self, max_power):
        self._push(max_power=max_power)

    def set_power(self, power):
        self._push(power=power)

    def _check_pending(self, pending):
        """For the workers that refuse a change: sees every value before it is adopted, all
        taken in one go (a load pushed between two reads slipped through; R23-07)."""

    def _adopt_limit(self):
        """Take over pending settings pushed mid-run; True when something changed."""
        with self._lock:
            pending, self._pending = self._pending, {}
        self._check_pending(pending)
        changed = False
        for key, value in pending.items():
            if getattr(self.cfg, key, None) != value:
                setattr(self.cfg, key, value)
                changed = True
        return changed

    def _current_amp(self, dev):
        if self._driven is not None:
            return self._driven
        a = getattr(dev, "amp", None)
        if a is None:
            gen = getattr(dev, "gen", None)
            if gen is not None:
                try:
                    a = gen.amplitude
                except Exception:
                    a = None
        return a

    def _set_amp(self, dev, amp):
        dev.set_amplitude(amp)
        self._driven = amp
        return amp

    def _emit_level(self, amp, gain):
        """The level signal. Square wave: the drive follows the output's peak at the edges
        (gain: peak / drive), but the gain shown is the midband one, from the step between
        the plateaus without LF tilt (review HIS10-1)."""
        shown = getattr(self, "_gain_shown", None)
        self.level.emit(amp, shown if shown is not None else gain)

    def _sync_after_capture(self, dev, amp, gain=None):
        """The drive actually used for the capture just taken: adopt a limit changed
        meanwhile and lower the generator at once if it is above it, report a changed
        amplitude and return the amplitude for the result / next decision."""
        self._adopt_limit()
        lim = getattr(self.cfg, "gen_limit", None)
        cur = self._driven if self._driven is not None else amp
        if lim is not None and cur is not None and cur > lim:
            self._set_amp(dev, lim)
            cur = lim
        if cur is not None and cur != amp:
            amp = cur
            if gain is not None:
                self._emit_level(amp, gain)
        return amp

    def _lower_if_above(self, dev, amp):
        """Lower the generator at once if it is currently driven above amp."""
        cur = self._current_amp(dev)
        if cur is not None and cur > amp:
            self._set_amp(dev, amp)
            return True
        return False

    def _target_amp(self, gain, amp, dev, force=False):
        """Adopt a lowered limit/level; lower the drive at once if above the new target.
        With force (a round/decision start) a raised limit is followed too."""
        c = self.cfg
        self._adopt_limit()
        new = min(self._drive_to(self._level_cap(), gain), c.gen_limit)
        if new < amp:
            amp = new
            self._lower_if_above(dev, amp)
            self._emit_level(amp, gain)
        elif force and new != amp:
            amp = new
            self._set_amp(dev, amp)
            self._emit_level(amp, gain)
        return amp

    def _stopping(self):
        return self._stop

    def _drive_cap(self):
        """The highest drive allowed now: the generator limit; during the Overload recovery
        bursts the burst level of the current power limit and load (never above the
        generator limit), so a lowered Max. output power lowers the drive at once inside a
        settle or capture, as a lowered generator limit does (review HIS9-3)."""
        gain = getattr(self, "_burst_gain", None)
        if gain is not None:
            return self._recovery_levels(self.cfg, gain)[2]
        return getattr(self.cfg, "gen_limit", None)

    def _cap_now(self):
        """_drive_cap with the limits that came in just now (StepHS3.amp_cap)."""
        self._adopt_limit()
        return self._drive_cap()

    def _settle(self, s, dev=None):
        """Wait for settling / the ramp-down; poll the stop flag and, when a device is
        given, adopt a changed generator limit and lower the drive above it at once."""
        if self.cfg.simulate:
            s = 0.02
        if dev is None:
            wait(s, self._stopping)
            return

        def poll():
            self._adopt_limit()
            lim = self._drive_cap()
            cur = self._current_amp(dev)
            if lim is not None and cur is not None and cur > lim:
                self._set_amp(dev, lim)
            return self._stop

        wait(s, poll)

    def _tone_off(self, dev):
        """Switch the tone off after the ramp-down the Amplifier tab sets (review SEQ4-7);
        the simulator has no generator and just goes to 0 V."""
        gen = getattr(dev, "gen", None)
        if gen is not None:
            ramp_down(gen)
        self._set_amp(dev, 0.0)

    def _capture(self, dev, fs, n, rng, autorange=True):
        for attempt in range(7):
            self._adopt_limit()
            lim = self._drive_cap()
            if lim is not None and self._driven is not None and self._driven > lim:
                self._set_amp(dev, lim)           # lowered during a capture
            self._captured = self._driven         # the drive of the record returned
            fs_act, x1, x2 = dev.acquire(fs, n)
            if not autorange or attempt == 6:
                break
            changed = False
            for ch, x in enumerate((x1, x2)):
                new = bode_hs3.autorange(dev, ch, float(np.max(np.abs(x))), rng[ch])
                if new is not None:
                    rng[ch] = dev.set_range(ch, new)
                    changed = True
            if not changed:
                break
        xs = (np.asarray(x1, float), np.asarray(x2, float))
        clip = [float(np.max(np.abs(x))) >= CLIP_FRACTION * rng[ch] for ch, x in enumerate(xs)]
        return float(fs_act), xs, clip

    def _off_range(self, dev, xs, rng, clip=None):
        """Whether a record asks for another HS3 range: with "Repeat until Stop" the output
        changes from round to round (the ringing, while a compensation capacitor is tried),
        and on the first round's range it clipped the input: an overshoot of 17 % and "no
        ringing" for 68 % (review SQ22-2). clip: only for the channels that clipped."""
        return any(bode_hs3.autorange(dev, ch, float(np.max(np.abs(x))), rng[ch]) is not None
                   for ch, x in enumerate(xs) if clip is None or clip[ch])

    def _probe(self):
        """The probe level, never above the generator limit of the Amplifier tab; lower with a
        low Max. output power, which 50 mV and a high gain alone would pass (review R24-02)."""
        self._adopt_limit()
        c = self.cfg
        top = getattr(c, "max_power", None)
        return min(PROBE_VPK, getattr(c, "gen_limit", PROBE_VPK),
                   math.sqrt(top * c.load) / PROBE_GAIN if top else PROBE_VPK)

    def _gain_capture(self, dev, settle_s, capture):
        """Run the gain (probe) capture; return (its result, the amplitude actually driven
        during it). The gain must be divided by that amplitude, not by a re-read probe
        level: a limit raised during the capture would make the gain too low and the full
        level overdrive the amplifier (review HIS8-1). If the drive changed during the
        capture (a limit lowered meanwhile), settle and capture again at the new level."""
        for _ in range(5):
            driven = self._driven
            out = capture()
            self._adopt_limit()
            if self._driven == driven:
                return out, driven
            if self._stop:
                raise Aborted
            self._settle(settle_s, dev)
        raise RuntimeError("The generator limit kept changing while the gain was measured. "
                           "Start again once it is set.")

    def _probe_capture(self, dev, settle_s, capture, peaks, square=False, channels=None):
        """_gain_capture of the first, small level: (its result, the output V pk per channel,
        the drive). That level gave more than Max. output power with a high gain and a low
        limit: it is lowered at once then and read again (review R24-02, as the crosstalk
        sweep's BIC9-4). peaks(result): the output V pk per channel."""
        c = self.cfg
        for k in range(PROBE_TRIES):
            out, driven = self._gain_capture(dev, settle_s, capture)
            amps = peaks(out)
            top = getattr(c, "max_power", None)
            v = max(amps[ch] for ch in channels or c.channels)
            p = v ** 2 / c.load / (1 if square else 2) if top else 0.0
            if not top or not p > POWER_MARGIN * top:
                return out, amps, driven
            if k < PROBE_TRIES - 1:
                self._set_amp(dev, driven * math.sqrt(PROBE_SHARE * top / p))
                self._settle(settle_s, dev)
                if self._stop:
                    raise Aborted
        self._check_output_power(v, top, square, advice="The generator is down to "
                                 f"{driven * 1e3:.2g} mV pk already: turn the volume down.")

    @staticmethod
    def _quiet(probe):
        """The output V pk below which there is hardly any signal at the first level: 2 mV
        at its usual 50 mV, less where that level is lower (a small Max. output power; a right
        wiring was refused at 10 mW into 2 ohm, review SQ24-5), never below 0.3 mV."""
        return max(2e-3 * min(probe / PROBE_VPK, 1.0), 3e-4)

    def _check_gain(self, amps, probe=None):
        """Gain from the probe capture; probe: the amplitude actually driven (HIS8-1)."""
        c = self.cfg
        if probe is None:
            probe = self._probe()
        v = max(amps[ch] for ch in c.channels)
        gain = v / probe
        if gain < 0.05 or v < self._quiet(probe):
            raise RuntimeError(
                f"Hardly any signal at the output ({v * 1e3:.2f} mV pk for {probe * 1e3:.0f} "
                "mV pk from the generator). Check the wiring, and that the amplifier is on.")
        return gain

    def _climb(self, dev, gain, driven, settle_s, target, read, last=True, slope=None):
        """The gain at the working level, from the probe's (gain, at the drive driven). Output
        tubes almost cut off at idle amplify a small signal far less than a large one: with
        the gain of the 50 mV probe, read inside the crossover notch, the output was 1.4 ... 7
        times the power asked for (review SQ21-1, as HB20-9 in B+ sag). So up in small steps,
        with the gain read again at each; target(): the output wanted now, read(): (the output
        V pk at the present drive, the drive) as _gain_capture gives them.
        The climb ends where the output read is the one wanted, not where the gain of the step
        before says so: with a crossover notch the last step gave 1.2 ... 2 times the power, and
        the gain read there, larger than at the level kept, 0.3 ... 0.9 times (review SQ24-1).
        How steeply the output rose with the drive tells the size of the next step. Where it
        hardly follows (CLIMB_FLAT) the largest gain counts: that is the amplifier's clipping,
        which the level must not make up for. last False: the level itself is not driven.
        slope: as told by a climb before, dB of output per dB of drive."""
        c = self.cfg
        top, v, near, sure = max(gain, self._climbed[1]), gain * driven, 0, False
        for _ in range(CLIMB_TRIES):
            self._adopt_limit()              # lowered or raised meanwhile (SQ22-5, SQ23-2)
            if self._stop:
                raise Aborted
            goal, lim = target(), c.gen_limit
            flat = slope is not None and slope < CLIMB_FLAT
            tol = CLIMB_TOL * (1 + near)     # hum or noise in the reading: it ends all the same
            if v > goal * (1 + tol):   # too much: down to where it is the one wanted
                if not last:
                    break
                want = driven * (goal / v) ** (1 / max(slope or 1.0, 1.0))
                if v > CHANGED * goal:
                    # the limit was lowered meanwhile: compressed at this drive, the amplifier
                    # gives more per volt at the lower one (review SQ26-2)
                    want = min(want, goal / top)
            else:
                want = goal / top if flat else driven * (goal / v) ** (1 / max(slope or 1.0, 1.0))
            want = min(want, lim)
            ratio = want / driven
            if abs(ratio - 1) <= tol or flat and ratio < 1 and v <= goal or (
                    not last and ratio <= CLIMB_LAST):
                break
            near += 1
            if ratio > CLIMB_LAST:           # far away: closer first
                ratio = min(CLIMB, max(ratio / CLIMB_LAST, CLIMB_LAST))
                near = 0
            self.status.emit("Measuring the gain: raising the level…" if ratio > 1 else
                             "Measuring the gain…")
            self._set_amp(dev, driven * ratio)
            self._settle(settle_s, dev)
            if self._stop:
                raise Aborted
            out, a = read()
            if not a or not out > 0:
                break
            if abs(a / driven - 1) > CLIMB_SLOPE:
                slope = min(math.log(out / v) / math.log(a / driven), 5.0)
                self._adopt_limit()          # not back up above a level lowered meanwhile
                if slope < CLIMB_FLAT and a > driven and not sure \
                        and v <= CHANGED * target() and driven <= c.gen_limit:
                    # it clips, or the volume was turned down meanwhile, and the old volume's
                    # largest gain kept the output far below the level: the drive before tells
                    # (review SQ27-2)
                    sure = True
                    self._set_amp(dev, driven)
                    self._settle(settle_s, dev)
                    if self._stop:
                        raise Aborted
                    top = max(top, out / a)
                    out, a = read()
                    if not a or not out > 0:
                        break
                    if out < v / CHANGED ** 2:
                        top, slope, near, self._changed = 0.0, None, 0, True
            driven, v = a, out
            top = max(top, out / a)
        flat = slope is not None and slope < CLIMB_FLAT
        self._climbed = driven, top, slope, v
        return top if flat or not last else v / driven

    def _drive_to(self, out, gain):
        """The drive for the output V pk out. gain holds at the level climbed to; far below it
        an amplifier that compressed there gives more, so the largest gain read counts until
        _follow_up has read it again: 4 W lowered to 1 W gave 1.17 W."""
        amp = out / gain
        at, top = self._climbed[:2]
        return out / max(gain, top) if amp < CLIMB_LOWER * at else amp

    def _other_amp(self, a, out):
        """Whether the output out at the drive a is not what the amplifier gave when the level
        was set: another volume, load or amplifier."""
        at, _top, slope, v = self._climbed
        if not (a and v > 0 and 1 / CLIMB_LAST < a / at < CLIMB_LAST):
            return False
        e = v * (a / at) ** max(slope or 1.0, 1.0)
        return out > 0 and not min(v, e) / CHANGED < out < max(v, e) * CHANGED

    def _follow_up(self, dev, gain, amp, settle_s, target, read):
        """A limit, power or load raised after the climb: followed by climbing on from the
        present drive amp, not in one jump with the gain read at that lower level, which gave
        up to 4 times Max. output power with a crossover notch (review SQ23-2), and 1.5 times
        for a limit raised by less than half (SQ24-2). A lowered level is read again too.
        Returns (gain, the drive now); as given when the level wanted is the present one.
        The volume control or the load may have been changed since the level was set: the gain
        of the last round counts then, not the largest one of the run (review SQ26-1)."""
        self._adopt_limit()
        goal, before = (target(), self.cfg.gen_limit, self.cfg.load), self._goal
        self._goal = goal
        if before is not None and goal != before and self._seen is not None:
            a, output = self._seen
            self._seen = None                # older than what is read from here on (SQ27-1)
            out = output()
            if self._other_amp(a, out):
                gain = out / a
                self._climbed, self._changed = (a, gain, None, out), True
        low = min(self._drive_to(target(), gain), self.cfg.gen_limit, amp)
        at, top, slope, v = self._climbed
        if low < CLIMB_LOWER * at:
            self._set_amp(dev, low)
            self._settle(settle_s, dev)
            if self._stop:
                raise Aborted
            out, a = read()
            if a and out > 0:
                gain, amp = out / a, a
                # the largest gain of the run stays: where the amplifier still compresses, the
                # gain read here is too low for the next, lower level (review SQ25-1)
                slope = (min(math.log(out / v) / math.log(a / at), 5.0)
                         if v > 0 and abs(a / at - 1) > CLIMB_SLOPE else None)
                if slope is not None and slope > CHANGED_SLOPE or \
                        before is not None and goal[2] != before[2]:
                    top, slope, self._changed = 0.0, None, True                 # SQ26-1
                self._climbed = amp, max(top, gain), slope, out
                if slope is not None and slope < CLIMB_FLAT:
                    gain = self._climbed[1]
        if min(self._drive_to(target(), gain), self.cfg.gen_limit) <= amp * (1 + CLIMB_TOL):
            return gain, amp
        slope = self._climbed[2]
        return self._climb(dev, gain, amp, settle_s, target, read, slope=slope), self._driven

    def _no_signal(self, amps, probe):
        """Channels with hardly any signal at the gain capture (a lead off, a dead channel):
        _check_gain's criterion per channel (as XY's XY5-1), or below 5 % of the louder
        channel (pickup on an open input). The gain comes from the louder channel, and a
        dead channel's noise spectrum would pass the oscillation check as "none"
        (review HIS9-1)."""
        chans = self.cfg.channels
        v = max(amps[ch] for ch in chans)
        return [ch for ch in chans
                if amps[ch] < self._quiet(probe) or amps[ch] / probe < 0.05 or amps[ch] < 0.05 * v]

    def _level_cap(self, share=None):
        """Square wave: the output level, never above the power limit (V pk² / R). The tab
        pushes Max. output power and the clamped level separately, and the square wave's
        power check would stop on a level not yet clamped (review HIS8-1). The oscillation
        check keeps its own check of the predicted power.
        _power_share: below 1 where ringing lasts through the half period and the waveform's
        rms is above its plateau: the power is rms² / R then (review TS19-3, repair); share 1:
        the level asked for, without that."""
        c = self.cfg
        if getattr(c, "mode", 0) != 0:
            return c.level
        return min(c.level, math.sqrt(c.max_power * c.load)
                   * (self._power_share if share is None else share))

    def _check_output_power(self, vpk, max_power, square, margin=POWER_MARGIN, advice=None):
        """Stop if a captured output is above Max. output power (review HIS8-1; the
        manual says the Square and XY modes warn above it). vpk: the measured output peak
        (a square wave's plateau, V pk² / R; a sine's peak, V pk² / 2R). POWER_MARGIN
        covers the gain measurement's error at a level set right at the limit."""
        c = self.cfg
        p = vpk ** 2 / c.load / (1 if square else 2)
        if p > margin * max_power:
            raise RuntimeError(
                f"The output reached {fmt_v(vpk)} pk ({fmt_w(p)} into {c.load:g} Ω), above "
                f"the power limit of the Amplifier tab ({fmt_w(max_power)}). "
                + (advice or "Lower the output level, or check the gain."))

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            dev = SimStep(c) if c.simulate else StepHS3(probes=getattr(c, "probes", None))
            no_test_signal(dev)      # motorboating and the idle spectrum come first (R24-11)
            dev.should_stop, dev.amp_cap = self._stopping, self._cap_now
            if self._stop:
                raise Aborted
            self._limited = None
            self._dead = []
            self._burst_gain = None
            self._gain_shown = None
            self._power_share = 1.0
            (self._square, self._oscillation, self._recovery)[c.mode](dev)
            if self._stop:
                self.status.emit("Stopped")
            else:
                notes = []
                if self._dead:
                    # Square wave / oscillation check / overload recovery: a channel with no
                    # signal has no result; the '⚠' marks a sequence step (review HIS9-1,
                    # HIS10-4, as XY's XY5-1)
                    notes.append("Hardly any signal at "
                                 + ", ".join(f"CH{ch + 1}" for ch in self._dead)
                                 + " (check the wiring)")
                if self._limited is not None:
                    # the generator limit cut the level: say so in the final status as XY
                    # and IMD do, not only in the level label (review HIS8-6)
                    got, want = self._limited
                    notes.append(f"generator limit: output {got:.3g} V pk instead of "
                                 f"{want:.3g} V pk")
                elif self._power_share < 0.95 and self._level_cap() < 0.999 * c.level:
                    notes.append(f"output {self._level_cap():.3g} V pk instead of "
                                 f"{c.level:.3g} V pk: with its ringing that is Max. output "
                                 "power")
                self.status.emit("Done" + (" · ⚠ " + "; ".join(notes) if notes else ""))
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()                       # ramps the generator down, output off

    # ---- square wave
    @staticmethod
    def _square_levels(x, fs, f=None):
        """(midband amplitude, output peak) of a square wave: _square_readings without its
        midband flag."""
        return StepWorker._square_readings(x, fs, f)[:2]

    @staticmethod
    def _square_metrics(x, fs, f=None):
        """(square_metrics or None, period in samples or None) of a record; f: the
        generator's frequency (see step_analysis.period_fit)."""
        try:
            x, t0, p = sa.locate(x, fs / f if f else None)
            if p is None:
                return None, None
            return sa.square_metrics(sa.fold(x, t0, p, sa.fold_bins(p)), p / fs), p
        except (TypeError, ValueError, IndexError, np.linalg.LinAlgError):
            return None, None                # "edges" in the pickup of an open input (SQ25-2)

    @staticmethod
    def _square_readings(x, fs, f=None):
        """(midband amplitude, output peak, midband) of a square wave, both without
        overshoot or ringing. The peak is that of the plateaus right after the edges
        (square_metrics' edge_pp / 2): with LF tilt the late-plateau median (pp) read
        1.3 … 3x below it at 40 Hz with an f_L of 5 … 20 Hz, and the Output level and the
        Max. output power check were met only there (review HIS10-1). The midband amplitude
        (jump / 2, the step between the plateaus extrapolated to the edge) gives the gain
        shown; None where the plateaus could not be extrapolated (a tilt of all of it, a
        step near 0); the peak where the edge has not settled (a negative tilt behind a
        slow edge). midband: True only where that amplitude is the measured midband step
        (a tilt measured, the edge settled), so the level line may call it so.
        A channel with no signal (edges found in its noise) can give no finite plateaus:
        the 95/5 % spread then; a NaN here made the gain NaN through max() and the square
        wave's averaging restart for ever (review HIS9-1, square part)."""
        return StepWorker._readings(x, fs, *StepWorker._square_metrics(x, fs, f))

    @staticmethod
    def _readings(x, fs, m, p):
        """_square_readings from the record's _square_metrics."""
        if m is not None and np.isfinite(m["pp"]):
            pk = m.get("edge_pp", m["pp"])
            if not (np.isfinite(pk) and pk >= m["pp"]):
                pk = m["pp"]
            if pk > 0:
                mid = m.get("jump", m["pp"])
                tilt = m.get("tilt")
                midband = tilt is not None
                if not (np.isfinite(mid) and mid > MID_MIN * pk) \
                        or (tilt is not None and tilt >= sa.TILT_CAP):
                    mid, midband = None, False
                elif tilt is not None and tilt < 0 and unsettled_edge(m, p / fs / 2):
                    # a negative tilt behind a slow edge: the plateau still rises, the edge
                    # has not settled (a bandwidth near the square-wave frequency). The step
                    # extrapolated to the edge is then far below the gain (1 kHz through
                    # 4 kHz ζ 1.5: 14.6 for 20); the midband is never below the peak there,
                    # which is the late plateau (fix-verifier note on HIS10-1). Behind a fast
                    # edge a rising plateau is a real LF boost (a bass shelf: 40 Hz, ×1.2
                    # below 20 Hz) and the step is the midband (review-10 residual: the peak
                    # read it 9 … 24 % high)
                    mid, midband = pk, False
                return (None if mid is None else mid / 2), pk / 2, midband
        v = 0.5 * float(np.subtract(*np.percentile(x, [95, 5])))
        return v, v, False

    @staticmethod
    def _square_amp(x, fs, f=None):
        """Peak of a square wave at the edges, without overshoot (review HIS10-1)."""
        return StepWorker._square_levels(x, fs, f)[1]

    @staticmethod
    def _square_rms(x, fs, f=None):
        """Rms of a square wave about its mean, over its periods: rms² / R is its power.
        Ringing through the half period makes it larger than the plateaus' level (TS19-3)."""
        x, t0, p = sa.locate(x, fs / f if f else None)
        return 0.0 if p is None else float(np.std(sa.fold(x, t0, p, sa.fold_bins(p))))

    def _note_limited(self, amp, gain):
        """Remember whether the result's level was cut by the generator limit (HIS8-6)."""
        self._limited = (gain * amp, self._level_cap(1.0)) if amp is not None \
            and gain * amp < 0.999 * self._level_cap() else None

    def _check_square_power(self, xs, fs, max_power, f=None):
        """Stop if a captured square wave's plateau is above Max. output power (HIS8-1),
        judged at the edges, where the output is highest with LF tilt (HIS10-1), or by its
        rms, the peak of a flat square wave of that power, where ringing makes it larger.
        Where the half period is too short to tell the plateau, by the rms alone: the level is
        the waveform's peak there, and an overshoot clipped at the working level, no damped
        sine any more, stopped runs at half the limit (review TS19-3, final check).
        A channel with no signal is left out: its noise has no plateaus (HIS9-1)."""
        def level(x):
            m, p = self._square_metrics(x, fs, f)
            rms = self._square_rms(x, fs, f)
            return rms if m is not None and m.get("unsettled") \
                else max(rms, self._readings(x, fs, m, p)[1])
        self._check_output_power(max(level(xs[ch]) for ch in self.cfg.channels
                                     if ch not in self._dead), max_power, square=True)

    def _square(self, dev):
        c = self.cfg
        fs_max = {b: dev.set_resolution(b) for b in (16, 14, 12)}
        bits, fs = sa.square_capture(c.freq, fs_max, N_REC)
        dev.set_resolution(bits)
        rng = [dev.set_range(ch, 8) for ch in (0, 1)]
        settle = 0.3 + 5 / c.freq
        self.status.emit("Measuring the gain…")
        self._adopt_limit()
        probe = self._probe()
        if self._stop:
            raise Aborted
        f_act = dev.standard("Square", c.freq, probe)
        self._driven = probe
        self._settle(settle, dev)
        levels = []

        def peaks(out):
            # the drive from the output's peak at the edges: the Output level is the peak
            # output voltage, also with LF tilt (review HIS10-1)
            levels[:] = [self._square_readings(x, out[0], f_act) if ch in c.channels
                         else (None, 0.0, False) for ch, x in enumerate(out[1])]
            return [pk for _mid, pk, _ in levels]

        (fs, xs, _), amps, probe = self._probe_capture(
            dev, settle, lambda: self._capture(dev, fs, N_REC, rng), peaks, square=True)
        gain = self._check_gain(amps, probe)
        # the gain shown: midband, from the louder channel's step between the plateaus
        mid, _pk, midband = levels[max(c.channels, key=lambda ch: amps[ch])]
        self._gain_shown = mid / probe if mid is not None else gain
        # the level line says "Midband gain" only for a measured midband step, else "Gain"
        # (the peak, or the late plateau above TILT_MAX_F) (review-10 residual)
        c.gain_midband = bool(midband and mid is not None)
        # CH1 + CH2 with one lead off: the level comes from the louder channel, and the
        # other's noise must not be reported as a step response (review HIS9-1, square part)
        self._dead = self._no_signal(amps, probe)
        live = [ch for ch in c.channels if ch not in self._dead]
        last, peak_only = [], mid is None or mid == _pk
        first = dict(gain=gain, out=gain * probe, shown=self._gain_shown, mid=c.gain_midband)
        self._power_share = 1.0

        def set_share(x, pk):
            """What ringing takes from the power (_level_cap), of this record: before the
            climb and at each of its steps, whose last one drives the level itself (review
            SQ22-1: up to 5 times Max. output power there). It only goes down: where the
            amplifier clips the overshoot the plateau reads as the waveform's peak, and the
            share jumped back to 1 (review SQ23-1)."""
            rms = max([self._square_rms(x[ch], fs, f_act) for ch in live], default=0.0)
            if rms > 0:
                self._power_share = min(self._power_share, pk / rms)

        def read():
            (_, x, _), a = self._gain_capture(
                dev, settle, lambda: self._capture(dev, fs, N_REC, rng))
            last[:] = [max((self._square_readings(x[ch], fs, f_act) for ch in live),
                           key=lambda v: v[1]), a]
            set_share(x, last[0][1])
            return last[0][1], a

        set_share(xs, max(amps[ch] for ch in live))

        normal = []                      # the gain shown before a round that had another (SQ27-3)

        def shown(gain):
            normal.clear()
            (mid, pk, midband), a = last or ((None, 0.0, False), 0.0)
            # the probe's gain was too low; or, with a crossover notch, the level is now below
            # the probe's and its gain too (review SQ26-3); or the amplifier has changed
            lower = a and pk / a < first["gain"] / CLIMB_TRIM and pk < first["out"] * CHANGED
            if last and (gain > CLIMB_TRIM * first["gain"] or lower or self._changed):
                if lower or self._changed:
                    gain = pk / a
                self._gain_shown = mid / a if mid is not None and mid != pk else gain
                c.gain_midband = bool(midband and mid is not None)
                if self._changed:
                    first.update(gain=gain, out=pk, shown=self._gain_shown, mid=c.gain_midband)
                    self._changed = False
            elif peak_only:                              # no midband step: the peak's gain
                self._gain_shown = gain
            else:
                self._gain_shown, c.gain_midband = first["shown"], first["mid"]

        def seen(x, a):
            last[:] = [max((self._square_readings(x[ch], fs, f_act) for ch in live),
                           key=lambda v: v[1]), a]
            return last[0][1]

        def level(gain, amp):
            """The drive for the level wanted now, a raised one climbed to (SQ23-2)."""
            g, amp = self._follow_up(dev, gain, amp, settle, self._level_cap, read)
            if g != gain:
                shown(g)
            return g, self._target_amp(g, amp, dev, force=True)

        gain = self._climb(dev, gain, probe, settle, self._level_cap, read)
        shown(gain)
        amp = min(self._level_cap() / gain, c.gen_limit, CLIMB_LAST * self._driven)
        self._set_amp(dev, amp)
        self._emit_level(amp, gain)
        self._settle(settle, dev)
        gain, amp = level(gain, amp)
        mp0, load0 = c.max_power, c.load
        fs, xs, _ = self._capture(dev, fs, N_REC, rng)
        # a limit lowered during the capture must not stop the run (HIS8-1), nor a changed
        # Load: the power is that of the new one only once the level is set for it. The loop
        # below measures and checks again (review SQ20-4)
        if c.load == load0:
            self._check_square_power(xs, fs, max(mp0, c.max_power), f_act)
        amp = self._sync_after_capture(dev, amp, gain)
        amp_rng = amp                     # the drive the HS3 ranges were set for (HIS10-5)
        rnd = 0
        while not self._stop:
            rnd += 1
            reranged = 0
            if rnd > 1 and self._off_range(dev, xs, rng):
                amp_rng = None                         # set them again (review SQ22-2)
            self.status.emit(f"{bits} bit · {fs / 1e6:.4g} MSa/s · measuring"
                             + (f" (round {rnd})…" if rnd > 1 else "…"))
            # All captures of one average must be at one amplitude and one setup: if the
            # limit or setup changes during a capture or between captures, the partial
            # average is discarded and the round starts again at the new target (HIS7-1).
            while not self._stop:
                gain, amp = level(gain, amp)
                setup0 = (c.level, c.gen_limit, c.load, c.max_power)
                if amp != amp_rng:
                    # The level changed since the ranges were set: a raised limit (followed
                    # here, force=True) clipped every capture of the average on the old
                    # ranges, judged as the amplifier's clipping and by the power check.
                    # Autorange once at the new level; the average keeps one range set
                    # (review HIS10-5, as XY).
                    fs, xs, _ = self._capture(dev, fs, N_REC, rng)
                    a1 = self._sync_after_capture(dev, amp, gain)
                    self._adopt_limit()
                    if a1 != amp or (c.level, c.gen_limit, c.load, c.max_power) != setup0:
                        amp = a1                       # changed meanwhile: range again
                        continue
                    self._check_square_power(xs, fs, c.max_power, f_act)      # HIS8-1
                    amp_rng = amp
                sums = {ch: None for ch in c.channels}
                periods, clipped, m = [], [False, False], None
                amp_avg = None
                restart = False
                for k in range(c.averages):
                    amp = self._target_amp(gain, amp, dev)
                    a0 = amp
                    if (amp_avg is not None and a0 != amp_avg) \
                            or (c.level, c.gen_limit, c.load, c.max_power) != setup0:
                        restart = True
                        break
                    fs, xs, clip = self._capture(dev, fs, N_REC, rng, autorange=False)
                    amp = self._sync_after_capture(dev, amp, gain)
                    self._adopt_limit()
                    if amp != a0 or (c.level, c.gen_limit, c.load, c.max_power) != setup0:
                        restart = True                 # changed during the capture
                        break
                    if reranged < RERANGE_MAX and self._off_range(dev, xs, rng, clip):
                        reranged += 1
                        amp_rng, restart = None, True
                        break
                    self._check_square_power(xs, fs, c.max_power, f_act)      # HIS8-1
                    found = {ch: sa.locate(xs[ch], fs / f_act) for ch in live}
                    fit = next((v[1:] for v in found.values() if v[2] is not None), None)
                    if fit is None:
                        raise RuntimeError(
                            "No square wave found on " + " and ".join(f"CH{ch + 1}" for ch in live)
                            + ": hum or noise hides it. Raise the output level, or look for the "
                              "hum first (Hum & noise tab).")
                    for ch in live + self._dead:
                        x, t0, p = found.get(ch, (xs[ch], None, None))
                        if p is None:
                            # no signal: folded on a live channel's edges (same generator),
                            # so its trace and CSV column keep the shape; no metrics (HIS9-1).
                            # So is one whose edges the hum hides (review SQ27-4)
                            t0, p = fit
                        if ch in live:
                            periods.append(p)
                        if m is None:
                            m = sa.fold_bins(p)
                        y = sa.fold(x, t0, p, m)
                        sums[ch] = y if sums[ch] is None else sums[ch] + y
                        clipped[ch] = clipped[ch] or clip[ch]
                    amp_avg = a0
                    self.progress.emit(k + 1, c.averages)
                if not restart:
                    break
            if self._stop:
                break
            period_s = float(np.mean(periods)) / fs
            chans = {}
            for ch in c.channels:
                y = sums[ch] / c.averages
                dead = ch in self._dead
                chans[ch] = dict(y=y, metrics=None if dead else sa.square_metrics(y, period_s),
                                 clip=clipped[ch], range=rng[ch], no_signal=dead)
            self._note_limited(amp_avg, gain)
            self._seen = amp_avg, lambda x=xs, a=amp_avg: seen(x, a)
            # the volume turned while it repeats: the gain of this round (review SQ27-3)
            out, g_peak = seen(xs, amp_avg), gain
            if self._other_amp(amp_avg, out):
                normal[:] = normal or [(self._gain_shown, c.gain_midband)]
                (mid, pk, midband), g_peak = last[0], out / amp_avg
                self._gain_shown = (mid if mid is not None else pk) / amp_avg
                c.gain_midband = bool(midband and mid is not None)
                self._emit_level(amp_avg, g_peak)
            elif normal:
                self._gain_shown, c.gain_midband = normal.pop()
                self._emit_level(amp_avg, gain)
            # gain: the midband gain shown; gain_peak: output peak at the edges / drive,
            # the one the level is set with (review HIS10-1)
            self.result.emit(dict(run=c.run, simulate=bool(c.simulate),
                                  mode=0, f=f_act, fs=fs, bits=bits,
                                  period=period_s, chans=chans, amp=amp_avg,
                                  gain=self._gain_shown, gain_peak=g_peak, round=rnd,
                                  load=c.load_note, dead=list(self._dead)))
            if not c.repeat:
                break

    # ---- oscillation check
    def _motorboating(self, dev):
        """21.5 s at idle (generator off), DC coupled, 16 bit at 6.1 kSa/s: the slow line
        and the envelope pumping per channel (step_analysis.motorboating). A short record
        sets the ranges first (an autorange step on the long one would cost 21 s each)."""
        c = self.cfg
        dev.set_resolution(16)
        rng = [dev.set_range(ch, 8) for ch in (0, 1)]
        self.status.emit("Motorboating check: setting the ranges…")
        self._capture(dev, MB_FS, MB_RANGE_N, rng)
        self.status.emit(f"Motorboating check: {MB_N / MB_FS:.1f} s at idle…")
        fs, xs, clip = self._capture(dev, MB_FS, MB_N, rng, autorange=False)
        out = {}
        for ch in c.channels:
            d = sa.motorboating(xs[ch], fs)
            d.update(clip=bool(clip[ch]), range=rng[ch])
            if clip[ch]:
                d["verdict"] = "motorboating"         # more than the range: far too much
            out[ch] = d
        return out

    def _oscillation(self, dev):
        c = self.cfg
        mb = None
        if getattr(c, "motorboat", False):
            if self._stop:
                raise Aborted
            mb = self._motorboating(dev)              # before anything is driven
        fs_max = dev.set_resolution(12)
        rng_idle = [dev.set_range(ch, 8) for ch in (0, 1)]
        rng = [dev.set_range(ch, 8) for ch in (0, 1)]
        self._adopt_limit()
        probe = self._probe()
        if self._stop:
            raise Aborted
        f_act = dev.standard("Sine", c.osc_freq, probe)
        self._driven = probe
        self.status.emit("Measuring the gain…")
        self._settle(0.3, dev)
        # gain from a sine fit at the generator's frequency over several periods: a 13 ms
        # record at 10 MSa/s holds a quarter period of 20 Hz, whose std() reads 0.15 … 0.6 of
        # the amplitude - and the generator would be set up to 7 times too high
        fs_g = min(fs_max, N_REC * f_act / GAIN_PERIODS)
        (fs_g, xs, _), amps, probe = self._probe_capture(
            dev, 0.3, lambda: self._capture(dev, fs_g, N_REC, rng),
            lambda out: [abs(bode_hs3.sine_fit(x, out[0], f_act)) for x in out[1]])
        gain = self._check_gain(amps, probe)
        self._dead = self._no_signal(amps, probe)                 # HIS9-1
        if mb:
            # the motorboating check ran before the gain capture: a channel with no signal
            # passed it on the HS3's noise alone; it has no verdict (review OS11-5). An idle
            # output beyond the range stays motorboating
            for ch in self._dead:
                if ch in mb and not mb[ch].get("clip"):
                    mb[ch]["verdict"] = "no signal"
        # the level itself tells whether it is within the power limit, before it is driven
        self._check_power(vpk=min(self._level_cap(), gain * c.gen_limit))

        def read():
            (_, x, _), a = self._gain_capture(
                dev, 0.3, lambda: self._capture(dev, fs_g, N_REC, rng))
            amps[:] = [abs(bode_hs3.sine_fit(v, fs_g, f_act)) for v in x]
            return max(amps[ch] for ch in c.channels), a

        gain = self._climb(dev, gain, probe, 0.3, self._level_cap, read)
        amp = min(self._level_cap() / gain, c.gen_limit, CLIMB_LAST * self._driven)
        self.level.emit(amp, gain)
        # the driven range and the power check from the gain capture (≥ 10 periods): below
        # 76 Hz one driven record holds less than a period, whose peak can be 0.73 of the
        # real one (20 Hz) - autoranged on it, every later record clipped, flattening the
        # very peaks an oscillation rides on, and the power was underestimated by up to
        # 47 %. Records that hold a whole period are still autoranged (review STEP-R3).
        top = max(amps[ch] for ch in c.channels)
        pk = [a / top * gain * amp for a in amps]
        self._check_power(vpk=max(pk[ch] for ch in c.channels))
        for ch in (0, 1):
            fit = [r for r in dev.ranges(ch) if r >= 1.25 * pk[ch]]
            rng[ch] = dev.set_range(ch, fit[0] if fit else dev.ranges(ch)[-1])
        whole = N_REC * f_act / fs_max >= 1.0
        # records for the driven check: at low tones one record holds few periods, and an
        # oscillation on part of the cycle is only seen where the records happen to fall
        n_rec = int(min(OSC_MAX_RECORDS, math.ceil(OSC_PERIODS * fs_max / (N_REC * f_act))))
        rnd = 0
        while not self._stop:
            rnd += 1
            reranged = 0
            sfx = f" (round {rnd})…" if rnd > 1 else "…"
            amp = self._target_amp(gain, amp, dev)       # adopt a lowered limit
            self.status.emit("Idle: generator at 0 V" + sfx)
            self._tone_off(dev)
            # the HS3 has one range per channel: put back the idle one (the driven capture
            # changed it), so idle oscillations of a few mV are not lost on a large range
            for ch in (0, 1):
                rng_idle[ch] = dev.set_range(ch, rng_idle[ch])
            self._settle(0.3, dev)
            fs, xs, clip_i = self._capture(dev, fs_max, N_REC, rng_idle)
            idle = {ch: sa.oscillation(xs[ch], fs, None) for ch in c.channels}
            self.progress.emit(1, n_rec + 1)
            self.status.emit(f"Driven: {fmt_freq(f_act)} at {c.level:g} V pk" + sfx)
            for ch in (0, 1):
                rng[ch] = dev.set_range(ch, rng[ch])
            amp = self._target_amp(gain, amp, dev)
            if self._stop:
                raise Aborted
            self._set_amp(dev, amp)
            self._settle(0.3, dev)
            # Records of one check must all be at one amplitude and setup: if the limit or
            # setup changes during or between records, the partial set is discarded and
            # collected again at the new target (HIS7-1).
            while not self._stop:
                amp = self._target_amp(gain, amp, dev)
                a0 = amp
                if self._driven is None or self._driven != a0:
                    self._set_amp(dev, a0)
                setup0 = (c.level, c.gen_limit, c.load, c.max_power)
                recs, clip = {ch: [] for ch in c.channels}, [False, False]
                amp_avg = None
                restart = False
                k = 0
                while k < n_rec:
                    amp = self._target_amp(gain, amp, dev)
                    a0 = amp
                    if (amp_avg is not None and a0 != amp_avg) \
                            or (c.level, c.gen_limit, c.load, c.max_power) != setup0:
                        restart = True
                        break
                    fs, xs, cl = self._capture(dev, fs_max, N_REC, rng,
                                               autorange=(k == 0 and whole and not reranged))
                    amp = self._sync_after_capture(dev, amp, gain)
                    self._adopt_limit()
                    if amp != a0 or (c.level, c.gen_limit, c.load, c.max_power) != setup0:
                        restart = True            # changed during the capture
                        break
                    # every record (each covers part of a cycle), after the restart check
                    # and against the limit it was taken at: a Max. output power lowered
                    # during the capture re-levels the check instead of failing it on a
                    # record taken at the old level; with POWER_MARGIN as Square / XY
                    # (review HIS9-3). Judged on the tone, not on the raw peak an
                    # oscillation rides on (review HIS10-7)
                    self._check_power(xs, max_power=setup0[3], fs=fs, f=f_act)
                    # the range is for the tone's own peak, and only records that hold a whole
                    # period are autoranged: a strong oscillation on a low tone clipped the
                    # input and got no verdict. The next range, and the set again (SQ23-4)
                    if reranged < RERANGE_MAX:
                        for ch in c.channels:
                            up = [v for v in dev.ranges(ch) if v > rng[ch] * 1.001]
                            if cl[ch] and up:
                                rng[ch] = dev.set_range(ch, up[0])
                                restart = True
                    if restart:
                        reranged += 1
                        break
                    for ch in c.channels:
                        recs[ch].append(xs[ch].astype(np.float32))    # 12 bit: plenty
                        clip[ch] = clip[ch] or cl[ch]
                    amp_avg = a0
                    self.progress.emit(k + 2, n_rec + 1)
                    k += 1
                if not restart:
                    break
            if self._stop:
                break
            amp = amp_avg if amp_avg is not None else amp
            self._tone_off(dev)                   # nothing driven while analysing
            chans = {}
            # 2.5 cycles of the tone, centred in the record: the slice from its middle held
            # at most half a record, 0.66 cycle at 100 Hz; the residual's ends are tapered.
            # One record (13 ms) holds 2.5 cycles only from about 190 Hz (review HIS10-8)
            n_show = min(N_REC, int(round(2.5 * fs / f_act)))
            i0 = (N_REC - n_show) // 2
            for ch in c.channels:
                # a driven output that itself clips (flat-topped) also has no verdict, even
                # when the scope range had headroom (review HIS7-8)
                cl_ch = bool(clip[ch] or sa.waveform_clipped(recs[ch]))
                d = sa.oscillation(recs[ch], fs, f_act, clipped=cl_ch)
                if ch in self._dead:
                    # hardly any signal at the gain capture: its noise is no verdict,
                    # idle or driven (review HIS9-1)
                    idle[ch]["verdict"] = d["verdict"] = "no signal"
                fi, si = sa.log_decimate(idle[ch]["freqs"], idle[ch]["spectrum"], 5e3, 5e6)
                fd, sd = sa.log_decimate(d["freqs"], d["spectrum"], 5e3, 5e6)
                for r in (idle[ch], d):
                    for key in ("freqs", "spectrum"):
                        r.pop(key)
                x0 = recs[ch][0]
                chans[ch] = dict(idle=idle[ch], driven=d, idle_plot=(fi, si), plot=(fd, sd),
                                 signal=x0[i0:i0 + n_show],
                                 residual=d["residual"][i0:i0 + n_show],
                                 clip=cl_ch, range=rng[ch], range_idle=rng_idle[ch],
                                 no_signal=ch in self._dead)
                d.pop("residual")
                idle[ch].pop("residual", None)
            self._note_limited(amp, gain)
            self.result.emit(dict(run=c.run, simulate=bool(c.simulate),
                                  mode=1, f=f_act, fs=fs, chans=chans, amp=amp,
                                  gain=gain, round=rnd, load=c.load_note,
                                  dead=list(self._dead), motorboat=mb))
            if not c.repeat:
                break

    def _check_power(self, xs=None, vpk=None, max_power=None, fs=None, f=None):
        """Stop if the driven output exceeds the power limit of the Amplifier tab (a wrong
        gain, or an amplifier that is not what it seems). xs: captured records, judged with
        POWER_MARGIN as Square and XY judge theirs (review HIS9-3), or vpk: the predicted
        output peak (before driving). max_power: the limit the records were taken at (the
        caller adopted the setup and checked that it did not change); None adopts the
        current one. With fs and f (the tone) the records are judged on the tone's peak, a
        sine fit at f, as XY judges its fundamental (HIS9-7): the raw sample peak stopped
        the run on a strong parasitic oscillation riding on the peaks, the very thing this
        mode reports, and blamed the gain. A raw peak above PEAK_MARGIN times the power
        still stops (review HIS10-7)."""
        c = self.cfg
        if max_power is None:
            self._adopt_limit()
            max_power = c.max_power
        if vpk is None:
            raw = max(float(np.max(np.abs(xs[ch]))) for ch in c.channels)
            if fs is None or f is None:
                self._check_output_power(raw, max_power, square=False)
                return
            # a record shorter than a period (below about 76 Hz) is fitted over part of a
            # cycle, which a clipped tone can bend upwards: never above the raw peak
            tone = max(min(abs(bode_hs3.sine_fit(xs[ch], fs, f)),
                           float(np.max(np.abs(xs[ch])))) for ch in c.channels)
            self._check_output_power(tone, max_power, square=False)
            self._check_output_power(
                raw, max_power, square=False, margin=PEAK_MARGIN,
                advice="Lower the output level, or check the gain and for a strong "
                       "oscillation on the peaks.")
            return
        p = vpk ** 2 / 2 / c.load
        if p > max_power:
            raise RuntimeError(
                f"The output would reach {fmt_v(vpk)} pk ({fmt_w(p)} into {c.load:g} Ω), above "
                f"the power limit of the Amplifier tab ({fmt_w(max_power)}). Lower the output "
                "level, or check the gain.")

    # ---- overload recovery
    def _stage_od(self, c):
        """The overdrive of the burst now. +12 and +20 dB are played only once the burst
        before them has shown that the amplifier clips below twice the limit: +6 dB first,
        +12, +20 (review SQ21-4: by the small-signal gain they are 16x and 100x the limit, and
        were always refused). A changed limit or load starts at +6 dB again."""
        key = (c.max_power, c.load)
        if self._stage is None or self._stage[0] != key:
            self._stage = [key, 6]
        return min(c.overdrive, self._stage[1])

    def _next_stage(self, c, gain, burst_in):
        """After a burst within twice the limit: the next overdrive. True when it is a
        higher burst (not where the generator limit holds it)."""
        while self._stage_od(c) < c.overdrive:
            self._stage[1] = next(v for v in OVERDRIVES if v > self._stage[1])
            if self._recovery_levels(c, gain)[2] > burst_in * (1 + 1e-6):
                return True
        return False

    def _recovery_levels(self, c, gain):
        vin_lim = math.sqrt(2 * c.max_power * c.load) / gain      # input for the power limit
        quiet_in = vin_lim * 10 ** (QUIET_DB / 20)
        burst_in = min(vin_lim * 10 ** (self._stage_od(c) / 20), c.gen_limit)
        quiet_rel = quiet_in / burst_in
        od_act = 20 * math.log10(burst_in / vin_lim)
        p_burst = (burst_in * gain) ** 2 / (2 * c.load)
        return vin_lim, quiet_in, burst_in, quiet_rel, od_act, p_burst

    @staticmethod
    def _check_recovery(c, quiet_rel):
        if quiet_rel > 0.5:
            raise RuntimeError(
                f"The generator limit ({c.gen_limit:g} V pk, Amplifier tab) puts the burst at "
                f"{20 * math.log10(1 / quiet_rel):+.1f} dB from the quiet tone; an overload test "
                "needs at least +6 dB. Raise the generator limit.")

    def _recovery(self, dev):
        c = self.cfg
        self._burst_gain = None
        burst_s = c.burst_ms / 1000
        guard = sa.envelope_guard(c.rec_freq)          # window reach across a burst edge
        if burst_s < sa.min_burst(c.rec_freq):
            raise RuntimeError(burst_too_short(c.burst_ms, c.rec_freq))
        # CH1 at the output-tube grid: the outputs analysed are CH2 only (the tab sets
        # channels [1]); refused without the 1:10 probe before anything is driven
        grid_on = bool(getattr(c, "grid", False))
        if grid_on:
            problem = grid_probe_problem(float(getattr(c, "probes", probe_factors())[0]))
            if problem:
                raise RuntimeError(problem)
            c.channels = [1]                 # CH1 is the grid, never an output
        dev.set_resolution(REC_BITS)
        # the grid sits tens of volts off 0 V: CH1 starts on a range that holds it, not
        # four autorange steps below
        rng = [dev.set_range(ch, 80 if grid_on and ch == 0 else 8) for ch in (0, 1)]
        self.status.emit("Measuring the gain…")
        buf, f_t = sa.flat_buffer(REC_NBUF, REC_FA, c.rec_freq, 1.0)
        self._adopt_limit()
        probe = self._probe()
        if self._stop:
            raise Aborted
        fa = dev.arbitrary(buf, REC_FA, probe)
        self._driven = probe
        self._settle(0.7, dev)
        (fs, xs, _), amps, probe = self._probe_capture(
            dev, 0.7, lambda: self._capture(dev, REC_FS, 32768, rng),
            lambda out: [float(np.median(sa.envelope(x, out[0], f_t)[1])) for x in out[1]],
            # CH1 at the grid is no output
            channels=[1] if grid_on else None)
        gain = self._check_gain(amps, probe)
        # CH1 + CH2 with one lead off: the gain comes from the louder channel, and bursts
        # found in the other's noise read as severe grid blocking (dips of -14 … -19 dB at
        # random times), "Done". It is named and left out (review HIS10-4, as HIS9-1)
        self._dead = self._no_signal(amps, probe)
        live = [ch for ch in c.channels if ch not in self._dead]
        self._stage = None

        def read():
            (_, x, _), a = self._gain_capture(
                dev, 0.7, lambda: self._capture(dev, REC_FS, 32768, rng))
            return max(float(np.median(sa.envelope(x[ch], fs, f_t)[1])) for ch in live), a

        gain = self._climb(dev, gain, probe, 0.7,
                           lambda: math.sqrt(2 * c.max_power * c.load), read, last=False)
        # +12/+20 dB put the small-signal burst level 16x/100x above the power limit: they
        # follow a +6 dB burst that has shown the clipping (review SEQ4-2, _stage_od)
        vin_lim, quiet_in, burst_in, quiet_rel, od_act, p_burst = \
            self._recovery_levels(c, gain)
        self._check_recovery(c, quiet_rel)
        self.level.emit(burst_in, gain)

        self.status.emit("Quiet tone: reference level…")
        # the generator scales its buffer to peak 1, so the quiet level comes from the amplitude
        self._adopt_limit()
        vin_lim, quiet_in, burst_in, quiet_rel, od_act, p_burst = \
            self._recovery_levels(c, gain)
        self._check_recovery(c, quiet_rel)
        buf, _ = sa.flat_buffer(REC_NBUF, REC_FA, c.rec_freq, 1.0)
        if self._stop:
            raise Aborted
        dev.arbitrary(buf, fa, quiet_in)
        self._driven = quiet_in
        ref_level = quiet_in                       # tone level the reference is measured at
        self._settle(0.7, dev)
        self._adopt_limit()
        vin_lim, quiet_in, burst_in, quiet_rel, od_act, p_burst = \
            self._recovery_levels(c, gain)
        self._check_recovery(c, quiet_rel)
        fs, xs, _ = self._capture(dev, REC_FS, 32768, rng)
        self._adopt_limit()
        ref = {ch: float(np.median(sa.envelope(xs[ch], fs, f_t)[1])) for ch in live}
        if grid_on:
            # the grid's bias and its swing at the quiet tone; a plate, B+ or a cathode on
            # CH1 is refused before the burst is driven
            bias, q_swing = gb.quiet_grid(*sa.envelope(xs[0], fs, f_t))
            problem = gb.grid_problem(bias, q_swing)
            if problem:
                self._tone_off(dev)
                raise RuntimeError(problem)
            # the gain at the quiet tone, for the output power where grid current starts
            q_gain = ref[1] / ref_level if 1 in ref else gain

        self._adopt_limit()
        vin_lim, quiet_in, burst_in, quiet_rel, od_act, p_burst = \
            self._recovery_levels(c, gain)
        quiet_rel = ref_level / burst_in           # the tail stays at the reference level
        p_burst = (burst_in * gain) ** 2 / (2 * c.load)
        self._check_recovery(c, quiet_rel)
        buf, f_t, _ = sa.burst_buffer(REC_NBUF, REC_FA, c.rec_freq, burst_s, quiet_rel)
        if self._stop:
            raise Aborted
        # from here on the start, settles and captures cap the drive at the burst level of the
        # current power limit and load, not only at the generator limit (review HIS9-3)
        self._burst_gain = gain
        dev.arbitrary(buf, fa, burst_in)
        self._driven = burst_in
        span = REC_NBUF / fa - burst_s - 0.025
        self._settle(0.7, dev)
        curves = {ch: [] for ch in live}
        burst_pk = {ch: 0.0 for ch in live}
        clipped = [False, False]
        grid_curves, grid_clip = [], False             # CH1 at the grid
        k = 0
        while k < c.averages:
            if self._stop:
                raise Aborted
            self._adopt_limit()
            vin_lim, quiet_in, target_burst, _qr, _od, _pb = \
                self._recovery_levels(c, gain)
            mp0 = c.max_power               # the power limit this burst is planned for
            lowered = self._driven is not None and self._driven < burst_in
            if target_burst != burst_in or lowered:
                if k > 0:
                    # the burst level changed mid-average: discard the captures taken at
                    # the old level and average again at the new one (HIS7-6)
                    for ch in live:
                        curves[ch].clear()
                        burst_pk[ch] = 0.0
                    clipped = [False, False]
                    grid_curves, grid_clip = [], False
                    k = 0
                burst_in = target_burst
                # the quiet tail of the buffer must stay at the reference level
                quiet_rel = ref_level / burst_in
                self._check_recovery(c, quiet_rel)
                buf, f_t_new, _ = sa.burst_buffer(REC_NBUF, REC_FA, c.rec_freq, burst_s,
                                                  quiet_rel)
                f_t = f_t_new
                if self._stop:
                    raise Aborted
                dev.arbitrary(buf, fa, burst_in)
                self._driven = burst_in
                self.level.emit(burst_in, gain)
                # the rebuilt burst settles as the first one did before it is captured
                # (review HIS9-4)
                self._settle(0.7, dev)
            else:
                quiet_rel = ref_level / burst_in
            od_act = 20 * math.log10(burst_in / vin_lim)
            od_now = self._stage_od(c)
            self.status.emit(f"Burst at +{od_now} dB first: does the amplifier clip?"
                             if od_now < c.overdrive else
                             f"Bursts: capture {k + 1} of {c.averages}…")
            fs, xs, clip = self._capture(dev, REC_FS, N_REC, rng, autorange=(k == 0))
            self._adopt_limit()
            if (self._driven is not None and self._driven < burst_in) \
                    or self._recovery_levels(c, gain)[2] < burst_in:
                # the limit was lowered inside the settle / capture (the buffer still held
                # the old quiet_rel), or a lowered power limit / load now plans a lower
                # burst: rebuild it for the new burst level and redo this capture rather
                # than judge one driven at the old level against the new limit (HIS9-3).
                # A raised one keeps the capture; the result then reports the overdrive
                # actually delivered (HIS7-6)
                continue
            for ch in c.channels:
                clipped[ch] = clipped[ch] or clip[ch]
            env_grid = None
            if grid_on:
                grid_clip = grid_clip or clip[0]
                env_grid = (sa.envelope(xs[0], fs, f_t), gb.peak_envelope(xs[0], fs, f_t))
            for ch in live:
                t, a, d = sa.envelope(xs[ch], fs, f_t)
                burst_pk[ch] = max(burst_pk[ch], float(np.percentile(a, 98)))
                for e in sa.burst_ends(t, a):
                    rec = sa.recovery(t, a, d, ref[ch], e, burst_s, span)
                    if rec is not None:
                        curves[ch].append(rec)
                        if env_grid is not None:
                            # the grid around the same burst end (both channels are
                            # sampled together), on the same time grid as the output
                            (t1, _a1, d1), (tp, pos, neg) = env_grid
                            gc = gb.grid_curve(t1, d1, tp, pos, neg, e, burst_s, span)
                            if gc is not None:
                                grid_curves.append(gc)
                        break
            # judged against the power limit the burst was planned for, or a higher one set
            # during the capture (as Square's max(mp0, …)), not against one lowered
            # meanwhile (review HIS9-3)
            mp = max(mp0, c.max_power)
            p_burst = max(v ** 2 / 2 / c.load for v in burst_pk.values())
            if p_burst > 2 * mp:
                raise RuntimeError(
                    f"The burst reached {fmt_w(p_burst)}, more than twice the power limit "
                    f"({fmt_w(mp)}): the amplifier does not clip near the limit. Raise "
                    "the power limit on the Amplifier tab to about the clipping power, or lower "
                    "the overdrive.")
            if self._next_stage(c, gain, burst_in):
                for ch in live:                    # that burst was only a step on the way
                    curves[ch].clear()
                    burst_pk[ch] = 0.0
                clipped = [False, False]
                grid_curves, grid_clip = [], False
                k = 0
                continue
            self.progress.emit(k + 1, c.averages)
            k += 1
        self._burst_gain = None
        self._adopt_limit()
        # report what was actually delivered against the (possibly changed) setup: the
        # burst's overdrive and the quiet tone's level relative to the current power limit
        vin_lim, quiet_in, target_burst, _qr, _od, _pb = self._recovery_levels(c, gain)
        od_act = 20 * math.log10(burst_in / vin_lim)
        quiet_db = 20 * math.log10(max(ref_level, 1e-12) / vin_lim)
        quiet_rel = ref_level / burst_in
        chans = {}
        for ch in c.channels:
            if ch in self._dead:
                # no signal at the gain capture: no figures; summary, key and CSV say so
                chans[ch] = dict(no_signal=True, metrics=None, clip=clipped[ch],
                                 range=rng[ch], n=0)
                continue
            if not curves[ch]:
                raise RuntimeError(f"No burst found on CH{ch + 1}: is the amplifier on?")
            grid = curves[ch][0][0]
            g = np.mean([cv[1] for cv in curves[ch]], axis=0)
            d = np.mean([cv[2] for cv in curves[ch]], axis=0)
            g_plot, d_plot = g.copy(), d.copy()
            during = (grid > -burst_s) & (grid < 0)
            g_plot[during] += 20 * math.log10(quiet_rel)        # gain change in the burst
            edge = (np.abs(grid) < guard) | (np.abs(grid + burst_s) < guard)
            g_plot[edge] = np.nan                                # window straddles an edge
            d_plot[edge] = np.nan
            chans[ch] = dict(grid=grid, gain_db=g, lf=d, gain_plot=g_plot, lf_plot=d_plot,
                             metrics=sa.recovery_metrics(grid, g, d, burst_s, quiet_rel,
                                                         guard),
                             burst_w=burst_pk[ch] ** 2 / 2 / c.load,
                             quiet_w=ref[ch] ** 2 / 2 / c.load, clip=clipped[ch],
                             range=rng[ch], n=len(curves[ch]), no_signal=False)
        grid_r = None
        if grid_on:
            if not grid_curves:
                raise RuntimeError("No burst found at the grid (CH1): is it on the grid of "
                                   "the output tube of the channel CH2 measures?")
            # averaged over the bursts like the output curves; kept apart from chans, so
            # references and the output analysis stay as they are
            tg = grid_curves[0][0]
            dc, pos, neg = (np.mean([gc[i] for gc in grid_curves], axis=0) for i in (1, 2, 3))
            dc_plot = dc.copy()
            dc_plot[(np.abs(tg) < guard) | (np.abs(tg + burst_s) < guard)] = np.nan
            grid_r = dict(grid=tg, dc=dc, pos=pos, neg=neg, dc_plot=dc_plot,
                          metrics=gb.grid_metrics(tg, dc, pos, neg, burst_s, guard, bias,
                                                  q_swing, ref_level, gain=q_gain,
                                                  load=c.load),
                          gain=q_gain, clip=grid_clip, range=rng[0], n=len(grid_curves))
        self.result.emit(dict(run=c.run, simulate=bool(c.simulate),
                                  mode=2, f=f_t, fs=fs, chans=chans, amp=burst_in,
                              gain=gain, overdrive=od_act, burst_s=burst_s, round=1,
                              load=c.load_note, quiet_db=quiet_db, dead=list(self._dead),
                              grid=grid_r))


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
MODE_SHORT = ("Square", "Oscillation", "Recovery")


def redraw_keeping_view(plots, redraw):
    """Run redraw() (a theme / palette change: recolour only) and put back each plot's
    view range and auto-range state, so the user's zoom survives (review HIS8-5, as Hum's
    FHI4-10)."""
    saved = []
    for p in plots:
        vb = p.getViewBox()
        saved.append((vb, vb.viewRange(), list(vb.state["autoRange"])))
    redraw()
    for vb, (xr, yr), auto in saved:
        vb.setRange(xRange=xr, yRange=yr, padding=0)
        vb.enableAutoRange(x=auto[0], y=auto[1])


def _plot(label_b, unit_b, label_l, unit_l, axis=None):
    p = pg.PlotWidget(viewBox=CursorViewBox(), axisItems={"bottom": axis} if axis else None)
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setLabel("bottom", label_b, units=unit_b)
    p.setLabel("left", label_l, units=unit_l)
    p.getAxis("left").setWidth(70)
    return p


class KeyRow(QWidget):
    """The line under the plots: the colour key and, at its right while cursor pairs are
    placed, their values. It is always as high as the whole key needs at its width, so a
    cursor never moves the plots. Where both do not fit, the values get smaller and then
    shorter (13 … 11 px, the differences only: the positions stand at the lines), and the key
    leaves out entries, its explanations first and the channels last; the tooltip has the
    whole text."""

    FORMS = ((13, True, True), (13, False, True), (12, False, True), (11, False, True),
             (11, False, False))               # font px, '(click to fix)', the positions
    KEY_SEP, VALUE_SEP, GAP = " &nbsp;&nbsp; ", "&nbsp;" * 4, 16

    def __init__(self):
        super().__init__()
        self.key, self.info = QLabel(" ", self), QLabel("&nbsp;", self)
        self._key_probe, self._info_probe = QLabel(self), QLabel(self)      # to measure with
        for lb in (self.key, self._key_probe):
            lb.setTextFormat(Qt.RichText)
            lb.setWordWrap(True)
        for lb in (self.info, self._info_probe):
            lb.setTextFormat(Qt.RichText)
            lb.setStyleSheet("font-family: Consolas, monospace; font-size: 13px;")
        self.info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        for lb in (self.info, self._key_probe, self._info_probe):
            lb.hide()
        self._parts, self._lines, self._widest = [], [], []
        p = self.sizePolicy()
        p.setHeightForWidth(True)
        p.setVerticalPolicy(QSizePolicy.Fixed)
        self.setSizePolicy(p)

    def set_key(self, channels=(), notes=(), refs=(), tail=()):
        """The key's entries (rich text), shown in this order."""
        self._parts = ([(s, 0) for s in channels] + [(s, 2) for s in notes]
                       + [(s, 1) for s in refs] + [(s, 2) for s in tail])
        self.updateGeometry()                  # another result: another height
        self._fit()

    def set_values(self, lines, widest):
        """The placed pairs' readouts and the widest each can become."""
        self._lines, self._widest = list(lines), list(widest)
        self._fit()

    # ---- size
    def _key_html(self, parts):
        return self.KEY_SEP.join(s for s, _ in parts) or " "

    def _key_height(self, parts, w):
        self._key_probe.ensurePolished()
        self._key_probe.setText(self._key_html(parts))
        return self._key_probe.heightForWidth(w)

    def _info_size(self, lines, form):
        self._info_probe.ensurePolished()
        self._info_probe.setText(self._values_html(lines, form))
        return self._info_probe.sizeHint()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return max(self._key_height(self._parts, w),
                   self._info_size(["<b>X</b>"], self.FORMS[0]).height())

    def sizeHint(self):
        return QSize(300, self.heightForWidth(max(self.width(), 300)))

    def minimumSizeHint(self):
        return QSize(100, self.sizeHint().height())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.updateGeometry()
            self._fit()

    # ---- what is shown
    def _values_html(self, lines, form):
        size, hint, ends = form
        out = []
        for s in lines:
            fix = s.endswith(CLICK_HINT)
            s = s.removesuffix(CLICK_HINT)
            if not ends:                       # name and position, position, difference(s)
                name, rest = s.split("</b> ", 1)
                s = f"{name}</b> " + " · ".join(rest.split(" · ")[2:])
            out.append(s + (CLICK_HINT if fix and hint else ""))
        return f"<span style='font-size:{size}px'>{self.VALUE_SEP.join(out)}</span>"

    def _fit(self):
        w, h = self.width(), self.height()
        parts, tip = list(self._parts), ""
        self.info.setVisible(bool(self._lines))
        if self._lines:
            # the channels' squares keep their place if the values fit beside them
            chans = [p for p in parts if p[1] == 0]
            self._key_probe.setText(self._key_html(chans))
            room = w - (self._key_probe.sizeHint().width() + self.GAP if chans else 0)
            for form in self.FORMS:
                need = max(self._info_size(ls, form).width() for ls in (self._lines, self._widest))
                if need <= room:
                    break
            need = min(need, w)
            self.info.setText(self._values_html(self._lines, form))
            self.info.setGeometry(w - need, 0, need, h)
            self.info.setToolTip("" if form == self.FORMS[0] else _plain_text(self._lines))
            w -= need + self.GAP
            while parts and (w < 1 or self._key_height(parts, w) > h):
                last = max(r for _, r in parts)
                del parts[max(i for i, (_, r) in enumerate(parts) if r == last)]
            if len(parts) < len(self._parts):
                tip = _plain_text([s for s, _ in self._parts])
        else:
            self.info.setText("&nbsp;")
        self.key.setText(self._key_html(parts))
        self.key.setToolTip(tip)
        self.key.setGeometry(0, 0, max(w, 0), h)


def _channel_key(r):
    return [f"<span style='color:{CH_COLORS[ch]}'>■ CH{ch + 1}</span>"
            for ch in sorted(r["chans"])]


def _plain_text(lines):
    """Rich-text lines as plain text, one below the other, for a tooltip."""
    return "\n".join(html.unescape(re.sub("<[^>]+>", "", s)).replace("\xa0", " ") for s in lines)


class StepTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None
        self.worker = None
        self._old_worker = None           # the previous run's worker (review HIS10-9)
        self._holding = False
        self._run = 0
        self.result = None
        self.open_timeout = 15.0
        self.cfg = None
        self.items = []

        # ---- settings ----
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Square wave: rise time, overshoot, ringing and LF tilt.\n"
            "Oscillation check: ultrasonic / parasitic oscillation, idle and driven.\n"
            "Overload recovery: grid blocking after a tone burst that overdrives the amplifier.")
        self.freq = QComboBox()
        self.freq.setEditable(True)
        self.freq.addItems(["40", "90", "1k", "10k"])    # not 100: hum (review SQ21-7)
        self.freq.setCurrentText("1k")
        self.freq.setToolTip("40 or 90 Hz: LF tilt (output transformer, coupling capacitors).\n"
                             "Not 50, 60, 100 or 120 Hz: averaging cannot remove hum there.\n"
                             "1 kHz: rise time, overshoot and ringing. 10 kHz: fast amplifiers\n"
                             "only (a half period is 50 µs; ringing below about 20 kHz has not\n"
                             "settled in it).")
        self.level = QDoubleSpinBox()
        self.level.setRange(0.05, 100)
        self.level.setDecimals(2)
        self.level.setValue(2.0)
        self.level.setSuffix(" V pk")
        self.level.setToolTip(
            "Output peak voltage (square wave or sine). A square wave of V pk delivers V²/R:\n"
            "2 V pk into 8 Ω is 0.5 W. Small enough to stay clear of clipping and slewing.\n"
            "Square wave: the peak right after the edges (without overshoot), where a\n"
            "tilted plateau is highest.")
        self.osc_freq = QLineEdit("1k")
        self.osc_freq.setToolTip(
            "Sine for the driven check (Hz). The search ends at 4.9 MHz; a line can also be the\n"
            "image of one above 5 MHz (at 10 MHz minus the frequency shown).")
        self.rec_freq = QLineEdit("1k")
        self.rec_freq.setToolTip("Tone of the burst and of the quiet part (Hz).")
        self.burst = QComboBox()
        for v in BURSTS_MS:
            self.burst.addItem(f"{v} ms", v)
        self.burst.setCurrentIndex(1)
        self.burst.setToolTip("Length of the overload burst. Longer bursts charge the grid\n"
                              "coupling capacitors further.")
        self.overdrive = QComboBox()
        for v in OVERDRIVES:
            self.overdrive.addItem(f"+{v} dB" if v else "0 dB", v)
        self.overdrive.setCurrentIndex(1)
        self.overdrive.setToolTip(
            "Burst level above the generator level that gives the power limit of the Amplifier\n"
            "tab. Set that limit to about the clipping power: if the amplifier does not clip,\n"
            "the burst delivers the limit times the overdrive (+6 dB: 4×). The measurement\n"
            "stops when a burst gives more than twice the limit. +12 and +20 dB start with a\n"
            "+6 dB burst (then +12 dB) and go on only when the amplifier clips below that.")
        self.grid_mode = QCheckBox("CH1 at the output-tube grid")
        self.grid_mode.setToolTip(
            "CH1 on a 1:10 probe at the grid of one output tube, DC coupled; CH2 on that\n"
            "channel's output, on its load. Shows the grid's bias, whether grid current\n"
            "flows in the burst and where its peaks clamp, how far the grid is pushed\n"
            "negative afterwards and how fast it recovers (τ ≈ C·Rg). Only CH2's output is\n"
            "analysed. Needs CH1 probe / divider = 10 on the Amplifier tab.")
        self.grid_mode.toggled.connect(self._mode_changed)
        self.motorboat = QCheckBox("Motorboating check (21 s idle first)")
        self.motorboat.setToolTip(
            "Before the check: 21.5 s at idle, DC coupled, 16 bit at 6.1 kSa/s. Reports the\n"
            "largest line between 0.2 and 20 Hz (motorboating: a slow 'putt-putt' from dried-\n"
            "out decoupling capacitors) and whether the hum and noise pump in level\n"
            "(0.2–8 Hz), with the same 10 mV / 2 mV thresholds as the oscillation check\n"
            "(pumping: 20 % / 5 %).")
        self.channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            self.channel.addItem(name, chs)
        self.averages = QSpinBox()
        self.averages.setRange(1, 16)
        self.averages.setValue(4)
        self.averages.setToolTip("Records averaged (square wave: every period of each record\n"
                                 "is averaged as well; overload recovery: bursts averaged).")
        self.repeat = QCheckBox("Repeat until Stop")
        self.repeat.setToolTip("Measure again and again, e.g. while adjusting a compensation\n"
                               "capacitor. Stops when you leave the tab.")
        self.load_note = QLineEdit("8 Ω")
        self.load_note.setToolTip("Your note on the load (e.g. '8 Ω ∥ 1 µF'): goes into the\n"
                                  "CSV and the reference label.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Mode", self.mode)
        form.addRow("Frequency", self.freq)
        form.addRow("Output level", self.level)
        form.addRow("Test tone", self.osc_freq)
        form.addRow("Tone", self.rec_freq)
        form.addRow("Burst", self.burst)
        form.addRow("Overdrive", self.overdrive)
        form.addRow(self.grid_mode)
        form.addRow(self.motorboat)
        form.addRow("Channels", self.channel)
        form.addRow("Averages", self.averages)
        form.addRow("Load", self.load_note)
        form.addRow(self.repeat)
        form.addRow(self.simulate)
        self.form = form
        box = QGroupBox("Measurement")
        box.setLayout(form)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.limits = QLabel()
        self.limits.setWordWrap(True)

        self.start_btn = QPushButton("Measure")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.export_btn.clicked.connect(self.export_csv)
        r1 = QHBoxLayout()
        r1.addWidget(self.start_btn)
        r1.addWidget(self.stop_btn)
        r2 = QHBoxLayout()
        r2.addWidget(self.export_btn)
        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.level_label = QLabel("")
        self.level_label.setWordWrap(True)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        sum_box = QGroupBox("Result")
        QVBoxLayout(sum_box).addWidget(self.summary)
        self.wiring = QLabel()
        self.wiring.setWordWrap(True)
        self.wiring.setTextFormat(Qt.RichText)

        left = QVBoxLayout()
        for w in (self.wiring, box, self.limits):
            left.addWidget(w)
        left.addLayout(r1)
        left.addLayout(r2)
        for w in (self.progress, self.status, self.level_label, sum_box):
            left.addWidget(w)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)

        # ---- plots: one page per mode ----
        self.pages = QStackedWidget()
        self.plots = []
        specs = [
            (("Time", "s", "Output", "V", None),
             ("Time from the edge", "s", "Step", "%", None)),
            (("Frequency", None, "Line level", "dBV", LogAxis("bottom", fmt_freq)),
             ("Time", "s", "Above 20 kHz", "V", None)),
            (("Time after the burst", "s", "Gain change", "dB", None),
             ("Time after the burst", "s", "LF shift", "V", None)),
        ]
        for top_s, bot_s in specs:
            page = QWidget()
            v = QVBoxLayout(page)
            v.setContentsMargins(0, 0, 0, 0)
            top, bot = _plot(*top_s), _plot(*bot_s)
            v.addWidget(top, 3)
            v.addWidget(bot, 2)
            self.pages.addWidget(page)
            self.plots.append((top, bot))
        self.plots[1][0].setLogMode(x=True, y=False)
        for p in (self.plots[1][1],):
            p.setDownsampling(auto=True, mode="peak")
            p.setClipToView(True)
        # the key and the cursors' values share one line, of a height that no cursor changes
        self.key_row = KeyRow()
        self.key, self.cursor_info = self.key_row.key, self.key_row.info

        # two reference slots: each keeps a whole result (both channels), drawn dashed in its
        # colour on the plots of the mode it was measured in
        tip = ("Keep the current result as this reference (both channels), e.g. the resistive\n"
               "load to compare with the capacitive one. It is shown, dashed in its colour, on\n"
               "the plots of the mode it was measured in.")
        self.ref_slots = [ChannelRefSlot(i, self._store_ref, self._refs_changed,
                                         label=f"Ref {i + 1}", tip=tip) for i in (0, 1)]

        # cursors, as on the Oscilloscope tab: a pair goes in the plot clicked, in its units
        fmts = ((fmt_volt, fmt_pct), (fmt_dbv, fmt_volt), (fmt_db, fmt_volt))
        deltas = (("ΔV", "Δ"), ("Δ", "ΔV"), ("Δ", "ΔV"))
        plots = [p for pair in self.plots for p in pair]
        vbs = [p.getPlotItem().vb for p in plots]
        self.ycursors = [[YCursor(ch, vb, lambda: None, fmt=fmts[k // 2][k % 2],
                                  delta=deltas[k // 2][k % 2]) for k, vb in enumerate(vbs)]
                         for ch in (0, 1)]
        self.xcursors = [(FreqXCursor if k == 2 else XCursor)(vb, lambda: None)
                         for k, vb in enumerate(vbs)]
        self.cset = CursorSet(list(zip(plots, vbs)), self._set_cursor_text)
        y_tip = ("Measure levels and their difference for CH{n} in either plot, in that plot's\n"
                 "units: click for the first line, move the mouse up or down, click again to\n"
                 "fix the second (or press, drag and release). Afterwards both lines can be\n"
                 "dragged; a new click starts again. Click the button again to remove them.")
        self.ycur_btns = [self.cset.add(f"CH{ch + 1} Y-cursor", y_tip.format(n=ch + 1),
                                        self.ycursors[ch]) for ch in (0, 1)]
        self.xcur_btn = self.cset.add(
            "X-cursor", "Measure along the horizontal axis of either plot: a time difference\n"
                        "and 1/Δt (e.g. the ringing period), or on the oscillation spectrum\n"
                        "two frequencies and their ratio. Click, move, click (or press, drag\n"
                        "and release). Click the button again to remove the lines.",
            self.xcursors)
        self.cset.refresh()
        top_row = QHBoxLayout()
        for slot in self.ref_slots:
            top_row.addWidget(slot, 1)
        for b in self.cset.buttons:                 # next to the references, as on all tabs
            top_row.addWidget(b)
        right = QVBoxLayout()
        right.setSpacing(2)
        right.addLayout(top_row)
        right.addWidget(self.pages, 1)
        # the key a normal layout gap below the plots, as on the XY transfer tab, not 2 px
        # under the time axis's label
        right.addSpacing(max(0, self.style().pixelMetric(QStyle.PM_LayoutVerticalSpacing) - 2))
        right.addWidget(self.key_row)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self._mode_changed()
        self.update_from_setup()

    # ------------------------------------------------------------------ setup
    def _limits(self):
        s = self.setup
        if s is None:
            return 8.0, 15.0, 12.0
        return s.load_ohm(), s.max_power_w(), s.gen_limit_vpk()

    def update_from_setup(self):
        load, max_p, gen_lim = self._limits()
        vmax = math.sqrt(max_p * load)                # square wave: V pk² / R
        before = self.level.value()
        self.level.setMaximum(max(0.05, vmax))
        self.limits.setText(f"<span style='color:#666666'>Amplifier tab: load {load:g} Ω · max. "
                            f"{max_p:g} W (square ≤ {vmax:.3g} V pk) · generator ≤ {gen_lim:g} "
                            f"V pk · quiet tone {QUIET_DB:g} dB re {max_p:g} W</span>")
        w = self.worker
        if w is not None and getattr(w, "isRunning", lambda: False)():
            setter = getattr(w, "set_gen_limit", None)
            if callable(setter):
                setter(gen_lim)
            setup_setter = getattr(w, "set_setup", None)
            if callable(setup_setter):
                setup_setter(load=load, max_power=max_p)
            if self.level.value() != before:
                level_setter = getattr(w, "set_level", None)
                if callable(level_setter):
                    level_setter(self.level.value())

    def _set_cursor_text(self, _html=None):
        if not hasattr(self, "cset"):
            return
        placed = [c for c in self.cset.all_cursors() if c.state]
        # the widest values: five digits, a sign and the longer units
        wide = {YCursor: (-888.888, -1777.777), XCursor: (-445.1e-6, -888.8e-6),
                FreqXCursor: (math.log10(888.8e3), math.log10(4.444e6))}
        self.key_row.set_values(
            [self.cset.line(c) for c in placed],
            [c.readout(wide[type(c)]) + (CLICK_HINT if c.state != 2 else "") for c in placed])

    def _mode_changed(self, *_):
        mode = self.mode.currentIndex()
        grid = mode == 2 and self.grid_mode.isChecked()
        show = {self.freq: mode == 0, self.level: mode in (0, 1), self.osc_freq: mode == 1,
                self.rec_freq: mode == 2, self.burst: mode == 2, self.overdrive: mode == 2,
                self.channel: not grid}               # CH1 at the grid: CH2's output only
        for w, on in show.items():
            w.setVisible(on)
            self.form.labelForField(w).setVisible(on)
        self.repeat.setVisible(mode in (0, 1))
        self.grid_mode.setVisible(mode == 2)
        self.motorboat.setVisible(mode == 1)
        self.pages.setCurrentIndex(mode)
        if hasattr(self, "cset"):
            self.cset.clear_all()                  # the cursors belong to the plots left
        self._update_ref_buttons()
        wiring = ("<b>Wiring</b>: generator to both amplifier inputs (T-piece); each output on "
                  "its load to CH1 / CH2 — as for the gain test.")
        if grid:
            wiring = ("<b>Wiring</b>: generator to the amplifier input; CH1 on a 1:10 probe at "
                      "the grid of one output tube (DC coupled), CH2 on that channel's output "
                      "on its load.")
        if mode == 0:
            wiring += (" For the capacitive load put 0.1 … 2.2 µF across the load resistor and "
                       "compare with a reference slot (<i>Store</i>).")
        elif mode == 1:
            wiring += " Try it with the capacitive load too, and at several levels."
        else:
            wiring += (" <b>Drives the amplifier into clipping</b>: dummy load only, never "
                       "loudspeakers.")
        self.wiring.setText(wiring)
        if self.result is not None and self.result["mode"] == mode:
            self._redraw()
        else:
            self._clear_plots()
            self.summary.setText("")
            self.key_row.set_key(refs=self._draw_refs(mode) if hasattr(self, "ref_slots") else [])

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        load, max_p, gen_lim = self._limits()
        mode = self.mode.currentIndex()
        try:
            freq = parse_freq(self.freq.currentText())
            osc_freq = parse_freq(self.osc_freq.text())
            rec_freq = parse_freq(self.rec_freq.text())
            if mode == 0 and not 10 <= freq <= 20e3:
                raise ValueError("Square-wave frequency: 10 Hz … 20 kHz.")
            if mode == 1 and not 20 <= osc_freq <= 10e3:
                raise ValueError("Test tone: 20 Hz … 10 kHz.")
            if mode == 2 and not 100 <= rec_freq <= 5e3:
                raise ValueError("Tone: 100 Hz … 5 kHz.")
            if mode == 2 and self.burst.currentData() / 1000 < sa.min_burst(rec_freq):
                raise ValueError(burst_too_short(self.burst.currentData(), rec_freq))
            grid = mode == 2 and self.grid_mode.isChecked()
            probes = probe_factors()           # the run's snapshot: checked and used
            if grid and grid_probe_problem(probes[0]):
                raise ValueError(grid_probe_problem(probes[0]))
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        self._run += 1
        cfg = SimpleNamespace(
            run=self._run, mode=mode, freq=freq, osc_freq=osc_freq, rec_freq=rec_freq,
            level=min(self.level.value(), math.sqrt(max_p * load)),
            burst_ms=self.burst.currentData(), overdrive=self.overdrive.currentData(),
            channels=[1] if grid else list(self.channel.currentData()),
            averages=self.averages.value(),
            repeat=self.repeat.isChecked() and mode in (0, 1), load_note=self.load_note.text(),
            load=load, max_power=max_p, gen_limit=gen_lim, simulate=self.simulate.isChecked(),
            grid=grid, probes=probes, motorboat=mode == 1 and self.motorboat.isChecked())
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.cfg = cfg
        self.level_label.setText("")
        self.progress.setValue(0)
        self.result = None                # a failed run must not leave the old result to export
        self.clipped_points = 0
        self.export_btn.setEnabled(False)
        # nor on screen, unmarked, after a failed or stopped new run (review HIS8-4, as
        # FFT4-1): plots, summary and key go; the stored references stay
        self._clear_plots()
        self.summary.setText("")
        self.key_row.set_key(refs=self._draw_refs(mode))
        self._update_ref_buttons()
        # keep the previous worker alive: its signals still queued then carry it as sender()
        # and are dropped (review HIS10-9, as AMP9-7)
        self._old_worker = self.worker
        self.worker = StepWorker(cfg)
        run = cfg.run
        self.worker.result.connect(lambda r: self._on_result(r) if r["run"] == self._run else None)
        self.worker.level.connect(lambda a, g, r=run: self._on_level(r, a, g))
        self.worker.progress.connect(self._on_progress)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def stop(self):
        if self.is_running():
            self.worker.stop()
            self.status.setText("Stopping…")

    request_stop = stop

    def shutdown(self):
        if self.is_running():
            self.worker.stop()
            if not self.worker.wait(15000):
                return
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.mode, self.freq, self.level, self.osc_freq, self.rec_freq, self.burst,
                  self.overdrive, self.grid_mode, self.motorboat, self.channel, self.averages,
                  self.repeat, self.load_note, self.simulate):
            w.setEnabled(not running)

    def _stale_sender(self):
        """A signal from a worker that is no longer self.worker: the previous run's
        `finished`, still queued when Start made a new worker, released the new run's HS3
        guard and enabled its controls; its status or error overwrote the new run's
        (review HIS10-9, the AMP9-7 pattern). A direct call (no sender) is not stale."""
        w = self.sender()
        return w is not None and w is not self.worker

    def _on_status(self, text):
        if not self._stale_sender():
            self.status.setText(text)

    def _on_progress(self, i, n):
        if not self._stale_sender():
            self.progress.setRange(0, n)
            self.progress.setValue(i)

    def _on_failed(self, msg):
        if self._stale_sender():
            return
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Measurement failed", msg)

    def _on_finished(self):
        if self._stale_sender():
            return
        self._release()
        self._set_running(False)
        has = self.result is not None
        self.export_btn.setEnabled(has)
        self._update_ref_buttons()
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")

    def _on_level(self, run, amp, gain):
        if run != self._run:
            return
        c = self.cfg
        if c.mode == 2:
            self.level_label.setText(f"Gain {gain:.3g} · burst {amp:.3g} V pk from the generator"
                                     f" ({20 * math.log10(max(gain * amp, 1e-9) / math.sqrt(2 * c.max_power * c.load)):+.1f} dB re {fmt_w(c.max_power)})")
        else:
            # square wave: the midband gain (review HIS10-1); "Gain" where the value is the
            # peak (an unsettled edge) or no tilt was measured (review-10 residual)
            midband = c.mode == 0 and getattr(c, "gain_midband", False)
            self.level_label.setText(("Midband gain" if midband else "Gain")
                                     + f" {gain:.3g} · generator {amp:.3g} V pk"
                                     + (" (generator limit)" if amp >= c.gen_limit * 0.999
                                        else ""))

    # ------------------------------------------------------------------ results
    def _on_result(self, r):
        self.result = r
        # clipped on the largest range: the test sequence stops on it (review R25-02)
        self.clipped_points = sum(bool(d.get("clip")) for d in r["chans"].values()) \
            if r["mode"] == 0 else 0
        self.export_btn.setEnabled(True)
        self._update_ref_buttons()
        if r["mode"] == self.mode.currentIndex():
            self._redraw()

    # ---- reference slots
    def _update_ref_buttons(self):
        """Store: only with a result of the mode shown. A channel's Y-cursor: only while
        that channel is in the result shown."""
        if not hasattr(self, "ref_slots"):
            return
        mode = self.mode.currentIndex()
        r = self.result if (self.result is not None and self.result["mode"] == mode) else None
        for slot in self.ref_slots:
            slot.store_btn.setEnabled(r is not None)
        for ch, b in enumerate(self.ycur_btns):
            # CH1 at the grid: its Y-cursor measures on the grid plot
            on = r is None or ch in r["chans"] or (ch == 0 and r.get("grid") is not None)
            if not on and b.isChecked():
                b.setChecked(False)
            b.setEnabled(on)

    def _store_ref(self, i):
        r = self.result
        if r is None or r["mode"] != self.mode.currentIndex():
            return
        name = f"{MODE_SHORT[r['mode']]} {fmt_freq(r['f'])}"
        if r.get("load"):
            name += f", {r['load']}"
        self.ref_slots[i].set_data({"name": f"{name} · {time.strftime('%H:%M:%S')}",
                                    "result": r})

    def _refs_changed(self):
        if self.result is not None and self.result["mode"] == self.mode.currentIndex():
            self._redraw()
        else:
            self._clear_plots()
            ref_key = self._draw_refs(self.mode.currentIndex())
            # rebuild the key too: a cleared or hidden reference would otherwise keep its
            # old legend entry while a result of another mode is shown (review SEQ4-9)
            self.key_row.set_key(refs=ref_key)

    def _refs_for(self, mode, r=None):
        """(slot, result) of the shown references of this mode (not the result itself)."""
        return [(s, s.data["result"]) for s in self.ref_slots
                if s.visible() and s.data["result"]["mode"] == mode
                and s.data["result"] is not r]

    def _grid_view(self, r=None):
        """Overload recovery: the bottom plot shows the grid (CH1 at the grid) for such a
        result, or with no result shown while the box is ticked; else the LF shift."""
        if r is not None:
            return r.get("grid") is not None
        return self.grid_mode.isChecked()

    def _draw_refs(self, mode, r=None, window=None):
        """References of this mode, dashed in their slot's colour; returns key entries."""
        top, bot = self.plots[mode]
        key = []
        grid_view = mode == 2 and self._grid_view(r)
        if mode == 2:
            bot.setLabel("left", "Grid (CH1)" if grid_view else "LF shift", units="V")
        for slot, ref in self._refs_for(mode, r):
            col = slot.color
            if grid_view and ref.get("grid") is not None:
                g = ref["grid"]
                self._curve(bot, g["grid"], g["dc_plot"], col, 1.5, Qt.DashLine)
            for ch in sorted(ref["chans"]):
                d = ref["chans"][ch]
                if mode == 0:
                    t, y, step, _ = self._square_traces(ref, ch)
                    self._curve(top, t, y, col, 1.5, Qt.DashLine)
                    if step is not None:
                        lo, hi = window or self._zoom_window(ref)
                        sel = (t >= lo) & (t <= hi)
                        self._curve(bot, t[sel], step[sel], col, 1.5, Qt.DashLine)
                elif mode == 1:
                    fd, sd = d["plot"]
                    self._curve(top, fd, 20 * np.log10(np.maximum(sd, 1e-9)), col, 1.2,
                                Qt.DashLine)
                    t = np.arange(len(d["residual"])) / ref["fs"]
                    self._curve(bot, t, d["residual"], col, 1.0, Qt.DashLine)
                elif not d.get("no_signal"):              # HIS10-4
                    self._curve(top, d["grid"], d["gain_plot"], col, 1.5, Qt.DashLine)
                    if not grid_view:          # the grid plot is in V absolute, not a shift
                        self._curve(bot, d["grid"], d["lf_plot"], col, 1.5, Qt.DashLine)
            key.append(f"<span style='color:{col}'>– – {slot.label}: "
                       f"{slot.data['name']}</span>")
        return key

    def _clear_plots(self):
        for p, item in self.items:
            p.removeItem(item)
        self.items = []

    def _add(self, plot, item):
        plot.addItem(item)
        self.items.append((plot, item))
        return item

    def _curve(self, plot, x, y, color, width=2.0, style=Qt.SolidLine):
        return self._add(plot, pg.PlotDataItem(x, y, connect="finite",
                                               pen=pg.mkPen(color, width=width, style=style)))

    def _hline(self, plot, y, label=None):
        ln = pg.InfiniteLine(pos=y, angle=0, pen=pg.mkPen(REF_COLOR, width=1, style=Qt.DashLine),
                             label=label, labelOpts={"position": 0.02, "color": REF_COLOR,
                                                     # from there on, not centred: cut at the
                                                     # axis in a narrow window (SQ22-8)
                                                     "anchors": [(0, 0), (0, 1)]})
        return self._add(plot, ln)

    def _vline(self, plot, x):
        return self._add(plot, pg.InfiniteLine(pos=x, angle=90,
                                               pen=pg.mkPen(REF_COLOR, width=1,
                                                            style=Qt.DashLine)))

    def _redraw(self):
        self._clear_plots()
        r = self.result
        if r is None:
            return
        (self._draw_square, self._draw_osc, self._draw_recovery)[r["mode"]](r)

    # ---- square wave
    @staticmethod
    def _square_traces(r, ch):
        d = r["chans"][ch]
        y, m = d["y"], d["metrics"]
        t = (np.arange(len(y)) / len(y) - sa.EDGE_AT) * r["period"]
        if m is None:
            return t, y, None, None
        step = (y - m["lo"]) / m["pp"] * 100
        return t, y, step, m

    def _zoom_window(self, r):
        rises = [d["metrics"]["rise"] for d in r["chans"].values()
                 if d["metrics"] and d["metrics"]["rise"]]
        rings = [d["metrics"]["ring_hz"] for d in r["chans"].values()
                 if d["metrics"] and d["metrics"]["ring_hz"]]
        tr = max(rises) if rises else r["period"] / 200
        span = max(15 * tr, 3 / min(rings)) if rings else 15 * tr
        return -3 * tr, min(span, 0.45 * r["period"])

    def _draw_square(self, r):
        top, bot = self.plots[0]
        lo, hi = self._zoom_window(r)
        ref_key = self._draw_refs(0, r, (lo, hi))
        for ch in sorted(r["chans"]):
            col = CH_COLORS[ch]
            t, y, step, m = self._square_traces(r, ch)
            self._curve(top, t, y, col)
            if step is not None:
                sel = (t >= lo) & (t <= hi)
                self._curve(bot, t[sel], step[sel], col)
        for v in (0, 10, 90, 100):
            self._hline(bot, v)
        top.enableAutoRange()
        bot.setXRange(lo, hi, padding=0.02)
        bot.enableAutoRange(axis="y")
        self.key_row.set_key(
            _channel_key(r),
            [f"{fmt_freq(r['f'])} square, {r['bits']} bit · {r['fs'] / 1e6:.4g} MSa/s, "
             f"load {r['load']}"],
            ref_key, ["Bottom: the rising edge as % of the step (0, 10, 90, 100 % dashed)"])
        lines = []
        for ch in sorted(r["chans"]):
            d = r["chans"][ch]
            m = d["metrics"]
            col = CH_COLORS[ch]
            if d.get("no_signal"):                    # review HIS9-1, square part
                lines.append(f"<b style='color:{col}'>CH{ch + 1}</b> &nbsp;<b style='color:"
                             "#cc0000'>no signal</b>")
                lines.append("&nbsp;&nbsp;hardly any at the gain measurement: no result; "
                             "check the wiring")
                continue
            # the output's peak at the edges (without overshoot), the Output level; with LF
            # tilt the midband amplitude is lower (review HIS10-1). Only where the tilt was
            # measured: above TILT_MAX_F the "midband" is the late median pp, not the step
            # between extrapolated plateaus (fix-verifier note on HIS10-1)
            pk = m.get("edge_pp", m["pp"]) / 2 if m else None
            mid = m.get("jump", m["pp"]) / 2 if m else None
            # nor with a negative tilt behind a slow edge, one that has not settled
            # (fix-verifier note); behind a fast edge it is an LF boost (review-10 residual)
            show_mid = (m is not None and math.isfinite(mid) and mid > MID_MIN * pk
                        and m["tilt"] is not None and m["tilt"] < sa.TILT_CAP
                        and (m["tilt"] >= 0 or not unsettled_edge(m, 0.5 / r["f"]))
                        and abs(pk - mid) > 0.03 * pk)
            lines.append(f"<b style='color:{col}'>CH{ch + 1}</b> &nbsp;{fmt_v(pk) if m else '–'} pk"
                         + (f" <span style='color:#666666'>(midband {fmt_v(mid)} pk)</span>"
                            if show_mid else "")
                         + (" <b style='color:#cc0000'>input clipped</b>" if d["clip"] else ""))
            if m is None:
                lines.append("&nbsp;&nbsp;no square wave found")
                continue
            if m.get("unsettled"):
                # no overshoot, rise time or ringing of one step, and no level: said instead
                # of numbers that are wrong by up to 2x (review TS19-3)
                lines.append("&nbsp;&nbsp;rise – · fall – · overshoot – · ringing –")
                lines.append("&nbsp;&nbsp;<span style='color:#cc0000'>⚠ not settled within "
                             "the half period (the level is the waveform's peak): measure at "
                             "1 kHz</span>")
                continue
            lines.append(f"&nbsp;&nbsp;rise {fmt_t(m['rise'])} · fall {fmt_t(m['fall'])}"
                         + (f" (≈ {fmt_freq(m['f_h'])})" if m["f_h"] else ""))
            if m["rise"] and 1 / r["fs"] > m["rise"] / 5:
                if r["fs"] < 9e6:
                    note = (f"coarse: a sample every {fmt_t(1 / r['fs'])}; measure edges at "
                            "1 kHz or above")
                else:
                    note = ("at the HS3's limit (a sample every 0.1 µs): faster than it can "
                            "resolve")
                lines.append(f"&nbsp;&nbsp;<span style='color:#666666'>({note})</span>")
            if m.get("slow"):                         # reviews SQ21-2, SQ21-8
                lines.append("&nbsp;&nbsp;overshoot – · tilt – <span style='color:#666666'>(the "
                             "plateau moves to another level after the edge: a gain step at "
                             "LF, e.g. a small or dried-out cathode bypass capacitor, a tone "
                             "control or a bass boost. The level is the real peak. See Bode "
                             "plot)</span>")
            # NaN when the plateau decays too fast to extrapolate to the edge (review DSP9-2)
            ovs = [m[k] for k in ("overshoot", "undershoot")]
            if all(v is not None and math.isfinite(v) for v in ovs):
                lines.append(f"&nbsp;&nbsp;overshoot {ovs[0]:.1f} % · {ovs[1]:.1f} %")
            elif not m.get("slow"):
                lines.append("&nbsp;&nbsp;overshoot – <span style='color:#666666'>(the plateau "
                             "decays too fast to measure it: use a higher square-wave "
                             "frequency)</span>")
            # ringing that has not died away by the next edge: the plateaus, the overshoot and
            # ζ are then not those of one step - say so instead of a bare "no ringing" for an
            # amplifier that rings hard (review STEP-R1)
            # (one_step: what is left of the edge before has been taken out, review TS19-3)
            left = m.get("ring_left", 0.0) > sa.RING_LEFT_WARN
            apart, left = left and m.get("one_step"), left and not m.get("one_step")
            if m["ring_hz"]:
                warn = " ⚠ little damping" if m["zeta"] < 0.2 or left else ""
                q, tau = sa.pole_figures(m["ring_hz"], m["zeta"])
                extra = f", Q {q:.2g}, decay τ {fmt_t(tau)}" if q is not None else ""
                lines.append(f"&nbsp;&nbsp;ringing {fmt_freq(m['ring_hz'])}: least-damped "
                             f"closed-loop pole ζ {m['zeta']:.2f}{extra}{warn}")
                lines.append("&nbsp;&nbsp;<span style='color:#666666'>(how close the amplifier "
                             "is to oscillating, not its phase margin: the Feedback loop tab "
                             "measures that)</span>")
            elif m.get("clip_ring"):                  # review SQ22-4
                lines.append(f"&nbsp;&nbsp;⚠ ringing at about {fmt_freq(m['clip_ring'])}, "
                             "clipped by the amplifier <span style='color:#666666'>(no "
                             "damping can be told from it; overshoot, tilt and level are "
                             "approximate: lower the level)</span>")
            elif not left:
                lines.append("&nbsp;&nbsp;no ringing")
            if left:
                lines.append(f"&nbsp;&nbsp;<span style='color:#cc0000'>⚠ still ringing at the "
                             f"next edge ({m['ring_left']:.0f} % of the step): overshoot and ζ "
                             f"approximate - measure at a lower frequency</span>")
            elif apart:
                lines.append("&nbsp;&nbsp;<span style='color:#666666'>(still ringing at the next "
                             f"edge, {m['ring_left']:.0f} % of the step: taken out of these "
                             "figures)</span>")
            if m["tilt"] is not None:
                lines.append(f"&nbsp;&nbsp;tilt {m['tilt']:.2f} %"
                             + (f" (≈ f<sub>L</sub> {fmt_freq(m['f_l'])})" if m["f_l"] else ""))
                # a negative tilt behind a slow edge: the plateau is still rising, the
                # bandwidth is too low for this frequency (1 kHz through a 1.5 kHz roll-off:
                # −44 %), said instead of a bare number (fix-verifier note on DSP10-1)
                if m["tilt"] < SLOW_TILT and unsettled_edge(m, 0.5 / r["f"]):
                    lines.append("&nbsp;&nbsp;<span style='color:#cc0000'>⚠ the edge has not "
                                 "settled within the half period (bandwidth too low for this "
                                 "frequency): tilt not meaningful - use a lower square-wave "
                                 "frequency</span>")
        if r["round"] > 1:
            lines.append(f"<span style='color:#666666'>round {r['round']}</span>")
        self.summary.setText("<br>".join(lines))

    # ---- oscillation check
    def _draw_osc(self, r):
        top, bot = self.plots[1]
        ref_key = self._draw_refs(1, r)
        db = lambda v: 20 * np.log10(np.maximum(v, 1e-9))   # noqa: E731
        for ch in sorted(r["chans"]):
            d = r["chans"][ch]
            col = CH_COLORS[ch]
            fi, si = d["idle_plot"]
            fd, sd = d["plot"]
            self._curve(top, fi, db(si), col, 1.0, Qt.DotLine)
            self._curve(top, fd, db(sd), col, 1.5)
            t = np.arange(len(d["residual"])) / r["fs"]
            self._curve(bot, t, d["residual"], col, 1.0)
        self._hline(top, 20 * math.log10(sa.OSC_WARN), "oscillation")
        self._hline(top, 20 * math.log10(sa.OSC_NOTE), "check")
        self._add(top, pg.LinearRegionItem(values=(math.log10(5e3), math.log10(sa.OSC_BAND[0])),
                                           movable=False, brush=pg.mkBrush(128, 128, 128, 30),
                                           pen=pg.mkPen(None)))
        top.setXRange(math.log10(5e3), math.log10(5e6), padding=0.01)
        top.setYRange(-110, 10)
        bot.enableAutoRange()
        self.key_row.set_key(
            _channel_key(r),
            [f"····· idle &nbsp; —— driven ({fmt_freq(r['f'])}); lines below 20 kHz "
             "(grey) are not checked. Bottom: what is left above 20 kHz with the tone and "
             "its harmonics removed — where in the cycle it oscillates"], ref_key)

        def verdict(o):
            if o["verdict"] == "no signal":           # review HIS9-1
                return ("<b style='color:#cc0000'>no signal</b> (hardly any at the gain "
                        "measurement: no verdict; check the wiring)")
            if o["verdict"] == "clipped":
                return ("no verdict: the output clipped (a clipped tone's harmonics cannot "
                        "be told from an oscillation)")
            if o["verdict"] == "masked":
                return "no verdict: the whole band is the tone's harmonics"
            txt = f"{fmt_v(o['level'])} at {fmt_freq(o['line_f'])}"
            if o["level"] > 1.5 * o["line_v"]:
                txt += " (with sidebands)"
            lk = o.get("locked")                   # review SQ21-5
            if o.get("line_harm") and o["verdict"] in ("oscillation", "note"):
                # a burst locked to the cycle, or clipping
                txt += f", on harmonic {o['line_harm']} of the tone"
                if not lk and r["f"] > 1.5e3:      # one piece of advice (review SQ22-6)
                    txt += " (crossover distortion gives such lines too: repeat at 1 kHz)"
            if lk:
                txt += (f"; <b>check</b>: harmonics of the tone, {fmt_v(lk['rms'])} around "
                        f"{fmt_freq(lk['f'])}, are left out, but they do not fall off as "
                        "distortion does: maybe a burst at the same point of every cycle. "
                        "Repeat with a 200 Hz tone")
            if o["verdict"] == "oscillation":
                return f"<b style='color:#cc0000'>⚠ oscillation</b>: {txt}"
            if o["verdict"] == "note":
                return f"line {txt} — check (RF pickup?)"
            return f"none (largest line {txt})"

        lines = []
        for ch in sorted(r["chans"]):
            d = r["chans"][ch]
            col = CH_COLORS[ch]
            lines.append(f"<b style='color:{col}'>CH{ch + 1}</b>"
                         + (" <b style='color:#cc0000'>clipped</b>" if d["clip"] else ""))
            lines.append(f"&nbsp;&nbsp;idle: {verdict(d['idle'])}")
            lines.append(f"&nbsp;&nbsp;driven: {verdict(d['driven'])}")
            lines.append(f"&nbsp;&nbsp;band rms idle {fmt_v(d['idle']['band_rms'])}, driven "
                         f"{fmt_v(d['driven']['band_rms'])}")
            mb = (r.get("motorboat") or {}).get(ch)
            if mb is not None:
                lines.append(f"&nbsp;&nbsp;motorboating: {motorboat_text(mb)}")
        if r.get("motorboat"):
            lines.append("<span style='color:#666666'>motorboating: 21.5 s at idle before the "
                         "check, 0.2–20 Hz line and envelope pumping 0.2–8 Hz</span>")
        if r["round"] > 1:
            lines.append(f"<span style='color:#666666'>round {r['round']}</span>")
        self.summary.setText("<br>".join(lines))

    # ---- overload recovery
    def _draw_recovery(self, r):
        top, bot = self.plots[2]
        ref_key = self._draw_refs(2, r)
        # a channel with no signal has no curves (review HIS10-4)
        live = {ch: d for ch, d in r["chans"].items() if not d.get("no_signal")}
        gr = r.get("grid")
        for ch in sorted(live):
            d = live[ch]
            col = CH_COLORS[ch]
            self._curve(top, d["grid"], d["gain_plot"], col)
            if gr is None:              # CH1 at the grid: the LF shift is in the summary
                self._curve(bot, d["grid"], d["lf_plot"], col)
        if gr is not None:
            # the grid in absolute volts: DC, and the positive / negative peaks thin
            gm = gr["metrics"]
            col = CH_COLORS[0]
            self._curve(bot, gr["grid"], gr["dc_plot"], col)
            for y in (gr["pos"], gr["neg"]):
                self._curve(bot, gr["grid"], y, col, 1.0)
            self._hline(bot, gm["bias"], "bias")
            if gm["clamp"] is not None:
                self._hline(bot, gm["clamp"], "clamp")
        for p in (top, bot):
            self._vline(p, 0.0)
            self._vline(p, -r["burst_s"])
        self._hline(top, 0.0)
        self._hline(top, -1.0, "−1 dB")
        if gr is None:
            self._hline(bot, 0.0)
        lo = min((float(np.nanmin(d["gain_plot"])) for d in live.values()), default=0.0)
        top.setYRange(min(-3.0, lo - 1), 2.0)
        top.enableAutoRange(axis="x")
        bot.enableAutoRange()
        notes = [f"{fmt_freq(r['f'])}: burst {fmt_t(r['burst_s'])} at {r['overdrive']:+.1f} dB, "
                 f"then the tone at {r['quiet_db']:g} dB. Gain change re the small-signal gain; "
                 "during the burst it shows the compression (clipping). Load "
                 f"{r['load']}"]
        if gr is not None:
            notes.append(f"Bottom: <span style='color:{CH_COLORS[0]}'>CH1 at the grid</span> — "
                         "its DC (thick) and positive / negative peaks (thin); bias and clamp "
                         "dashed")
        self.key_row.set_key(_channel_key(r), notes, ref_key)
        lines = []
        if r.get("overdrive") is not None:
            lines.append(f"<span style='color:#666666'>burst {r['overdrive']:+.1f} dB, quiet tone "
                         f"{r.get('quiet_db', QUIET_DB):g} dB re the power limit</span>")
        for ch in sorted(r["chans"]):
            d = r["chans"][ch]
            m = d["metrics"]
            col = CH_COLORS[ch]
            if d.get("no_signal"):                    # review HIS10-4
                lines.append(f"<b style='color:{col}'>CH{ch + 1}</b> &nbsp;<b style='color:"
                             "#cc0000'>no signal</b>")
                lines.append("&nbsp;&nbsp;hardly any at the gain measurement: no result; "
                             "check the wiring")
                continue
            comp = (f", gain {m['burst_db']:+.1f} dB" if m["burst_db"] is not None else "")
            lines.append(f"<b style='color:{col}'>CH{ch + 1}</b> &nbsp;burst {fmt_w(d['burst_w'])}"
                         f"{comp}" + (" <b style='color:#cc0000'>input clipped</b>"
                                      if d["clip"] else ""))
            if m["dip_db"] > -0.1:
                lines.append("&nbsp;&nbsp;no gain dip after the burst (&lt; 0.1 dB)")
            else:
                lines.append(f"&nbsp;&nbsp;dip {m['dip_db']:+.2f} dB at {fmt_t(m['dip_t'])}")
            for lab, key_ in (("1 dB", "t_1db"), ("0.2 dB", "t_02db")):
                v = m[key_]
                if v == 0.0:
                    continue
                lines.append(f"&nbsp;&nbsp;within {lab} after "
                             + (fmt_t(v) if v is not None else
                                f"<b>more than {fmt_t(m['span'])}</b>"))
            lines.append(f"&nbsp;&nbsp;LF shift {fmt_v(m['lf_shift'])} · {d['n']} bursts")
        if gr is not None:
            lines += self._grid_lines(gr)
        self.summary.setText("<br>".join(lines))

    @staticmethod
    def _grid_lines(gr):
        """Summary lines of CH1 at the output-tube grid."""
        m = gr["metrics"]
        col = CH_COLORS[0]
        out = [f"<b style='color:{col}'>CH1 grid</b> &nbsp;bias {m['bias']:+.1f} V, quiet tone "
               f"{fmt_v(m['quiet_swing'])} pk"
               + (" <b style='color:#cc0000'>input clipped</b>" if gr["clip"] else "")]
        if not m["blocked"]:
            pk = (f": the peaks reach {m['pos_pk']:+.1f} V" if m["pos_pk"] is not None
                  else "")
            out.append(f"&nbsp;&nbsp;no grid current{pk}, no shift after the burst")
            return out
        out.append(f"&nbsp;&nbsp;<b style='color:#cc0000'>grid current</b>: the peaks clamp at "
                   f"{m['clamp']:+.1f} V" if m["clamp"] is not None else
                   "&nbsp;&nbsp;<b style='color:#cc0000'>grid current</b>")
        out.append(f"&nbsp;&nbsp;shift {m['shift']:+.2f} V at {fmt_t(m['shift_t'])}")
        if m["tau"] is not None:
            out.append("&nbsp;&nbsp;τ " + ("at least " if m["tau_at_max"] else "")
                       + f"{fmt_t(m['tau'])} (≈ C·R<sub>g</sub>)")
        out.append("&nbsp;&nbsp;back within 10 % after "
                   + (fmt_t(m["t_back"]) if m["t_back"] is not None else
                      f"<b>more than {fmt_t(m['span'])}</b>"))
        if m["onset_gen"] is not None:
            w = f"{fmt_w(m['onset_w'])} " if m["onset_w"] is not None else ""
            out.append(f"&nbsp;&nbsp;grid current from about {w}(generator "
                       f"{fmt_v(m['onset_gen'])} pk)")
        return out

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "summary") and \
                self.result is not None and self.result["mode"] == self.mode.currentIndex():
            redraw_keeping_view(self.plots[self.result["mode"]], self._redraw)
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        r = self.result
        if r is None:
            return
        import settings_store
        name = ("square_wave.csv", "oscillation_check.csv", "overload_recovery.csv")[r["mode"]]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export", os.path.join(settings_store.default_folder(), name), "CSV (*.csv)")
        if not path:
            return
        chs = sorted(r["chans"])
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), r.get("simulate", False)))
                head = ["# " + MODES[r["mode"]], time.strftime("%Y-%m-%d %H:%M:%S"),
                        f"{r['f']:.6g} Hz", f"load {r['load']}",
                        f"generator {r['amp']:.4g} V pk", f"gain {r['gain']:.4g}"]
                if r.get("gain_peak") is not None:
                    # square wave: the gain is the midband one; the output's peak at the
                    # edges over the drive is what the level is set with (HIS10-1)
                    head.append(f"peak gain {r['gain_peak']:.4g}")
                if r["mode"] == 2:
                    head += [f"burst overdrive {r['overdrive']:+.2f} dB re the power limit",
                             f"quiet tone {r.get('quiet_db', QUIET_DB):.2f} dB re the power "
                             "limit"]
                w.writerow(head)
                if r["mode"] == 0:
                    keys = ("pp", "rise", "fall", "overshoot", "undershoot", "ring_hz", "zeta",
                            "tilt", "f_l", "f_h", "jump", "edge_pp",           # HIS10-1
                            "unsettled", "slow", "clip_ring",         # TS19-3, SQ21-2, SQ22-4
                            "ring_left")                              # SQ24-4
                    for ch in chs:
                        if r["chans"][ch].get("no_signal"):            # HIS9-1
                            w.writerow([f"# CH{ch + 1}", "no signal"])
                            continue
                        m = r["chans"][ch]["metrics"] or {}
                        q, tau = sa.pole_figures(m.get("ring_hz"), m.get("zeta"))
                        w.writerow([f"# CH{ch + 1}"] + [f"{k}={m.get(k)}" for k in keys]
                                   + [f"q={q}", f"decay_tau_s={tau}",
                                      f"input_clipped={yes_no(r['chans'][ch].get('clip'))}"])
                    w.writerow(["time_s"] + [f"CH{ch + 1}_V" for ch in chs])
                    y0 = r["chans"][chs[0]]["y"]
                    t = (np.arange(len(y0)) / len(y0) - sa.EDGE_AT) * r["period"]
                    for i in range(len(t)):
                        w.writerow([f"{t[i]:.9g}"] + [f"{r['chans'][ch]['y'][i]:.6g}"
                                                       for ch in chs])
                elif r["mode"] == 1:
                    w.writerow(["channel", "state", "verdict", "largest_line_v_rms",
                                "line_freq_hz", "band_rms_v", "level_v_rms",
                                "harmonic_of_tone", "locked_v_rms", "locked_freq_hz"])
                    for ch in chs:
                        for st in ("idle", "driven"):
                            # the verdict is on the level with its sidebands, and the box
                            # asks to check what is locked to the cycle (review SQ23-3)
                            o = r["chans"][ch][st]
                            lk = o.get("locked") or {}
                            w.writerow([f"CH{ch + 1}", st, o["verdict"], o["line_v"],
                                        o["line_f"], o["band_rms"], o.get("level"),
                                        o.get("line_harm"), lk.get("rms"), lk.get("f")])
                    mbs = r.get("motorboat") or {}
                    if mbs:
                        w.writerow(["channel", "motorboating_verdict", "line_0p2_20hz_v_rms",
                                    "line_freq_hz", "envelope_pumping", "pumping_freq_hz",
                                    "envelope_v_rms", "clipped"])
                        for ch in chs:
                            mb = mbs.get(ch)
                            if mb is not None:
                                w.writerow([f"CH{ch + 1}", mb["verdict"], mb["line_v"],
                                            mb["line_f"], mb["pump"], mb["pump_f"],
                                            mb["env_rms"], "yes" if mb["clip"] else "no"])
                else:
                    for ch in chs:
                        d = r["chans"][ch]
                        if d.get("no_signal"):                         # HIS10-4
                            w.writerow([f"# CH{ch + 1}", "no signal"])
                            continue
                        w.writerow([f"# CH{ch + 1}", f"burst_w={d['burst_w']:.4g}",
                                    f"input_clipped={yes_no(d.get('clip'))}"]    # SQ24-4
                                   + [f"{k}={v}" for k, v in d["metrics"].items()])
                    gr = r.get("grid")
                    if gr is not None:
                        # CH1 at the output-tube grid: its figures, and its curves as columns
                        w.writerow(["# CH1 grid", f"quiet_gain={gr['gain']:.4g}",
                                    f"clipped={gr['clip']}", f"bursts={gr['n']}"]
                                   + [f"{k}={v}" for k, v in gr["metrics"].items()])
                    chs = [ch for ch in chs if not r["chans"][ch].get("no_signal")]
                    w.writerow(["time_after_burst_s"] + [f"CH{ch + 1}_{q}" for ch in chs
                                                         for q in ("gain_db", "lf_v")]
                               + (["CH1_grid_dc_v", "CH1_grid_pos_v", "CH1_grid_neg_v"]
                                  if gr is not None else []))
                    g = r["chans"][chs[0]]["grid"]
                    # the curves of the screen: the gain within the burst against its own
                    # level, nothing across the edges (it read +19 dB for -7; review SQ24-3)
                    for i in range(len(g)):
                        v = [r["chans"][ch][q][i] for ch in chs for q in ("gain_plot", "lf_plot")]
                        w.writerow([f"{g[i]:.5f}"]
                                   + [f"{x:.5g}" if math.isfinite(x) else "" for x in v]
                                   + ([f"{gr[q][i]:.5g}" for q in ("dc", "pos", "neg")]
                                      if gr is not None else []))
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
