"""
THD vs power tab: distortion of both amplifier channels against their output power.

Wiring as for the gain test: generator to both amplifier inputs, each output on its load
to CH1 / CH2. For each test frequency the output power is stepped logarithmically from a
start power upwards; the generator level for the next step is worked out from the gain
measured at the previous one (tube amplifiers compress, so a fixed generator step would
not give even power steps). The sweep stops at the THD or power limit of the Amplifier
tab, when the generator limit is reached, or when an input clips.

Per point and channel: output voltage and power (Vrms² / R), THD, THD+N, H2…H5, H2/H3.
Curves THD / THD+N / H2 / H3 against power (log-log) with marks at 1, 3, 5 and 10 %,
and the power at those THD levels (interpolated). Low test frequencies (20, 40 Hz) show
output-transformer saturation as a curve that rises earlier.
Below it, on the same power axis, how far the gain has moved from its small-signal value, with
marks at 0.1, 0.5, 1 and 3 dB of compression (gain_compression.py).
"""

import csv
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
from dut_info import dut_rows
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import gain_compression as compression
import thd_analysis as ta
from hs3_common import driver_error, probe_factors, wait, Aborted
from si_units import fmt_freq, parse_freq
from thd_tab import (CH_COLORS, CLIP_FRACTION, HS3_RANGES, NOMINAL_RATES, Hs3Backend,
                     pick_range, range_list, theme_color)
import theme
from levels import PowerSpin

OWNER = "THD vs power"
THD_MARKS = (1.0, 3.0, 5.0, 10.0)                   # % : horizontal marks and power table
COMP_COLUMNS = (0.5, 1.0)                           # dB of compression in the power table
CHANNEL_CHOICES = [("CH1 + CH2", [0, 1]), ("CH1", [0]), ("CH2", [1])]
PROBE_VRMS = 0.01                                    # first generator level: gain estimate
PROBE_GAIN = 100.0    # … lower where a gain up to this could pass Max. output power (R24-02);
PROBE_SHARE = 0.25    # where it still gives more, down to this share of that power,
PROBE_TRIES = 4       # this often at most
MIN_GAIN = 0.1        # below this the probe found no amplifier (off, standby, volume at 0)
MAX_STEP = 4.0        # the generator level rises at most 4× (12 dB) from one step to the next
LIMIT_NEAR = 0.95     # the ramp ends on Max. output power once a point is this close to it
LIMIT_TRIES = 3       # steps aimed at Max. output power (not held by MAX_STEP) at most
LIMIT_AIM = 0.97      # with a gain rising with level, aim this far below Max. output power
LIMIT_RISE = 1.5      # ... and near it raise the power at most this much a step (FFT9-3)
EXPANDING = 0.01      # gain rising faster than drive^0.01 over the last steps: expanding
MIN_BINS = 40         # fundamental at least this many bins from DC (as choose_acquisition)
NO_SIGNAL = 0.01      # a channel below 1 % (−40 dB) of the expected output has no signal
FOLLOW_FRAC = 0.1     # a step that gives less than 10 % of the rise asked for (in dB) ...
FOLLOW_MIN = 1.2      # ... of at least 1.2x the power, twice in a row: output stuck (FFT9-5)
THD_STOP_ORDER = 3    # H2 and H3 must lie in the THD+N band for a THD limit (review DS19-1)
# Mains hum in the harmonics' lobes (review DS19-2). analyze() sums +-8 bins around each
# harmonic; the main lobe of its window holds all but 0.0014 % of the power within +-4, so
# that is enough next to a mains line, and the line may lie 3.7 bins closer
HARM_BINS = 4         # harmonics are summed over +-4 bins where a mains line is near ...
MAINS_NEAR = 11.0     # ... i.e. within 11 bins (+-8, and 3 for the line's own width)
MAINS_TOP = 10        # mains lines up to 10 x mains, as the FFT tab's hum lines
MAINS_TOL = 0.001     # the mains is up to 0.1 % off nominal (49.95 ... 50.05 Hz)
# share of a mains line's power that counts as harmonic, against its distance (bins)
HUM_BINS = (3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5)
HUM_SHARE = (1.0, 0.84, 0.69, 0.5, 0.31, 0.16, 0.067, 0.022, 0.006, 0.001, 0.0)
HUM_FLAG = 0.1        # hum above a tenth of the THD's power: THD reads 5 % high or more
NAN = float("nan")


MODES = ["THD vs power sweep", "Dynamic headroom (IHF tone burst)",
         "B+ sag (supply under load)"]
SWEEP, HEADROOM, SAG = 0, 1, 2
WIRING = ("<b>Wiring</b>: generator to both amplifier inputs (T-piece); each output on its "
          "load to CH1 / CH2 — as for the gain test.")


def check_probe_gain(gain):
    """A gain this small means no working amplifier is connected (or it is still warming up):
    levelling with it would put the generator straight at its limit."""
    if not gain >= MIN_GAIN:
        raise RuntimeError(
            f"Hardly any signal at the output (gain {gain:.3g} at the probe level): is the "
            "amplifier on (not on standby), warmed up, with the volume up? Check the wiring.")


def dead_channels(p, chs, expect=None):
    """Channels of a measured point that have no signal (lead off, dead channel): output
    below NO_SIGNAL of the other channel's, or of `expect` (V rms that the drive and the
    gain measured last imply). Such a channel's noise read as THD 166–280 % at ~1e-11 W and
    ended the ramp with "THD limit reached" or "lower the power" (review FFT9-2). A NaN
    level is unreadable, not dead: the callers handle that as before (FHI4-2)."""
    ref = max([p["v1"][ch] for ch in chs if math.isfinite(p["v1"][ch])]
              + [expect if expect is not None and math.isfinite(expect) else 0.0])
    if not ref > 0:
        return []
    return [ch for ch in chs if math.isfinite(p["v1"][ch]) and p["v1"][ch] < NO_SIGNAL * ref]


def gain_slope(gains, span=1.1):
    """d ln(gain) / d ln(drive) from the last (drive, gain) pair back to the latest one
    at a drive at least `span` x lower; 0 when there is none. Two points close together
    (a short re-aim) said nothing about the trend (review FFT9-3)."""
    v1, g1 = gains[-1]
    for v0, g0 in reversed(gains[:-1]):
        if 0 < v0 * span <= v1:
            return math.log(g1 / g0) / math.log(v1 / v0)
    return 0.0


def no_signal_reason(dead):
    """Stop reason for the channels in `dead` (review FFT9-2)."""
    return f"No signal on {' and '.join(f'CH{ch + 1}' for ch in dead)} (check the wiring)"


def over_power(p, chs, max_power):
    """Why a measured point ends the run and a test sequence ('' = it does not): an output
    more than 5 % above max_power on any channel, also beside one without signal, which ended
    only its own frequency (reviews R23-03, R24-01)."""
    pw = finite_max((p["power"][ch] for ch in chs), default=0.0)
    if not pw > max_power * 1.05:
        return ""
    return (f"output {fmt_w(pw)} above the max. output power {fmt_w(max_power)} "
            "(Amplifier tab)")


def drop_channels(p, dead):
    """Leave the dead channels out of a point: their values NaN, not in p['chs'], so they
    are not plotted, tabulated or exported (review FFT9-2)."""
    for ch in dead:
        for key in ("v1", "power", "thd", "thdn"):
            p[key][ch] = NAN
        p["h"][ch] = {}
    p["chs"] = [ch for ch in p["chs"] if ch not in dead]
    return p


SYMBOLS = ("o", "s", "t", "d", "+")                  # one per test frequency
QUANTITIES = [("thd", "THD", Qt.SolidLine), ("thdn", "THD+N", Qt.DashLine),
              ("h2", "H2", Qt.DotLine), ("h3", "H3", Qt.DashDotLine)]


def finite_max(vals, default=float("nan")):
    """max() of the finite values: max([nan, 12.0]) is nan in Python, which silently
    skipped the THD limit of the other channel (review DPF-2)."""
    return max((v for v in vals if v == v), default=default)


def no_thd_stop(p, chs):
    """Reason to end a power ramp when no channel has a THD (no harmonic inside the THD+N
    band: test frequency above half the band, or Nyquist below 2 f): THD is NaN, so the
    Max. THD stop can never fire and the ramp went on to the power limit with the amplifier
    in hard clipping (review DPF3-1). '' when a channel has a THD: its limit still guards
    the ramp (both channels share the band, so one without a THD is a fault of its own)."""
    if math.isnan(finite_max(p["thd"][ch] for ch in chs)):
        return (f"no THD at {fmt_freq(p['freq'])}: no harmonic in the THD+N band, so the "
                "THD limit can't protect the amplifier; ramp stopped (raise THD+N band high)")
    return ""


def band_for(f):
    """THD+N band high (Hz) a power ramp needs at test frequency f, rounded up to three
    digits: the value in a message must be enough when it is typed in as shown."""
    x = THD_STOP_ORDER * f
    step = 10 ** (math.floor(math.log10(x)) - 2)
    return math.ceil(x / step - 1e-6) * step


def check_band(freqs, bandwidth):
    """Raise ValueError for a test frequency whose 3rd harmonic lies above the THD+N band.
    A push-pull amplifier clips symmetrically: its distortion is H3, H5 ... With only H2 in
    the band THD read 0.06 % at a true 20 %, and the ramp went on to Max. output power
    (review DS19-1; with no harmonic at all: DPF3-1)."""
    bad = [f for f in freqs if THD_STOP_ORDER * f > bandwidth * (1 + 1e-9)]
    if bad:
        raise ValueError(
            f"Test frequency {', '.join(fmt_freq(f) for f in bad[:3])}"
            f"{' …' if len(bad) > 3 else ''}: the 3rd harmonic "
            f"({fmt_freq(THD_STOP_ORDER * max(bad))}) lies above the THD+N band "
            f"({fmt_freq(bandwidth)}). A push-pull amplifier clips mostly in H3, so the THD "
            "limit could not stop the sweep. Set 'THD+N band high' to "
            f"{fmt_freq(band_for(max(bad)))} or more, or lower the frequency.")


def mains_bins(f, mains, df, n_harm):
    """Distance in bins (width df) from the harmonics H2 ... Hn of f to the mains lines
    1 ... MAINS_TOP x mains, less the mains' own tolerance: [..., harmonic, line]. f and df
    may be arrays (the candidates of the frequency grid)."""
    n = np.arange(2, int(n_harm) + 1)[:, None]
    line = np.arange(1, MAINS_TOP + 1) * float(mains)
    f, df = (np.asarray(v, float)[..., None, None] for v in (f, df))
    return np.maximum(np.abs(n * f - line) - MAINS_TOL * line, 0.0) / df


def hum_share(d):
    """Share of a mains line's power that a harmonic d bins away takes in (+-HARM_BINS)."""
    return np.interp(d, HUM_BINS, HUM_SHARE)


def hum_in_thd(res, mains):
    """True when the mains lines inside the harmonics' sums carry more than HUM_FLAG of the
    THD's power: read from the spectrum at each line, 3 bins or more from the harmonic where
    that is possible (closer, the two can't be told apart; review DS19-2)."""
    if res.thd_upper_limit or not res.thd_ratio > 0:
        return False
    tone, hum = res.spectrum_vrms, 0.0
    for h in res.harmonics:
        for k in range(1, MAINS_TOP + 1) if h.available else ():
            x = k * mains / res.df
            # from the middle of the bins summed; HUM_SHARE is for the worst half bin
            share = float(hum_share(abs(x - round(h.freq / res.df)) + 0.5))
            if share > 0:
                c = int(round(x))
                js = [j for j in (c - 1, c, c + 1) if abs(j - h.freq / res.df) >= HUM_BINS[0]]
                hum += share * max(tone[j] for j in js or [c]) ** 2
    return hum > HUM_FLAG * (res.thd_ratio * res.v1_rms) ** 2


def nominal_acquisition(f, n_harm, record_length, bandwidth, rates=None):
    """Plan the acquisition at test frequency f as PowerSweepWorker._acquisition does with
    a device, using the HS3's nominal rate steps (fmax / 2^k, rounded down and stepped up
    to fs_min as the instrument does). Returns (bits, fs_act, n_act)."""
    rates = NOMINAL_RATES if rates is None else rates
    bits, fs, ok = ta.choose_acquisition(f, n_harm, record_length,
                                         {b: v[0] for b, v in rates.items()})
    fs_max, n_max = rates[bits]
    n = min(record_length, n_max)
    fs_min = 2 * 1.25 * n_harm * f if ok else None
    fs_band = min(2 * bandwidth, fs_max)
    if fs < fs_band * 0.999:
        n = min(n_max, max(n, 2 ** math.ceil(math.log2(2 * MIN_BINS * fs_band / f))))
        fs_band = min(fs_band, n * f / (2 * MIN_BINS))
        fs, fs_min = max(fs, fs_band), max(fs_min or 0.0, fs_band)

    def snap(t):
        k = max(0, math.ceil(math.log2(fs_max / min(t, fs_max)) - 1e-9))
        return fs_max / 2 ** k

    act = snap(fs)
    if fs_min and act < fs_min * 0.999:
        act = min(fs_max, fs_max / 2 ** max(
            0, math.floor(math.log2(fs_max / fs_min) + 1e-9)))
    return bits, act, n


def check_band_low(freqs, bandwidth, n_harm=10, record_length=65536, rates=None,
                   window="bh7", lobe_extra=1):
    """The THD+N band must have room above the low edge the worker uses (min(20 Hz, f/2))
    and above the lowest analysis bin of the acquisition: otherwise analyze() raises "The
    analysis band is empty" mid-sweep (review DSP6-2, FFT7-4). Refused at Start with a
    clear message naming the setting."""
    if not (math.isfinite(bandwidth) and bandwidth > 0):
        raise ValueError(f"The THD+N band high ({fmt_freq(bandwidth)}) must be a finite "
                         "frequency above 0 Hz.")
    L = ta.lobe_halfwidth(window) + int(lobe_extra)
    for f in freqs:
        low = min(20.0, 0.5 * f)
        if bandwidth <= low:
            raise ValueError(
                f"The THD+N band high ({fmt_freq(bandwidth)}) must be above the low edge "
                f"({fmt_freq(low)}) at the test frequency {fmt_freq(f)}. Raise "
                "'THD+N band high' or lower the test frequency.")
        bits, fs_act, n_act = nominal_acquisition(f, n_harm, record_length, bandwidth,
                                                  rates)
        df = fs_act / n_act
        k_lo = max(L + 1, int(math.ceil(low / df - 1e-9)))
        k_hi = min(n_act // 2, int(math.floor(min(bandwidth, fs_act / 2) / df + 1e-9)))
        if k_hi < k_lo:
            raise ValueError(
                f"The THD+N band high ({fmt_freq(bandwidth)}) is below the lowest analysis "
                f"bin ({fmt_freq(k_lo * df)}) at the test frequency {fmt_freq(f)} (low edge "
                f"{fmt_freq(low)}, bin width {fmt_freq(df)}, {bits} bit at "
                f"{fmt_freq(fs_act)}). Raise 'THD+N band high' or lower the test "
                "frequency.")


def fmt_w(p):
    if p >= 0.9995:
        return f"{p:.3g} W"
    if p >= 0.9995e-3:
        return f"{p * 1e3:.3g} mW"
    return f"{p * 1e6:.3g} µW"


def fmt_pct_axis(p):
    return f"{p:.3g} %"


def fmt_pct(v, limit=False, unit=" %"):
    """A percentage for a table cell or readout: '–' when there is none (NaN: no harmonic in
    the band, or one under the noise), '< x' for an upper limit. Raw "nan" showed in the
    H2 / H3 cells and the THD vs frequency readout (review FFT10-4)."""
    if not math.isfinite(v):
        return "–"
    return f"{'< ' if limit else ''}{v:.3g}{unit}"


class LogAxis(pg.AxisItem):
    """Log axis with decade ticks labelled in real units (and 2 / 5 when there is room)."""

    def __init__(self, orientation, fmt):
        super().__init__(orientation=orientation)
        self.enableAutoSIPrefix(False)
        # tickValues already picks which ticks get a label; pyqtgraph's default fill limit
        # would drop the 2 / 5 labels again with a 9-pt UI font
        self.setStyle(textFillLimits=[(0, 0.9)])
        self.fmt = fmt
        self._labelled = []

    def tickValues(self, minVal, maxVal, size):
        if not self.logMode:
            return super().tickValues(minVal, maxVal, size)
        lo, hi = math.floor(minVal), math.ceil(maxVal)
        majors = [float(d) for d in range(lo, hi + 1) if minVal <= d <= maxVal]
        minors = [d + math.log10(m) for d in range(lo, hi + 1) for m in range(2, 10)
                  if minVal <= d + math.log10(m) <= maxVal]
        labelled = list(majors)
        span = maxVal - minVal
        # room a label needs along the axis: its text width on a horizontal axis
        if self.orientation in ("bottom", "top"):
            texts = [self.fmt(10 ** v) for v in majors + minors] or ["0"]
            need = 6.5 * max(len(t) for t in texts) + 10
        else:
            need = 16
        ppd = size / span if span > 0 else 0               # pixels per decade
        if ppd > max(600, need / math.log10(10 / 9)):     # room between 9 and 10: all
            labelled += minors
        elif ppd > max(220 if self.orientation == "bottom" else 120, need / math.log10(2)):
            labelled += [v for v in minors if round(10 ** (v - math.floor(v))) in (2, 5)]
        self._labelled = labelled
        return [(1.0, majors), (0.1, minors)]

    def tickStrings(self, values, scale, spacing):
        if not self.logMode:
            return super().tickStrings(values, scale, spacing)
        return [self.fmt(10 ** v) if any(abs(v - u) < 1e-9 for u in self._labelled) else ""
                for v in values]


def parse_freqs(text):
    out = [parse_freq(t) for t in text.replace(";", ",").split(",") if t.strip()]
    if not out:
        raise ValueError("Enter at least one test frequency.")
    for f in out:
        if not 10 <= f <= 20e3:
            raise ValueError(f"Test frequency {fmt_freq(f)}: 10 Hz … 20 kHz.")
    return out


def thd_points(points, ch, level_pct=None):
    """(power, THD) of the points at which channel `ch` has both. level_pct: those that tell
    on which side of that THD the output is. A record that clipped the HS3's input does not
    (its power and THD are the clipped ones, as in dynamic headroom; review R24-05), nor does
    an upper limit at or above the level: the THD may lie below it (review R24-06)."""
    out = []
    for p in points:
        pw, thd = p["power"][ch], p["thd"][ch]
        if not (pw > 0 and thd == thd):
            continue
        if level_pct is not None and (p.get("clip", (False, False))[ch]
                                      or thd >= level_pct
                                      and p.get("thd_limit", (False, False))[ch]):
            continue
        out.append((pw, thd))
    return out


def thd_unresolved(points, ch, level_pct):
    """The noise hid the harmonics at every point that could tell whether channel `ch` is
    above level_pct: neither 'not reached' nor 'below the start' is known (review R24-06)."""
    return (not thd_points(points, ch, level_pct)
            and any(p.get("thd_limit", (False, False))[ch] for p in points))


def power_below_thd(points, ch, level_pct):
    """The highest power of channel `ch` at which THD was seen to be below level_pct: what
    '> x' may say when the level was not reached. A clipped record or an upper limit above
    the level shows nothing (review R25-04). None without such a point."""
    return max((p for p, t in thd_points(points, ch, level_pct) if t < level_pct), default=None)


def power_at_thd(points, ch, level_pct):
    """Output power where the THD of channel `ch` first crosses level_pct (log-log
    interpolation between the two points around it), or None. When the output fell at that
    step (blocking, foldback) there is nothing to interpolate: the power of the last point
    below the level (review DS19-3)."""
    pts = thd_points(points, ch, level_pct)
    for (p0, t0), (p1, t1) in zip(pts, pts[1:]):
        if t0 < level_pct <= t1:
            if p1 <= p0 or t0 <= 0:
                return p0
            a = (math.log(level_pct) - math.log(t0)) / (math.log(t1) - math.log(t0))
            return math.exp(math.log(p0) + a * (math.log(p1) - math.log(p0)))
    return None


def power_below_start(points, ch, level_pct):
    """The first point's power when THD is at or above level_pct at every point: the power
    at that level lies below it. None otherwise, also when only the first points are above
    it (hum at a few mW) and THD is below the level at the end (review DS19-3)."""
    pts = thd_points(points, ch, level_pct)
    return pts[0][0] if pts and min(t for _, t in pts) >= level_pct else None


# --------------------------------------------------------------------------- #
# Simulated tube amplifier
# --------------------------------------------------------------------------- #
class SimAmp:
    """Two-channel tube power amplifier, gain ~20: soft clipping near 9 W into 8 Ω,
    some H2 (CH2 more), and an output transformer that saturates at low frequency."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.chs = list(cfg.channels)
        self.ranges = list(HS3_RANGES)
        self.range = {0: 8.0, 1: 8.0}
        self.rng = np.random.default_rng()
        self.f, self.amp = 1e3, 0.0
        self.bits, self.fs, self.n = 16, 1e5, 65536

    def rates(self):
        return dict(NOMINAL_RATES)

    def configure(self, bits, fs, n, fs_min=None):
        fmax, rlmax = NOMINAL_RATES[bits]
        k = max(0, math.ceil(math.log2(fmax / min(fs, fmax)) - 1e-9))
        act = fmax / 2 ** k
        if fs_min and act < fs_min * 0.999:
            act = fmax / 2 ** max(0, math.floor(math.log2(fmax / fs_min) + 1e-9))
        self.bits, self.fs, self.n = bits, act, min(n, rlmax)
        return self.fs, self.n

    def set_range(self, v, ch):
        self.range[ch] = min(r for r in self.ranges if r >= v * 0.9999)
        return self.range[ch]

    def start_gen(self, kind, f, amplitude):
        self.f, self.amp = f, amplitude
        return f

    def set_amplitude(self, a):
        self.amp = a
        return a

    def capture(self, should_stop=None):
        delay = min(self.n / self.fs, 0.1)
        if should_stop is None:
            time.sleep(delay)
        else:
            if should_stop():
                raise InterruptedError
            time.sleep(delay)
            if should_stop():
                raise InterruptedError
        t = np.arange(self.n) / self.fs
        x = self.amp * np.sin(2 * np.pi * self.f * t + self.rng.uniform(0, 6.3))
        out = []
        for ch in self.chs:
            gain, vmax, h2 = (20.0, 12.0, 0.04) if ch == 0 else (18.5, 11.0, 0.09)
            vmax *= min(1.0, (self.f / 60.0) ** 0.7)        # transformer saturation
            vmax /= math.sqrt(1 + (self.f / 30e3) ** 2)      # less headroom at HF (slewing)
            y = vmax * np.tanh(gain * x / vmax)                # soft clipping: odd orders
            y = y + h2 * y * y / vmax                          # H2, rising with level
            y = y - y.mean() + self.rng.normal(0, 0.3e-3, self.n)
            r = self.range[ch]
            q = 2 * r / 2 ** self.bits
            out.append(np.clip(np.round(y / q) * q, -r, r - q))
        return out

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class PowerSweepWorker(QThread):
    point = Signal(object)
    status = Signal(str)
    info = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self.reasons = []
        self.safety_stop = ""         # why the run had to end for safety; the sequence stops too
        self._lock = threading.Lock()
        self._gen_limit = None
        self._pending_max_power = None
        self._pending_max_thd = None
        self._pending_load = None
        self._load_error = ""
        self._applied_pk = 0.0
        self._limit_lowered = False
        self._gain = None                  # last measured output/input gain
        self._gen_clamps = 0               # times a lowered generator limit cut the drive
        self._power_clamps = 0             # times a lowered max power cut the drive
        self._power_lowered = False         # Max. output power was lowered this run
        self._seen_max_power = getattr(cfg, "max_power", None)
        self.dead_chs = []                 # channels without signal that ended a ramp (FFT9-2)

    def stop(self):
        self._stop = True

    def set_gen_limit(self, lim):
        """Generator limit changed on the Amplifier tab while the run continues: the
        sweep adopts it before its next step or capture (review LIVE5-1, as the Bode,
        Balance and FFT workers)."""
        with self._lock:
            self._gen_limit = float(lim)

    def set_limits(self, gen_limit=None, max_power=None, max_thd=None, load=None):
        """Current Amplifier-tab settings, pushed from the GUI thread while the sweep
        runs (review LIM6-5). Adopted thread-safely before the next target/stop check or
        capture; a changed Load is refused (the sweep stops, as mixing loads in one curve
        would mislabel the powers)."""
        with self._lock:
            if gen_limit is not None:
                self._gen_limit = float(gen_limit)
            if max_power is not None:
                self._pending_max_power = float(max_power)
            if max_thd is not None:
                self._pending_max_thd = float(max_thd)
            if load is not None:
                self._pending_load = float(load)

    def _adopt_pending(self):
        """Move the pending limits into cfg; returns (pending generator limit or None,
        True when Max. output power was lowered)."""
        with self._lock:
            gen = self._gen_limit
            max_power = self._pending_max_power
            max_thd = self._pending_max_thd
            load = self._pending_load
            self._pending_max_power = None
            self._pending_max_thd = None
            self._pending_load = None
        c = self.cfg
        power_lowered = False
        if max_power is not None:
            old = getattr(c, "max_power", None)
            if old is not None and max_power < old - 1e-12 * max(
                    1.0, abs(old), abs(max_power)):
                power_lowered = True
                self._power_lowered = True
            c.max_power = max_power
        if max_thd is not None:
            c.max_thd = max_thd
        if load is not None and not self._load_error:
            old = getattr(c, "load", None)
            if old is not None and abs(load - old) > 1e-9 * max(1.0, abs(old), abs(load)):
                self._load_error = (f"load changed from {old:g} Ω to {load:g} Ω "
                                    "(Amplifier tab): sweep stopped, start again")
        return gen, power_lowered

    def _stopping(self):
        return self._stop

    def _adopt_gen_limit(self, dev):
        """Adopt pending limits (generator, Max. output power, Max. THD, Load) into cfg.
        When the generator is currently driven above the new generator limit, or above
        the new Max. output power (from the last measured gain), lower it at once
        (review FFT7-2). Returns the current generator limit (V pk)."""
        lim, power_lowered = self._adopt_pending()
        c = self.cfg
        cur_mp = getattr(c, "max_power", None)
        if cur_mp is not None:
            if self._seen_max_power is not None and cur_mp < self._seen_max_power - (
                    1e-12 * max(1.0, abs(self._seen_max_power), abs(cur_mp))):
                power_lowered = True
            self._seen_max_power = cur_mp
        if power_lowered:
            self._power_lowered = True
        if lim is not None:
            old = getattr(c, "gen_limit", None)
            if old is None:
                c.gen_limit = lim
            elif lim != old:
                if lim < old:
                    self._limit_lowered = True
                c.gen_limit = lim
        cur_lim = getattr(c, "gen_limit", math.inf)
        applied = self._applied_pk
        new_pk = applied
        cut_by_gen = applied > 0 and cur_lim < applied * (1 - 1e-9)
        if cut_by_gen:
            new_pk = max(0.0, cur_lim)
        cut_by_power = False
        if power_lowered and applied > 0 and self._gain and self._gain > 0:
            vmax = math.sqrt(max(getattr(c, "max_power", 0.0), 0.0) * c.load) / self._gain
            vmax_pk = vmax * math.sqrt(2)
            if vmax_pk < new_pk * (1 - 1e-9):
                new_pk = max(0.0, vmax_pk)
                cut_by_power = True
        if new_pk < applied * (1 - 1e-9):
            self._set_amp(dev, new_pk)
            self._applied_pk = new_pk
            if cut_by_gen:
                self._gen_clamps += 1
            if cut_by_power:
                self._power_clamps += 1
        return cur_lim

    def _drive_cap(self, vin, lim):
        """V rms actually applied for a requested vin: at most the generator limit and
        at most the amplitude the clamp (FFT7-2) left on the generator (0 = unknown)."""
        v = min(vin, lim / math.sqrt(2))
        if self._applied_pk > 0:
            v = min(v, self._applied_pk / math.sqrt(2))
        return v

    def _drive_vin(self, dev, vin):
        """V rms now applied after adopting a changed limit (lowered at once if the drive
        was above it)."""
        lim = self._adopt_gen_limit(dev)
        return self._drive_cap(vin, lim)

    def _set_drive(self, dev, vin):
        """Set the generator to vin V rms, clamped to the current limits and to the new
        Max. output power from the last gain (adopted right here, so a change cannot slip
        in before the amplitude is applied). Returns the V rms actually applied."""
        lim = self._adopt_gen_limit(dev)
        vin = min(vin, lim / math.sqrt(2))
        c = self.cfg
        if (self._power_lowered and self._gain and self._gain > 0
                and getattr(c, "max_power", None) is not None):
            vmax = math.sqrt(max(c.max_power, 0.0) * c.load) / self._gain
            if vmax < vin * (1 - 1e-9):
                vin = max(0.0, vmax)
        self._set_amp(dev, vin * math.sqrt(2))
        self._applied_pk = vin * math.sqrt(2)
        return vin

    def _start_drive(self, dev, f, vin):
        """Start the generator at f and vin V rms, clamped to the current limits and to
        Max. output power when the gain is known."""
        if self._stopping():
            # Stop pressed while the instrument was opening or configuring: never start
            # the generator (review FFT8-3, as BIC7-8); run() reports "Stopped"
            raise InterruptedError
        lim = self._adopt_gen_limit(dev)
        vin = min(vin, lim / math.sqrt(2))
        c = self.cfg
        if (self._power_lowered and self._gain and self._gain > 0
                and getattr(c, "max_power", None) is not None):
            vmax = math.sqrt(max(c.max_power, 0.0) * c.load) / self._gain
            if vmax < vin * (1 - 1e-9):
                vin = max(0.0, vmax)
        f_act = dev.start_gen("Sine", f, vin * math.sqrt(2))
        self._applied_pk = vin * math.sqrt(2)
        return f_act, vin

    def _settle(self, dev, seconds):
        """Wait for the amplifier to settle, adopting a lowered generator limit during
        the wait so the generator follows before the next capture."""
        def should_stop():
            self._adopt_gen_limit(dev)
            return self._stopping()
        wait(seconds, should_stop)

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            if c.simulate:
                dev = SimAmp(c)
            else:
                dev = Hs3Backend(c.channels, True, timeout=c.open_timeout,
                                 should_stop=self._stopping, status=self.status.emit)
            rates = dev.rates()
            for fi, f in enumerate(c.freqs):
                if self._stop:
                    break
                reason = self._sweep(dev, rates, fi, f)
                self.reasons.append((f, reason))
                mark = "⚠ " if reason and not reason.startswith("stopped") else ""
                self.status.emit(f"{fmt_freq(f)}: {mark}{reason}")
                if reason.startswith("load changed"):
                    break                # Load changed mid-run: refuse and stop
                if self._limit_lowered and reason.startswith("generator limit"):
                    break                # lowered mid-run: the ramp cannot go on safely
                if self.safety_stop:
                    break                # more power than allowed: no further frequency
            self.status.emit("Stopped" if self._stop else "Done — " + "; ".join(
                f"{fmt_freq(f)}: {'⚠ ' if r and not r.startswith('stopped') else ''}{r}"
                for f, r in self.reasons))
        except (InterruptedError, Aborted):
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass

    def _thd_done(self, p, chs):
        """Why the power ramp ends at this point ('' = it goes on): THD of a channel above
        the limit, or no channel with a THD at all."""
        if finite_max(p["thd"][ch] for ch in chs) > self.cfg.max_thd:
            return f"THD limit {self.cfg.max_thd:g} % reached" + self._only_bound(p, chs)
        return no_thd_stop(p, chs)

    def _only_bound(self, p, chs):
        """' (…)' for a stop at Max. THD on an upper limit alone: it stays a stop, but the
        distortion itself is not known (review R24-06)."""
        lim = p.get("thd_limit", (False, False))
        real = [ch for ch in chs if p["thd"][ch] > self.cfg.max_thd and not lim[ch]]
        return "" if real else " by an upper limit (the noise hides the harmonics)"

    def _probe_vin(self, lim):
        """V rms of the first level: 10 mV, lower where the limit asks for it: Max. output power
        may be so low that 10 mV and a high gain alone would pass it (review R24-02)."""
        c = self.cfg
        return min(PROBE_VRMS, lim / math.sqrt(2), math.sqrt(c.max_power * c.load) / PROBE_GAIN)

    def _measure_probe(self, dev, f, fs, rng, vin, settle):
        """The point at the first, small level: (point, "") or (None, why the run ends). Where
        that level itself gives more than Max. output power it goes down at once, and the
        gain is read again there (review R24-02)."""
        c = self.cfg
        for _ in range(PROBE_TRIES):
            vin = self._drive_vin(dev, vin)
            p = self._measure(dev, f, fs, rng, vin)
            self._adopt_gen_limit(dev)
            if self._load_error:
                return None, self._load_error
            over = over_power(p, c.channels, c.max_power)
            if not over:
                return p, ""
            pw = finite_max(p["power"][ch] for ch in c.channels)
            vin = self._set_drive(dev, p["vin"] * math.sqrt(PROBE_SHARE * c.max_power / pw))
            self._settle(dev, settle)
        self.safety_stop = over
        return None, over

    def _on_step(self, p):
        """A measured point of the power ramp (subclasses collect them instead). A levelling
        step below the start power is shown only when the ramp ends on it."""
        if not p.get("levelling") or p.get("ramp_end"):
            self.point.emit(p)

    def _acquisition(self, dev, rates, f):
        """Choose and set resolution, rate and record length for test frequency f."""
        c = self.cfg
        bits, fs, ok = ta.choose_acquisition(f, c.n_harm, c.record_length,
                                             {b: v[0] for b, v in rates.items()})
        fs_max, n_max = rates[bits]
        n = min(c.record_length, n_max)
        fs_min = 2 * 1.25 * c.n_harm * f if ok else None
        # choose_acquisition keeps the fundamental >= MIN_BINS bins from DC by lowering the
        # rate, which at low frequencies put Nyquist below the THD+N band, and analyze()
        # silently measured THD+N over fs/2 only (12 kHz at 23 Hz; review DPF3-3). Raise
        # the rate to 2 x band and lengthen the record with it so the fundamental keeps its
        # MIN_BINS (x 2: the instrument may round the rate up to twice the one asked for).
        # Where the longest record does not allow it, the band used is reported per point.
        fs_band = min(2 * c.bandwidth, fs_max)
        if fs < fs_band * 0.999:
            n = min(n_max, max(n, 2 ** math.ceil(math.log2(2 * MIN_BINS * fs_band / f))))
            fs_band = min(fs_band, n * f / (2 * MIN_BINS))
            # as a lower bound too: the instrument rounds the rate down (37.7 kSa/s asked
            # gave 24.4 kSa/s at 23 Hz)
            fs, fs_min = max(fs, fs_band), max(fs_min or 0.0, fs_band)
        fs_act, n_act = dev.configure(bits, fs, n, fs_min=fs_min)
        band = min(c.bandwidth, fs_act / 2)
        self.info.emit(f"{fmt_freq(f)}: {bits} bit · {fs_act / 1e3:.4g} kSa/s · {n_act} pts "
                       f"({n_act / fs_act:.3g} s)" + (
                           "" if band >= c.bandwidth * 0.999 else
                           f" · THD+N band only {fmt_freq(band)} (record too short)"))
        return fs_act

    @staticmethod
    def _set_amp(dev, a_pk):
        if hasattr(dev, "set_amplitude"):
            return dev.set_amplitude(a_pk)
        dev.gen.amplitude = a_pk
        return float(dev.gen.amplitude)

    @staticmethod
    def _set_freq(dev, f):
        if getattr(dev, "gen", None) is None:
            dev.f = f
            return f
        dev.gen.frequency = f
        return float(dev.gen.frequency)

    def _sweep(self, dev, rates, fi, f):
        """One frequency: returns the reason it ended (self.dead_chs: the channels that had
        no signal, when that ended it)."""
        c = self.cfg
        chs = list(c.channels)
        self.dead_chs = []
        self._adopt_gen_limit(dev)
        if self._load_error:
            return self._load_error
        fs_act = self._acquisition(dev, rates, f)
        settle = 0.3 + 5.0 / f
        rng = [dev.set_range(0.8, ch) for ch in chs]

        # 1. small level: gain estimate
        lim = self._adopt_gen_limit(dev)
        if self._load_error:
            return self._load_error
        vin = self._probe_vin(lim)
        if self._gain:                       # the gain is known from the frequency before
            vin = min(vin, math.sqrt(PROBE_SHARE * c.max_power * c.load) / self._gain)
        if fi == 0:
            f_act, vin = self._start_drive(dev, f, vin)
        else:                                # running: level down first, then frequency
            vin = self._set_drive(dev, vin)
            f_act = self._set_freq(dev, f)
        self._settle(dev, settle)
        if self._load_error:
            return self._load_error
        lim = self._adopt_gen_limit(dev)
        if vin * math.sqrt(2) > lim * (1 + 1e-9):
            return f"generator limit {lim:g} V pk reached"
        p, why = self._measure_probe(dev, f_act, fs_act, rng, vin, settle)
        if why:
            return why
        lim, vin = getattr(c, "gen_limit", math.inf), p["vin"]
        gain = finite_max((p["v1"][ch] for ch in chs), default=0.0) / vin
        if gain > 0:
            self._gain = gain
        # one channel far below the other: no signal there (lead off, dead channel); the
        # ramp read its noise as THD 200 % and stopped "THD limit reached" (review FFT9-2)
        dead = dead_channels(p, chs)
        if dead:
            self.dead_chs = dead
            return no_signal_reason(dead)
        check_probe_gain(gain)
        # goes with every point: the reference for the gain compression
        probe = {key: p[key] for key in ("vin", "v1", "power", "clip")}
        # drive and power of the point before: does the output still follow (FFT9-5)
        prev_vin, prev_power, stuck = vin, max(p["power"][ch] for ch in chs), 0
        gains = [(vin, gain)]                # (drive, gain) of the points so far (FFT9-3)

        # 2. power steps from the start power up
        k = 0
        last_vin, last_power, last_p, limit_tries = 0.0, 0.0, None, 0
        while not self._stop:
            was_pk = self._applied_pk
            lim = self._adopt_gen_limit(dev)
            max_p = c.max_power                 # the limit this step is aimed under
            if self._load_error:
                return self._load_error
            if self._applied_pk < was_pk:
                # lowered at once to a new limit: last_vin tracks the drive actually on
                last_vin = self._applied_pk / math.sqrt(2)
            # lower limits adopted on the way: stop before driving past a limit the point
            # in hand already exceeded (review LIM6-5)
            if last_p is not None:
                if last_power > c.max_power * 1.05:
                    return f"power limit {fmt_w(c.max_power)} reached"
                if finite_max(last_p["thd"][ch] for ch in chs) > c.max_thd:
                    return f"THD limit {c.max_thd:g} % reached"
            target = c.p_start * 10 ** (k / c.ppd)
            # a gain that rose with the drive over the last steps (expanding) rises on: the
            # step aimed at the limit with the last gain landed up to 13 % above it
            # (review FFT9-3). Then aim a little below the limit, and near it raise the
            # power at most LIMIT_RISE x from the point before (at the gain measured there),
            # after one step to LIMIT_AIM / LIMIT_RISE of the limit when that point is
            # lower: the gain changes little over such a step. A compressing amplifier
            # lands short anyway and keeps aiming at the limit itself (FFT8-1)
            expanding = gain_slope(gains) > EXPANDING
            top = c.max_power * (LIMIT_AIM if expanding else 1.0)
            limit_step = target > top * 1.0001
            if limit_step:
                # aim at the limit itself until a point is close to it. One step with the
                # previous (higher) gain landed a compressing amplifier well short (7.36 W
                # of 8.5 W) and the ramp ended there, losing P at Max. THD: re-aim with the
                # gain just measured, a few times at most (review FFT8-1)
                if last_power >= LIMIT_NEAR * c.max_power:
                    return f"power limit {fmt_w(c.max_power)} reached"
                if limit_tries >= LIMIT_TRIES:
                    return f"power limit: reached only {fmt_w(last_power)}"
                target = top
            want = math.sqrt(target * c.load) / gain
            approach = False
            if expanding:
                v_near = math.sqrt(top / LIMIT_RISE * c.load) / gain
                if want > v_near * 1.001:
                    cap = max(v_near, last_vin * math.sqrt(LIMIT_RISE))
                    if cap < want * 0.999:
                        want, approach = cap, True
            aim = (want * gain) ** 2 / c.load      # the power this step is aimed at
            # never more than MAX_STEP above the level measured last: a wrong gain estimate
            # then costs a few steps, not an overdriven amplifier
            vin = min(want, max(last_vin, min(PROBE_VRMS, prev_vin)) * MAX_STEP)
            levelling = vin < want * 0.999
            at_gen_limit = vin * math.sqrt(2) > lim * (1 + 1e-9)
            if at_gen_limit:
                vin = lim / math.sqrt(2)
                if vin <= last_vin * 1.001:
                    return f"generator limit {lim:g} V pk reached"
            if vin <= last_vin * 1.001:
                k += 1                       # gain estimate rose: skip to a higher target
                limit_tries += limit_step    # bounded: the same limit target again
                continue
            wanted_vin = vin
            g0 = self._gen_clamps
            p0 = self._power_clamps
            vin = self._set_drive(dev, vin)
            if self._load_error:
                return self._load_error
            if vin < wanted_vin * (1 - 1e-9):
                # the limit was lowered just before applying: the drive is at the limit
                if (wanted_vin * math.sqrt(2) > getattr(c, "gen_limit", math.inf)
                        * (1 + 1e-9) or self._gen_clamps > g0):
                    at_gen_limit = True
                    if vin <= last_vin * 1.001:
                        return f"generator limit {c.gen_limit:g} V pk reached"
            last_vin = vin
            self._settle(dev, settle)
            if self._load_error:
                return self._load_error
            lim = self._adopt_gen_limit(dev)
            if vin * math.sqrt(2) > lim * (1 + 1e-9):
                # lowered while settling: the generator is already at the new limit and
                # this step cannot go on
                return f"generator limit {lim:g} V pk reached"
            p = self._measure(dev, f_act, fs_act, rng, vin)
            if p is None:
                break
            lim = self._adopt_gen_limit(dev)
            if self._load_error:
                return self._load_error
            if p["vin"] * math.sqrt(2) > lim * (1 + 1e-9):
                # lowered after the captures finished: the point is valid at the drive it
                # was measured at (p["vin"]), do not relabel it with the new limit;
                # the step cannot go on (review LIM6-4)
                at_gen_limit = True
            elif self._gen_clamps > g0:
                at_gen_limit = True         # lowered during the capture (restarted)
            power_clamped = self._power_clamps > p0
            vin = p["vin"]
            last_vin = vin
            p["target"] = min(aim, c.max_power)
            p["probe"] = probe
            p["levelling"] = levelling and not at_gen_limit
            # a channel far below the other one, or below what this drive gives at the gain
            # measured last: no signal there (lead off, dead channel). Its point is left out
            # and the ramp ends; its noise read as THD 200 % (review FFT9-2)
            dead = dead_channels(p, chs, gain * vin)
            if dead:
                self.dead_chs = dead
                # the other channel may give too much at the same time: that ends the run,
                # not this frequency alone (review R24-01)
                self.safety_stop = over_power(p, chs, max(max_p, c.max_power))
                end = p["ramp_end"] = ("; ".join(filter(None, (self.safety_stop,
                                                               no_signal_reason(dead)))))
                if len(dead) < len(chs):
                    self._on_step(drop_channels(p, dead))
                return end
            last_power = max(p["power"][ch] for ch in chs)
            last_p = p
            g = max(p["v1"][ch] for ch in chs) / vin
            if g > 0:
                gain = g
                gains.append((vin, g))
                self._gain = gain
            # the output no longer follows the drive (an output stage or limiter at its end
            # with THD still low): two steps in a row that asked for FOLLOW_MIN x the power
            # or more gave under FOLLOW_FRAC of that rise in dB. The ramp went on to the
            # generator limit (0.385 -> 12 V pk at a flat 2 W; review FFT9-5)
            asked = (vin / prev_vin) ** 2 if prev_vin > 0 else 1.0
            if asked >= FOLLOW_MIN and prev_power > 0:
                stuck = 0 if last_power / prev_power >= asked ** FOLLOW_FRAC else stuck + 1
            prev_vin, prev_power = vin, last_power
            over = over_power(p, chs, max(max_p, c.max_power))
            if over:
                # not the ramp's normal end: the amplifier gave more than was asked for
                # (R23-03). A limit lowered meanwhile is no such case. Before the other
                # reasons: an amplifier that gives too much mostly clips as well, and the run
                # and the sequence went on then (review DS23-1)
                end = self.safety_stop = over
            elif any(p["clip"]):
                end = "an input clipped (output above the HS3 range)"
            else:
                end = self._thd_done(p, chs)
            if not end and last_power > c.max_power * 1.05:
                end = f"power limit {fmt_w(c.max_power)} reached"
            if not end and power_clamped:
                end = f"power limit {fmt_w(c.max_power)} reached"
            if not end and at_gen_limit:
                end = f"generator limit {lim:g} V pk reached"
            if not end and stuck >= 2:
                end = f"output no longer follows the drive at {fmt_w(last_power)}"
            p["ramp_end"] = end
            self._on_step(p)
            if end:
                return end
            if not p["levelling"] and not approach:
                # this target is measured: on to the next. A step held back by MAX_STEP was
                # only on the way to it: aim at the same target again, so the ramp really
                # starts at the start power and keeps its steps per decade (review DPF-5).
                # So was a step held back near the limit (FFT9-3), though it is shown
                k += 1
                limit_tries += limit_step
        return "stopped"

    def _poll(self, dev):
        """Capture poll callback: adopts a changed limit at once and honours Stop."""
        def should_stop():
            self._adopt_gen_limit(dev)
            return self._stopping()
        return should_stop

    def _capture_checked(self, dev, vin):
        """Capture one record at vin V rms, clamped to the current limits. A limit
        lowered before, during or just after the capture changes the drive: the capture is
        then marked as taken at another drive and must be discarded (review LIM6-4).
        Returns (xs, vin_used, changed)."""
        lim = self._adopt_gen_limit(dev)
        v = self._drive_cap(vin, lim)
        before = self._applied_pk
        xs = dev.capture(self._poll(dev))
        lim2 = self._adopt_gen_limit(dev)
        v2 = self._drive_cap(v, lim2)
        changed = (not math.isclose(self._applied_pk, before, rel_tol=0, abs_tol=1e-12)
                   or not math.isclose(v2, v, rel_tol=1e-12, abs_tol=1e-15))
        return xs, v2, changed

    def _measure(self, dev, f, fs, rng, vin):
        """Range for the signal, capture n_avg, analyse each channel. A limit lowered
        during the captures restarts them at the new drive, so one average never mixes
        amplitudes and vin always matches the captures (review LIM6-4)."""
        c = self.cfg
        chs = list(c.channels)
        while True:
            lim = self._adopt_gen_limit(dev)
            set_vin = self._drive_cap(vin, lim)
            restart = False
            xs = None
            range_changed_on_last = False
            for attempt in range(6):                     # auto range
                xs, v2, changed = self._capture_checked(dev, set_vin)
                if changed or not math.isclose(v2, set_vin, rel_tol=1e-12, abs_tol=1e-15):
                    vin, restart = v2, True
                    break
                changed_range = False
                for i, (x, ch) in enumerate(zip(xs, chs)):
                    peak = float(np.max(np.abs(x)))
                    new = pick_range(range_list(dev, ch), peak, rng[i],
                                     peak >= CLIP_FRACTION * rng[i])
                    if new != rng[i]:
                        rng[i] = dev.set_range(new, ch)
                        changed_range = True
                if not changed_range:
                    break
                if attempt == 5:
                    range_changed_on_last = True
            if restart:
                continue
            if range_changed_on_last:
                # The sixth pass raised the range, so its capture was taken at the old one
                # (clipped, and averaged in it read the level low). Take one at the final
                # range; every capture from here on is at that range, so the clip test
                # below compares each against the range it was taken at (review FFT4-2).
                xs, v2, changed = self._capture_checked(dev, set_vin)
                if changed or not math.isclose(v2, set_vin, rel_tol=1e-12, abs_tol=1e-15):
                    vin, restart = v2, True
                    continue
            caps = [xs]
            while len(caps) < c.n_avg:
                xs2, v2, changed = self._capture_checked(dev, set_vin)
                if changed or not math.isclose(v2, set_vin, rel_tol=1e-12, abs_tol=1e-15):
                    vin, restart = v2, True
                    break
                caps.append(xs2)
            if restart:
                continue
            vin = set_vin
            break
        clip = [any(np.max(np.abs(x[i])) >= CLIP_FRACTION * rng[i] for x in caps)
                for i in range(len(chs))]
        p = dict(freq=f, vin=vin, ch=chs, v1=[], power=[], thd=[], thdn=[], h=[], clip=clip,
                 range=list(rng), thd_limit=[], n_avail=[], f_high=[], hum=[])
        f_low = min(20.0, 0.5 * f)
        mains = getattr(c, "mains", None)
        for i in range(len(chs)):
            def analyse(**kw):
                return ta.analyze([x[i] for x in caps], fs, f0_hint=f, n_harmonics=c.n_harm,
                                  bandwidth=c.bandwidth, f_low=f_low, full_scale=rng[i], **kw)
            res = har = analyse()
            hum = False
            if mains and mains_bins(res.f0, mains, res.df, c.n_harm).min() < MAINS_NEAR:
                # a mains line beside a harmonic counted as a part of it. THD+N keeps the
                # wide sums: the fundamental's skirt would show in it (review DS19-2)
                har = analyse(lobe_extra=HARM_BINS - ta.lobe_halfwidth("bh7"))
                hum = hum_in_thd(har, mains)
            # a harmonic not above the noise is only an upper limit: not plotted or exported
            hp = {h.order: (h.pct if h.available and not h.upper_limit else float("nan"))
                  for h in har.harmonics}
            p["v1"].append(res.v1_rms)
            p["power"].append(res.v1_rms ** 2 / c.load)
            p["thd"].append(har.thd_pct)
            p["thdn"].append(res.thdn_pct)
            p["h"].append(hp)
            p["thd_limit"].append(bool(har.thd_upper_limit))
            p["n_avail"].append(sum(1 for h in har.harmonics if h.available))   # in the band
            p["hum"].append(hum)                    # hum in the THD (review DS19-2)
            p["f_high"].append(res.f_high)          # THD+N band used (review DPF3-3)
        # results are indexed by channel number (0/1); fill the unmeasured one with NaN
        out = dict(freq=f, vin=vin, clip=[False, False], range=[0.0, 0.0],
                   v1=[float("nan")] * 2, power=[float("nan")] * 2, thd=[float("nan")] * 2,
                   thdn=[float("nan")] * 2, h=[{}, {}], chs=chs, thd_limit=[False, False],
                   n_avail=[0, 0], f_high=[float("nan")] * 2, hum=[False, False])
        for i, ch in enumerate(chs):
            for key in ("v1", "power", "thd", "thdn", "h", "clip", "range", "thd_limit",
                        "n_avail", "f_high", "hum"):
                out[key][ch] = p[key][i]
        # '–' / '< x' as the table, not "THD nan %" (review FFT10-4)
        self.status.emit(f"{fmt_freq(f)}: " + ", ".join(
            f"CH{ch + 1} {fmt_w(out['power'][ch])} THD "
            f"{fmt_pct(out['thd'][ch], out['thd_limit'][ch])}" for ch in chs))
        return out


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class PowerTab(QWidget):
    OWNER = OWNER       # the modes (B+ sag) take the HS3 as tab.OWNER (review XC11-1)

    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None                  # the Amplifier tab, set by the main window
        self.worker = None
        self._holding = False
        self.points = []
        self.open_timeout = 15.0

        # ---- settings ----
        self.freqs = QLineEdit("997")
        self.freqs.setToolTip(
            "Test frequencies, comma separated, e.g. '997' or '997, 43, 23'. Each gives its own\n"
            "curves. Low frequencies show output-transformer saturation (THD rising at a lower\n"
            "power than at 1 kHz). 997, 43 and 23 Hz rather than 1000, 40 and 20 Hz: their\n"
            "harmonics miss the mains hum lines.")
        self.channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            self.channel.addItem(name, chs)
        self.p_start = PowerSpin()
        self.p_start.setRange(0.0001, 10)
        self.p_start.setDecimals(4)
        self.p_start.setValue(0.01)
        self.p_start.setSuffix(" W")
        self.p_start.setToolTip("First output power. The sweep goes up from here to the power\n"
                                "or THD limit of the Amplifier tab.")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 20)
        self.ppd.setValue(6)
        self.ppd.setToolTip("Power steps per decade (6: 10, 15, 22, 32, 46, 68 mW, 100 mW …).")
        self.n_harm = QSpinBox()
        self.n_harm.setRange(3, 20)
        self.n_harm.setValue(10)
        self.n_harm.setToolTip("Harmonics included in THD (H2 … Hn).")
        self.n_avg = QSpinBox()
        self.n_avg.setRange(1, 16)
        self.n_avg.setValue(2)
        self.n_avg.setToolTip("Captures averaged per point (power average).")
        self.bandwidth = QLineEdit("20k")
        self.bandwidth.setToolTip("Upper band edge for THD and THD+N (Hz). At least three "
                                  "times the highest test\nfrequency (10 kHz needs 30k): "
                                  "without H3 the THD limit can't stop the sweep.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "THD vs power sweep: distortion against output power with a continuous sine.\n"
            "Dynamic headroom: the power at clipping with the IHF tone burst (20 ms of the\n"
            "tone, 480 ms at -20 dB) against a continuous sine; optionally longer bursts\n"
            "for the supply's time constant. For rectifier and supply changes.\n"
            "B+ sag: B+ (CH2, 1:10 probe) and its ripple against the output power of a\n"
            "continuous sine, both channels driven.")
        top_form = QFormLayout()
        top_form.addRow("Mode", self.mode)
        top_form.addRow("Channels", self.channel)
        top_form.addRow(self.simulate)
        top_box = QGroupBox("Measurement")
        top_box.setLayout(top_form)
        form = QFormLayout()
        form.addRow("Frequencies", self.freqs)
        form.addRow("Start power", self.p_start)
        form.addRow("Steps / decade", self.ppd)
        form.addRow("Harmonics", self.n_harm)
        form.addRow("Averages", self.n_avg)
        form.addRow("THD+N band high", self.bandwidth)
        box = QGroupBox("Sweep")
        box.setLayout(form)
        self.sweep_box = box

        # ---- dynamic headroom ----
        import headroom as hr         # here: headroom imports step_tab, which imports this module
        self.hr_freq = QLineEdit("1k")
        self.hr_freq.setToolTip("Tone of the bursts and of the continuous sine (Hz); IHF uses "
                                "1 kHz. 500 Hz … 5 kHz.")
        self.hr_thd = QComboBox()
        for v in hr.THRESHOLDS:
            self.hr_thd.addItem(f"{v:g} %", v)
        self.hr_thd.setToolTip("THD at which the output counts as clipping, for the burst "
                               "(its last cycles)\nand for the continuous sine.")
        self.hr_lengths = QCheckBox("Also 50, 100, 200 ms bursts")
        self.hr_lengths.setChecked(True)
        self.hr_lengths.setToolTip(
            "Besides the IHF 20 ms burst, 50, 100 and 200 ms bursts (10 % duty): the power at\n"
            "clipping falls with the burst length towards the continuous power, with the\n"
            "supply's time constant.")
        self.hr_ref_btn = QPushButton("Store as reference")
        self.hr_ref_btn.setToolTip("Keep this result (dashed, grey) to compare, e.g. before a "
                                   "rectifier swap.")
        self.hr_ref_btn.setEnabled(False)
        self.hr_ref_btn.clicked.connect(self._store_hr_ref)
        self.hr_clear_ref_btn = QPushButton("Clear reference")
        self.hr_clear_ref_btn.setEnabled(False)
        self.hr_clear_ref_btn.clicked.connect(self._clear_hr_ref)
        hform = QFormLayout()
        hform.addRow("Frequency", self.hr_freq)
        hform.addRow("Clipping at THD", self.hr_thd)
        hform.addRow(self.hr_lengths)
        rrow = QHBoxLayout()
        rrow.addWidget(self.hr_ref_btn)
        rrow.addWidget(self.hr_clear_ref_btn)
        hform.addRow(rrow)
        self.hr_box = QGroupBox("Tone burst")
        self.hr_box.setLayout(hform)
        self.hr_page = hr.HeadroomPage()
        self.hr_last = None
        self.hr_ref = None

        # ---- B+ sag ----
        import bplus                  # here: bplus imports this module
        self.sag = bplus.SagMode(self)            # its controls: sag_* attributes

        self.limits = QLabel()
        self.limits.setWordWrap(True)
        lim_box = QGroupBox("Limits (Amplifier tab)")
        ll = QVBoxLayout(lim_box)
        ll.addWidget(self.limits)

        # ---- display ----
        self.show_q = {}
        disp = QVBoxLayout()
        row = QHBoxLayout()
        for key, name, _ in QUANTITIES:
            cb = QCheckBox(name)
            cb.setChecked(key in ("thd", "h2", "h3"))
            cb.toggled.connect(self._redraw)
            self.show_q[key] = cb
            row.addWidget(cb)
        disp.addLayout(row)
        self.show_gain = QCheckBox("Gain compression")
        self.show_gain.setChecked(True)
        self.show_gain.setToolTip(
            "Lower plot: how far the gain has moved from its value at small signal. The input\n"
            "voltage is the generator's setting, not a measurement. Dashed curve: the gain\n"
            "already changes at the lowest levels, so no compression points are given.")
        disp.addWidget(self.show_gain)
        disp_box = QGroupBox("Show")
        disp_box.setLayout(disp)
        self.key_label = QLabel()
        self.key_label.setWordWrap(True)
        disp.addWidget(self.key_label)

        self.start_btn = QPushButton("Start sweep")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.export_btn.clicked.connect(self.export_csv)
        brow = QHBoxLayout()
        brow.addWidget(self.start_btn)
        brow.addWidget(self.stop_btn)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.acq_label = QLabel("")
        self.acq_label.setWordWrap(True)
        wiring = QLabel(WIRING)
        wiring.setWordWrap(True)
        self.wiring_label = wiring

        left = QVBoxLayout()
        for w in (wiring, top_box, box, self.hr_box, self.sag.box, lim_box, disp_box):
            left.addWidget(w)
        self.disp_box = disp_box
        left.addLayout(brow)
        left.addWidget(self.export_btn)
        left.addWidget(self.status)
        left.addWidget(self.acq_label)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        theme.fit_column(scroll)

        # ---- plot ----
        self.plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_w),
                                             "left": LogAxis("left", fmt_pct_axis)})
        self.plot.setLogMode(x=True, y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "Output power per channel")
        self.plot.setLabel("left", "Distortion")
        self.marks = []
        for lvl in THD_MARKS:
            m = pg.InfiniteLine(pos=math.log10(lvl), angle=0,
                                pen=pg.mkPen("#999", style=Qt.DashLine),
                                label=f"{lvl:g} %", labelOpts=dict(position=0.98, color="#666666"))
            m.setZValue(-10)
            self.plot.addItem(m)
            self.marks.append(m)
        self.curves = {}

        self.gain_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_w)})
        self.gain_plot.setLogMode(x=True, y=False)
        self.gain_plot.showGrid(x=True, y=True, alpha=0.3)
        self.gain_plot.setLabel("bottom", "Output power per channel")
        self.gain_plot.setLabel("left", "Gain change (dB)")
        self.gain_plot.setXLink(self.plot)
        for plot in (self.plot, self.gain_plot):          # the same left edge: one power axis
            plot.getAxis("left").setWidth(65)
        for mark, x in zip(compression.MARKS, (0.03, 0.1, 0.03, 0.03)):   # 0.1 and 0.5 side by side
            m = pg.InfiniteLine(pos=-mark, angle=0, pen=pg.mkPen("#999", style=Qt.DashLine),
                                label=f"−{mark:g} dB",
                                labelOpts=dict(position=x, color="#666666"))
            m.setZValue(-10)
            self.gain_plot.addItem(m)
        # keeps 0 to −1 dB in view: autoscaled, a flat gain filled the plot with its noise
        self.gain_span = self.gain_plot.plot(pen=None)
        self.gain_curves = {}
        self.show_gain.toggled.connect(self.gain_plot.setVisible)

        # ---- tables ----
        self.summary = QTableWidget(0, 2 + len(THD_MARKS) + len(COMP_COLUMNS))
        self.summary.setHorizontalHeaderLabels(
            ["Frequency", "Ch"] + [f"P at {lvl:g} %" for lvl in THD_MARKS]
            + [f"P −{mark:g} dB" for mark in COMP_COLUMNS])
        for j, mark in enumerate(COMP_COLUMNS, 2 + len(THD_MARKS)):
            self.summary.horizontalHeaderItem(j).setToolTip(
                f"Output power where the gain is {mark:g} dB below its small-signal value\n"
                "(gain compression; input voltage from the generator setting)")
        self.table = QTableWidget(0, 11)
        self.table.setHorizontalHeaderLabels(["Frequency", "Ch", "Gen. V rms", "Out V rms", "Power",
                                              "THD %", "THD+N %", "H2 %", "H3 %", "H2/H3 dB",
                                              "Range"])
        for t in (self.summary, self.table):
            t.verticalHeader().setVisible(False)
            t.setEditTriggers(QTableWidget.NoEditTriggers)
            t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for j in (0, 1):
            self.summary.horizontalHeader().setSectionResizeMode(j, QHeaderView.ResizeToContents)
        # 11 columns beside the wider power table: as wide as their text, not cut off
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(10, QHeaderView.Stretch)
        tables = QSplitter(Qt.Horizontal)
        tables.addWidget(self.summary)
        tables.addWidget(self.table)
        tables.setSizes([450, 630])
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(self.plot)
        vs.addWidget(self.gain_plot)
        vs.addWidget(tables)
        vs.setSizes([370, 200, 210])

        self.pages = QStackedWidget()
        self.pages.addWidget(vs)
        self.pages.addWidget(self.hr_page)
        self.pages.addWidget(self.sag.page)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(self.pages, 1)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        self.update_from_setup()
        self._update_key([])

    def _mode_changed(self, *_):
        import bplus
        mode = self.mode.currentIndex()
        self.sweep_box.setVisible(mode == SWEEP)
        self.disp_box.setVisible(mode == SWEEP)
        self.hr_box.setVisible(mode == HEADROOM)
        self.sag.box.setVisible(mode == SAG)
        self.pages.setCurrentIndex(mode)
        self.start_btn.setText("Start sweep" if mode == SWEEP else "Start")
        self.wiring_label.setText(bplus.SAG_WIRING if mode == SAG else WIRING)
        # the sag's channels are fixed: CH1 the output, CH2 B+
        self.channel.setEnabled(mode != SAG and not self.is_running())
        self.export_btn.setEnabled(self._have_result(mode) and not self.is_running())
        self.update_from_setup()

    def _have_result(self, mode):
        if mode == HEADROOM:
            return bool(self.hr_last)
        if mode == SAG:
            return self.sag.has_result()
        return bool(self.points)

    # ------------------------------------------------------------------ setup
    def update_from_setup(self):
        s = self.setup
        if s is None:
            self.limits.setText(
                "Load 8 Ω · continuous up to 15 W, bursts up to 30 W · generator ≤ 12 V pk"
                if self.mode.currentIndex() == HEADROOM
                else "Load 8 Ω · up to 15 W or 10 % THD · generator ≤ 12 V pk"
                if self.mode.currentIndex() == SAG
                else "Load 8 Ω · max. 15 W · max. THD 10 % · generator ≤ 12 V pk")
            return
        lim = s.gen_limit_vpk()
        load = s.load_ohm()
        if self.mode.currentIndex() == SAG:
            self.limits.setText(f"Load {load:g} Ω · up to {s.max_power_w():g} W or "
                                f"{s.max_thd_pct():g} % THD · generator ≤ {lim:g} V pk")
        elif self.mode.currentIndex() == HEADROOM:
            self.limits.setText(f"Load {load:g} Ω · continuous up to {s.max_power_w():g} W, "
                                f"bursts up to {2 * s.max_power_w():g} W · generator ≤ "
                                f"{lim:g} V pk")
        else:
            self.limits.setText(f"Load {load:g} Ω · stops at {s.max_power_w():g} W or "
                                f"{s.max_thd_pct():g} % THD · generator ≤ {lim:g} V pk")
        self._push_limits(load=load, max_power=s.max_power_w(), max_thd=s.max_thd_pct(),
                          gen_limit=lim)

    def _push_limits(self, **kw):
        """Forward the Amplifier tab's limits/load to a running sweep (LIVE5-1, LIM6-5)."""
        w = self.worker
        if w is None or not getattr(w, "isRunning", lambda: False)():
            return
        setter = getattr(w, "set_limits", None)
        if callable(setter):
            setter(**kw)
            return
        gen = getattr(w, "set_gen_limit", None)
        if callable(gen) and "gen_limit" in kw:
            gen(kw["gen_limit"])

    def _push_gen_limit(self, lim):
        """Forward the Amplifier tab's generator limit to a running sweep (LIVE5-1)."""
        self._push_limits(gen_limit=lim)

    def _limits(self):
        s = self.setup
        if s is None:
            return 8.0, 15.0, 10.0, 12.0
        return s.load_ohm(), s.max_power_w(), s.max_thd_pct(), s.gen_limit_vpk()

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        if self.mode.currentIndex() == HEADROOM:
            self._start_headroom()
            return
        if self.mode.currentIndex() == SAG:
            self.sag.start()
            return
        try:
            freqs = parse_freqs(self.freqs.text())
            bw = parse_freq(self.bandwidth.text())
            check_band(freqs, bw)
            check_band_low(freqs, bw, n_harm=self.n_harm.value(),
                           record_length=65536, rates=NOMINAL_RATES)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        load, max_p, max_thd, gen_lim = self._limits()
        if self.p_start.value() >= max_p:
            QMessageBox.warning(self, "Invalid settings", "The start power is above the power "
                                "limit (Amplifier tab).")
            return
        cfg = SimpleNamespace(freqs=freqs, channels=list(self.channel.currentData()),
                              p_start=self.p_start.value(), ppd=self.ppd.value(),
                              n_harm=self.n_harm.value(), n_avg=self.n_avg.value(),
                              bandwidth=bw, record_length=65536, load=load, max_power=max_p,
                              max_thd=max_thd, gen_limit=gen_lim,
                              mains=getattr(self.setup, "mains_hz", lambda: 50.0)(),
                              simulate=self.simulate.isChecked(), open_timeout=self.open_timeout)
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.points = []
        self.cfg = cfg
        self._clear()
        self.worker = PowerSweepWorker(cfg)
        self.worker.point.connect(self._on_point)
        self.worker.status.connect(self.status.setText)
        self.worker.info.connect(self.acq_label.setText)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def _start_headroom(self):
        import headroom as hr
        try:
            f = parse_freq(self.hr_freq.text())
            if not hr.F_RANGE[0] <= f <= hr.F_RANGE[1]:
                raise ValueError("The burst tone must lie between 500 Hz and 5 kHz (at least "
                                 "10 cycles in a 20 ms burst).")
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        load, max_p, _max_thd, gen_lim = self._limits()
        self._hr_run = getattr(self, "_hr_run", 0) + 1
        cfg = SimpleNamespace(run=self._hr_run, mode=HEADROOM, f=f,
                              channels=list(self.channel.currentData()),
                              thr=self.hr_thd.currentData(),
                              lengths=self.hr_lengths.isChecked(), load=load, max_power=max_p,
                              gen_limit=gen_lim, simulate=self.simulate.isChecked(),
                              probes=probe_factors())
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.hr_cfg = cfg
        self.hr_last = None
        self.hr_page.clear()
        self.acq_label.setText("")        # no acquisition line of the last sweep (DS25-5)
        self.export_btn.setEnabled(False)
        self.hr_ref_btn.setEnabled(False)
        self.worker = hr.HeadroomWorker(cfg)
        self.worker.result.connect(self._on_hr_result)
        self.worker.status.connect(self.status.setText)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def _on_hr_result(self, snap):
        if snap.get("run") != getattr(self, "_hr_run", None):
            return
        self.hr_last = snap
        self.hr_page.show_result(snap)

    def _store_hr_ref(self):
        if self.hr_last is not None:
            self.hr_ref = self.hr_last
            self.hr_page.set_ref(self.hr_ref)
            self.hr_clear_ref_btn.setEnabled(True)

    def _clear_hr_ref(self):
        self.hr_ref = None
        self.hr_page.set_ref(None)
        self.hr_clear_ref_btn.setEnabled(False)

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
        for w in (self.freqs, self.channel, self.p_start, self.ppd, self.n_harm, self.n_avg,
                  self.bandwidth, self.simulate, self.mode, self.hr_freq, self.hr_thd,
                  self.hr_lengths):
            w.setEnabled(not running)
        self.hr_ref_btn.setEnabled(not running and self.hr_last is not None)
        self.sag.set_running(running)
        if self.mode.currentIndex() == SAG:
            self.channel.setEnabled(False)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        title = ("THD vs power sweep failed" if isinstance(self.worker, PowerSweepWorker)
                 else "B+ sag failed" if self.sag.is_worker(self.worker)
                 else "Dynamic headroom failed")
        QMessageBox.critical(self, title, msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        mode = (SWEEP if isinstance(self.worker, PowerSweepWorker)
                else SAG if self.sag.is_worker(self.worker) else HEADROOM)
        self.export_btn.setEnabled(self._have_result(mode)
                                   and self.mode.currentIndex() == mode)
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")

    # ------------------------------------------------------------------ results
    def _clear(self):
        for c in self.curves.values():
            self.plot.removeItem(c)
        self.curves = {}
        self._redraw_gain()
        self.table.setRowCount(0)
        self.summary.setRowCount(0)
        self.export_btn.setEnabled(False)
        self.acq_label.setText("")        # no acquisition line of the previous sweep (FFT6-3)
        self._update_key([])              # and no old frequency key

    def _on_point(self, p):
        self.points.append(p)
        self._add_rows(p)
        self._redraw()
        self._fill_summary()

    def _add_rows(self, p):
        for ch in p["chs"]:
            h = p["h"][ch]
            h2, h3 = h.get(2, float("nan")), h.get(3, float("nan"))
            ratio = 20 * math.log10(h2 / h3) if h2 > 0 and h3 > 0 else float("nan")
            # '–' for a value there is none of, '<' for a THD under the noise (an upper
            # limit, hollow on the THD vs frequency plot): cells read "nan" (FFT10-4)
            lim = bool(p.get("thd_limit", [0, 0])[ch])
            cells = [fmt_freq(p["freq"]), f"CH{ch + 1}", f"{p['vin']:.4g}", f"{p['v1'][ch]:.4g}",
                     fmt_w(p["power"][ch]), fmt_pct(p["thd"][ch], lim, ""),
                     fmt_pct(p["thdn"][ch], unit=""),
                     fmt_pct(h2, unit=""), fmt_pct(h3, unit=""),
                     "–" if ratio != ratio else f"{ratio:+.1f}",
                     f"±{p['range'][ch]:g} V" + (" ⚠" if p["clip"][ch] else "")]
            r = self.table.rowCount()
            self.table.insertRow(r)
            for j, text in enumerate(cells):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if j == 1:
                    it.setForeground(QColor(theme_color(CH_COLORS[ch])))
                self.table.setItem(r, j, it)
        self.table.scrollToBottom()

    def _fill_summary(self):
        rows = []
        for f in sorted({p["freq"] for p in self.points}, reverse=True):
            pts = [p for p in self.points if p["freq"] == f]
            for ch in pts[0]["chs"]:
                vals = []
                for lvl in THD_MARKS:
                    pw = power_at_thd(pts, ch, lvl)
                    # "< start" only when no point lies below the level: it also stood where
                    # the output fell as THD passed the level (review DS19-3), and where there
                    # was no THD at all (review DPF3-1)
                    top = power_below_thd(pts, ch, lvl)
                    vals.append(fmt_w(pw) if pw else "–" if not thd_points(pts, ch) else
                                "< start" if power_below_start(pts, ch, lvl) else
                                "noise" if thd_unresolved(pts, ch, lvl) else
                                f"> {fmt_w(top)}" if top else "clipped")
                comp = compression.Compression(pts, ch)
                vals += [comp.text(mark, fmt_w) for mark in COMP_COLUMNS]
                rows.append((fmt_freq(f), ch, vals))
        self.summary.setRowCount(len(rows))
        for i, (f, ch, vals) in enumerate(rows):
            for j, text in enumerate([f, f"CH{ch + 1}"] + vals):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if j == 1:
                    it.setForeground(QColor(theme_color(CH_COLORS[ch])))
                if text == compression.NOT_FLAT:
                    it.setToolTip(
                        "The gain already changes by more than "
                        f"{compression.REF_FLAT_DB:g} dB at the lowest levels, so there is no\n"
                        "small-signal gain to compare with. Lower the start power. If that does\n"
                        "not help, look for hum at the test frequency or a cold bias.")
                self.summary.setItem(i, j, it)

    def _redraw(self, *_):
        freqs = sorted({p["freq"] for p in self.points}, reverse=True)
        wanted = set()
        for fi, f in enumerate(freqs):
            pts = [p for p in self.points if p["freq"] == f]
            for ch in pts[0]["chs"]:
                for key, name, style in QUANTITIES:
                    if not self.show_q[key].isChecked():
                        continue
                    xs, ys = [], []
                    for p in pts:
                        v = p[key][ch] if key in ("thd", "thdn") else p["h"][ch].get(
                            int(key[1]), float("nan"))
                        if p["power"][ch] > 0 and v > 0:
                            xs.append(p["power"][ch])
                            ys.append(v)
                    k = (f, ch, key)
                    wanted.add(k)
                    sym = SYMBOLS[fi % len(SYMBOLS)]
                    if k not in self.curves:
                        col = CH_COLORS[ch]
                        c = self.plot.plot(
                            pen=pg.mkPen(col, width=2 if key == "thd" else 1, style=style),
                            symbol=sym, symbolSize=6 if key == "thd" else 4,
                            symbolBrush=col, symbolPen=None)
                        self.curves[k] = c
                    elif self.curves[k].opts["symbol"] != sym:
                        # fi is the place among the frequencies high to low, as in the key: a
                        # higher frequency measured later moves this one down a place, so the
                        # symbol fixed at creation no longer matched the key (review DPF3-5)
                        self.curves[k].setSymbol(sym)
                    self.curves[k].setData(xs, ys)
        for k in [k for k in self.curves if k not in wanted]:
            self.plot.removeItem(self.curves[k])
            del self.curves[k]
        self._redraw_gain()
        self._update_key(freqs)

    def _redraw_gain(self):
        """The gain against its small-signal value: one curve per frequency and channel."""
        wanted, x0 = set(), None
        for fi, f in enumerate(sorted({p["freq"] for p in self.points}, reverse=True)):
            pts = [p for p in self.points if p["freq"] == f]
            for ch in pts[0]["chs"]:
                comp = compression.Compression(pts, ch)
                if comp.state == compression.FEW:
                    continue
                k, col = (f, ch), CH_COLORS[ch]
                wanted.add(k)
                if k not in self.gain_curves:
                    self.gain_curves[k] = self.gain_plot.plot(symbolSize=6, symbolBrush=col,
                                                              symbolPen=None)
                c = self.gain_curves[k]
                c.setSymbol(SYMBOLS[fi % len(SYMBOLS)])          # as in the plot above
                c.setPen(pg.mkPen(col, width=2, style=Qt.SolidLine
                                  if comp.state == compression.OK else Qt.DashLine))
                c.setData([r[2] for r in comp.rows], [r[4] for r in comp.rows])
                x0 = comp.rows[0][2]
        for k in [k for k in self.gain_curves if k not in wanted]:
            self.gain_plot.removeItem(self.gain_curves.pop(k))
        self.gain_span.setData(*(([x0, x0], [0.2, -1.2]) if x0 else ([], [])))

    def _update_key(self, freqs=None):
        """Text key instead of a legend: colour = channel, symbol = frequency, line = quantity."""
        freqs = freqs if freqs is not None else sorted({p["freq"] for p in self.points},
                                                       reverse=True)
        sym = {"o": "●", "s": "■", "t": "▼", "d": "◆", "+": "+"}
        col = [theme_color(c) for c in CH_COLORS]
        parts = [f'<span style="color:{col[0]}">CH1</span> / '
                 f'<span style="color:{col[1]}">CH2</span>']
        if freqs:
            parts.append(" ".join(f"{sym[SYMBOLS[i % len(SYMBOLS)]]} {fmt_freq(f)}"
                                  for i, f in enumerate(freqs)))
        parts.append("THD ━ (thick), THD+N ╌, H2 ┈, H3 ─·")
        self.key_label.setText("<br>".join(parts))

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "key_label"):
            self._update_key()
        if e.type() == QEvent.PaletteChange and hasattr(self, "sag"):
            self.sag.page.redraw()
        if e.type() == QEvent.PaletteChange and self.points:
            self.table.setRowCount(0)
            for p in self.points:
                self._add_rows(p)
            self._fill_summary()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        if self.mode.currentIndex() == HEADROOM:
            self._export_headroom()
            return
        if self.mode.currentIndex() == SAG:
            self.sag.export_csv()
            return
        if not self.points:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, "Export THD vs power", os.path.join(settings_store.default_folder(),
                                                      "thd_vs_power.csv"), "CSV (*.csv)")
        if not path:
            return
        c = self.cfg
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), c.simulate))
                w.writerow(["# THD vs power", time.strftime("%Y-%m-%d %H:%M:%S"),
                            f"load {c.load:g} ohm", f"harmonics H2-H{c.n_harm}",
                            f"THD+N band high {c.bandwidth:g} Hz",
                            "gain from the generator setting"])
                w.writerow(["freq_hz", "channel", "gen_vrms", "out_vrms", "power_w", "thd_pct",
                            "thdn_pct"] + [f"h{k}_pct" for k in range(2, 6)]
                           + ["clipped", "thd_upper_limit", "thdn_band_hz", "gain_db",
                              "gain_change_db"])
                freqs = sorted({p["freq"] for p in self.points}, reverse=True)
                comp = {(f, ch): compression.Compression(
                            [p for p in self.points if p["freq"] == f], ch)
                        for f in freqs for ch in (0, 1)}
                gains = {(id(r[0]), ch): r[3:] for (_, ch), cm in comp.items() for r in cm.rows}
                for p in self.points:
                    for ch in p["chs"]:
                        # thdn_band_hz: the band THD+N was measured over; below the header's
                        # setting where the record was too short for fs >= 2 x band (DPF3-3)
                        band = p.get("f_high", [None, None])[ch]
                        w.writerow([p["freq"], ch + 1, p["vin"], p["v1"][ch], p["power"][ch],
                                    p["thd"][ch], p["thdn"][ch]]
                                   + [p["h"][ch].get(k, "") for k in range(2, 6)]
                                   + ["yes" if p["clip"][ch] else "no",
                                      "yes" if p.get("thd_limit", [0, 0])[ch] else "no",
                                      "" if band is None or band != band else f"{band:.0f}"]
                                   + ["" if g != g else f"{g:.4f}"
                                      for g in gains.get((id(p), ch), (NAN, NAN))])
                w.writerow([])
                w.writerow(["freq_hz", "channel"] + [f"power_at_{lvl:g}pct_w" for lvl in THD_MARKS]
                           + ["small_signal_gain_db", "gain_reference"]
                           + [f"power_at_{mark:g}db_compression_w" for mark in compression.MARKS]
                           + ["gen_vrms_at_1db_compression", "thd_pct_at_1db_compression"])
                for f in freqs:
                    pts = [p for p in self.points if p["freq"] == f]
                    for ch in pts[0]["chs"]:
                        cm = comp[f, ch]
                        hits = [cm.at(mark) or {} for mark in compression.MARKS]
                        p1 = cm.at(1.0) or {}
                        w.writerow([f, ch + 1]
                                   + [power_at_thd(pts, ch, lvl) or "" for lvl in THD_MARKS]
                                   + ["" if cm.gain_db is None else f"{cm.gain_db:.4f}", cm.state]
                                   + [h.get("power", "") for h in hits]
                                   + [p1.get("vin", ""), p1.get("thd") or ""])
        except OSError as e:
            QMessageBox.warning(self, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)

    def _export_headroom(self):
        import headroom as hr
        import settings_store
        snap = self.hr_last
        if not snap:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export dynamic headroom", os.path.join(settings_store.default_folder(),
                                                          "dynamic_headroom.csv"),
            "CSV (*.csv)")
        if not path:
            return
        summ, pts = hr.csv_rows(snap)
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), self.hr_cfg.simulate))
                w.writerow(["# Dynamic headroom (IHF tone burst)",
                            time.strftime("%Y-%m-%d %H:%M:%S"), f"load {snap['load']:g} ohm",
                            f"tone {snap['f']:.6g} Hz", f"clipping at {snap['thr']:g} % THD",
                            f"harmonics H2-H{snap.get('n_harm', 10)}",
                            "burst 20 ms / 480 ms at -20 dB; longer bursts at 10 % duty"])
                w.writerow(hr.CSV_SUMMARY)
                w.writerows(summ)
                w.writerow([])
                w.writerow(hr.CSV_POINTS)
                w.writerows(pts)
        except OSError as e:
            QMessageBox.warning(self, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
