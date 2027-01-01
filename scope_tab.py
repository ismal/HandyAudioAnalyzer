"""
Oscilloscope tab for the HS3 analyzer GUI.

Acquisition runs in a QThread (ScopeWorker) that owns the instrument for as
long as the scope runs. The GUI never calls libtiepie itself: it hands the
worker a new ScopeSettings object (under a lock) and the worker applies it
between captures. Scope and generator settings are applied separately, so
changing e.g. the generator frequency doesn't reconfigure the scope.

DeviceGuard is shared with the Bode tab so only one of them opens the HS3.
"""

import math
import threading
import time
import traceback
from dataclasses import dataclass, fields, replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from hs3_common import (CAPTURE_GRACE_S, GENERATOR_STUCK, HS3_FS_MAX, HS3_RECORD_MAX, OFFSET_MIN,
                        dc_coupling, driver_error, generator_off, hw_range, note_serial, probe_factors,
                        ramp_down, ramp_offset, real_limits)
from si_units import fmt_freq, fmt_rate, fmt_time, parse_freq, parse_time
from ref_slot import ChannelRefSlot
import theme


def _themed(c):
    """Colour as the active theme shows it (for setters the theme does not hook)."""
    try:
        import theme
        return theme.map_color(c)
    except Exception:
        return c

from plot_cursors import (CH_COLORS, CLICK_HINT, CursorSet, XCursor, YCursor,  # noqa: E402
                          fmt_dt, fmt_volt, info_label)
DEFAULT_RANGES = [0.2, 0.4, 0.8, 2.0, 4.0, 8.0, 20.0, 40.0, 80.0]
SPANS = [k * 10.0 ** e for e in range(-5, 1) for k in (1, 2, 5)]          # 10 µs … 5 s
RECORD_LENGTHS = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 131072]   # HS3 max 131 072
# the widest values the channel table can show (±80 V range, less than one period on screen,
# over range): its width is fixed to them
MEAS_WIDEST = dict(vpp=160.0, vrms=56.5685, mean=-80.0, freq=None, over=True, partial=True)
# the cursor readout beside that table never wraps, so it never needs more height: it takes
# the first of these forms whose widest text fits the width left (font size in px, separator)
READOUT_FORMS = ((13, " · "), (12, " · "), (11, " · "), (11, " "))
PRE_SAMPLE_RATIO = 0.5                       # trigger point mid-screen
AUTO_TIMEOUT_MIN = 0.1                       # s, Auto mode: free-run after this
MAX_FPS = 30
STUCK_RETRY = 1.0          # s between tries when the generator does not switch off

# Generator signal types: name -> libtiepie ST_* constant name and its bit in
# gen.signal_types (same values as libtiepie's ST_* constants, checked on the HS3).
WAVEFORMS = [("Sine", "ST_SINE", 1), ("Square", "ST_SQUARE", 4),
             ("Triangle", "ST_TRIANGLE", 2), ("DC", "ST_DC", 8), ("Noise", "ST_NOISE", 16)]
# lowest generator frequency the GUI offers: 1 Hz, as on the other tabs (the
# HS3's own reported minimum is used when it is higher)
GEN_FMIN = 1.0
GEN_DEFAULT_LIMITS = dict(freq_min=GEN_FMIN, freq_max=2e6, amp_min=0.0, amp_max=12.0,
                          offset_min=-12.0, offset_max=12.0)


def fmt_gen_freq(f, digits=9):
    """A generator frequency as fmt_freq writes it, but with up to `digits` significant
    digits (trailing zeros dropped): the Frequency field is parsed back for the generator,
    and fmt_freq's 4 digits made 10001 Hz into 10 kHz, 12345 Hz into 12.35 kHz
    (review BOD10-7)."""
    for div, unit in ((1e6, "MHz"), (1e3, "kHz")):
        if f >= div * 0.999999:
            return f"{f / div:.{digits}g} {unit}"
    return f"{f:.{digits}g} Hz"


# Simulated HS3 limits (12/14/16 bit), as read from the HS3-10 with both channels on
SIM_SR_MAX = dict(HS3_FS_MAX)
SIM_RL_MAX = HS3_RECORD_MAX


# --------------------------------------------------------------------------- #
# Shared instrument guard
# --------------------------------------------------------------------------- #
class DeviceGuard:
    """Who currently holds the HS3 (None = free). Owned by MainWindow and
    shared by the tabs; only hardware use takes it, simulations don't."""

    def __init__(self):
        self._lock = threading.Lock()
        self._owner = None

    def acquire(self, owner):
        with self._lock:
            if self._owner in (None, owner):
                self._owner = owner
                return True
            return False

    try_acquire = acquire        # name used by the THD and Distortion tabs

    def release(self, owner):
        with self._lock:
            if self._owner == owner:
                self._owner = None

    @property
    def owner(self):
        return self._owner


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ScopeSettings:
    simulate: bool = False
    enabled: tuple = (True, True)
    ranges: tuple = (8.0, 8.0)
    ac: tuple = (False, False)
    span: float = 5e-3                 # s, total time on screen
    record_length: int = 10000
    resolution: int = 12
    trig_source: object = 0            # 0 = CH1, 1 = CH2, None = free run
    trig_rising: bool = True
    trig_level: float = 0.0            # V
    trig_auto: bool = True
    gen_on: bool = False
    gen_wave: str = "Sine"
    gen_freq: float = 1e3
    gen_amp: float = 1.0               # V peak
    gen_offset: float = 0.0
    # generator limit in V peak; gen_amp and gen_offset keep to it already. In neither key
    # below: it only matters while the offset is still ramping to them (review SH19-2)
    gen_limit: float = math.inf

    _GEN = ("gen_on", "gen_wave", "gen_freq", "gen_amp", "gen_offset")

    def scope_key(self):
        return tuple(getattr(self, f.name) for f in fields(self)
                     if f.name not in self._GEN and f.name != "gen_limit")

    def gen_key(self):
        return tuple(getattr(self, n) for n in self._GEN)


# --------------------------------------------------------------------------- #
# Signal analysis
# --------------------------------------------------------------------------- #
def schmitt_rising(x, lo, hi):
    """Indices k where x reaches >= hi after having been below lo."""
    s = np.zeros(len(x), np.int8)
    s[x >= hi] = 1
    s[x < lo] = -1
    idx = np.where(s != 0, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    st = s[idx]                                         # forward-filled state
    return np.flatnonzero((st[1:] == 1) & (st[:-1] == -1)) + 1


HYSTERESIS = 0.2          # crossing hysteresis, fraction of the peak (half the swing)
MIN_SWING_LSB = 4         # below this peak (in LSB) the trace counts as flat
PERIOD_SPREAD_MAX = 0.05  # periods more irregular than this (std / mean): no frequency


def rising_crossings(a, h, h_lo=None):
    """Interpolated (fractional) sample indices where `a` rises through 0, with
    hysteresis: a crossing counts only once `a` reaches +h after having been
    below -h_lo (default -h), so noise and ripple near 0 don't add false crossings.
    The time is that of the last 0 crossing before the +h point (linear interpolation)."""
    a = np.asarray(a, dtype=np.float64)
    k = schmitt_rising(a, -(h if h_lo is None else h_lo), h)
    if not len(k):
        return np.zeros(0)
    last_le = np.where(a <= 0, np.arange(len(a)), -1)
    np.maximum.accumulate(last_le, out=last_le)
    j = last_le[k - 1]
    j = j[(j >= 0) & (j + 1 < len(a))]
    denom = a[j + 1] - a[j]                       # > 0: a[j] <= 0 < a[j + 1]
    return j + np.where(denom != 0, -a[j] / np.where(denom != 0, denom, 1), 0)


def edge_crossings(x, lsb):
    """(rising, falling) fractional crossing indices of the mean level, with a
    hysteresis of HYSTERESIS x the peak; None if the trace is flat (peak below
    MIN_SWING_LSB) or too short."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 8:
        return None
    a = x - x.mean()
    pk = (a.max() - a.min()) / 2
    if pk < MIN_SWING_LSB * lsb:
        return None
    # each threshold a fraction of that side's own swing from the mean, so a pulse train
    # with a small duty cycle (mean close to the low level) still crosses both
    h_hi, h_lo = HYSTERESIS * a.max(), HYSTERESIS * -a.min()
    return rising_crossings(a, h_hi, h_lo), rising_crossings(-a, h_lo, h_hi)


def _lsq_period(tc):
    """Period (in samples) as the least-squares slope of crossing time against
    crossing number, over all crossings; None if fewer than two."""
    if len(tc) < 2:
        return None
    k = np.arange(len(tc), dtype=np.float64)
    k -= k.mean()
    return float(np.dot(k, tc - tc.mean()) / np.dot(k, k))


def period_from_crossings(rising, falling):
    """Period in samples, or None if there is no clear periodic signal (fewer
    than 2 full periods, or irregular periods).

    Least-squares fit over all rising crossings, and over all falling crossings
    when there are enough, averaged: a slow ripple or drift on the signal delays
    the rising crossings while it advances the falling ones (and the other way
    round), so the average cancels most of its effect on the period. With fewer
    than 3 rising crossings the falling ones are used on their own."""
    if (rising is None or len(rising) < 3) and falling is not None and len(falling) >= 3:
        rising, falling = falling, None
    if rising is None or len(rising) < 3:
        return None
    d = np.diff(rising)
    if d.mean() <= 0 or d.std() > PERIOD_SPREAD_MAX * d.mean():
        return None
    t = _lsq_period(rising)
    if falling is not None and len(falling) >= 3:
        df = np.diff(falling)
        tf = _lsq_period(falling)
        if df.std() <= PERIOD_SPREAD_MAX * df.mean() and abs(tf - t) <= PERIOD_SPREAD_MAX * t:
            t = (t + tf) / 2
    return t


def measure_frequency(x, fs, lsb):
    """Frequency from the interpolated mean-level crossings (see
    period_from_crossings); None if there is no clear periodic signal (fewer
    than 2 full periods, signal too small, or irregular periods)."""
    c = edge_crossings(x, lsb)
    if c is None:
        return None
    t = period_from_crossings(*c)
    return None if t is None or t <= 0 else fs / t


def whole_period_window(rising):
    """Sample slice [i0, i1) from the first to the last rising crossing, i.e. a
    whole number of periods; None if there isn't one full period."""
    if rising is None or len(rising) < 2:
        return None
    i0, i1 = int(round(rising[0])), int(round(rising[-1]))
    return (i0, i1) if i1 - i0 >= 2 else None


def measure(x, fs, rng, bits):
    """Readout values for one trace.

    vrms (AC) and mean (DC) are taken over whole periods, between the first and
    the last rising crossing, so a few periods on screen don't bias them. A trace
    that swings but holds less than one full period gets them over the whole
    trace with partial=True (they then depend on where the trace starts); a flat
    trace (DC) or one without a period (noise) gets the whole trace, partial=False."""
    x = np.asarray(x, dtype=np.float64)
    lsb = 2 * rng / 2 ** bits
    c = edge_crossings(x, lsb)
    rising, falling = c if c is not None else (None, None)
    # whole periods between rising crossings, or between falling ones (a record that
    # starts on a rising edge misses its first rising crossing)
    win = whole_period_window(rising) or whole_period_window(falling)
    seg = x[win[0]:win[1]] if win else x
    t = period_from_crossings(rising, falling)
    return dict(vpp=float(np.ptp(x)), vrms=float(seg.std()), mean=float(seg.mean()),
                freq=fs / t if t else None,
                partial=bool(c is not None and win is None),
                over=bool(np.max(np.abs(x)) >= 0.995 * rng))


def wave(kind, f, amp, offset, t, rng):
    if kind == "DC":
        return np.full(len(t), float(offset))
    if kind == "Noise":
        return offset + amp * np.clip(rng.normal(0, 1 / 3, len(t)), -1, 1)
    ph = 2 * np.pi * f * t
    if kind == "Square":
        y = np.where(np.sin(ph) >= 0, 1.0, -1.0)
    elif kind == "Triangle":
        y = 2 / np.pi * np.arcsin(np.sin(ph))
    else:
        y = np.sin(ph)
    return offset + amp * y


# --------------------------------------------------------------------------- #
# Backends: both have open() -> info, configure(s) -> cfg, set_generator(s) -> gen,
# capture(abort) -> frame dict or None, close().
# --------------------------------------------------------------------------- #
class SimScope:
    """Simulated HS3: generator output goes to CH1 directly and to CH2 through
    a 10 kHz RC low-pass, so the two traces are distinguishable."""

    FC = 10e3
    NOISE = 2e-3      # V rms

    def __init__(self):
        self.rng = np.random.default_rng()
        self.s = ScopeSettings()
        self.fs, self.n = 1e6, 1000
        self.gen = None

    def open(self):
        return dict(name="Simulated HS3", ranges=list(DEFAULT_RANGES), resolutions=[12, 14, 16],
                    waveforms=[w[0] for w in WAVEFORMS], ac=True, **GEN_DEFAULT_LIMITS)

    def configure(self, s):
        self.s = s
        fs = min(s.record_length / s.span, SIM_SR_MAX[s.resolution])
        self.fs = fs
        self.n = int(min(max(round(s.span * fs), 16), SIM_RL_MAX))
        return dict(fs=fs, n=self.n, ranges=list(s.ranges), resolution=s.resolution,
                    sr_max=SIM_SR_MAX[s.resolution], rl_max=SIM_RL_MAX)

    def set_generator(self, s):
        if not s.gen_on:
            self.gen = None
            return dict(on=False)
        self.gen = (s.gen_wave, s.gen_freq, s.gen_amp, s.gen_offset)
        return dict(on=True, wave=s.gen_wave, freq=s.gen_freq, amp=s.gen_amp, offset=s.gen_offset)

    def _sleep(self, dt, abort):
        end = time.monotonic() + dt
        while time.monotonic() < end:
            if abort():
                return False
            time.sleep(min(0.01, max(0.0, end - time.monotonic())))
        return True

    def capture(self, abort):
        s, fs, n = self.s, self.fs, self.n
        if not self._sleep(max(0.01, min(n / fs, 1.0)), abort):   # "acquisition time"
            return None
        guard = min(int(5 / (2 * np.pi * self.FC) * fs) + 2, n)   # RC start-up, discarded
        m = 2 * n + guard
        t = self.rng.uniform(0, 1) + np.arange(m) / fs             # random phase
        if self.gen:
            g = wave(*self.gen, t, self.rng)
        else:
            g = np.zeros(m)
        spec = np.fft.rfft(g)
        spec *= 1 / (1 + 1j * np.fft.rfftfreq(m, 1 / fs) / self.FC)
        sigs = [g, np.fft.irfft(spec, m)]
        proc = []
        for ch in range(2):
            r = s.ranges[ch]
            x = sigs[ch] - (sigs[ch][guard:].mean() if s.ac[ch] else 0)
            x = x + self.rng.normal(0, self.NOISE, m)
            q = 2 * r / 2 ** s.resolution
            proc.append(np.clip(np.round(x / q) * q, -r, r))

        mode = "free"
        start, trig_idx = guard, n // 2
        if s.trig_source is not None:
            pre = int(round(PRE_SAMPLE_RATIO * n))
            x = proc[s.trig_source]
            r = s.ranges[s.trig_source]
            h = max(0.01 * 2 * r, 3 * 2 * r / 2 ** s.resolution)
            L = s.trig_level
            k = schmitt_rising(x, L - h, L) if s.trig_rising else schmitt_rising(-x, -L - h, -L)
            k = k[(k >= guard + pre) & (k - pre + n <= m)]
            if len(k):
                start, trig_idx, mode = k[0] - pre, pre, "trig"
            elif s.trig_auto:
                trig_idx, mode = pre, "auto"
                self._sleep(AUTO_TIMEOUT_MIN, abort)
            else:
                self._sleep(0.05, abort)                     # Normal: keep waiting
                return None
        ys = [p[start:start + n].astype(np.float32) for p in proc]
        return dict(fs=fs, n=n, trig_idx=trig_idx, mode=mode,
                    ys=[ys[i] if s.enabled[i] else None for i in range(2)])

    def close(self):
        self.gen = None


class HwScope:
    """The real HS3 via libtiepie."""

    # set by the worker: true once Stop is asked for or newer generator settings or a lower
    # limit wait, so an offset ramp ends at once. The close ramps down from there (review
    # BOD10-2), the newer settings go on from there (review SH19-2)
    stop_requested = None
    unfinished = False             # set_generator ended early: its settings are not reached

    def __init__(self):
        import libtiepie
        self.lt = libtiepie
        self.scp = self.gen = None
        self.serial = None
        self.s = None
        self.pre_ratio = 0.0
        self.trig_on = False
        self.k = (1.0, 1.0)            # probe factors: ranges and data in V at the tip

    def open(self):
        lt = self.lt
        lt.device_list.update()
        for item in lt.device_list:
            if item.can_open(lt.DEVICETYPE_OSCILLOSCOPE) and \
               item.can_open(lt.DEVICETYPE_GENERATOR):
                self.serial = item.serial_number      # first: close() frees the device by it
                self.scp = item.open_oscilloscope()
                self.gen = item.open_generator()
                note_serial(self.gen, self.serial)
                name = f"{item.name} (serial {item.serial_number})"
                break
        else:
            raise RuntimeError("No TiePie instrument with scope + generator found.\n"
                               "Is the HS3 plugged in? Another program may also be using it.")
        scp, gen = self.scp, self.gen
        scp.measure_mode = lt.MM_BLOCK
        ch = scp.channels[0]
        types = gen.signal_types
        return dict(
            name=name, ranges=sorted(float(r) for r in ch.ranges),
            resolutions=[int(r) for r in scp.resolutions if r >= 12],
            waveforms=[w for w, _st, bit in WAVEFORMS if types & bit],
            ac=bool(ch.couplings & lt.CK_ACV),
            freq_min=gen.frequency_min, freq_max=gen.frequency_max,
            amp_min=gen.amplitude_min, amp_max=gen.amplitude_max,
            offset_min=gen.offset_min, offset_max=gen.offset_max)

    def configure(self, s):
        lt, scp = self.lt, self.scp
        if scp.resolution != s.resolution:
            scp.resolution = s.resolution
        # read here, not at open: the tab's range lists follow the Amplifier tab at once
        self.k = k = probe_factors()
        ranges = []
        for i, ch in enumerate(scp.channels):
            # the trigger source must be enabled even if its trace isn't shown
            ch.enabled = bool(s.enabled[i] or s.trig_source == i)
            ch.range = hw_range(ch.ranges, s.ranges[i], k[i])
            ch.coupling = lt.CK_ACV if s.ac[i] else lt.CK_DCV
            ch.trigger.enabled = False
            ranges.append(ch.range * k[i])
        sr_max, rl_max = real_limits(scp)        # the driver's own maxima are 2x too high
        scp.sample_rate = min(s.record_length / s.span, sr_max)
        fs = scp.sample_rate
        n = int(min(max(round(s.span * fs), 16), rl_max))   # samples shown on screen

        self.trig_on = s.trig_source is not None
        # The HS3 can't wait for its pre-samples to fill (no presamples_valid), so a
        # trigger often arrives early and part of the left half of the screen is
        # missing. When triggered, record twice the screen with the trigger at 1/4;
        # if the pre-samples are incomplete, capture() re-finds the same edge
        # further into the record in software (see _window).
        self.double = self.trig_on and 2 * n <= rl_max and n / fs <= 0.2
        scp.record_length = 2 * n if self.double else n
        self.n_hw = scp.record_length
        self.n = n = self.n_hw // 2 if self.double else self.n_hw
        if self.trig_on:
            self.pre_ratio = (n // 2) / self.n_hw
            scp.pre_sample_ratio = self.pre_ratio
            ch = scp.channels[s.trig_source]
            tr = ch.trigger
            tr.kind = lt.TK_RISINGEDGE if s.trig_rising else lt.TK_FALLINGEDGE
            r = ch.range * k[s.trig_source]                # V at the tip
            tr.levels[0] = float(np.clip((s.trig_level / r + 1) / 2, 0, 1))   # 0..1 of range
            # hysteresis is a fraction of the full scale (2 × range); the 0.05
            # default (0.8 V on ±8 V) misses e.g. a falling edge at 0.5 V on a 1 V sine
            tr.hystereses[0] = 0.01
            self.hyst_v = 0.01 * 2 * r
            self.trig_ch, self.range_v = s.trig_source, r
            tr.enabled = True
            scp.trigger.timeout = max(AUTO_TIMEOUT_MIN, 2 * self.n_hw / fs) if s.trig_auto \
                else lt.TO_INFINITY
        else:
            self.pre_ratio = 0.0
            scp.pre_sample_ratio = 0
            scp.trigger.timeout = 0                     # no trigger: start immediately
        self.s = s
        return dict(fs=fs, n=n, ranges=ranges, resolution=scp.resolution,
                    sr_max=sr_max, rl_max=rl_max)

    def _window(self, d, timeout):
        """Pick the n samples to show from the record and the trigger index in them."""
        n, half, s = self.n, self.n // 2, self.s
        L = d.shape[1]
        hw = L - (self.n_hw - int(round(self.pre_ratio * self.n_hw)))   # hw trigger index
        if hw < half and not timeout and self.double:
            x = d[self.trig_ch]
            L_, h = s.trig_level, self.hyst_v
            k = schmitt_rising(x, L_ - h, L_) if s.trig_rising else schmitt_rising(-x, -L_ - h, -L_)
            k = k[(k >= half) & (k + n - half <= L)]
            if len(k):
                hw = int(k[0])
        start = max(hw - half, 0)
        return d[:, start:start + n], hw - start

    def set_generator(self, s):
        lt, gen = self.lt, self.gen
        ramping, self.unfinished = self.unfinished, False
        if not s.gen_on:
            return dict(on=False) if generator_off(gen) else dict(on=False, stuck=True)
        st = getattr(lt, dict((w, c) for w, c, _ in WAVEFORMS)[s.gen_wave])
        if gen.signal_type != st:
            if gen.is_running:
                # type change: stop, set, restart; ramped down first (amplitude and offset),
                # as when switching off, so the stop is no click or DC step into the
                # amplifier (reviews BOD9-8, BOD10-2)
                ramp_down(gen)
                gen.stop()
                if self.stop_requested is not None and self.stop_requested():
                    # Stop or newer settings came meanwhile: no restart at the old level,
                    # which may be above a lowered limit (review SH19-2)
                    self.unfinished = True
                    return dict(on=False)
            gen.signal_type = st
        # (noise reports has_frequency but frequency_max = 0 on the HS3: leave it alone)
        if gen.has_frequency and s.gen_wave not in ("DC", "Noise"):
            gen.frequency = min(max(s.gen_freq, gen.frequency_min), gen.frequency_max)
        amp = min(max(s.gen_amp, gen.amplitude_min), gen.amplitude_max) \
            if gen.has_amplitude else None
        off = min(max(s.gen_offset, gen.offset_min), gen.offset_max) if gen.has_offset else None
        # a generator that starts now (switched on, or restarted after a type change) starts
        # at 0 V offset and the offset is ramped up after the start, like the switch-off:
        # no DC step of up to 12 V into the amplifier (review BOD10-2)
        ramp_to = None
        if off is not None and abs(off) >= OFFSET_MIN and not gen.is_running:
            ramp_to, off = off, 0.0
        elif off is not None and ramping and gen.is_running:
            # these settings cut a ramp-up short: the offset goes on from the level it has,
            # also without a step. Only what a lowered limit no longer allows goes at once
            # (review SH19-2)
            cap = s.gen_limit if s.gen_wave == "DC" else max(0.0, s.gen_limit - (amp or 0.0))
            ramp_to, off = off, min(max(gen.offset, -cap), cap)
        # on a running output, write the offset first when it shrinks or the amplitude
        # rises, so amplitude + |offset| never passes the limit in between (review BOD8-2)
        offset_first = False
        if amp is not None and off is not None and gen.is_running:
            try:
                offset_first = abs(off) < abs(gen.offset) or amp > gen.amplitude
            except Exception:
                offset_first = True
        if gen.is_running and self.stop_requested is not None and self.stop_requested():
            # the same for a running generator: it goes on as it is, not first up to a level
            # that may be above a limit lowered meanwhile (review R27-01)
            self.unfinished = True
            return self._gen_state(s)
        if offset_first:
            gen.offset = off
        if amp is not None:
            gen.amplitude = amp
        if off is not None and not offset_first:
            gen.offset = off
        if not gen.is_running and self.stop_requested is not None and self.stop_requested():
            # Stop, other settings or a lower limit came while these were written: no start
            # at a level that may be above it (review R26-01)
            self.unfinished = True
            return dict(on=False)
        gen.output_enable = True
        if not gen.is_running:
            gen.start()
        if ramp_to is not None:
            self.unfinished = not ramp_offset(gen, ramp_to, should_stop=self.stop_requested)
        return self._gen_state(s)

    def _gen_state(self, s):
        """What the running generator puts out, read back."""
        gen = self.gen
        return dict(on=True, wave=s.gen_wave,
                    freq=gen.frequency if gen.has_frequency else None,
                    amp=gen.amplitude if gen.has_amplitude else None,
                    offset=gen.offset if gen.has_offset else None)

    def _halt(self):
        """Stop a running measurement. stop() right after start() can fail on the
        HS3 (UnsuccessfulError) while the measurement keeps running, so retry."""
        scp = self.scp
        for _ in range(100):
            try:
                if not scp.is_running:
                    return
                scp.stop()
            except Exception:
                pass
            time.sleep(0.005)

    def capture(self, abort):
        scp = self.scp
        if scp.is_running:
            self._halt()
        # free running and Auto: the record, the wait for a trigger and the driver's time; past
        # that the HS3 has stopped answering, with the generator still on (review R24-12, as
        # bode_hs3's acquire). In Normal mode the trigger may come at any time
        deadline = math.inf
        if not self.trig_on or self.s.trig_auto:
            wait_s = float(scp.trigger.timeout) if self.trig_on else 0.0
            deadline = (time.monotonic() + self.n_hw / max(scp.sample_rate, 1e-9)
                        + max(wait_s, 0.0) + CAPTURE_GRACE_S)
        scp.start()
        while not scp.is_data_ready:
            if abort():
                self._halt()
                return None
            if time.monotonic() > deadline:
                self._halt()
                raise RuntimeError(
                    f"The HS3 delivered no data {CAPTURE_GRACE_S:g} s after the end of the "
                    "record: stopped. Start again; if it persists, unplug and reconnect the "
                    "HS3.")
            time.sleep(0.002)
        timeout = self.trig_on and scp.is_timeout_triggered
        d = scp.get_data_numpy()
        if self.k != (1.0, 1.0):
            d = d * np.asarray(self.k, dtype=d.dtype)[:d.shape[0], None]
        if self.trig_on:
            # get_data drops pre-samples that weren't recorded; the trigger is
            # always `post` samples before the end of the record
            d, trig_idx = self._window(d, timeout)
            mode = "auto" if timeout else "trig"
        else:
            trig_idx, mode = self.n // 2, "free"
        s = self.s
        return dict(fs=scp.sample_rate, n=self.n, trig_idx=trig_idx, mode=mode,
                    ys=[d[i] if s.enabled[i] else None for i in range(2)])

    def close(self):
        """Returns False when the generator could not be switched off."""
        off = self.gen is None or generator_off(self.gen)
        try:
            if self.scp is not None:
                self._halt()
        except Exception:
            pass
        dc_coupling(self.scp)                           # (review SH25-1)
        self.scp = self.gen = None                      # drop handles -> device closed
        # libtiepie keeps a USB device claimed in its device list even after it
        # is closed, which hides it from other programs; remove it from the list
        # (the next open's device_list.update() finds it again).
        try:
            if self.serial is not None:
                self.lt.device_list.remove_device(self.serial)
        except Exception:
            pass
        return off


# --------------------------------------------------------------------------- #
# Acquisition worker
# --------------------------------------------------------------------------- #
class ScopeWorker(QThread):
    info = Signal(object)         # device capabilities after open
    configured = Signal(object)   # actual fs / record length / ranges
    gen_state = Signal(object)    # actual generator state
    frame = Signal(object)        # one capture
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, settings, single=False):
        super().__init__()
        self._lock = threading.Lock()
        self._settings, self._version = settings, 1
        self._stop = threading.Event()
        self._ack = threading.Event()
        self._ack.set()
        self.single = single

    def update_settings(self, s):
        with self._lock:
            self._settings = s
            self._version += 1

    @property
    def gen_limit(self):
        return self._settings.gen_limit

    @gen_limit.setter
    def gen_limit(self, v):
        """A new generator limit that the settings keep to already. Only an offset still on
        its way to them is ended by it, so it is no new version: a capture goes on
        (review SH19-2)."""
        with self._lock:
            self._settings = replace(self._settings, gen_limit=v)

    def stop(self):
        self._stop.set()

    def ack(self):
        """GUI has drawn the last frame; the next one may be sent."""
        self._ack.set()

    def run(self):
        dev = None
        try:
            with self._lock:
                s = self._settings
            self.status.emit("Opening instrument…")
            dev = SimScope() if s.simulate else HwScope()
            self.info.emit(dev.open())
            applied, scope_key, gen_key = 0, None, None
            stuck = 0               # the generator did not go off: when to try again
            last_emit = last_frame = time.monotonic()
            waiting = False
            no_trig_after = 0.5
            while not self._stop.is_set():
                with self._lock:
                    s, ver = self._settings, self._version
                if stuck and time.monotonic() > stuck:
                    applied = 0                     # try to switch the generator off again
                if ver != applied:
                    if s.scope_key() != scope_key:
                        cfg = dev.configure(s)
                        self.configured.emit(cfg)
                        scope_key = s.scope_key()
                        # a triggered capture of a long record lasts longer than 0.5 s:
                        # "Waiting for trigger…" only after 1.5 × the record time, so it
                        # does not flash up during every capture (review BOD10-3)
                        try:
                            no_trig_after = max(0.5, 1.5 * cfg["n"] / cfg["fs"] + 0.2)
                        except Exception:
                            no_trig_after = 0.5
                        # setting up the inputs takes a while: the generator follows the
                        # newest settings, and does not start after a Stop (review R26-01)
                        with self._lock:
                            newest, now = self._settings, self._version
                        if self._stop.is_set() or now != ver:
                            continue
                        s = newest                      # (a lower limit is no new version)
                    if s.gen_key() != gen_key:
                        # Stop (review BOD10-2) or other generator settings than these
                        # (generator off, a new offset) end an offset ramp. So does a lower
                        # limit alone: on the way down to an offset within it the output can
                        # still be above it (review SH19-2)
                        dev.stop_requested = lambda s=s: (
                            self._stop.is_set() or self._settings.gen_key() != s.gen_key()
                            or self._settings.gen_limit < s.gen_limit)
                        state = dev.set_generator(s)
                        stuck = time.monotonic() + STUCK_RETRY if state.get("stuck") else 0
                        self.gen_state.emit(state)
                        if getattr(dev, "unfinished", False):
                            # not at these settings: the next pass applies the newest ones,
                            # also when they are these again (review SH19-2). Before any
                            # capture: a lower limit alone would not end it. Not None: no
                            # wait below for a generator that runs already
                            gen_key = ()
                            continue
                        if s.gen_on and gen_key is None:
                            time.sleep(0.05)            # let the generator start up
                        # still on: the settings are not reached (external review, point 2)
                        gen_key = () if stuck else s.gen_key()
                    applied = ver
                    # the no-trigger check starts again from here: otherwise "Waiting
                    # for trigger…" never came back after a change in Normal mode, though
                    # still nothing triggered (review BOD10-3)
                    waiting, last_frame = False, time.monotonic()
                    self.status.emit("Running…")

                def abort(ver=ver, s=s):
                    nonlocal waiting
                    if not waiting and s.trig_source is not None and not s.trig_auto \
                            and time.monotonic() - last_frame > no_trig_after:
                        waiting = True
                        self.status.emit("Waiting for trigger…")
                    return (self._stop.is_set() or self._version != ver
                            or bool(stuck) and time.monotonic() > stuck)

                fr = dev.capture(abort)
                if fr is None:
                    abort()
                    continue
                fs = fr["fs"]
                cfg_r = s.ranges
                fr["meas"] = [None if y is None else measure(y, fs, cfg_r[i], s.resolution)
                              for i, y in enumerate(fr["ys"])]
                # throttle: wait until the GUI drew the last frame, and cap the rate
                while not self._ack.wait(0.01):
                    if self._stop.is_set():
                        break
                if self._stop.is_set():
                    break
                dt = time.monotonic() - last_emit
                if dt < 1 / MAX_FPS:
                    time.sleep(1 / MAX_FPS - dt)
                self._ack.clear()
                last_emit = last_frame = time.monotonic()
                waiting = False
                self.frame.emit(fr)
                if self.single:
                    break
        except Exception as e:                          # report to GUI instead of dying
            # a missing python-libtiepie / driver: the friendly text the other tabs show
            # instead of a raw "ImportError: ..." (review BOD9-8)
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
            traceback.print_exc()       # full trace on the console, last: it may fail (SH20-1)
        finally:
            if dev is not None:
                self.stuck = dev.close() is False


# --------------------------------------------------------------------------- #
# The tab
# --------------------------------------------------------------------------- #
def _fmt_range(r):
    return f"±{r:g} V"


class ValueSlider(QWidget):
    """A slider in 10 mV steps with a readout, e.g. generator offset (-12 … +12 V) or
    amplitude (0 … max). Same interface as a QDoubleSpinBox (value, setValue, setRange,
    valueChanged). Arrow keys: 10 mV; Page Up/Down: 1 V; double-click the readout: reset."""
    valueChanged = Signal(float)
    STEP = 0.01

    def __init__(self, lo=-12.0, hi=12.0, fmt="{:+.2f} V", reset=0.0, tick=4.0):
        super().__init__()
        self.fmt, self.reset = fmt, reset
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(100)
        self.slider.setTickPosition(QSlider.TicksBelow)
        self.slider.setTickInterval(int(round(tick / self.STEP)))
        self.readout = QLabel()
        self.readout.setMinimumWidth(70)
        self.readout.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.readout.setToolTip(f"Double-click: {fmt.format(reset)}")
        self.readout.mouseDoubleClickEvent = lambda e: self.setValue(self.reset)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.readout)
        self.setRange(lo, hi)
        self.slider.valueChanged.connect(self._moved)
        self._show()

    def _moved(self, _):
        self._show()
        self.valueChanged.emit(self.value())

    def _show(self):
        self.readout.setText(self.fmt.format(self.value()))

    def value(self):
        return round(self.slider.value() * self.STEP, 3)

    def setValue(self, v):
        self.slider.setValue(int(round(v / self.STEP)))
        self._show()

    def setRange(self, lo, hi):
        self.slider.setRange(int(round(lo / self.STEP)), int(round(hi / self.STEP)))
        self._show()

    def setToolTip(self, text):
        super().setToolTip(text)
        self.slider.setToolTip(text)

    def setKeyboardTracking(self, _):
        pass


OffsetSlider = ValueSlider        # name used before the amplitude slider existed


class _TimeOnlyAreaViewBox(pg.ViewBox):
    """Mouse inside the plot moves/zooms only the time axis; the left axis passes
    axis=1 and so still zooms/moves CH1's voltage axis. While a Y-cursor is armed,
    drag_hook takes a left-button drag in the plot (press: first line, release: second)."""

    drag_hook = None

    def wheelEvent(self, ev, axis=None):
        super().wheelEvent(ev, 0 if axis is None else axis)

    def mouseDragEvent(self, ev, axis=None):
        if (axis is None and self.drag_hook is not None and ev.button() == Qt.LeftButton
                and self.drag_hook(ev)):
            ev.accept()
            return
        super().mouseDragEvent(ev, 0 if axis is None else axis)


class AxisOnlyViewBox(pg.ViewBox):
    """The second view box of a two-axis plot (CH2 on the right axis). It lies on top
    of the main view, so it would take every mouse drag / wheel / click in the plot
    area. It only reacts to its own axis; elsewhere it passes the event on, so the
    main view (time axis) and its items (e.g. the CH1 trigger line) get it. Items in
    this view itself (the CH2 trigger line) still get their own events."""

    def mouseDragEvent(self, ev, axis=None):
        if axis is None:
            ev.ignore()
            return
        super().mouseDragEvent(ev, axis)

    def wheelEvent(self, ev, axis=None):
        if axis is None:
            ev.ignore()
            return
        super().wheelEvent(ev, axis)

    def mouseClickEvent(self, ev):
        ev.ignore()                     # context menu / clicks: the main view


class ScopeTab(QWidget):
    OWNER = "Oscilloscope"

    def __init__(self, guard=None):
        super().__init__()
        self.guard = guard if guard is not None else DeviceGuard()
        self.worker = None
        self.gen_limits = dict(GEN_DEFAULT_LIMITS)
        self.gen_amp_limit = GEN_DEFAULT_LIMITS["amp_max"]
        self.ac_supported = True
        self._hw_ranges = list(DEFAULT_RANGES)   # the HS3's own ranges (V at its input)
        self._probe_k = (1.0, 1.0)
        self.last_frame = None
        self._last_settings = None      # last ScopeSettings that parsed (for Stop Generator)
        self._push_error = False        # status shows an error from a push (BOD7-4)
        self._holding_guard = False

        # ---- channels ----
        grid = QGridLayout()
        grid.addWidget(QLabel("Range"), 0, 1)
        grid.addWidget(QLabel("Coupling"), 0, 2)
        self.ch_en, self.ch_range, self.ch_coupling = [], [], []
        for i in range(2):
            en = QCheckBox(f"CH{i + 1}")
            en.setChecked(True)
            en.setStyleSheet(f"QCheckBox {{ color: {CH_COLORS[i]}; font-weight: bold; }}")
            rng = QComboBox()
            self._fill_ranges(rng, DEFAULT_RANGES, 8.0)
            rng.setToolTip("Input range, in volts at the probe tip: with a probe or divider\n"
                           "factor (Amplifier tab) the HS3's ranges are multiplied by it.")
            cpl = QComboBox()
            cpl.addItems(["DC", "AC"])
            cpl.setToolTip("Coupling. ⚠ Never AC on a point above 200 V DC (B+, plates), not "
                           "even\nthrough a 1:10 probe: behind the coupling capacitor the probe "
                           "may not\ndivide the DC, and the full voltage can reach the HS3.")
            for w, row in ((en, 0), (rng, 1), (cpl, 2)):
                grid.addWidget(w, i + 1, row)
            self.ch_en.append(en)
            self.ch_range.append(rng)
            self.ch_coupling.append(cpl)
            en.toggled.connect(lambda on, i=i: self._on_channel_toggled(i, on))
            rng.currentIndexChanged.connect(lambda _idx, i=i: self._on_range_changed(i))
            cpl.currentIndexChanged.connect(self._push)
        ch_box = QGroupBox("Channels")
        ch_box.setLayout(grid)

        # ---- timebase ----
        self.span = QComboBox()
        self.span.setEditable(True)
        self.span.setInsertPolicy(QComboBox.NoInsert)
        self.span.addItems([fmt_time(t) for t in SPANS])
        self.span.setCurrentText(fmt_time(5e-3))
        self.span.setToolTip("Total time on screen. Type e.g. 1m, 200u, 10 ms, 0.5 s.")
        self.span.lineEdit().editingFinished.connect(self._on_span_edited)
        self.span.activated.connect(lambda _i: self._on_span_edited())
        self.record_length = QComboBox()
        for n in RECORD_LENGTHS:
            self.record_length.addItem(f"{n:,}".replace(",", " "), n)
        self.record_length.setCurrentIndex(RECORD_LENGTHS.index(10000))
        self.record_length.setToolTip("Samples per capture. Sample rate = record length / span,\n"
                                      "limited to the instrument maximum.")
        self.record_length.currentIndexChanged.connect(self._push)
        self.resolution = QComboBox()
        self.resolution.addItems(["12", "14", "16"])
        self.resolution.setToolTip("12 bit: up to 10 MSa/s. 14/16 bit: lower noise, "
                                   "but max 3.125 MSa/s / 195.3 kSa/s.")
        self.resolution.currentIndexChanged.connect(self._push)
        self.rate_label = QLabel("–")
        self.rate_label.setWordWrap(True)
        tb = QFormLayout()
        tb.addRow("Time span", self.span)
        tb.addRow("Record length", self.record_length)
        tb.addRow("Resolution (bit)", self.resolution)
        tb.addRow("Sample rate", self.rate_label)
        tb_box = QGroupBox("Timebase")
        tb_box.setLayout(tb)

        # ---- trigger ----
        self.trig_source = QComboBox()
        self.trig_source.addItems(["CH1", "CH2", "Free run"])
        self.trig_edge = QComboBox()
        self.trig_edge.addItems(["Rising", "Falling"])
        self.trig_level = QDoubleSpinBox()
        self.trig_level.setRange(-8, 8)          # ± the source's range (_update_trig_level_range)
        self.trig_level.setDecimals(3)
        self.trig_level.setSingleStep(0.1)
        self.trig_level.setSuffix(" V")
        self.trig_level.setKeyboardTracking(False)
        self.trig_mode = QComboBox()
        self.trig_mode.addItems(["Auto", "Normal"])
        self.trig_mode.setToolTip("Auto: show a capture even without a trigger (after a timeout).\n"
                                  "Normal: only show triggered captures.")
        for w in (self.trig_source, self.trig_edge, self.trig_mode):
            w.currentIndexChanged.connect(self._on_trigger_changed)
        self.trig_level.valueChanged.connect(self._on_trigger_changed)
        tr = QGridLayout()
        tr.addWidget(QLabel("Source"), 0, 0)
        tr.addWidget(self.trig_source, 0, 1)
        tr.addWidget(QLabel("Edge"), 0, 2)
        tr.addWidget(self.trig_edge, 0, 3)
        tr.addWidget(QLabel("Level"), 1, 0)
        tr.addWidget(self.trig_level, 1, 1)
        tr.addWidget(QLabel("Mode"), 1, 2)
        tr.addWidget(self.trig_mode, 1, 3)
        tr.setColumnStretch(1, 1)
        tr.setColumnStretch(3, 1)
        tr_box = QGroupBox("Trigger")
        tr_box.setLayout(tr)

        # ---- run controls ----
        self.run_btn = QPushButton("Run")
        theme.set_role(self.run_btn, "start")
        self.single_btn = QPushButton("Single")
        theme.set_role(self.single_btn, "alt")       # blue: a second way to start
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.run_btn.clicked.connect(lambda: self.start_acquisition(single=False))
        self.single_btn.clicked.connect(lambda: self.start_acquisition(single=True))
        self.stop_btn.clicked.connect(self.stop_acquisition)

        # ---- generator ----
        self.gen_btn = QPushButton()
        self.gen_btn.setCheckable(True)
        self.gen_btn.setMinimumHeight(30)
        self.gen_btn.setToolTip("Start/stop the HS3 generator. Starting it also starts the scope\n"
                                "(the device must be open); stopping the scope stops the generator.")
        self.gen_btn.toggled.connect(self._on_gen_toggled)
        self.gen_wave = QComboBox()
        self.gen_wave.addItems([w[0] for w in WAVEFORMS])
        self.gen_wave.currentIndexChanged.connect(self._on_gen_wave_changed)
        self.gen_freq = QLineEdit("1 kHz")       # as the field rewrites it
        self.gen_freq.editingFinished.connect(self._on_gen_freq_edited)
        self.gen_amp = ValueSlider(0.0, GEN_DEFAULT_LIMITS["amp_max"], fmt="{:.2f} V pk",
                                   reset=1.0, tick=2.0)
        self.gen_offset = ValueSlider(-12.0, 12.0)
        self.gen_amp.setValue(1.0)
        self.gen_offset.setValue(0.0)
        self.gen_amp.valueChanged.connect(self._on_gen_amp_changed)
        self.gen_offset.valueChanged.connect(self._push)
        self._apply_gen_limits()
        self.gen_actual = QLabel("")
        self.gen_actual.setStyleSheet("color: #555;")
        self.gen_actual.setWordWrap(True)
        gf = QFormLayout()
        gf.addRow(self.gen_btn)
        gf.addRow("Waveform", self.gen_wave)
        gf.addRow("Frequency", self.gen_freq)
        gf.addRow("Amplitude", self.gen_amp)
        gf.addRow("Offset", self.gen_offset)
        gf.addRow(self.gen_actual)
        gen_box = QGroupBox("Generator (wired to CH1 + CH2)")
        gen_box.setLayout(gf)
        self._set_gen_button(False)

        self.simulate = QCheckBox("Simulate (no hardware)")
        self.simulate.setToolTip("Synthetic signals: generator → CH1, and via a 10 kHz RC low-pass → CH2.")
        self.status = QLabel("Stopped")
        self.status.setWordWrap(True)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(ch_box)
        left.addWidget(tb_box)
        left.addWidget(tr_box)
        btns = QHBoxLayout()
        btns.addWidget(self.run_btn)
        btns.addWidget(self.single_btn)
        btns.addWidget(self.stop_btn)
        left.addLayout(btns)
        left.addWidget(self.simulate)
        left.addWidget(self.status)
        left.addWidget(gen_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(310)

        # ---- plot ----
        self.plot = pg.PlotWidget(viewBox=_TimeOnlyAreaViewBox())
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "Time", units="s")        # auto SI prefix: ms, µs
        self.plot.setLabel("left", "Voltage", units="V")
        self.plot.getAxis("left").enableAutoSIPrefix(False)   # always V, never mV
        self.plot.getAxis("left").setWidth(70)
        self.plot.setClipToView(True)
        self.plot.setDownsampling(auto=True, mode="peak")
        legend = self.plot.addLegend(offset=(10, 10))
        # CH1 on the left axis (main view), CH2 on the right axis (own view, time linked):
        # scroll/drag on an axis zooms/moves only that channel; in the plot, only time.
        pi = self.plot.getPlotItem()
        self.vb1 = pi.getViewBox()
        self.vb2 = AxisOnlyViewBox()
        self.vb2.setZValue(-1)           # below the main view, which gets the plot-area mouse
        pi.scene().addItem(self.vb2)
        pi.showAxis("right")
        pi.getAxis("right").linkToView(self.vb2)
        self.vb2.setXLink(self.vb1)
        self.vb1.sigResized.connect(self._sync_vb2)
        for side, i in (("left", 0), ("right", 1)):
            ax = self.plot.getAxis(side)
            ax.enableAutoSIPrefix(False)
            ax.setWidth(70)
            ax.setLabel(f"CH{i + 1}", units="V")
            ax._theme_text_color = CH_COLORS[i]           # numbers in the channel colour
            ax.setTextPen(_themed(CH_COLORS[i]))
        self.curves = [self.plot.plot([], [], name="CH1", pen=pg.mkPen(CH_COLORS[0], width=1.5))]
        c2 = pg.PlotDataItem([], [], pen=pg.mkPen(CH_COLORS[1], width=1.5))
        c2.setClipToView(True)
        c2.setDownsampling(auto=True, method="peak")
        self.vb2.addItem(c2)
        legend.addItem(c2, "CH2")
        self.curves.append(c2)
        # stored reference waveforms, one per channel, dashed on the channel's axis
        self.ref_curves = []
        for i, vb in enumerate((self.vb1, self.vb2)):
            rc = pg.PlotDataItem([], [], pen=pg.mkPen("#9467bd", width=1.2, style=Qt.DashLine))
            rc.setClipToView(True)
            rc.setDownsampling(auto=True, method="peak")
            rc.setZValue(-10)
            vb.addItem(rc)
            self.ref_curves.append(rc)
        self.ref_slots = [ChannelRefSlot(i, self._store_ref, self._redraw_refs, what="waveform")
                          for i in range(2)]
        # one trigger-level line per channel axis; the trigger source's line is shown
        self.trig_lines = []
        for i, vb in enumerate((self.vb1, self.vb2)):
            ln = pg.InfiniteLine(angle=0, movable=True,
                                 pen=pg.mkPen(CH_COLORS[i], width=1.5, style=Qt.DashLine))
            ln.setToolTip("Trigger level (drag to change)")
            ln.sigPositionChangeFinished.connect(
                lambda line: self.trig_level.setValue(round(line.value(), 3)))
            vb.addItem(ln, ignoreBounds=True)
            self.trig_lines.append(ln)
        self.trig_line = self.trig_lines[0]
        self.t0_line = pg.InfiniteLine(pos=0, angle=90,
                                       pen=pg.mkPen("#888", width=1, style=Qt.DotLine))
        self.plot.addItem(self.t0_line, ignoreBounds=True)
        self.trig_state = pg.TextItem("", color="#555", anchor=(1, 0))
        self.plot.addItem(self.trig_state, ignoreBounds=True)
        self.plot.getViewBox().sigRangeChanged.connect(self._place_trig_state)

        # cursors: one pair of horizontal lines per channel on its own axis, one pair of
        # vertical lines on the time axis (plot_cursors)
        self.ycursors = [YCursor(i, vb, lambda: None) for i, vb in enumerate((self.vb1, self.vb2))]
        self.xcursor = XCursor(self.vb1, lambda: None)
        self.cursors = self.ycursors + [self.xcursor]   # index 2: the X-cursor
        self.cset = CursorSet([(self.plot, self.vb1)], self._set_cursor_text,
                              extra_lines=lambda: [ln for ln in self.trig_lines
                                                   if ln.scene() is not None])
        self.ycur_btns = [
            self.cset.add(f"CH{i + 1} Y-cursor",
                          f"Measure a level and a voltage difference on CH{i + 1}'s axis:\n"
                          "click in the plot for the first line, move the mouse up or down,\n"
                          "click again to fix the second (or press, drag and release).\n"
                          "Afterwards both lines can be dragged; a new click starts again.\n"
                          "Click the button again to remove the lines.", [self.ycursors[i]])
            for i in range(2)]
        self.xcur_btn = self.cset.add(
            "X-cursor", "Measure a time difference: click in the plot for the first\n"
                        "vertical line, move the mouse left or right, click again to\n"
                        "fix the second (or press, drag and release). Shows Δt and\n"
                        "1/Δt (the frequency of one period between the lines).\n"
                        "Click the button again to remove the lines.", [self.xcursor])
        self.cur_btns = self.cset.buttons
        # the readout: right of the channel table, the time pair on its header row and each
        # channel's pair on that channel's row, in a space that is always there and no higher
        # than the table: a cursor switched on or placed never moves the plot, at any width
        self.cursor_info = info_label()
        self.cursor_info.setWordWrap(False)
        self.cursor_info.setText(self._cursor_table(["x"] * 3))
        self.cursor_info.ensurePolished()      # its style sheet's font (Consolas 13 px) now
        self.cursor_info.setFixedHeight(self.cursor_info.sizeHint().height())
        # its form follows its width instead, so a narrow window never cuts off 1/Δt (review
        # SH11-2): measured on a label of its own, with the widest values. A label that is
        # never shown takes its style sheet's font only when polished (review UI12-1)
        self._cursor_probe = info_label()
        self._cursor_probe.setWordWrap(False)
        self._cursor_probe.ensurePolished()
        self._cursor_form, self._cursor_hint = READOUT_FORMS[0], (True, True)
        self.cursor_info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cursor_info.setMinimumWidth(self._cursor_width(      # the last form always fits
            [self._cursor_row(s, READOUT_FORMS[-1], False)
             for s in self._widest_cursor_lines(1000.0)]))
        self.cursor_info.installEventFilter(self)
        self.cset.refresh()

        self.reset_y_btn = QPushButton("Reset Y axes")
        self.reset_y_btn.setToolTip("Both channel axes back to their input range.\n"
                                    "Scroll or drag on the left / right axis to zoom or move "
                                    "CH1 / CH2 only; in the plot, the time axis.")
        self.reset_y_btn.clicked.connect(lambda: self._update_y_range())
        self.meas = QLabel("")
        self.meas.setTextFormat(Qt.RichText)
        self.meas.setStyleSheet("font-family: Consolas, monospace; font-size: 13px;")
        # a fixed width, that of the widest values, so a changing frequency (1 kHz, then
        # 1.00001 kHz) or an OVER RANGE never moves the cursor readout beside it
        self._fit_meas_width((1.0, 1.0))

        right = QVBoxLayout()
        refs = QHBoxLayout()
        for slot in self.ref_slots:
            refs.addWidget(slot, 1)
        for b in self.cur_btns:                     # next to the references, as on all tabs
            refs.addWidget(b, 0)
        right.addLayout(refs)
        right.addWidget(self.plot, 1)
        below = QHBoxLayout()
        below.addWidget(self.meas, 0, Qt.AlignTop)
        below.addSpacing(16)
        below.addWidget(self.cursor_info, 1, Qt.AlignTop)
        below.addWidget(self.reset_y_btn, 0, Qt.AlignTop)
        right.addLayout(below)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)

        self._update_gen_fields()
        self._update_trigger_line()
        self._update_x_range(self._span_value())
        self._update_y_range()
        self._update_rate_estimate()
        self._show_meas(None)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _fill_ranges(combo, ranges, keep):
        combo.blockSignals(True)
        combo.clear()
        for r in ranges:
            combo.addItem(_fmt_range(r), float(r))
        best = min(range(len(ranges)), key=lambda k: abs(ranges[k] - keep))
        combo.setCurrentIndex(best)
        combo.blockSignals(False)

    def _checked_span(self):
        """The time span in s; ValueError when it can't be read or is out of range. One rule
        for the field, Run and the rate estimate: a refused value such as 0 stays in the
        field, and the estimate divided by it (review SH19-6)."""
        span = parse_time(self.span.currentText())
        if not 1e-6 <= span <= 10:
            raise ValueError("Time span must be between 1 µs and 10 s.")
        return span

    def _span_value(self):
        try:
            return self._checked_span()
        except ValueError:
            return 5e-3

    def _gen_freq_value(self):
        f = parse_freq(self.gen_freq.text())
        lo, hi = self.gen_limits["freq_min"], self.gen_limits["freq_max"]
        if not lo <= f <= hi:
            raise ValueError(f"Generator frequency must be {fmt_freq(lo)} … {fmt_freq(hi)}.")
        return f

    def settings(self):
        """Current control values -> ScopeSettings (raises ValueError if invalid)."""
        span = self._checked_span()
        src = self.trig_source.currentIndex()
        wave = self.gen_wave.currentText()
        if wave in ("DC", "Noise"):
            # the Frequency field is disabled and ignored for these waveforms (BOD6-7)
            gen_freq = (self._last_settings.gen_freq
                        if self._last_settings is not None else 1e3)
        else:
            gen_freq = self._gen_freq_value()
        lim = self._gen_limit()
        amp = min(self.gen_amp.value(), lim)
        off_lim = lim if wave == "DC" else max(0.0, lim - amp)
        off_lim = min(off_lim, max(0.0, self.gen_limits.get("offset_max", off_lim)))
        offset = max(-off_lim, min(off_lim, self.gen_offset.value()))
        return ScopeSettings(
            simulate=self.simulate.isChecked(),
            enabled=tuple(c.isChecked() for c in self.ch_en),
            ranges=tuple(c.currentData() for c in self.ch_range),
            ac=tuple(c.currentIndex() == 1 for c in self.ch_coupling),
            span=span, record_length=self.record_length.currentData(),
            resolution=int(self.resolution.currentText()),
            trig_source=None if src == 2 else src,
            trig_rising=self.trig_edge.currentIndex() == 0,
            trig_level=self.trig_level.value(),
            trig_auto=self.trig_mode.currentIndex() == 0,
            gen_on=self.gen_btn.isChecked(),
            gen_wave=wave,
            gen_freq=gen_freq,
            gen_amp=amp,
            gen_offset=offset,
            gen_limit=lim,
        )

    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def _push(self, *_args, gen_off=False):
        """Send the current settings to the running worker (applied on the next capture).
        Returns False when a field does not parse (and was not switched off).

        With `gen_off`, a field that does not parse must not keep the generator running:
        the last settings that did parse are sent with gen_on=False (review BOD4-1)."""
        self._update_rate_estimate()
        try:
            s = self.settings()
        except ValueError as e:
            self._push_error = True
            self._set_status(str(e), error=True)
            if gen_off and self.is_running():
                base = self._last_settings if self._last_settings is not None \
                    else ScopeSettings(gen_on=False)
                s = replace(base, gen_on=False)
                self._last_settings = s          # so a later limit push stays off (BOD7-1)
                self.worker.update_settings(s)
                return True
            return False
        if self._push_error:
            self._push_error = False
            if self._status_is_error():
                self._set_status("Running" if self.is_running() else "Stopped")
        self._last_settings = s
        if self.is_running():
            self.worker.update_settings(s)
        return True

    def _set_status(self, text, error=False):
        self.status.setText(text)
        self.status.setStyleSheet("color: #c00;" if error else "")

    def _status_is_error(self):
        return "c00" in self.status.styleSheet()

    # ------------------------------------------------------------- callbacks
    def _on_channel_toggled(self, i, on):
        if not any(c.isChecked() for c in self.ch_en):        # keep at least one channel
            self.ch_en[i].blockSignals(True)
            self.ch_en[i].setChecked(True)
            self.ch_en[i].blockSignals(False)
            return
        self.curves[i].setVisible(on)
        # hidden, not emptied: on a stopped tab the capture is shown again when it is ticked
        # again (review SH22-5)
        self._update_y_range(i)
        self._show_meas(self.last_frame)
        self._push()

    def _on_range_changed(self, i=None):
        self._update_y_range(i)
        self._update_trigger_line()          # level clamped to the (new) source range
        self._push()

    def _on_span_edited(self):
        try:
            span = self._checked_span()
        except ValueError as e:
            self._push_error = True
            self._set_status(str(e), error=True)
            return
        self.span.setCurrentText(fmt_time(span))
        self._update_x_range(span)
        self._push()

    def _on_trigger_changed(self, *_):
        self._update_trigger_line()
        self._push()

    def _on_gen_toggled(self, on):
        self._set_gen_button(on)
        if on and not self.is_running():
            self.start_acquisition(single=False)            # open device + Run
        else:
            ok = self._push(gen_off=not on)                 # Stop: even if a field is invalid
            if on and not ok:
                self._set_gen_button(False)                 # start failed: generator stays off

    def _on_gen_amp_changed(self, *_):
        self._sync_offset_range()
        self._push()

    def _on_gen_wave_changed(self, *_):
        self._update_gen_fields()
        self._sync_offset_range()
        self._push()

    def _on_gen_freq_edited(self):
        """A value outside the generator's range is set to the nearest limit (also for a
        settings file of an older version, e.g. 0.5 Hz), so the scope can always start."""
        try:
            f = parse_freq(self.gen_freq.text())
        except ValueError as e:
            self._push_error = True
            self._set_status(str(e), error=True)
            return
        lo, hi = self.gen_limits["freq_min"], self.gen_limits["freq_max"]
        notice = None
        if not lo <= f <= hi:
            f = min(max(f, lo), hi)
            notice = (f"Generator frequency limited to {fmt_gen_freq(f)} "
                      f"(range {fmt_freq(lo)} … {fmt_freq(hi)}).")
        # all the digits typed: settings() parses this text for the generator (BOD10-7)
        self.gen_freq.setText(fmt_gen_freq(f))
        ok = self._push()
        if notice and ok:
            self._set_status(notice, error=True)
            self._push_error = True             # kept until the next successful push

    def _set_gen_button(self, on):
        self.gen_btn.blockSignals(True)
        self.gen_btn.setChecked(on)
        self.gen_btn.blockSignals(False)
        # the label and colour name the action: green starts it, red (while running) stops it
        self.gen_btn.setText("Stop Generator" if on else "Start Generator")
        theme.set_role(self.gen_btn, "stop" if on else "start")
        if not on:
            self.gen_actual.setText("")

    def _update_gen_fields(self):
        w = self.gen_wave.currentText()
        self.gen_freq.setEnabled(w not in ("DC", "Noise"))
        self.gen_amp.setEnabled(w != "DC")

    def _gen_limit(self):
        """Generator limit in V peak (instrument maximum and Amplifier tab limit)."""
        return max(0.0, min(self.gen_limits["amp_max"], self.gen_amp_limit))

    def _offset_limit(self):
        """Largest |offset| allowed now: within the generator limit, and for a waveform
        with amplitude + |offset| also within it (BOD7-2)."""
        g = self.gen_limits
        lim = min(self._gen_limit(), max(0.0, g.get("offset_max", self._gen_limit())))
        if self.gen_wave.currentText() != "DC":
            lim = max(0.0, lim - min(self.gen_amp.value(), self._gen_limit()))
        return lim

    def _sync_offset_range(self):
        lim = self._offset_limit()
        self.gen_offset.blockSignals(True)
        self.gen_offset.setRange(-lim, lim)
        self.gen_offset.blockSignals(False)

    def _apply_gen_limits(self):
        g = self.gen_limits
        self.gen_freq.setToolTip(f"Hz. Accepts 10, 1k, 2.5M, 1e6 …  (generator: "
                                 f"{fmt_freq(g['freq_min'])} … {fmt_freq(g['freq_max'])})")
        amp_max = self._gen_limit()                       # instrument and Amplifier limit
        before = self.gen_amp.value()
        self.gen_amp.blockSignals(True)
        self.gen_amp.setRange(0.0, amp_max)
        self.gen_amp.blockSignals(False)
        before_off = self.gen_offset.value()
        self._sync_offset_range()
        off_max = self._offset_limit()
        # judged on the settings the worker holds, not on the UI fields: with a field
        # invalid they can differ in amplitude and waveform (review BOD8-1)
        base = self._last_settings
        over = False
        if base is not None:
            _, w_off = self._worker_gen_caps(base, amp_max)
            over = base.gen_amp > amp_max + 1e-9 or abs(base.gen_offset) > w_off + 1e-9
        if (self.gen_amp.value() != before or self.gen_offset.value() != before_off
                or (self.is_running() and over)):
            self._push_amp_limit(amp_max, off_max)
        elif self.is_running():
            # nothing to send, but the offset may still be ramping down to the settings
            # from above the new limit (review SH19-2)
            self.worker.gen_limit = amp_max
        self.gen_amp.setToolTip(
            f"Peak amplitude, 0 … {amp_max:g} V (arrow keys 10 mV, Page Up/Down 1 V; "
            "double-click the value for 1 V)."
            + (" Limited on the Amplifier tab." if amp_max < g["amp_max"] else ""))
        self.gen_offset.setToolTip(
            f"DC offset, -{off_max:g} … +{off_max:g} V (arrow keys 10 mV, Page Up/Down 1 V; "
            "double-click the value for 0 V).\nThe DC output level and, with a waveform, "
            f"amplitude + offset stay within the generator limit ({amp_max:g} V"
            + (", Amplifier tab)." if amp_max < g["amp_max"] else ")."))

    def _worker_gen_caps(self, s, lim):
        """(amplitude, largest |offset|) allowed for settings `s` under limit `lim`, by
        s's own waveform: DC alone within the limit, otherwise amplitude + |offset| (BOD8-1)."""
        amp = max(0.0, min(s.gen_amp, lim))
        cap = min(lim, max(0.0, self.gen_limits.get("offset_max", lim)))
        return amp, (cap if s.gen_wave == "DC" else max(0.0, cap - amp))

    def _push_amp_limit(self, amp_max, off_max=None):
        """The range pulled the amplitude/offset down (a lowered limit): the running
        generator must follow, not only the sliders (review BOD5-2, LIM6-7, BOD7-2). Also
        when another field does not parse (then _push sends nothing): the last settings that
        did, with the amplitude and offset capped, and those settings become the fallback
        for the next push."""
        if not self.is_running():
            return
        # (off_max, the UI's offset limit, is no longer used: the fallback clamps with
        # the worker's own waveform and amplitude, BOD8-1)
        try:
            self.settings()
        except ValueError:
            base = self._last_settings if self._last_settings is not None else \
                ScopeSettings(gen_on=self.gen_btn.isChecked())
            # clamp with the worker's own amplitude and waveform, not the UI's (BOD8-1)
            amp, off_lim = self._worker_gen_caps(base, amp_max)
            s = replace(base, gen_on=self.gen_btn.isChecked(), gen_amp=amp,
                        gen_offset=max(-off_lim, min(off_lim, base.gen_offset)),
                        gen_limit=amp_max)
            self._last_settings = s
            self.worker.update_settings(s)
            return
        self._push()

    def set_gen_amp_limit(self, v):
        """Largest generator amplitude (V pk), from the Amplifier tab."""
        self.gen_amp_limit = v
        self._apply_gen_limits()

    def _update_trig_level_range(self):
        """Trigger level limited to ± the source channel's input range (the line on
        each channel axis to that channel's range); a level outside it is clamped."""
        for i, ln in enumerate(self.trig_lines):
            r = self.ch_range[i].currentData() or 8.0
            ln.setBounds((-r, r))
        src = self.trig_source.currentIndex()
        # Free run: the level is not used, but saved with the settings, and loading them
        # must find room for it (review SH20-5)
        r = max(self.ch_range[i].currentData() or 8.0 for i in ((src,) if src < 2 else (0, 1)))
        self.trig_level.blockSignals(True)            # callers push the new settings
        self.trig_level.setRange(-r, r)
        self.trig_level.blockSignals(False)

    def _update_trigger_line(self):
        self._update_trig_level_range()
        src = self.trig_source.currentIndex()
        free = src == 2
        for i, ln in enumerate(self.trig_lines):
            ln.setVisible(not free and i == src)
        self.t0_line.setVisible(not free)
        self.trig_edge.setEnabled(not free)
        self.trig_level.setEnabled(not free)
        self.trig_mode.setEnabled(not free)
        if not free:
            self.trig_line = self.trig_lines[src]
            self.trig_line.setValue(self.trig_level.value())

    def _update_x_range(self, span):
        self._x_span = span              # the span the time axis was last set to (BOD10-4)
        self.plot.setXRange(-span / 2, span / 2, padding=0)

    def _update_y_range(self, ch=None):
        """Each channel's axis spans its own input range; with `ch`, only that channel
        (review BOD6-8: one channel's range or enable box must not reset the other's zoom)."""
        for i in (range(2) if ch is None else (ch,)):
            r = self.ch_range[i].currentData() or 8.0
            (self.vb1 if i == 0 else self.vb2).setYRange(-r, r, padding=0.02)

    # ------------------------------------------------------------ references
    def _store_ref(self, ch):
        fr = self.last_frame
        y = fr["ys"][ch] if fr is not None and ch < len(fr["ys"]) else None
        if y is None:
            QMessageBox.information(self, "Nothing to store",
                                    f"Capture CH{ch + 1} first, then store it as its reference.")
            return
        t = (np.arange(len(y)) - fr["trig_idx"]) / fr["fs"]
        self.ref_slots[ch].set_data(dict(t=t, y=np.array(y, dtype=float),
                                         name=time.strftime("%H:%M:%S")))

    def _redraw_refs(self):
        for slot, curve in zip(self.ref_slots, self.ref_curves):
            curve.setPen(pg.mkPen(slot.color, width=1.2, style=Qt.DashLine))
            if slot.visible():
                curve.setData(slot.data["t"], slot.data["y"])
            else:
                curve.setData([], [])

    # ------------------------------------------------------------------ cursors
    # (the work is in plot_cursors.CursorSet; these names are kept for the tests)
    @property
    def _armed(self):
        return self.cset.armed

    def _cursor_toggled(self, i, on):
        self.cset.toggled(i, on)

    def _cursor_click(self, ev):
        self.cset.click(0, ev)

    def _cursor_move(self, pos):
        self.cset.move(0, pos)

    def _cursor_drag(self, ev):
        return self.cset.drag(0, ev)

    def _show_cursors(self):
        self.cset.refresh()

    @staticmethod
    def _cursor_table(lines):
        """The readout as a table spaced like the channel table: the first line (the time
        pair) on its header row, then one line per channel row."""
        rows = "".join(f"<tr><td>{s or '&nbsp;'}</td></tr>" for s in lines)
        return f"<table cellspacing=4>{rows}</table>"

    @staticmethod
    def _cursor_row(s, form, hint):
        """The readout line s (CursorSet.line) in one of the READOUT_FORMS, with or without
        its '(click to fix)'."""
        size, sep = form
        if not hint:
            s = s.removesuffix(CLICK_HINT)
        s = s.replace(" · ", sep)
        if s and size != 13:                   # the row stays as high as the channel table's
            s = f"&#8203;<span style='font-size:{size}px'>{s}</span>"
        return s

    @staticmethod
    def _widest_cursor_lines(k=1.0):
        """The longest readout lines the scope shows (the X pair, both Y pairs), each with
        '(click to fix)' (review SH11-2); k: the largest probe factor."""
        v = fmt_volt(-888.888 * max(1.0, abs(float(k))))
        y = [f"<b>CH{i + 1}</b> Y1 {v} · Y2 {v} · <b>ΔV {v}</b>{CLICK_HINT}" for i in range(2)]
        t = fmt_dt(-888.888e-3)
        f = fmt_freq(888.888e3)
        x = f"<b>X</b> T1 {t} · T2 {t} · <b>Δt {t}</b> · 1/Δt {f}{CLICK_HINT}"
        return [x] + y

    def _cursor_width(self, rows):
        self._cursor_probe.setText(self._cursor_table(rows))
        return self._cursor_probe.sizeHint().width()

    def eventFilter(self, obj, ev):
        if obj is getattr(self, "cursor_info", None) and ev.type() == QEvent.Resize:
            self._fit_cursor_form(ev.size().width())
        return super().eventFilter(obj, ev)

    def _fit_cursor_form(self, w=None):
        """The readout's form for its width w, from the widest values and not those shown,
        so it does not change while a line is dragged. '(click to fix)' goes first, on the
        time pair's row and on the channels' rows separately."""
        w = self.cursor_info.width() if w is None else w
        widest = self._widest_cursor_lines(max(map(abs, self._probe_k)))
        self._cursor_form = next(
            (f for f in READOUT_FORMS
             if self._cursor_width([self._cursor_row(s, f, False) for s in widest]) <= w),
            READOUT_FORMS[-1])
        self._cursor_hint = tuple(
            self._cursor_width([self._cursor_row(s, self._cursor_form, True)]) <= w
            for s in widest[:2])
        self._set_cursor_text()

    def _fit_meas_width(self, k):
        """The channel table's fixed width: that of the widest values at the probe factors
        in use (±80 V × the factor, OVER RANGE, too few periods), so ×10 or ×100 probes do
        not cut off 'OVER RANGE' (review SH11-2)."""
        f = max(1.0, *(abs(float(x)) for x in k))
        m = dict(MEAS_WIDEST, vpp=MEAS_WIDEST["vpp"] * f, vrms=MEAS_WIDEST["vrms"] * f,
                 mean=MEAS_WIDEST["mean"] * f)
        shown = self.meas.text()
        self.meas.setMinimumWidth(0)           # measure free of the old fixed width, else
        self.meas.setMaximumWidth(16777215)    # each call adds 4 px and never narrows (XC13-2)
        self.meas.setText(self._meas_table(m, m, f))
        self.meas.setFixedWidth(self.meas.sizeHint().width() + 4)
        if shown:
            self.meas.setText(shown)           # the values shown stay; only the width moves

    def _set_cursor_text(self, _html=None):
        if not hasattr(self, "cursor_info"):
            return
        def line(c):
            return self._cursor_row(self.cset.line(c), self._cursor_form,
                                    self._cursor_hint[0 if c is self.xcursor else 1])
        on = [i for i in range(2) if self.ch_en[i].isChecked()]
        lines = [line(self.xcursor)]                             # beside the table's header
        lines += [line(self.ycursors[i]) for i in on]            # beside the channel's row
        lines += [s for s in (line(self.ycursors[i]) for i in range(2) if i not in on) if s]
        self.cursor_info.setText(self._cursor_table(lines))

    def _sync_vb2(self):
        self.vb2.setGeometry(self.vb1.sceneBoundingRect())
        self.vb2.linkedViewChanged(self.vb1, self.vb2.XAxis)

    def _update_rate_estimate(self):
        if self.is_running():
            return                                      # actual values come from the worker
        try:
            span = self._checked_span()
        except ValueError:
            return
        n = self.record_length.currentData()
        fs = min(n / span, SIM_SR_MAX.get(int(self.resolution.currentText()), 10e6))
        self.rate_label.setText(f"≈ {fmt_rate(fs)}  (max at "
                                f"{self.resolution.currentText()} bit; actual set when running)")

    def _place_trig_state(self, *_):
        (x0, x1), (y0, y1) = self.plot.getViewBox().viewRange()
        self.trig_state.setPos(x1, y1)

    # ------------------------------------------------------------ run / stop
    def start_acquisition(self, single=False):
        if self.is_running():
            return
        try:
            s = self.settings()
        except ValueError as e:
            self._set_gen_button(False)
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        if not s.simulate:
            if not self.guard.acquire(self.OWNER):
                self._set_gen_button(False)
                msg = (f"The HS3 is in use by the {self.guard.owner}. "
                       f"Stop it before starting the oscilloscope.")
                self._set_status(msg, error=True)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding_guard = True
        self._last_settings = s
        self.last_frame = None
        self.worker = ScopeWorker(s, single=single)
        self.worker.info.connect(self._on_info)
        self.worker.configured.connect(self._on_configured)
        self.worker.gen_state.connect(self._on_gen_state)
        self.worker.frame.connect(self._on_frame)
        self.worker.status.connect(self._on_worker_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self._set_running(True)
        self.worker.start()

    def stop_acquisition(self, wait=False):
        """Stop the scope (and generator) and release the instrument."""
        if self.worker is None:
            return
        self.worker.stop()
        self._set_status("Stopping…")
        if wait:
            self.worker.wait(5000)
            self._on_worker_finished()

    def shutdown(self):
        self.stop_acquisition(wait=True)

    def _on_worker_finished(self):
        if self.worker is None or self.worker.isRunning():
            return
        single = self.worker.single
        # keep the finished worker alive: its signals still queued then carry it as
        # sender() and are told apart from a new worker's (review BOD8-3)
        self._old_worker = self.worker
        self.worker = None
        if self._holding_guard:
            self.guard.release(self.OWNER)
            self._holding_guard = False
        self._set_running(False)
        self._set_gen_button(False)                     # device released -> generator off
        if self.trig_state.toPlainText().startswith("Waiting"):
            # a stopped scope waits for nothing: the indicator goes back to the frame on
            # screen (or is cleared without one) (review BOD10-3)
            lf = self.last_frame
            self._show_trig_state(lf.get("mode") if isinstance(lf, dict) else None)
        if getattr(self._old_worker, "stuck", False):
            self._show_stuck()                          # also over another error: act on this
            self._set_status(GENERATOR_STUCK, error=True)
        elif not self._status_is_error():
            self._set_status("Single capture done" if single and self.last_frame else "Stopped")
        self._update_rate_estimate()

    def _set_running(self, running):
        self.run_btn.setEnabled(not running)
        self.single_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.simulate.setEnabled(not running)

    # ------------------------------------------------------- worker signals
    def _stale_sender(self):
        """A queued signal from a worker that is no longer self.worker (after a
        synchronous stop): drop it, as _on_frame does (review BOD8-3). A finished worker is
        kept in _old_worker so sender() still names it; with no sender (a direct call, or a
        worker already freed) the call counts only while a worker runs."""
        w = self.sender()
        if w is None:
            return self.worker is None
        return w is not self.worker

    def _on_worker_status(self, text):
        """Worker progress text; a parse error shown in the status line stays visible
        (review BOD6-5)."""
        if self._stale_sender():
            return
        if text.startswith("Waiting for trigger"):
            # the indicator no longer shows the last frame's "Trig'd" (review BOD10-3)
            self.trig_state.setText("Waiting for trigger")
            self.trig_state.setColor("#b8860b")
            self._place_trig_state()
        if not self._status_is_error():
            self._set_status(text)

    def set_probe_factors(self, k):
        """Amplifier tab: probe / divider factor per channel. The range lists are the HS3's
        ranges × the factor (V at the tip); the same position in the list is kept."""
        k = tuple(k)
        if k == self._probe_k:
            return
        for i in range(2):
            c = self.ch_range[i]
            idx = max(c.currentIndex(), 0)
            self._fill_ranges(c, [r * k[i] for r in self._hw_ranges], 0)
            c.blockSignals(True)
            c.setCurrentIndex(min(idx, c.count() - 1))
            c.blockSignals(False)
        self._probe_k = k
        self._fit_meas_width(k)
        self._fit_cursor_form()
        self._on_range_changed()

    def _on_info(self, info):
        if self._stale_sender():
            return
        self._hw_ranges = list(info["ranges"])
        was = [c.currentData() for c in self.ch_range]
        for i in range(2):
            self._fill_ranges(self.ch_range[i], [r * self._probe_k[i] for r in self._hw_ranges],
                              self.ch_range[i].currentData())
        self.ac_supported = info["ac"]
        for c in self.ch_coupling:
            c.model().item(1).setEnabled(self.ac_supported)
        cur = self.gen_wave.currentText()
        self.gen_wave.blockSignals(True)
        self.gen_wave.clear()
        self.gen_wave.addItems(info["waveforms"])
        self.gen_wave.setCurrentText(cur if cur in info["waveforms"] else info["waveforms"][0])
        self.gen_wave.blockSignals(False)
        self.gen_limits = {k: info[k] for k in GEN_DEFAULT_LIMITS}
        self.gen_limits["freq_min"] = max(GEN_FMIN, self.gen_limits["freq_min"])
        self._apply_gen_limits()
        self._update_gen_fields()
        for i in range(2):                # Run and Single keep the zoom (review SH22-4)
            if self.ch_range[i].currentData() != was[i]:
                self._update_y_range(i)
        self._update_trigger_line()
        self._set_status(f"Opened {info['name']}")
        self._push()

    def _on_configured(self, cfg):
        if self._stale_sender():
            return
        fs, n = cfg["fs"], cfg["n"]
        note = "  (max rate)" if fs >= cfg["sr_max"] * 0.999 else ""
        self.rate_label.setText(f"{fmt_rate(fs)}{note}\n{n:,} pts × {fmt_time(1 / fs)} "
                                f"= {fmt_time(n / fs)}".replace(",", " "))
        # only a new time on screen resets the time axis: a trigger, range, coupling or
        # record-length change keeps the user's zoom (review BOD10-4, as BOD6-8 for Y).
        # Rounding of n (0.04 % at 16 bit, 5 ms) is no new time on screen.
        span = getattr(self, "_x_span", None)
        if span is None or not math.isclose(n / fs, span, rel_tol=1e-3):
            self._update_x_range(n / fs)

    def _show_stuck(self):
        self.gen_actual.setText(f"<b style='color:#cc0000'>⚠ {GENERATOR_STUCK}</b>")

    def _on_gen_state(self, g):
        if self._stale_sender():
            return
        if g.get("stuck"):
            self._show_stuck()
            return
        if not g.get("on"):
            self.gen_actual.setText("")
            return
        parts = [g["wave"]]
        if g.get("freq") is not None and g["wave"] not in ("DC", "Noise"):
            # 6 digits: 10.001 kHz is not shown as 10 kHz (review BOD10-7)
            parts.append(fmt_gen_freq(g["freq"], 6))
        if g.get("amp") is not None and g["wave"] != "DC":
            parts.append(f"{g['amp']:.3g} V pk")
        if g.get("offset") is not None:
            parts.append(f"offset {g['offset']:+.3g} V")
        self.gen_actual.setText("Output: " + ", ".join(parts))

    def _show_trig_state(self, mode):
        """Plot indicator for the frame on screen: Trig'd / Auto / Free run; None clears it."""
        self.trig_state.setText({"trig": "Trig'd", "auto": "Auto (no trigger)",
                                 "free": "Free run"}.get(mode, ""))
        self.trig_state.setColor("#2ca02c" if mode == "trig" else "#b8860b")
        self._place_trig_state()

    def _on_frame(self, fr):
        worker = self.sender()
        if worker is None or worker is not self.worker:
            return                       # a frame from a stopped worker: ignore, don't ack
        try:
            self.last_frame = fr
            fs, k = fr["fs"], fr["trig_idx"]
            for i, y in enumerate(fr["ys"]):
                if y is None:
                    self.curves[i].setData([], [])
                    continue
                t = (np.arange(len(y)) - k) / fs
                self.curves[i].setData(t, y)
            self._show_trig_state(fr["mode"])
            self._show_meas(fr)
            if not self._status_is_error():
                self._set_status("Running" if worker and not worker.single else "Captured")
        finally:
            if worker is not None:
                worker.ack()

    def _on_failed(self, msg):
        if self._stale_sender():
            # an error of a worker stopped synchronously (a tab change) is not lost: shown
            # in the status line, no dialog, as long as no new worker runs (review BOD9-9)
            if self.worker is None:
                self._set_status(f"Error: {msg}", error=True)
            return
        self._set_status(f"Error: {msg}", error=True)
        QMessageBox.critical(self, "Oscilloscope error", msg)

    def _show_meas(self, fr):
        self.meas.setText(self._meas_table(*(
            [(fr["meas"][i] if fr and fr["meas"][i] else None) if self.ch_en[i].isChecked()
             else False for i in range(2)]), max(self._probe_k)))
        partial = any(fr and m and m.get("partial") for m in (fr or {}).get("meas", ()))
        self.meas.setToolTip(
            "Vrms (AC) and mean (DC) are taken over whole periods (first to last rising "
            "crossing);\nfrequency is a least-squares fit over all crossings (needs 2 periods)."
            + ("\n* Less than one full period on screen: Vrms and mean are over the whole "
               "trace\n  and depend on where it starts; use a longer time span." if partial else ""))
        if hasattr(self, "cursor_info"):
            self._set_cursor_text()               # its rows follow the channels shown

    @staticmethod
    def _meas_widths(k=1.0):
        """Characters per value column (the font is monospaced): those of the widest values
        at probe factor k (±80 V × k, a '*' or a space after Vrms and the mean), so a value
        that changes length (999.99 Hz → 1 kHz, 9.9 → 10.1 V) never moves the columns."""
        f = max(1.0, abs(float(k)))
        w = MEAS_WIDEST
        return (len(f"{w['vpp'] * f:.4f} V"), len(f"{w['vrms'] * f:.4f} V") + 1,
                len(f"{w['mean'] * f:+.4f} V") + 1,
                max(len("* too few periods"), len(fmt_freq(999.999e3))))

    @staticmethod
    def _meas_table(m1, m2, k=1.0):
        """The channel table: m = a channel's measurements, None (no values yet) or False
        (channel off, no row); k: the largest probe factor, for the column widths."""
        wv, wr, wm, wf = ScopeTab._meas_widths(k)

        def cell(html, shown, n):
            # right-aligned: the padding goes in front (review: columns no longer jump)
            return f"<td align=right>&nbsp;&nbsp;{'&nbsp;' * max(0, n - shown)}{html}</td>"
        head = ("<tr><th></th><th align=right>&nbsp;Vpp</th><th align=right>&nbsp;Vrms (AC)</th>"
                "<th align=right>&nbsp;Mean (DC)</th><th align=right>&nbsp;Frequency</th>"
                "<th></th></tr>")
        rows = []
        for i, m in enumerate((m1, m2)):
            if m is False:
                continue
            name = f"<td style='color:{CH_COLORS[i]}'><b>CH{i + 1}</b></td>"
            if m is None:
                cells = "".join(cell("–", 1, n) for n in (wv, wr, wm, wf)) + "<td></td>"
            else:
                f = fmt_freq(m["freq"]) if m["freq"] else "–"
                nf = len(f)
                warn = "<td style='color:#c00'>&nbsp;&nbsp;OVER RANGE</td>" if m["over"] \
                    else "<td></td>"
                # less than one period on screen: Vrms / mean over the whole trace, greyed
                # + '*', and the (empty) frequency cell says why
                if m.get("partial"):
                    pa, pz = "<span style='color:#666666'>", "*</span>"
                    if not m["freq"]:
                        f = "<span style='color:#666666'>* too few periods</span>"
                        nf = len("* too few periods")
                else:
                    pa, pz = "", "&nbsp;"
                vpp, vrms, mean = (f"{m['vpp']:.4f} V", f"{m['vrms']:.4f} V",
                                   f"{m['mean']:+.4f} V")
                cells = (cell(vpp, len(vpp), wv)
                         + cell(f"{pa}{vrms}{pz}", len(vrms) + 1, wr)
                         + cell(f"{pa}{mean}{pz}", len(mean) + 1, wm)
                         + cell(f, nf, wf) + warn)
            rows.append(f"<tr>{name}{cells}</tr>")
        return f"<table cellspacing=4>{head}{''.join(rows)}</table>"
