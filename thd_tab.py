"""
FFT tab (harmonic distortion, THD+N, SNR, spectrum) for the HS3 analyzer GUI.

    tab = ThdTab(busy=guard)      # guard: try_acquire(owner) -> bool, release(owner)
    ...
    tab.shutdown()                # on window close

The instrument is opened only while measuring (or running continuously) and
released afterwards, with the generator stopped and its output disabled.
Maths lives in thd_analysis.py (numpy only).

Run standalone for testing:  python thd_tab.py
"""

import copy
import csv
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout,
    QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

import thd_analysis as ta
from dut_info import dut_rows
from hs3_common import (COUPLING_TIP, HS3_FS_MAX, HS3_RECORD_MAX, Aborted, close_instrument, driver_error,
                        hw_range, no_test_signal, note_serial, probe_factors, real_limits, wait)

try:                                   # shared helpers (no Qt, no circular import)
    from si_units import fmt_freq, fmt_rate, parse_freq
except ImportError:                    # pragma: no cover - fallback copies
    import re

    _SI = {"": 1, "k": 1e3, "K": 1e3, "m": 1e-3, "M": 1e6, "meg": 1e6}

    def parse_freq(text):
        m = re.fullmatch(r"\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*(meg|[kKmM]?)\s*(?:[hH][zZ])?\s*",
                         text)
        if not m:
            raise ValueError(f"Can't read frequency '{text}'. Use e.g. 10, 1k, 2.5M or 1e6.")
        return float(m.group(1)) * _SI[m.group(2)]

    def fmt_freq(f):
        for div, unit in ((1e6, "MHz"), (1e3, "kHz")):
            if f >= div * 0.999999:
                return f"{f / div:.4g} {unit}"
        return f"{f:.4g} Hz"

    def fmt_rate(fs):
        for div, unit in ((1e6, "MSa/s"), (1e3, "kSa/s")):
            if fs >= div * 0.999999:
                return f"{fs / div:.4g} {unit}"
        return f"{fs:.4g} Sa/s"

OWNER = "FFT"
HS3_RANGES = [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]
# Nominal HS3 limits, only used for the settings preview and the simulator.
# The real values are read from the instrument every time it is opened.
NOMINAL_RATES = {b: (HS3_FS_MAX[b], HS3_RECORD_MAX) for b in (16, 14, 12)}
GEN_FMIN = 1.0      # Hz: as tiepie_gui.GEN_FMIN (one capture below 1 Hz takes minutes)
GEN_FMAX = 2e6
WAVEFORMS = ["Sine", "Square", "Triangle"]
RECORD_LENGTHS = [8192, 16384, 32768, 65536, 131072]
CLIP_FRACTION = 0.97      # |x| above this fraction of the range counts as clipping
HEADROOM = 1.15           # auto range: range >= 1.15 x peak
SIM_EXT_FREQ = 997.0      # simulated "external" source
# External source without a hint: the peak found must hold at least this share of the
# record's AC power to count as the fundamental (a square wave's holds 81 %), so a
# noise bin is never taken for it (review FFT-R3-1).
PROBE_TONE_SHARE = 0.25
LINE_DB = 20.0            # a line, not the highest noise bin: this far above the level around it
MOVES_MAX = 5             # an external source that keeps moving: a result after so many moves
HUM_TOL = 0.01            # 50, 100 and 150 Hz (or 60 …) are hum within this
REPROBE_S = 3.0           # the longest record of a search while measuring: with the 86 s of the
                          # lowest rates a source switched off held the results up for 3 min
MAINS_COLOR = "#ff7f0e"                    # hum lines and supply sidebands
CH_COLORS = ("#1f77b4", "#d62728")        # same as the scope tab (dark theme: yellow / cyan)
from ref_slot import REF_COLORS, ChannelRefSlot
from scope_tab import AxisOnlyViewBox
from plot_cursors import CursorSet, SpectrumXCursor, YCursor, info_label
import spectrum_csv
import theme

CHANNEL_CHOICES = [("CH1", [0]), ("CH2", [1]), ("CH1 + CH2", [0, 1])]


class _SpectrumViewBox(pg.ViewBox):
    """With two Y axes, the mouse inside the plot moves/zooms only the frequency axis;
    each channel's level axis is moved/zoomed by the mouse on that axis. drag_hook: a
    left drag in the plot that returns True is taken (the cursors)."""
    area_x_only = False
    drag_hook = None

    def wheelEvent(self, ev, axis=None):
        if axis is None and self.area_x_only:
            axis = 0
        super().wheelEvent(ev, axis)

    def mouseDragEvent(self, ev, axis=None):
        if (axis is None and self.drag_hook is not None and ev.button() == Qt.LeftButton
                and self.drag_hook(ev)):
            ev.accept()
            return
        if axis is None and self.area_x_only:
            axis = 0
        super().mouseDragEvent(ev, axis)


def fmt_freq_precise(f):
    for div, unit in ((1e6, "MHz"), (1e3, "kHz")):
        if f >= div * 0.999999:
            return f"{f / div:.7g} {unit}"
    return f"{f:.7g} Hz"


def fmt_volt(v):
    if v != v:
        return "–"
    for div, unit in ((1, "V"), (1e-3, "mV"), (1e-6, "µV")):
        text = f"{v / div:.4g}"
        if abs(float(text)) >= 1:       # the rounded value: 0.99996 V is 1 V, not 1000 mV
            return f"{text} {unit}"
    return f"{v / 1e-9:.4g} nV"


def fmt_pct(p):
    if p != p:
        return "–"
    return f"{p:#.4g} %" if p >= 1e-4 else f"{p:.3e} %"


def check_band(f0, f_low, bandwidth):
    """The fundamental must lie inside the THD+N band; otherwise THD+N / SNR are
    meaningless. Raises ValueError with a message for the user."""
    if bandwidth is not None and f0 >= bandwidth:
        raise ValueError(f"The THD+N bandwidth ({fmt_freq(bandwidth)}) must be above the "
                         f"fundamental ({fmt_freq(f0)}). Leave it empty for Nyquist.")
    if f_low and f0 <= f_low:
        raise ValueError(f"The THD+N low edge ({fmt_freq(f_low)}) must be below the "
                         f"fundamental ({fmt_freq(f0)}).")


def range_list(dev, ch):
    """The input ranges of channel `ch` (V at the probe tip: they differ per channel with
    different probe factors)."""
    f = getattr(dev, "range_list", None)
    return f(ch) if f is not None else dev.ranges


def pick_range(ranges, peak, current, clipped):
    """Auto range: one step up when clipping, else the smallest range with headroom."""
    if clipped:
        bigger = [r for r in ranges if r > current * 1.0001]
        return bigger[0] if bigger else current
    fitting = [r for r in ranges if r >= peak * HEADROOM]
    return fitting[0] if fitting else ranges[-1]


# --------------------------------------------------------------------------- #
# Frequency axis: Hz / kHz / MHz labels, linear or log, no SI auto-prefix
# --------------------------------------------------------------------------- #
class HzAxis(pg.AxisItem):
    def __init__(self):
        super().__init__(orientation="bottom")
        self.enableAutoSIPrefix(False)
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
        if span > 0 and size / span > 220:
            labelled += [v for v in minors if round(10 ** (v - math.floor(v))) in (2, 5)]
        self._labelled = labelled
        return [(1.0, majors), (0.1, minors)]

    def tickStrings(self, values, scale, spacing):
        if self.logMode:
            return [fmt_freq(10 ** v) if any(abs(v - u) < 1e-9 for u in self._labelled)
                    else "" for v in values]
        top = max((abs(v) for v in values), default=0)
        div, unit = (1e6, "MHz") if top >= 1e6 else (1e3, "kHz") if top >= 1e3 else (1, "Hz")
        dec = max(0, -int(math.floor(math.log10(spacing / div) + 1e-9))) if spacing > 0 else 0
        return [f"{v / div:.{dec}f} {unit}" if v != 0 else "0" for v in values]


# --------------------------------------------------------------------------- #
# Instrument back-ends
# --------------------------------------------------------------------------- #
class Hs3Backend:
    """HS3 scope + generator, configured for FFT / distortion capture on one or both channels."""

    def __init__(self, channels, coupling_ac, timeout=15.0, should_stop=None, status=None):
        import libtiepie
        self.lt = lt = libtiepie
        self.chs = list(channels)
        self.scp = self.gen = None
        self.serial = None
        self.k = probe_factors()            # V at the probe tip = V at the HS3 × k
        t0 = time.time()
        last = "no instrument found"
        while True:
            try:
                lt.device_list.update()
                for item in lt.device_list:
                    if item.can_open(lt.DEVICETYPE_OSCILLOSCOPE) and \
                       item.can_open(lt.DEVICETYPE_GENERATOR):
                        self.serial = item.serial_number
                        self.scp = item.open_oscilloscope()
                        self.gen = item.open_generator()
                        note_serial(self.gen, self.serial)
                        break
            except Exception as e:          # e.g. opened by another program
                last = f"{type(e).__name__}: {e}"
                close_instrument(self)
            if self.scp is not None:
                break
            if should_stop and should_stop():
                raise InterruptedError        # a Stop in the retry is not a failure (FFT4-3)
            if time.time() - t0 > timeout:
                raise RuntimeError("Could not open a TiePie instrument with scope and "
                                   f"generator ({last}). Is it plugged in and not in use "
                                   "by another program?")
            if status:
                status(f"Instrument not available, retrying… ({time.time() - t0:.0f} s)")
            time.sleep(2)

        try:
            scp = self.scp
            scp.measure_mode = lt.MM_BLOCK
            scp.pre_sample_ratio = 0
            for i, ch in enumerate(scp.channels):
                ch.enabled = i in self.chs
                ch.trigger.enabled = False
                if i in self.chs:
                    ch.coupling = lt.CK_ACV if coupling_ac else lt.CK_DCV
            scp.trigger.timeout = 0             # no trigger source -> start at once
            self._hw_ranges = sorted(scp.channels[self.chs[0]].ranges)
            self.ranges = self.range_list(self.chs[0])
        except Exception:
            close_instrument(self)              # don't leave the HS3 claimed
            raise

    def rates(self):
        # sample_rate_max / record_length_max overstate what the HS3 accepts (see
        # hs3_common.real_limits), so read back the real ones
        scp, out = self.scp, {}
        for bits in (16, 14, 12):
            scp.resolution = bits
            out[bits] = real_limits(scp)
        self._fs_max = {b: v[0] for b, v in out.items()}
        return out

    def configure(self, bits, fs, n, fs_min=None):
        scp = self.scp
        scp.resolution = bits
        scp.record_length = n               # set before and after: each may limit the other
        fmax = getattr(self, "_fs_max", {}).get(bits) or real_limits(scp)[0]
        target = fs
        for _ in range(25):                 # rates are discrete: step up if rounded too low
            scp.sample_rate = min(target, fmax)
            act = scp.sample_rate
            if fs_min is None or act >= fs_min * 0.999 or act >= fmax * 0.999:
                break
            target = max(target * 1.2, fs_min)
        scp.record_length = n
        return float(scp.sample_rate), int(scp.record_length)

    def range_list(self, ch):
        return [r * self.k[ch] for r in self._hw_ranges]

    def set_range(self, v, ch):
        c = self.scp.channels[ch]
        c.range = hw_range(self._hw_ranges, v, self.k[ch])
        return float(c.range) * self.k[ch]

    def start_gen(self, kind, f, amplitude):
        lt, gen = self.lt, self.gen
        gen.signal_type = {"Sine": lt.ST_SINE, "Square": lt.ST_SQUARE,
                           "Triangle": lt.ST_TRIANGLE}[kind]
        gen.frequency = f
        gen.amplitude = amplitude
        gen.offset = 0
        if kind != "Sine":
            try:
                gen.symmetry = 0.5
            except Exception:
                pass
        gen.output_enable = True
        gen.start()
        return float(gen.frequency)

    def set_amplitude(self, amplitude):
        """Generator limit lowered mid-run (Amplifier tab): the HS3 generator follows."""
        self.gen.amplitude = amplitude

    def capture(self, should_stop=None):
        scp = self.scp
        scp.start()
        deadline = time.time() + scp.record_length / scp.sample_rate + 5
        while not scp.is_data_ready:
            if should_stop and should_stop():
                raise InterruptedError
            if time.time() > deadline:
                raise TimeoutError("Capture did not complete.")
            time.sleep(0.005)
        data = scp.get_data()
        return [np.asarray(data[ch], dtype=float) * self.k[ch] for ch in self.chs]

    def close(self):
        return close_instrument(self)


class SimBackend:
    """Synthetic signal source with the HS3's ranges, resolutions and rate steps.
    CH1 gets the source; CH2 the source through a simulated device (gain 0.8,
    extra 0.3 % H3), so the two channels differ visibly."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.chs = list(cfg.channels)
        self.ranges = list(HS3_RANGES)
        self.rng = np.random.default_rng()
        self.kind, self.f, self.amp = "Sine", SIM_EXT_FREQ, 1.0   # external default
        self.range = {0: 8.0, 1: 8.0}
        self.bits, self.fs, self.n = 16, 1e5, 65536

    def rates(self):
        return dict(NOMINAL_RATES)

    def configure(self, bits, fs, n, fs_min=None):
        fmax, rlmax = NOMINAL_RATES[bits]
        def snap(t):                       # HS3-like: fmax / 2^k, rounded down
            k = max(0, math.ceil(math.log2(fmax / min(t, fmax)) - 1e-9))
            return fmax / 2 ** k
        act = snap(fs)
        if fs_min and act < fs_min * 0.999:
            act = min(fmax, fmax / 2 ** max(0, math.floor(math.log2(fmax / fs_min) + 1e-9)))
        self.bits, self.fs, self.n = bits, act, min(n, rlmax)
        return self.fs, self.n

    def set_range(self, v, ch):
        self.range[ch] = min(r for r in self.ranges if r >= v * 0.9999)
        return self.range[ch]

    def start_gen(self, kind, f, amplitude):
        self.kind, self.f, self.amp = kind, f, amplitude
        return f

    def set_amplitude(self, amplitude):
        self.amp = amplitude

    def capture(self, should_stop=None):
        delay = min(self.n / self.fs, 0.15)
        if should_stop is None:
            time.sleep(delay)
        else:
            end = time.monotonic() + delay
            while True:
                if should_stop():
                    raise InterruptedError
                rem = end - time.monotonic()
                if rem <= 0:
                    break
                before = time.monotonic()
                time.sleep(min(rem, 0.02))
                if time.monotonic() - before < 1e-4:
                    break                  # sleep patched out (tests): no real waiting
            if should_stop():
                raise InterruptedError
        c = self.cfg
        phase = self.rng.uniform(0, 2 * np.pi)
        out = []
        for ch in self.chs:
            harm = list(c.sim_harm) if self.kind == "Sine" else None
            amp = self.amp
            if ch == 1:                       # simulated device between CH1 and CH2
                amp *= 0.8
                if harm is not None:
                    harm = (harm + [0.0, 0.0])[:max(2, len(harm))]
                    harm[1] += 0.3
            x = ta.synth(self.kind.lower(), self.f, amp, self.fs, self.n,
                         harmonics_pct=harm, noise_rms=c.sim_noise, phase=phase, rng=self.rng)
            hum = getattr(c, "sim_hum", 0.0)
            if hum > 0:          # a tube amplifier's hum (50 / 100 / 150 Hz) and its supply
                fm = getattr(c, "mains", 50.0) * 1.0006  # ripple modulating the signal
                t = np.arange(self.n) / self.fs + self.rng.uniform(0, 1)
                ripple = np.cos(2 * np.pi * 2 * fm * t)
                x = x * (1 + 0.5 * hum * ripple)     # AM: sidebands at f0 ± 2·mains
                for k, rel in ((1, 0.3), (2, 1.0), (3, 0.2)):
                    x = x + math.sqrt(2) * hum * rel * np.cos(2 * np.pi * k * fm * t + k)
            r = self.range[ch]
            q = 2 * r / 2 ** self.bits
            out.append(np.clip(np.round(x / q) * q, -r, r - q))
        return out

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Measurement worker
# --------------------------------------------------------------------------- #
class ThdWorker(QThread):
    result = Signal(object)
    status = Signal(str)
    info = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._new_amp = None
        self._low_tried = False     # external source: a tone below the first bins was looked for
        self._clear = None          # freqs and spectrum of the last result with a clear tone
        self._seen = None           # … f0 and spectrum of the last result with a clear tone
        self._hum_f = None          # … it was left for this frequency, a mains harmonic
        self._probed = None         # the line _probe found

    def stop(self):
        self._stop = True

    def set_amplitude(self, amplitude):
        """Generator limit lowered while the run continues (Amplifier tab): the generator
        follows before the next capture (review FFT5-1, as the Bode and Balance sweeps)."""
        self._new_amp = float(amplitude)

    def _stopping(self):
        return self._stop

    def _adopt_amplitude(self, dev=None):
        """Adopt a generator limit lowered while the run is in progress (review FFT5-1,
        LIM6-2). Returns True when the amplitude changed."""
        new = self._new_amp
        if new is None or self.cfg.source != "gen" or new == self.cfg.amplitude:
            return False
        self.cfg.amplitude = new
        if dev is not None and hasattr(dev, "set_amplitude"):
            dev.set_amplitude(new)
        return True

    def _poll(self, dev):
        """Poll callback for a capture: stops on request and lowers the generator at once
        when the limit was lowered meanwhile."""
        def should_stop():
            self._adopt_amplitude(dev)
            return self._stop
        return should_stop

    def run(self):
        c = self.cfg
        dev = None
        try:
            if self._stop:                       # Stop already pressed (FFT6-1)
                self.status.emit("Stopped")
                return
            self.status.emit("Opening instrument…")
            if c.simulate:
                dev = SimBackend(c)
            else:
                dev = Hs3Backend(c.channels, c.coupling_ac, timeout=c.open_timeout,
                                 should_stop=self._stopping, status=self.status.emit)
            if self._stop:                       # Stop pressed while opening (FFT6-1)
                self.status.emit("Stopped")
                return
            if c.source != "gen":           # measured with an external source: a generator that
                no_test_signal(dev)         # did not switch off before is still on (R24-11)
            rates = dev.rates()
            self.rates = rates
            self._adopt_amplitude(dev)
            if self._stop:
                self.status.emit("Stopped")
                return

            chs = list(c.channels)
            # input ranges (one per channel): a first guess, refined by auto ranging below
            if c.range is None:
                guess = c.amplitude * HEADROOM if c.source == "gen" else 8.0
                first = [min([r for r in range_list(dev, ch) if r >= guess],
                             default=range_list(dev, ch)[-1]) for ch in chs]
                rng = [dev.set_range(r, ch) for r, ch in zip(first, chs)]
            else:
                rng = [dev.set_range(c.range, ch) for ch in chs]

            f_gen = None
            if c.source == "gen":
                self._adopt_amplitude(dev)        # before start_gen (LIM6-2)
                if self._stop:
                    self.status.emit("Stopped")
                    return
                f_gen = dev.start_gen(c.waveform, c.freq, c.amplitude)
                f0 = f_gen
                # let the generator settle, but stop at once and follow a lowered limit
                wait(0.2, self._poll(dev))
                self._adopt_amplitude(dev)
            else:
                f0 = c.hint
            if self._stop:
                self.status.emit("Stopped")
                return

            if c.auto_acq and f0 is None:
                self.status.emit("Looking for the fundamental…")
                f0, rng = self._probe(dev, rates, rng)
            bits, fs_act, n_act, rng = self._acquisition(dev, rates, f0, rng)

            first, moves = True, 0
            self.status.emit("Measuring…" if not c.continuous else "Measuring continuously…")
            while not self._stop:
                self._adopt_amplitude(dev)
                amp_used = c.amplitude
                caps, clipped = [], [False] * len(chs)     # caps: list of [x per channel]
                while len(caps) < c.n_avg and not self._stop:
                    if self._stop:
                        raise InterruptedError
                    self._adopt_amplitude(dev)
                    before = c.amplitude
                    xs = dev.capture(self._poll(dev))
                    changed = self._adopt_amplitude(dev) or c.amplitude != before
                    if changed or c.amplitude != amp_used:
                        # limit lowered while capturing: restart the average at the new level
                        amp_used = c.amplitude
                        caps = []
                        clipped = [False] * len(chs)
                        continue
                    clip = [bool(np.max(np.abs(x)) >= CLIP_FRACTION * r)
                            for x, r in zip(xs, rng)]
                    if any(clip) and c.range is None:
                        changed = []
                        for i, ch in enumerate(chs):
                            if clip[i]:
                                new = pick_range(range_list(dev, ch), 0, rng[i], True)
                                if new != rng[i]:
                                    rng[i] = dev.set_range(new, ch)
                                    changed.append(f"CH{ch + 1} {rng[i]:g} V")
                        if changed:
                            self.status.emit(f"Clipping: range up to {', '.join(changed)}, "
                                             "restarting average")
                            caps = []
                            continue
                    clipped = [a or b for a, b in zip(clipped, clip)]
                    caps.append(xs)
                if self._stop and len(caps) < c.n_avg:     # discard a partial average
                    break
                per, note = [], None
                for i, ch in enumerate(chs):
                    xi = [xs[i] for xs in caps]
                    res = ta.analyze(xi, fs_act, f0_hint=f0, n_harmonics=c.n_harm,
                                     window=c.window, bandwidth=c.bandwidth, f_low=c.f_low,
                                     full_scale=rng[i], mains=getattr(c, "mains", 50.0))
                    if i == 0 and c.source == "ext":
                        was = f0
                        f0, moved, note = self._follow(res, xi, f0)
                        if moved or note:
                            f0, moved, note = self._other_channel(caps, chs, fs_act, was) or (
                                f0, moved, note)
                        moves = moves + 1 if moved else 0
                        if 0 < moves <= MOVES_MAX:
                            break
                        if moved:
                            note = ("the source's frequency keeps changing: these readings are "
                                    "not of a steady tone")
                        self._low_tried = self._low_tried and note is not None
                    if not note:
                        check_band(res.f0, c.f_low, c.bandwidth)
                    per.append(dict(ch=ch, res=res, x=xi[-1], range=rng[i],
                                    clipped=clipped[i]))
                if not per:
                    # the external source has another frequency now: found anew, with the
                    # rate and the ranges for it, and measured again (review DS20-1)
                    self.status.emit("The source has another frequency: measuring again…"
                                     if f0 != was else "Looking for the fundamental…")
                    if c.auto_acq:
                        try:
                            f, rng = self._probe(dev, rates, rng, REPROBE_S)
                            if not self._background(self._probed):
                                f0 = f
                        except RuntimeError:
                            pass                      # as found in this record
                    self._hum_f = f0 if self._is_hum(f0) else None
                    if c.auto_acq:
                        bits, fs_act, n_act, rng = self._acquisition(dev, rates, f0, rng)
                        first = True
                    continue
                # the result carries its own frozen settings: the worker's cfg keeps
                # changing in a continuous run, the previous result must not (LIM6-2)
                self.result.emit(dict(chans=per, fs=fs_act, bits=bits, f_gen=f_gen,
                                      first=first, n_avg=len(caps), n=n_act,
                                      cfg=copy.copy(c), note=note))
                first = False
                if c.range is None:                    # down-range if the signal shrank
                    for i, ch in enumerate(chs):
                        peak = max(np.max(np.abs(xs[i])) for xs in caps)
                        new = pick_range(range_list(dev, ch), peak, rng[i], False)
                        if new < rng[i]:
                            rng[i] = dev.set_range(new, ch)
                if not c.continuous:
                    break
            if self._stop and first:
                self.status.emit("Stopped")
            # otherwise the last result's status line (with any clipping warning) stays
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

    def _acquisition(self, dev, rates, f0, rng):
        """Resolution, rate and record for a fundamental at f0 (or the ones chosen), then the
        ranges. Returns (bits, fs, n, ranges)."""
        c = self.cfg
        if c.auto_acq:
            bits, fs, ok = ta.choose_acquisition(
                f0, c.n_harm, c.record_length, {b: v[0] for b, v in rates.items()})
            fs_min = 2 * 1.25 * c.n_harm * f0 if ok else None
            # The reported maximum rate can depend on record length etc.: if the
            # rate actually set is too low, fall back to the next lower resolution.
            for b in [b for b in sorted(rates, reverse=True) if b <= bits]:
                n = min(c.record_length, rates[b][1])
                fs_act, n_act = dev.configure(b, fs if b == bits else max(fs, fs_min or 0),
                                              n, fs_min=fs_min)
                bits = b
                if fs_min is None or fs_act >= fs_min * 0.999:
                    break
            # Bins of <= ~2 Hz (longer record, up to the instrument's maximum), so
            # mains sidebands (f0 +/- 50 / 100 Hz) stay outside the component lobes.
            n_want = ta.choose_record(fs_act, n_act, rates[bits][1])
            if n_want > n_act:
                fs_act, n_act = dev.configure(bits, fs_act, n_want, fs_min=fs_min)
        else:
            bits, fs = c.bits, c.fs
            n = min(c.record_length, rates[bits][1])
            fs_act, n_act = dev.configure(bits, fs, n)
        info = (f"{bits} bit · {fmt_rate(fs_act)} · {n_act} pts "
                f"({n_act / fs_act * 1e3:.4g} ms) · bin {fs_act / n_act:.4g} Hz")
        lobe = ta.lobe_hz(c.window, fs_act / n_act)
        if lobe > ta.LOBE_WARN_HZ:
            info += f" · ⚠ lobe ±{lobe:.0f} Hz"
        self.info.emit(info)
        if c.range is None:
            self.status.emit("Auto ranging…")
            rng = self._autorange(dev, rng)
        if self._stop:
            raise InterruptedError
        return bits, fs_act, n_act, rng

    def _follow(self, res, recs, f0):
        """External source: is the peak found within ±10 % of f0 (res, of the records recs) the
        fundamental? Returns (where to look from now on, moved, note). A drift is followed. One
        that went further, or off, left the highest noise bin there, or another line's harmonic,
        and that was followed from then on, with a THD of noise and no message (review DS20-1).
        The fundamental holds PROBE_TONE_SHARE of the record's AC power. A smaller line at the
        hint typed in is kept, with a note (a small tone in hum). Else the whole band is looked
        at: moved, when another line holds that share, or most of the power is below the first
        bins searched; else a line is followed, with that note, and noise is said to be noise.
        A line that was there beside the tone, or outside the THD+N band, is not moved to: a
        source switched off, or turned down below the hum, was measured as 100 Hz, or ended the
        run at the low edge."""
        c = self.cfg
        ac = float(np.mean([np.var(x) for x in recs]))
        share = res.v1_rms ** 2 / ac if ac > 0 else 0.0
        near = np.abs(res.freqs - res.f0)
        around = (near < max(0.1 * res.f0, 40 * res.df)) & (near > 1.5 * res.lobe_hz)
        line = np.any(around) and res.v1_rms >= 10 ** (LINE_DB / 20) * float(
            np.median(res.spectrum_vrms[around]))
        if share >= PROBE_TONE_SHARE:
            if self._hum_f and abs(res.f0 / self._hum_f - 1) < 0.01:
                return res.f0, False, (f"{fmt_freq(res.f0)} is a mains harmonic: is the source "
                                       "on, or is this hum?")
            self._hum_f = None
            # what was there "before" (_background): the lower of the last two clear spectra,
            # bin by bin. An average during which the source changed frequency holds both
            # tones, and the new one was then taken for hum for good (review DS21-1)
            v, was, self._clear = res.spectrum_vrms, self._clear, (res.freqs, res.spectrum_vrms)
            if was is not None and len(was[0]) == len(res.freqs) and was[0][1] == res.freqs[1]:
                v = np.minimum(was[1], v)
            self._seen = (res.f0, res.freqs, v)
            if c.hint and abs(res.f0 / c.hint - 1) > 0.1:
                return res.f0, False, (f"nothing near the hint ({fmt_freq(c.hint)}): measured at "
                                       f"{fmt_freq(res.f0)}")
            return res.f0, False, None
        small = (f"the line at {fmt_freq(res.f0)} holds only {100 * share:.2g} % of the signal's "
                 "power: is that the fundamental?")
        if line and c.hint and abs(res.f0 / c.hint - 1) <= 0.1:
            return f0, False, small
        other = ""
        try:
            r = ta.analyze(recs, res.fs, n_harmonics=2, window=c.window)
            if r.v1_rms ** 2 >= PROBE_TONE_SHARE * ac:
                other = self._background(r)
                if not other:
                    return r.f0, True, None
        except ValueError:
            pass
        if c.auto_acq and not self._low_tried and not other:
            p = np.mean([np.abs(np.fft.rfft((x - np.mean(x)) * np.hanning(len(x)))) ** 2
                         for x in recs], axis=0)
            if p[:2 * int(res.lobe_hz / res.df) + 4].sum() > 0.5 * p.sum():
                self._low_tried = True              # once: it may be drift
                return f0, True, None
        if line:
            return res.f0, False, small
        return f0, False, (f"no clear fundamental near {fmt_freq(f0 or res.f0)}: is the source "
                           f"on? {other or 'These readings are noise'}")

    def _background(self, r):
        """Why the line r found is not the source's tone, "" when it may be: outside the THD+N
        band, where it can't be measured, or there already beside the last clear tone at half
        its level or more (hum; not that tone itself or a harmonic of it, where a new source
        can be)."""
        c = self.cfg
        if r is None:
            return ""
        if (c.f_low and r.f0 <= c.f_low) or (c.bandwidth and r.f0 >= c.bandwidth):
            return f"The line at {fmt_freq(r.f0)} lies outside the THD+N band"
        if self._seen is None:
            return ""
        f0, f, v = self._seen
        tol = max(0.005 * r.f0, 2 * (f[1] - f[0]))
        k = round(r.f0 / f0)
        near = np.abs(f - r.f0) <= tol
        if (k >= 1 and abs(r.f0 - k * f0) <= tol or not near.any()
                or r.v1_rms >= 2 * float(np.max(v[near]))):
            return ""
        return f"The line at {fmt_freq(r.f0)} was there before (hum?)"

    def _is_hum(self, f):
        """f, where a run that had a clear tone went to, is 1 … 3 × the mains."""
        return bool(self._seen and f) and self._mains_line(f)

    def _mains_line(self, f):
        mains = getattr(self.cfg, "mains", 50.0)
        k = round(f / mains)
        return 1 <= k <= 3 and abs(f / (k * mains) - 1) < HUM_TOL

    def _other_channel(self, caps, chs, fs, f0):
        """CH1 has no clear tone at f0, but another channel measured has: CH1's lead is off, or
        its amplifier. (f0, not moved, note) then, else None."""
        for i in range(1, len(chs)):
            xi = [xs[i] for xs in caps]
            ac = float(np.mean([np.var(x) for x in xi]))
            try:
                r = ta.analyze(xi, fs, f0_hint=f0, n_harmonics=2, window=self.cfg.window)
            except ValueError:
                continue
            if ac > 0 and r.v1_rms ** 2 >= PROBE_TONE_SHARE * ac:
                return r.f0, False, (f"no clear fundamental at CH{chs[0] + 1}: measured at the "
                                     f"{fmt_freq(r.f0)} of CH{chs[i] + 1}")
        return None

    def _autorange(self, dev, rng):
        """rng: list of ranges, one per measured channel (changed in place and returned)."""
        chs = list(self.cfg.channels)
        stable, attempts = 0, 0
        while stable < 8 and attempts < 16:
            if self._stop:
                raise InterruptedError
            attempts += 1
            self._adopt_amplitude(dev)
            before = self.cfg.amplitude
            xs = dev.capture(self._poll(dev))
            if self._adopt_amplitude(dev) or self.cfg.amplitude != before:
                continue                 # drive changed: range the signal at its new level
            stable += 1
            done = True
            for i, (x, ch) in enumerate(zip(xs, chs)):
                peak = float(np.max(np.abs(x)))
                new = pick_range(range_list(dev, ch), peak, rng[i], peak >= CLIP_FRACTION * rng[i])
                if new != rng[i]:
                    rng[i] = dev.set_range(new, ch)
                    done = False
            if done:
                break
        return rng

    def _probe(self, dev, rates, rng, t_max=math.inf):
        """Find an unknown external fundamental: fast capture, then slower if it's low, with
        records of up to about t_max (s)."""
        bits = 14 if 14 in rates else max(rates)
        fs = rates[bits][0]
        n = min(65536, rates[bits][1])
        f0 = None
        for _ in range(6):
            if self._stop:
                raise InterruptedError
            self._adopt_amplitude(dev)
            fs_act, n_act = dev.configure(bits, fs, n)
            if self.cfg.range is None:
                rng = self._autorange(dev, rng)
            if self._stop:
                raise InterruptedError
            self._adopt_amplitude(dev)
            found = None
            for x in dev.capture(self._poll(dev)):
                # the first measured channel with a clear tone, one that is not the mains
                # when there is one: CH1 may have no signal, or hum (review DS21-4)
                try:
                    r = ta.analyze(x, fs_act, n_harmonics=2, window=self.cfg.window)
                except ValueError:
                    continue
                # A tone that sits inside the DC lobe at this rate (below ~95 Hz at
                # 3.125 MSa/s) is not searched, so the largest bin left is just noise
                # far from DC. Accept a peak only if it really is the signal: its lobe
                # must hold a good share of the record's AC power. Otherwise try the
                # next lower rate (review FFT-R3-1).
                ac = float(np.var(x))
                if ac > 0 and r.v1_rms ** 2 >= PROBE_TONE_SHARE * ac:
                    if not self._mains_line(r.f0):
                        found = r
                        break
                    found = found or r
            if found is not None:
                f0, self._probed = found.f0, found
                if found.f0 / found.df > 200:
                    return f0, rng
            if fs_act / 10 < 200 or n_act / fs_act >= 0.5 * t_max:
                break
            fs = fs_act / 10
            if n > t_max * fs:                  # the last one: as long as it may be
                n = 2 ** int(math.log2(t_max * fs))
        if f0 is None:
            raise RuntimeError("Could not find a fundamental in the input signal.")
        return f0, rng


# --------------------------------------------------------------------------- #
# FFT tab
# --------------------------------------------------------------------------- #
class ThdTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.setup = None           # the Amplifier tab (load, limits), set by the main window
        self.busy = busy
        self.worker = None
        self.last = None              # last result dict
        self.last_cfg = None
        self.h2_min = {}              # channel -> (lowest H2 %, upper limit) since Start
        self._holding = False
        self._stopping = False        # Stop pressed: a late result must not change the status
        self.open_timeout = 15.0      # s to keep retrying if the instrument is busy
        self._rates = dict(NOMINAL_RATES)
        self._labels = []
        self._export_dir = None       # folder of the last export (default: Documents)

        # ---- signal source ----
        self.source = QComboBox()
        self.source.addItems(["Internal generator", "External signal"])
        self.waveform = QComboBox()
        self.waveform.addItems(WAVEFORMS)
        self.waveform.setToolTip("Square and triangle are for testing: their ideal THD over "
                                 "H2–H10 is 42.88 % and 12.05 %.")
        self.freq = QLineEdit("997")
        self.freq.setToolTip("Hz. Accepts 1000, 1k, 2.5M, 1e6 …  (HS3 generator: up to 2 MHz)\n"
                             "997 Hz rather than 1 kHz: not a multiple of 50 / 60 Hz, so mains\n"
                             "hum and rectifier buzz (100, 200 … Hz) don't land on the harmonics.")
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.01, 12)
        self.amplitude.setDecimals(3)
        self.amplitude.setSingleStep(0.1)
        self.amplitude.setValue(1.0)
        self.amplitude.setSuffix(" V pk")
        self.hint = QLineEdit()
        self.hint.setPlaceholderText("auto")
        self.hint.setToolTip("Optional: approximate fundamental frequency of the external "
                             "signal. Leave empty to find the largest peak.")
        src_form = QFormLayout()
        src_form.addRow("Source", self.source)
        src_form.addRow("Waveform", self.waveform)
        src_form.addRow("Frequency", self.freq)
        src_form.addRow("Amplitude", self.amplitude)
        src_form.addRow("Fundamental hint", self.hint)
        self.src_form = src_form
        src_box = QGroupBox("Signal source")
        src_box.setLayout(src_form)

        # ---- input ----
        self.channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            self.channel.addItem(name, chs)
        self.channel.setToolTip("CH1 + CH2: both channels are captured together and analysed\n"
                                "separately (each with its own auto range).")
        self.range = QComboBox()
        self.range.addItem("Auto", None)
        for r in HS3_RANGES:
            self.range.addItem(f"±{r:g} V", float(r))
        self.range.setToolTip("Auto: smallest range that doesn't clip, with ~15 % headroom.\n"
                              "Re-measures if a capture clips.")
        self.coupling = QComboBox()
        self.coupling.addItems(["DC", "AC"])
        self.coupling.setToolTip(COUPLING_TIP)
        in_form = QFormLayout()
        in_form.addRow("Channel", self.channel)
        in_form.addRow("Range", self.range)
        in_form.addRow("Coupling", self.coupling)
        in_box = QGroupBox("Input")
        in_box.setLayout(in_form)

        # ---- analysis ----
        self.n_harm = QSpinBox()
        self.n_harm.setRange(2, 50)
        self.n_harm.setValue(10)
        self.n_harm.setToolTip("THD includes harmonics 2 … N")
        self.n_avg = QSpinBox()
        self.n_avg.setRange(1, 100)
        self.n_avg.setValue(4)
        self.n_avg.setToolTip("Captures per result; their power spectra are averaged.")
        self.record_length = QComboBox()
        for n in RECORD_LENGTHS:
            self.record_length.addItem(f"{n // 1024} k ({n})", n)
        self.record_length.setCurrentIndex(RECORD_LENGTHS.index(65536))
        self.window = QComboBox()
        for key in ("bh7", "bh4", "hann"):
            self.window.addItem(ta.WINDOW_NAMES[key], key)
        self.window.setToolTip(
            "7-term Blackman-Harris: sidelobes below -180 dB (recommended).\n"
            "4-term Blackman-Harris (leakage about -100 dB) and Hann (about -55 dB) leak part\n"
            "of the fundamental into the noise: when that matters, THD+N, SINAD, ENOB and SNR\n"
            "are shown grey as limits (< / >). THD is not affected.")
        self.bandwidth = QLineEdit()
        self.bandwidth.setPlaceholderText("Nyquist")
        self.bandwidth.setToolTip("Upper analysis frequency for THD+N / SNR, e.g. 20k or 80k.\n"
                                  "Empty = up to half the sample rate.")
        self.band_low = QLineEdit("20")
        self.band_low.setPlaceholderText("lowest possible")
        self.band_low.setToolTip(
            "Lower analysis frequency for THD+N / SNR. 20 Hz (default, AES17) includes mains\n"
            "hum (50 / 100 Hz) in THD+N; 400 Hz leaves hum out (a '400 Hz high-pass').\n"
            "The tile shows the band actually used: a short record can't go as low as asked.")
        an_form = QFormLayout()
        an_form.addRow("Harmonics", self.n_harm)
        an_form.addRow("Averages", self.n_avg)
        an_form.addRow("Record length", self.record_length)
        an_form.addRow("Window", self.window)
        an_form.addRow("THD+N bandwidth", self.bandwidth)
        an_form.addRow("THD+N low edge", self.band_low)
        an_box = QGroupBox("Analysis")
        an_box.setLayout(an_form)

        # ---- sampling ----
        self.auto_acq = QCheckBox("Automatic")
        self.auto_acq.setChecked(True)
        self.auto_acq.setToolTip("Highest resolution whose sample rate keeps the highest "
                                 "harmonic below 80 % of Nyquist.\nThe record is made longer "
                                 "than set (up to 128 k points) where needed for bins of\n"
                                 "≤ 2 Hz, so mains sidebands (f0 ± 50 / 100 Hz) are not counted "
                                 "as part of the fundamental or a harmonic.")
        self.resolution = QComboBox()
        self.resolution.addItems(["16", "14", "12"])
        self.fs_edit = QLineEdit("97.65625k")
        self.fs_edit.setToolTip("Sample rate, e.g. 100k, 1M. The instrument rounds it; "
                                "the actual value is shown after measuring.")
        self.acq_label = QLabel()
        self.acq_label.setWordWrap(True)
        self.acq_label.setStyleSheet("color: #444;")
        sa_form = QFormLayout()
        sa_form.addRow(self.auto_acq)
        sa_form.addRow("Resolution (bit)", self.resolution)
        sa_form.addRow("Sample rate", self.fs_edit)
        sa_form.addRow(self.acq_label)
        sa_box = QGroupBox("Sampling")
        sa_box.setLayout(sa_form)

        # ---- simulation ----
        self.simulate = QCheckBox("Simulate (no hardware)")
        self.sim_harm = QLineEdit("1, 0.5")
        self.sim_harm.setToolTip("Harmonics added to a simulated sine, in % of the "
                                 "fundamental: H2, H3, …  (1, 0.5 gives THD 1.118 %)")
        self.sim_noise = QDoubleSpinBox()
        self.sim_noise.setRange(0, 100000)
        self.sim_noise.setDecimals(1)
        self.sim_noise.setValue(50)
        self.sim_noise.setSuffix(" µV rms")
        sim_form = QFormLayout()
        sim_form.addRow(self.simulate)
        sim_form.addRow("Harmonics (%)", self.sim_harm)
        sim_form.addRow("Noise", self.sim_noise)
        self.sim_hum = QDoubleSpinBox()
        self.sim_hum.setRange(0, 1000)
        self.sim_hum.setDecimals(2)
        self.sim_hum.setValue(0)
        self.sim_hum.setSuffix(" mV rms")
        self.sim_hum.setToolTip("Hum added to the simulated signal: this at 2 × mains, 30 % at\n"
                                "mains, 20 % at 3 × mains, and the same ripple modulating the\n"
                                "signal (sidebands at f0 ± 2 × mains). 0: none.")
        sim_form.addRow("Hum", self.sim_hum)
        self.sim_form = sim_form
        sim_box = QGroupBox("Simulation")
        sim_box.setLayout(sim_form)
        sim_box.setToolTip(f"Simulated external signal: {SIM_EXT_FREQ:g} Hz, 1 V pk sine.")

        # ---- buttons / status ----
        self.measure_btn = QPushButton("Measure")
        theme.set_role(self.measure_btn, "start")
        self.cont_btn = QPushButton("Continuous")
        theme.set_role(self.cont_btn, "alt")       # blue: a second way to start
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.export_btn = QPushButton("Export CSV…")
        self.stop_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.measure_btn.clicked.connect(lambda: self.start(False))
        self.cont_btn.clicked.connect(lambda: self.start(True))
        self.stop_btn.clicked.connect(self.stop)
        # a lowered generator limit (Amplifier tab) clamps the amplitude box: the running
        # generator follows (review FFT5-1)
        self.amplitude.valueChanged.connect(self._on_amplitude_changed)
        self.export_btn.clicked.connect(self.export_csv)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)

        left = QVBoxLayout()
        for b in (src_box, in_box, an_box, sa_box, sim_box):
            left.addWidget(b)
        row1, row2 = QHBoxLayout(), QHBoxLayout()
        row1.addWidget(self.measure_btn)
        row1.addWidget(self.cont_btn)
        row2.addWidget(self.stop_btn)
        row2.addWidget(self.export_btn)
        left.addLayout(row1)
        left.addLayout(row2)
        left.addStretch()
        left_inner = QWidget()
        left_inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(left_inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        theme.fit_column(scroll)

        # ---- readout tiles ----
        tiles = QGridLayout()
        tiles.setSpacing(6)
        self.tiles = {}
        for i, (key, title) in enumerate((("thd", "THD"), ("thdn", "THD+N"),
                                          ("sinad", "SINAD"), ("snr", "SNR"),
                                          ("f0", "Fundamental"), ("mains", "Hum & supply"),
                                          ("h2", "H2 (lowest held)"))):
            tiles.addWidget(self._make_tile(key, title), 0, i)

        # ---- spectrum ----
        self.units = QComboBox()
        self.units.addItems(["dBV", "dBc"])
        self.units.setToolTip("dBV: V rms of a tone in that bin.  dBc: relative to the "
                              "fundamental.")
        self.logx = QCheckBox("Log frequency axis")
        self.show_mains = QCheckBox("Mark mains lines")
        self.show_mains.setChecked(True)
        self.show_mains.setToolTip(
            "Mark the hum lines at 1 … 10 × mains (orange ▲, labelled in Hz) and the supply\n"
            "sidebands at f0 ± 1 … 3 × mains (orange ▼, labelled ±Hz) that stand above the\n"
            "noise. The mains frequency (Amplifier tab) is measured from the strongest line.")
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("color: #444;")
        opts = QHBoxLayout()
        opts.addWidget(QLabel("Spectrum in"))
        opts.addWidget(self.units)
        opts.addWidget(self.logx)
        opts.addWidget(self.show_mains)
        self.h2_reset_btn = QPushButton("Reset H2 min")
        self.h2_reset_btn.setToolTip(
            "The H2 tile holds the lowest H2 of each channel since Start (min-hold), for\n"
            "trimming a push-pull amplifier's AC balance (or a DC balance pot) to minimum H2\n"
            "in Continuous mode. Click to start holding again, e.g. after changing the level.")
        self.h2_reset_btn.clicked.connect(self._reset_h2_min)
        opts.addWidget(self.h2_reset_btn)
        opts.addStretch()
        opts.addWidget(self.info_label)

        self.freq_axis = HzAxis()
        self.spec_vb = _SpectrumViewBox()
        self.spec_plot = pg.PlotWidget(viewBox=self.spec_vb, axisItems={"bottom": self.freq_axis})
        self.spec_plot.showGrid(x=True, y=True, alpha=0.3)
        self.spec_plot.setLabel("bottom", "Frequency")
        # second level axis (right) for CH2 in two-channel mode: own ViewBox, X linked
        pi = self.spec_plot.getPlotItem()
        self.spec_vb2 = AxisOnlyViewBox()
        self.spec_vb2.setZValue(-1)          # below the main view: it gets the plot-area mouse
        pi.scene().addItem(self.spec_vb2)
        pi.getAxis("right").linkToView(self.spec_vb2)
        self.spec_vb2.setXLink(self.spec_vb)
        self.spec_vb.sigResized.connect(self._sync_vb2)
        pi.hideAxis("right")
        # Items per (kind, channel, axis). CH2 has a set on each axis (left when it is the
        # only channel, right with two channels); items are never moved between views.
        self._items = {}
        for ch, loc in ((0, "left"), (1, "left"), (1, "right")):
            add = self.spec_plot.addItem if loc == "left" else self.spec_vb2.addItem
            c = pg.PlotDataItem(pen=pg.mkPen(CH_COLORS[ch], width=1))
            c.setDownsampling(auto=True, method="peak")
            c.setClipToView(True)
            fund = pg.PlotDataItem(pen=None, symbol="o", symbolSize=9,
                                   symbolBrush="#2ca02c", symbolPen="k")
            harm = pg.PlotDataItem(pen=None, symbol="o", symbolSize=8,
                                   symbolBrush=CH_COLORS[ch], symbolPen="k")
            hum = pg.PlotDataItem(pen=None, symbol="t1", symbolSize=9,
                                  symbolBrush=MAINS_COLOR, symbolPen="k")
            sb = pg.PlotDataItem(pen=None, symbol="t", symbolSize=9,
                                 symbolBrush=MAINS_COLOR, symbolPen="k")
            r = pg.PlotDataItem(pen=pg.mkPen(REF_COLORS[ch], width=1, style=Qt.DashLine))
            r.setDownsampling(auto=True, method="peak")
            r.setClipToView(True)
            r.setZValue(-10)
            for kind, item in (("spec", c), ("fund", fund), ("harm", harm), ("ref", r),
                               ("hum", hum), ("sb", sb)):
                add(item)
                self._items[(kind, ch, loc)] = item
        self.cursor_label = QLabel(" ")
        self.cursor_label.setStyleSheet("font-family: Consolas, monospace; color: #555;")
        self.spec_plot.scene().sigMouseMoved.connect(self._on_mouse)

        # reference slots (one per channel)
        self.ref_slots = [ChannelRefSlot(ch, self._store_ref, self._redraw_refs, what="spectrum",
                                         on_load=self._load_ref, on_export=self._export_ref)
                          for ch in (0, 1)]
        self.fit_y_btn = QPushButton("Fit Y")
        self.fit_y_btn.setToolTip("Auto-scale the level axes.\nTwo channels: scroll or drag "
                                  "on the left / right axis to move or zoom CH1 / CH2 only.")
        self.fit_y_btn.clicked.connect(self._fit_y)
        # measuring cursors, as on the Oscilloscope and Bode tabs: levels and their
        # difference on a channel's level axis, frequencies and Δf on the frequency axis
        self._cursor_key = None
        self.ycursors = [YCursor(ch, self.spec_vb, lambda: None, fmt=self._fmt_level,
                                 delta="Δ") for ch in (0, 1)]
        self.xcursor = SpectrumXCursor(self.spec_vb, lambda: None)
        self.cursor_info = info_label()   # fixed height: the plot stays put
        self.cset = CursorSet([(self.spec_plot, self.spec_vb)], self.cursor_info.setText)
        y_tip = ("Measure a level and a level difference on CH{n}'s axis (in the units\n"
                 "shown, dBV or dBc): click in the spectrum for the first line, move the\n"
                 "mouse up or down, click again to fix the second (or press, drag and\n"
                 "release). Afterwards both lines can be dragged; a new click starts again.\n"
                 "Click the button again to remove the lines.")
        self.ycur_btns = [self.cset.add(f"CH{ch + 1} Y-cursor", y_tip.format(n=ch + 1),
                                        [self.ycursors[ch]], vb_for=self._ycursor_vb(ch))
                          for ch in (0, 1)]
        self.xcur_btn = self.cset.add(
            "X-cursor", "Measure frequencies and their difference: click in the spectrum for\n"
                        "the first vertical line, move the mouse left or right, click again\n"
                        "to fix the second (or press, drag and release). Shows f1, f2, Δf\n"
                        "(e.g. the spacing of mains sidebands) and f2/f1.\n"
                        "Click the button again to remove the lines.", [self.xcursor])
        self.cset.refresh()
        refs = QHBoxLayout()
        for slot in self.ref_slots:
            refs.addWidget(slot, 1)
        for b in self.cset.buttons:                 # next to the references, as elsewhere
            refs.addWidget(b)
        refs.addWidget(self.fit_y_btn)

        # ---- harmonics bar chart ----
        self.bar_plot = pg.PlotWidget()
        self.bar_plot.showGrid(x=False, y=True, alpha=0.3)
        self.bar_plot.setLabel("left", "Harmonic", units="dBc")
        self.bar_plot.setLabel("bottom", "Order")
        self.bar_plot.setMouseEnabled(x=False, y=True)
        self.bars = []

        # ---- time view ----
        self.time_plot = pg.PlotWidget()
        self.time_plot.showGrid(x=True, y=True, alpha=0.3)
        self.time_plot.setLabel("left", "Input", units="V")
        self.time_curves = {ch: self.time_plot.plot(pen=pg.mkPen(CH_COLORS[ch], width=1.5))
                            for ch in (0, 1)}

        for p in (self.spec_plot, self.bar_plot, self.time_plot):
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)    # never mdB / mV prefixes
            p.getAxis("left").setWidth(62)
        self.spec_plot.getAxis("right").enableAutoSIPrefix(False)
        self.spec_plot.getAxis("right").setWidth(62)

        # ---- harmonics table ----
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Ch", "Order", "Frequency", "V rms", "dBc", "%"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setMinimumWidth(330)

        bottom = QHBoxLayout()
        bottom.addWidget(self.bar_plot, 3)
        bottom.addWidget(self.table, 4)
        bottom.addWidget(self.time_plot, 3)

        right = QVBoxLayout()
        right.addLayout(tiles)
        right.addLayout(opts)
        right.addLayout(refs)
        right.addWidget(self.spec_plot, 5)
        right.addWidget(self.cursor_info)
        st = QHBoxLayout()
        self.status.setStyleSheet("font-weight: bold;")
        st.addWidget(self.status, 1)
        st.addWidget(self.cursor_label)
        right.addLayout(st)
        right.addLayout(bottom, 3)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)

        # ---- wiring ----
        self.source.currentIndexChanged.connect(self._update_visibility)
        self.waveform.currentIndexChanged.connect(self._update_visibility)
        self.auto_acq.toggled.connect(self._update_visibility)
        self.simulate.toggled.connect(self._update_visibility)
        for w in (self.freq, self.hint):
            w.textChanged.connect(self._update_preview)
        for w in (self.n_harm,):
            w.valueChanged.connect(self._update_preview)
        for w in (self.record_length, self.source, self.resolution, self.window):
            w.currentIndexChanged.connect(self._update_preview)
        self.channel.currentIndexChanged.connect(lambda _: self._cursors_for_view())
        self.fs_edit.textChanged.connect(self._update_preview)
        self.units.currentIndexChanged.connect(lambda _: self._redraw())
        self.logx.toggled.connect(self._on_logx)
        self.show_mains.toggled.connect(lambda *_: self._redraw())
        self._update_visibility()
        self._clear_results()

    # ------------------------------------------------------------------ UI bits
    def _make_tile(self, key, title):
        f = QFrame()
        f.setFrameShape(QFrame.StyledPanel)
        f.setStyleSheet("QFrame { background: #f6f8fa; border: 1px solid #d0d7de; "
                        "border-radius: 4px; } QLabel { border: none; }")
        v = QVBoxLayout(f)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(0)
        t = QLabel(title)
        t.setStyleSheet("color: #555; font-size: 11px;")
        val = QLabel("–")
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        val.setFont(font)
        sub = QLabel(" ")
        sub.setStyleSheet("color: #333; font-size: 11px;")
        for w in (t, val, sub):
            v.addWidget(w)
        self.tiles[key] = (val, sub)
        return f

    def _set_tile(self, key, value, sub=" "):
        """value / sub: a string, or a list of (channel, text) for one line per channel."""
        val, s = self.tiles[key]
        val.setToolTip("")                        # no tooltip of the previous result (FFT7-8)
        s.setToolTip("")
        val.setTextFormat(Qt.RichText)            # values may hold '&lt;' and colour spans
        s.setTextFormat(Qt.RichText)
        if isinstance(value, list):
            f = val.font()
            f.setPointSize(16 if len(value) == 1 else 12)
            val.setFont(f)
            if len(value) == 1:
                val.setText(value[0][1])
                s.setText(sub[0][1])
                return
            val.setText("<br>".join(f'<span style="color:{CH_COLORS[ch]}">{t}</span>'
                                    for ch, t in value))
            s.setText("<br>".join(f'<span style="color:{CH_COLORS[ch]}">{t}</span>'
                                  for ch, t in sub))
            return
        f = val.font()
        f.setPointSize(16)
        val.setFont(f)
        val.setText(value)
        s.setText(sub)

    def _update_visibility(self):
        gen = self.source.currentIndex() == 0
        for w in (self.waveform, self.freq, self.amplitude):
            self.src_form.setRowVisible(w, gen)
        self.src_form.setRowVisible(self.hint, not gen)
        auto = self.auto_acq.isChecked()
        self.resolution.setEnabled(auto is False and not self._running())
        self.fs_edit.setEnabled(auto is False and not self._running())
        sim = self.simulate.isChecked()
        self.sim_form.setRowVisible(self.sim_harm, sim)
        self.sim_form.setRowVisible(self.sim_noise, sim)
        self.sim_form.setRowVisible(self.sim_hum, sim)
        self._update_preview()

    def _running(self):
        return self.worker is not None and self.worker.isRunning()

    def _hint_max(self):
        """Highest plausible external fundamental hint: the Nyquist frequency of the
        fastest rate in the acquisition table (review FFT7-7)."""
        return max((v[0] for v in self._rates.values()), default=0.0) / 2

    def _preview_f0(self):
        try:
            if self.source.currentIndex() == 0:
                f0 = parse_freq(self.freq.text())
            elif self.hint.text().strip():
                f0 = parse_freq(self.hint.text())
                if not f0 <= self._hint_max():
                    return None
            else:
                return None
        except (ValueError, OverflowError):
            return None
        # 0 Hz is as good as empty (review FFT4-4); an overflowing value like 1e999 parses
        # to inf and is treated as invalid, not passed on to the maths (SH6-10)
        return f0 if math.isfinite(f0) and f0 > 0 else None

    def _update_preview(self):
        if self.auto_acq.isChecked():
            f0 = self._preview_f0()
            if f0 is None:
                if self.source.currentIndex() == 1 and not self.hint.text().strip():
                    self.acq_label.setText("Chosen after locating the fundamental.")
                else:
                    self.acq_label.setText("–")
                return
            try:
                bits, fs, ok = ta.choose_acquisition(
                    f0, self.n_harm.value(), self.record_length.currentData(),
                    {b: v[0] for b, v in self._rates.items()})
                n = ta.choose_record(fs, self.record_length.currentData(), self._rates[bits][1])
                txt = f"Planned: {bits} bit, ≈{fmt_rate(fs)}, {n // 1024} k points " \
                      f"(bin ≈{fs / n:.2g} Hz)"
                if not ok:
                    txt += f"\nH{self.n_harm.value()} is above what the instrument can sample; " \
                           "higher harmonics will be skipped."
                txt += self._lobe_warning(fs / n)
                self.acq_label.setText(txt)
            except (ValueError, OverflowError, ZeroDivisionError):
                self.acq_label.setText("–")    # no planned acquisition for this frequency
        else:
            try:
                fs = parse_freq(self.fs_edit.text())
                # 0 would divide by zero below (FFT4-4); inf is not a usable rate (SH6-10)
                if not (math.isfinite(fs) and fs > 0):
                    raise ValueError("sample rate")
                bits = int(self.resolution.currentText())
                fmax = self._rates[bits][0]
                f0 = self._preview_f0()
                txt = f"Max at {bits} bit: {fmt_rate(fmax)}"
                if f0:
                    # the instrument cannot sample faster than fmax, whatever is typed
                    hmax = int((min(fs, fmax) / 2) / f0)        # review FFT4-6
                    txt += f"\nHarmonics below Nyquist: up to H{max(hmax, 1)}"
                    bins = f0 * self.record_length.currentData() / min(fs, fmax)
                    need = 2 * (ta.lobe_halfwidth(self.window.currentData()) + 1) + 2
                    if bins < need:
                        txt += (f"\n⚠ Fundamental only {bins:.0f} bins from DC (need "
                                f"{need}): use a longer record or a lower rate.")
                n = min(self.record_length.currentData(), self._rates[bits][1])
                txt += self._lobe_warning(min(fs, fmax) / n)
                self.acq_label.setText(txt)
            except (ValueError, OverflowError, ZeroDivisionError):
                self.acq_label.setText("Invalid sample rate")

    def _lobe_warning(self, df, window=None):
        """'' or a warning line when the band summed around each component is wider
        than about +/- 40 Hz (it then swallows mains sidebands at +/- 50 / 100 Hz)."""
        lobe = ta.lobe_hz(window or self.window.currentData(), df)
        if lobe <= ta.LOBE_WARN_HZ:
            return ""
        return (f"\n⚠ Bins of {df:.3g} Hz: ±{lobe:.0f} Hz around the fundamental and each "
                "harmonic count as that tone, so mains sidebands (±50 / 100 Hz) are hidden. "
                "Use a longer record or a lower sample rate.")

    # ------------------------------------------------------------------ actions
    def _read_settings(self, continuous):
        gen = self.source.currentIndex() == 0
        freq = parse_freq(self.freq.text()) if gen else None
        if gen and not (math.isfinite(freq) and GEN_FMIN <= freq <= GEN_FMAX):
            raise ValueError(f"Generator frequency must be between {fmt_freq(GEN_FMIN)} and "
                             f"{fmt_freq(GEN_FMAX)}.")
        hint = None
        if not gen and self.hint.text().strip():
            hint = parse_freq(self.hint.text())
            if not math.isfinite(hint):
                raise ValueError("The fundamental hint must be a finite frequency.")
            if not hint > 0:                   # 0 Hz would give fs = 0 (review FFT4-4)
                hint = None
            elif hint > self._hint_max():
                # a huge finite value overflowed choose_acquisition in the worker (FFT7-7)
                raise ValueError(
                    f"The fundamental hint ({fmt_freq(hint)}) is above the instrument's "
                    f"highest Nyquist frequency ({fmt_freq(self._hint_max())}). Enter a "
                    "lower frequency or leave the hint empty.")
        bw = parse_freq(self.bandwidth.text()) if self.bandwidth.text().strip() else None
        if bw is not None and not (math.isfinite(bw) and bw > 0):
            raise ValueError("The THD+N bandwidth must be a finite frequency above 0.")
        f_low = parse_freq(self.band_low.text()) if self.band_low.text().strip() else 0.0
        if not math.isfinite(f_low):
            raise ValueError("The THD+N low edge must be a finite frequency.")
        if bw is not None and f_low >= bw:
            raise ValueError("The THD+N low edge must be below the bandwidth.")
        f0_known = freq if gen else hint
        if f0_known:
            check_band(f0_known, f_low, bw)
        fs = parse_freq(self.fs_edit.text()) if not self.auto_acq.isChecked() else None
        if fs is not None and not (math.isfinite(fs) and fs > 0):
            raise ValueError("The sample rate must be greater than 0 (e.g. 100k or 1M).")
        sim_harm = []
        if self.sim_harm.text().strip():
            try:
                sim_harm = [float(s) for s in self.sim_harm.text().replace(";", ",").split(",")
                            if s.strip()]
            except ValueError:
                raise ValueError("Simulated harmonics: comma-separated percentages, e.g. 1, 0.5")
        return SimpleNamespace(
            source="gen" if gen else "ext", waveform=self.waveform.currentText(),
            freq=freq, amplitude=self.amplitude.value(), hint=hint,
            channels=list(self.channel.currentData()), range=self.range.currentData(),
            coupling_ac=self.coupling.currentIndex() == 1,
            n_harm=self.n_harm.value(), n_avg=self.n_avg.value(),
            record_length=self.record_length.currentData(), window=self.window.currentData(),
            bandwidth=bw, f_low=f_low, auto_acq=self.auto_acq.isChecked(),
            bits=int(self.resolution.currentText()), fs=fs,
            simulate=self.simulate.isChecked(), sim_harm=sim_harm,
            sim_noise=self.sim_noise.value() * 1e-6, sim_hum=self.sim_hum.value() * 1e-3,
            mains=self.setup.mains_hz() if self.setup is not None else 50.0,
            continuous=continuous, open_timeout=self.open_timeout,
        )

    def start(self, continuous=False):
        if self._running():
            return
        try:
            cfg = self._read_settings(continuous)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {getattr(self.busy, 'owner', None) or 'another tab'}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        # A start drops the previous result only now: a refused start keeps it, while a
        # failed run or a Stop before the first result leaves nothing old on screen or
        # exportable (review FFT4-1).
        self._stopping = False
        self._clear_results()
        self.h2_min = {}                      # min-hold of H2 per channel, from this Start
        self.last_cfg = cfg
        self.worker = ThdWorker(cfg)
        self.worker.result.connect(self._on_result)
        self.worker.status.connect(self.status.setText)
        self.worker.info.connect(self._on_info)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def stop(self):
        """Stop a running measurement (safe to call at any time)."""
        if self._running():
            self._stopping = True
            self.worker.stop()
            self.status.setText("Stopping…")

    def is_running(self):
        return self._running()

    def shutdown(self):
        """Call on window close: stops the worker and releases the instrument."""
        if self._running():
            self.worker.stop()
            if not self.worker.wait(15000):
                return              # still holds the HS3: don't hand the guard out
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _on_amplitude_changed(self, value):
        """The Amplifier tab lowered the generator limit mid-run: lower the generator too
        (review FFT5-1, as the Bode and Balance sweeps)."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_amplitude(value)

    def _set_running(self, running):
        self.measure_btn.setEnabled(not running)
        self.cont_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.source, self.waveform, self.freq, self.amplitude, self.hint,
                  self.channel, self.range, self.coupling, self.n_harm, self.n_avg,
                  self.record_length, self.window, self.bandwidth, self.band_low, self.auto_acq,
                  self.simulate, self.sim_harm, self.sim_noise, self.sim_hum):
            w.setEnabled(not running)
        auto = self.auto_acq.isChecked()
        self.resolution.setEnabled(not running and not auto)
        self.fs_edit.setEnabled(not running and not auto)

    # ------------------------------------------------------------------ worker callbacks
    def _on_info(self, text):
        self.info_label.setText(text)
        if self.worker is not None and hasattr(self.worker, "rates"):
            self._rates = dict(self.worker.rates)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "FFT measurement failed", msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        if self._stopping or self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        self._stopping = False
        self.export_btn.setEnabled(self.last is not None)

    def _on_result(self, d):
        self.last = d
        cfg = d.get("cfg") or self.last_cfg       # the settings this result was measured with
        chans = d["chans"]
        rngs = ", ".join(f"CH{c['ch'] + 1} ±{c['range']:g} V" for c in chans) \
            if len(chans) > 1 else f"±{chans[0]['range']:g} V"
        res0 = chans[0]["res"]
        lobe_warn = self._lobe_warning(res0.df, res0.window)
        self.acq_label.setText(f"Used: {d['bits']} bit, {fmt_rate(d['fs'])}, "
                               f"{res0.n_samples // 1024} k points (bin {res0.df:.3g} Hz), "
                               f"range {rngs}" + lobe_warn)
        self.export_btn.setEnabled(True)
        for slot in self.ref_slots:
            slot.store_btn.setEnabled(any(c["ch"] == slot.ch for c in chans))

        # tiles: one line per channel. Readings that are only limits (THD below the noise,
        # THD+N / SNR limited by the window's leakage) are grey with < / >.
        tile = {k: ([], []) for k in self.tiles}
        tips = {k: [] for k in self.tiles}
        for c in chans:
            res, ch = c["res"], c["ch"]
            name = f"CH{ch + 1}: " if len(chans) > 1 else ""
            enob_fs = "" if res.enob_fs != res.enob_fs else f" ({res.enob_fs:.2f} FS)"
            warn = "⚠ " if c["clipped"] else ""
            band = f"BW {fmt_freq(res.f_low)}–{fmt_freq(res.f_high)}"
            if cfg is not None and cfg.f_low and res.f_low > 1.2 * cfg.f_low:
                band += " ⚠ record too short for the low edge"
            win = ta.WINDOW_NAMES.get(res.window, res.window)
            thd = warn + _limit(fmt_pct(res.thd_pct), "<", res.thd_upper_limit)
            thd_sub = ("CLIPPED: not valid" if warn else
                       res.harmonics_label if not res.harmonics_in_thd else
                       f"{'&lt;' if res.thd_upper_limit else ''}{res.thd_db:.2f} dB · "
                       f"{res.harmonics_label}   (floor {fmt_pct(res.thd_floor_pct)})")
            if res.thd_upper_limit:
                tips["thd"].append(f"{name}THD is not above the noise in the harmonic lobes: "
                                   "the value is an upper limit (3 σ).")
            if len(res.harmonics_in_thd) < res.n_requested - 1:
                tips["thd"].append(f"{name}THD covers {res.harmonics_label} only: the higher "
                                   "harmonics are above the bandwidth or Nyquist.")
            wl, sl = res.thdn_window_limited, res.snr_window_limited
            if wl or sl:
                why = (f"{name}limited by the {win} window's leakage of the fundamental "
                       f"({res.window_leak_db:.0f} dBc) into the noise. Use Blackman-Harris "
                       "7-term for low-noise measurements.")
                for key, on in (("thdn", wl), ("sinad", wl), ("snr", sl)):
                    if on:
                        tips[key].append(why)
            enob = f"ENOB {'&gt;' if wl else ''}{res.enob:.2f} bit{enob_fs}"
            tips["mains"].append(name + mains_tip(res))
            for key, v, sb in (
                    ("thd", thd, thd_sub),
                    ("thdn", warn + _limit(fmt_pct(res.thdn_pct), "<", wl),
                     f"{'&lt;' if wl else ''}{res.thdn_db:.2f} dB   {band}"),
                    ("sinad", _limit(f"{res.sinad_db:.2f} dB", ">", wl), enob),
                    ("snr", _limit(f"{res.snr_db:.2f} dB", ">", sl),
                     f"noise {'&lt;' if sl else ''}{fmt_volt(res.noise_rms)} rms"),
                    ("f0", fmt_freq_precise(res.f0), f"{fmt_volt(res.v1_rms)} rms   ({res.v1_dbv:.2f} dBV)"
                     + (f" · {self.setup.power_text(res.v1_rms)}" if self.setup else "")),
                    ("mains", *mains_tile(res))):
                tile[key][0].append((ch, v))
                tile[key][1].append((ch, sb))
        for key, (v, sb) in tile.items():
            if key == "h2":
                continue
            self._set_tile(key, v, sb)
            self.tiles[key][0].setToolTip("\n".join(tips[key]))
        for c in chans:
            self._hold_h2(c)
        self._show_h2(chans)

        # table: channels interleaved per order (CH1 fund., CH2 fund., CH1 H2, CH2 H2 …)
        rows = []
        for c in chans:
            res = c["res"]
            rows += [(c["ch"], h) for h in
                     [ta.Harmonic(1, res.f0, True, res.v1_rms, 0.0, 100.0)] + res.harmonics]
        rows.sort(key=lambda r: (r[1].order, r[0]))
        self.table.setRowCount(len(rows))
        grey = QColor(theme_color("#666666"))
        for i, (ch, h) in enumerate(rows):
            if h.available:
                lt = "< " if h.upper_limit else ""
                cells = [str(h.order) if h.order > 1 else "1 (fund.)", fmt_freq(h.freq),
                         lt + fmt_volt(h.vrms), f"{lt}{h.dbc:.2f}", lt + fmt_pct(h.pct)]
            else:
                # the note ("above bandwidth" / "above Nyquist") stays in the tooltip, not
                # in the V rms column (review FFT7-6)
                cells = [str(h.order), fmt_freq(h.freq), "–", "–", "–"]
            for j, text in enumerate([f"CH{ch + 1}"] + cells):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter if j > 1 else Qt.AlignCenter)
                if j == 0:
                    it.setData(Qt.UserRole, ch)
                    it.setForeground(QColor(theme_color(CH_COLORS[ch])))
                elif not h.available or h.near_noise:
                    it.setForeground(grey)
                    it.setToolTip(
                        "Not measured: " + h.note if not h.available else
                        "Not above the noise in its lobe: upper limit (3 σ).\nMeasured lobe "
                        f"{fmt_volt(h.vrms_raw)}, expected noise in it {fmt_volt(h.noise_vrms)}.")
                elif h.order > 1:
                    it.setToolTip("Noise-corrected: the noise expected in the lobe "
                                  f"({fmt_volt(h.noise_vrms)}) is subtracted.")
                self.table.setItem(i, j, it)

        # status line
        msg = (f"{'Continuous' if cfg and cfg.continuous else 'Done'}: "
               f"{d['n_avg']} average{'s' if d['n_avg'] > 1 else ''}")
        clipped = [f"CH{c['ch'] + 1}" for c in chans if c["clipped"]]
        if clipped:
            msg += f"  ⚠ {' and '.join(clipped)} clipped – choose a larger range"
        if d.get("note"):               # an external source that is off (review DS20-1)
            msg += f"  ⚠ {d['note']}"
        if self.setup is not None:
            for c in chans:
                res, name = c["res"], f"CH{c['ch'] + 1}"
                if self.setup.power(res.v1_rms) > self.setup.max_power_w():
                    msg += (f"  ⚠ {name} output {self.setup.power_text(res.v1_rms)} is above "
                            f"the power limit ({self.setup.max_power_w():g} W)")
                if not res.thd_upper_limit and res.thd_pct > self.setup.max_thd_pct():
                    msg += f"  ⚠ {name} THD above the limit ({self.setup.max_thd_pct():g} %)"
        if lobe_warn:
            msg += (f"  ⚠ bins {res0.df:.3g} Hz: ±{res0.lobe_hz:.0f} Hz around each tone counted "
                    "as that tone (mains sidebands hidden)")
        if any(c["res"].window_limited for c in chans):
            msg += f"  · {ta.WINDOW_NAMES.get(res0.window, res0.window)} window limits " \
                   "THD+N / SNR (grey)"
        mains = (self.setup.mains_hz(),) if self.setup else (50.0, 60.0)
        if d["f_gen"] is not None:
            msg += f"  · generator {fmt_freq(d['f_gen'])}"
            if any(abs(d["f_gen"] - m * round(d["f_gen"] / m)) < 1.0 for m in mains):
                msg += ("  · tip: a frequency like 997 Hz keeps mains hum off the "
                        "fundamental and harmonics")
        if not self._stopping:          # a late result must not overwrite "Stopping…" (FFT4-5)
            self.status.setText(msg)
        self._redraw(first=d["first"])

    def changeEvent(self, e):
        # theme switch: recolour the channel names in the table and the level axes
        if e.type() == QEvent.PaletteChange and hasattr(self, "table"):
            for i in range(self.table.rowCount()):
                it = self.table.item(i, 0)
                if it is not None and it.data(Qt.UserRole) is not None:
                    it.setForeground(QColor(theme_color(CH_COLORS[it.data(Qt.UserRole)])))
            self._color_axes()
        super().changeEvent(e)

    # ------------------------------------------------------------------ plotting
    def _reset_h2_min(self):
        """Hold the lowest H2 again from the next result (the shown one stays)."""
        self.h2_min = {}
        for c in (self.last or {}).get("chans", ()):
            self._hold_h2(c)
        if self.last:
            self._show_h2(self.last["chans"])

    def _hold_h2(self, c):
        """Take one channel's H2 into the min-hold: (pct, upper limit). A clipped capture
        is not counted."""
        h = h2_of(c["res"])
        if h is None or c["clipped"] or not math.isfinite(h.pct):
            return
        held = self.h2_min.get(c["ch"])
        if held is None or h.pct < held[0]:
            self.h2_min[c["ch"]] = (h.pct, bool(h.upper_limit))

    def _show_h2(self, chans):
        vals, subs = [], []
        held = self.h2_min
        for c in chans:
            h = h2_of(c["res"])
            ch = c["ch"]
            if h is None:
                vals.append((ch, "–"))
                subs.append((ch, "H2 not in the band"))
                continue
            v = ("⚠ " if c["clipped"] else "") + _limit(fmt_pct(h.pct), "<", h.upper_limit)
            low = held.get(ch)
            low_txt = (f"lowest {'&lt;' if low[1] else ''}{fmt_pct(low[0])}" if low
                       else "lowest –")
            subs.append((ch, f"{'&lt;' if h.upper_limit else ''}{h.dbc:.1f} dBc · {low_txt}"))
            vals.append((ch, v))
        self._set_tile("h2", vals, subs)

    def _clear_results(self):
        """Nothing measured is shown or exportable: a new start, a failed one or a Stop
        before the first result must not leave the previous run on screen (review FFT4-1)."""
        self.last = None
        for k in self.tiles:
            self._set_tile(k, "–")
        self.table.setRowCount(0)
        for item in self._items.values():
            item.setData([], [])
        for b in self.bars:
            self.bar_plot.removeItem(b)
        self.bars = []
        for ch in (0, 1):
            self.time_curves[ch].setData([], [])
        for vb, t in self._labels:
            vb.removeItem(t)
        self._labels = []
        self._redraw_refs()             # stored references are not a previous result
        self.info_label.setText("")
        self.cursor_label.setText(" ")
        self.spec_plot.setLabel("left", "Level", units=self.units.currentText())
        for slot in self.ref_slots:
            slot.store_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self._update_preview()          # the label describes the plan, not a shown result
        # reset the plot state too (right axis, area_x_only, labels); _redraw with
        # self.last None does all of it (review FFT6-2)
        self._redraw()

    def _color_axes(self):
        """Two channels: each level axis (numbers and label) in its channel's colour, as
        the theme shows it; one channel: the normal axis colour. _theme_text_color lets
        theme.apply() keep the colours on a theme switch."""
        pi = self.spec_plot.getPlotItem()
        left, right = pi.getAxis("left"), pi.getAxis("right")
        if self._dual():
            for ax, ch in ((left, 0), (right, 1)):
                ax._theme_text_color = CH_COLORS[ch]
                ax.setTextPen(theme_color(CH_COLORS[ch]))
        else:
            for ax in (left, right):
                ax._theme_text_color = None
                ax.setTextPen()                 # the current foreground (theme axis colour)

    def _sync_vb2(self):
        self.spec_vb2.setGeometry(self.spec_vb.sceneBoundingRect())
        self.spec_vb2.linkedViewChanged(self.spec_vb, self.spec_vb2.XAxis)

    def _dual(self):
        return self.last is not None and len(self.last["chans"]) > 1

    def _vb_for(self, ch):
        return self.spec_vb2 if (self._dual() and ch == 1) else self.spec_vb

    def _item(self, kind, ch):
        """The item of this kind for the channel's current axis; the same item on the
        other axis (CH2 only) is emptied."""
        loc = "right" if (self._dual() and ch == 1) else "left"
        if ch == 1:
            other = self._items[(kind, 1, "left" if loc == "right" else "right")]
            other.setData([], [])
        return self._items[(kind, ch, loc)]

    def _fit_y(self):
        self.spec_vb.enableAutoRange(axis="y")
        self.spec_vb2.enableAutoRange(axis="y")

    def _on_logx(self, on):
        self.spec_plot.setLogMode(x=on, y=False)
        self.xcursor.set_log(on)
        self._redraw(first=True)

    # ---- cursors
    def _fmt_level(self, v):
        return f"{v:+.2f} {self.units.currentText()}"

    def _ycursor_vb(self, ch):
        """CH1 always on the left axis; CH2 on the right one with two channels, else left."""
        return lambda _pi: self.spec_vb2 if (ch == 1 and self._dual()) else self.spec_vb

    def _cursors_for_view(self):
        """Other units or another axis layout: the Y-cursor pairs go (their buttons stay
        on). A channel's button only while that channel is measured (or selected)."""
        key = (self._dual(), self.units.currentText())
        if key != self._cursor_key:
            if self._cursor_key is not None:
                for i in (0, 1):
                    self.cset.clear(i)
            self._cursor_key = key
        chans = ([c["ch"] for c in self.last["chans"]] if self.last else
                 dict(CHANNEL_CHOICES).get(self.channel.currentText(), [0, 1]))
        for ch, b in enumerate(self.ycur_btns):
            on = ch in chans
            if not on and b.isChecked():
                b.setChecked(False)
            b.setEnabled(on)

    def _ref_level(self, res):
        return res.v1_dbv if self.units.currentText() == "dBc" else 0.0

    def _store_ref(self, ch):
        c = next((c for c in (self.last or {}).get("chans", []) if c["ch"] == ch), None)
        if c is None:
            QMessageBox.information(self, "Nothing to store",
                                    f"Measure CH{ch + 1} first, then store it as its reference.")
            return
        res, cfg = c["res"], self.last.get("cfg") or self.last_cfg
        with np.errstate(divide="ignore"):
            dbv = 20 * np.log10(np.maximum(res.spectrum_vrms[1:], 1e-15))
        # the acquisition is stored too: the noise floor per bin depends on it. The rest is
        # for the file: the amplifier now, not the one connected when it is exported
        self.ref_slots[ch].set_data(dict(f=np.array(res.freqs[1:]), dbv=dbv,
                                         v1_dbv=res.v1_dbv, f0=res.f0,
                                         fs=res.fs, n=res.n_samples, window=res.window,
                                         df=res.df, enbw=res.enbw_bins, ch=ch,
                                         simulate=None if cfg is None else bool(cfg.simulate),
                                         dut=dut_rows(getattr(self, "setup", None)),
                                         stored=time.strftime("%Y-%m-%d %H:%M:%S"),
                                         name=time.strftime("%H:%M:%S")))

    def _load_ref(self, ch):
        import settings_store
        path, _ = QFileDialog.getOpenFileName(
            self, f"Load the CH{ch + 1} reference", self._export_dir
            or settings_store.default_folder(), "CSV (*.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            data = spectrum_csv.load(path)
        except Exception as e:
            QMessageBox.warning(self, "Can't load file", f"{os.path.basename(path)}:\n{e}")
            return
        self._export_dir = os.path.dirname(path)
        data["file"] = os.path.basename(path)
        data["name"] = ("(simulated) " if data.get("simulate") else "") \
            + os.path.splitext(data["file"])[0]     # a long name is cut at its end
        self.ref_slots[ch].set_data(data)
        if self.last is None:                       # nothing else sets the frequency range
            x = data["f"][[0, -1]]
            self.spec_plot.setXRange(*(np.log10(x) if self.logx.isChecked() else x),
                                     padding=0.02)
        self._fit_y()

    def _export_ref(self, ch):
        data = self.ref_slots[ch].data
        if data is None:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export the CH{ch + 1} reference",
            os.path.join(self._export_dir or settings_store.default_folder(),
                         f"fft_reference_ch{ch + 1}.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            spectrum_csv.save(data, path)
        except OSError as e:
            QMessageBox.warning(self, "Export failed", f"Could not write {path}:\n{e}\n\n"
                                "Is the file open in another program?")
            return
        self._export_dir = os.path.dirname(path)
        theme.saved_status(self.status, path)

    @staticmethod
    def _ref_details(r):
        """What the reference in a slot is, for its tooltip."""
        what = [f"From {r['file']}" if "file" in r else "",
                f"CH{r['ch'] + 1}" if r.get("ch") is not None else "",
                f"fundamental {r['f0']:.5g} Hz, {r['v1_dbv']:.2f} dBV",
                f"stored {r['stored']}" if r.get("stored") else "",
                "simulated" if r.get("simulate") else ""]
        rows = [", ".join(w for w in what if w)]
        rows += [f"{k.lstrip('# ')}: {v}" for k, v in r.get("dut", [])]
        if "df" not in r:
            rows.append("Its bin width and window are not known: tones compare directly, the "
                        "noise floor may not.")
        return "\n".join(rows)

    def _ref_mismatch(self, ch):
        """None, or (short text, details) when the channel's reference was taken with
        another bin width or window than the current result: tones still compare, but
        the noise floor (power per bin) is shifted by 10 log10(df·ENBW ratio)."""
        r = self.ref_slots[ch].data
        cur = next((c["res"] for c in (self.last or {}).get("chans", []) if c["ch"] == ch),
                   None)
        if r is None or cur is None or "df" not in r:
            return None
        shift = 10 * math.log10(r["df"] * r["enbw"] / (cur.df * cur.enbw_bins))
        # a file saved again by a spreadsheet has a rounded bin width: no "floor -0.0 dB"
        if abs(shift) < 0.05 and r["window"] == cur.window:
            return None
        wn = ta.WINDOW_NAMES
        details = (f"Reference: {fmt_rate(r['fs'])}, {r['n']} points (bin {r['df']:.3g} Hz), "
                   f"{wn.get(r['window'], r['window'])}.\n"
                   f"Now: {fmt_rate(cur.fs)}, {cur.n_samples} points (bin {cur.df:.3g} Hz), "
                   f"{wn.get(cur.window, cur.window)}.\n"
                   f"Tones compare directly, but the reference's noise floor is {shift:+.1f} dB "
                   "off because of the different bin width / window.")
        return f"⚠ floor {shift:+.1f} dB", details

    def _redraw_refs(self):
        logx = self.logx.isChecked()
        units = self.units.currentText()
        for slot in self.ref_slots:
            ch = slot.ch
            curve = self._item("ref", ch)
            curve.setLogMode(logx, False)
            curve.setPen(pg.mkPen(slot.color, width=1, style=Qt.DashLine))
            # key: warn when the reference was measured differently (B15)
            if slot.data is not None:
                mm = self._ref_mismatch(ch)
                slot.show_box.setText(f"Ref CH{ch + 1} · " + (f"{mm[0]} · " if mm else "")
                                      + slot.data["name"])
                slot.show_box.setToolTip(self._ref_details(slot.data)
                                         + (f"\n{mm[1]}" if mm else ""))
            else:
                slot.show_box.setToolTip("")
            if not slot.visible():
                curve.setData([], [])
                continue
            r = slot.data
            db = r["dbv"] - (r["v1_dbv"] if units == "dBc" else 0.0)
            floor = np.percentile(db, 0.5) - 10
            curve.setData(r["f"], np.maximum(db, floor))

    def _redraw(self, *_, first=False):
        d = self.last
        units = self.units.currentText()
        dual = self._dual()
        pi = self.spec_plot.getPlotItem()
        self.spec_vb.area_x_only = dual
        if dual:
            pi.showAxis("right")
            self.spec_plot.setLabel("left", "CH1 level", units=units)
            self.spec_plot.setLabel("right", "CH2 level", units=units)
            self._sync_vb2()
        else:
            pi.hideAxis("right")
            name = f"CH{d['chans'][0]['ch'] + 1} level" if d else "Level"
            self.spec_plot.setLabel("left", name, units=units)
        self._color_axes()
        self._redraw_refs()
        self._cursors_for_view()
        logx = self.logx.isChecked()
        for vb, t in self._labels:
            vb.removeItem(t)
        self._labels = []
        present = {c["ch"]: c for c in d["chans"]} if d else {}
        for ch in (0, 1):
            for kind in ("spec", "fund", "harm", "hum", "sb"):
                item = self._item(kind, ch)
                item.setLogMode(logx, False)
                if ch not in present:
                    item.setData([], [])
        for slot in self.ref_slots:
            slot.store_btn.setEnabled(slot.ch in present)
        if d is None:
            return

        for ch, c in present.items():
            res = c["res"]
            ref = self._ref_level(res)
            f = res.freqs[1:]
            with np.errstate(divide="ignore"):
                db = 20 * np.log10(np.maximum(res.spectrum_vrms[1:], 1e-15)) - ref
            floor = np.percentile(db, 0.5) - 10       # keep empty bins from stretching the axis
            self._item("spec", ch).setData(f, np.maximum(db, floor))
            hs = [h for h in res.harmonics if h.available]
            self._item("fund", ch).setData([res.f0], [res.v1_dbv - ref])
            # markers where the harmonic shows in the spectrum (lobe as measured)
            self._item("harm", ch).setData([h.freq for h in hs],
                                           [_db(_shown_v(h)) - ref for h in hs])
            vb = self._vb_for(ch)
            for h in [ta.Harmonic(1, res.f0, True, res.v1_rms)] + hs:
                t = pg.TextItem("F" if h.order == 1 else str(h.order), anchor=(0.5, 1.15),
                                color="#2ca02c" if h.order == 1 else CH_COLORS[ch])
                t.setPos(math.log10(h.freq) if logx else h.freq, _db(_shown_v(h)) - ref)
                vb.addItem(t)
                self._labels.append((vb, t))
            # hum lines and supply sidebands above the noise
            shown = [m for m in res.mains_lines if m.available and not m.upper_limit] \
                if self.show_mains.isChecked() else []
            for kind, anchor in (("hum", (0.5, -0.25)), ("sb", (0.5, 1.15))):
                ms = [m for m in shown if (m.kind == "hum") == (kind == "hum")]
                self._item(kind, ch).setData([m.freq for m in ms],
                                             [_db(m.vrms) - ref for m in ms])
                for m in ms:
                    txt = (f"{m.freq:.0f}" if m.kind == "hum" else
                           f"{'+' if m.k > 0 else '−'}{abs(m.freq - res.f0):.0f}")
                    t = pg.TextItem(txt, anchor=anchor, color=MAINS_COLOR)
                    t.setPos(math.log10(m.freq) if logx else m.freq, _db(m.vrms) - ref)
                    vb.addItem(t)
                    self._labels.append((vb, t))

        res0 = d["chans"][0]["res"]
        if first:
            fmax = min(res0.f_high, (len(res0.harmonics) + 1.5) * res0.f0)
            if logx:
                self.spec_plot.setXRange(math.log10(max(res0.df, res0.f0 / 20)),
                                         math.log10(res0.fs / 2), padding=0.02)
            else:
                self.spec_plot.setXRange(0, fmax, padding=0.02)
            self._fit_y()

        # bars: grouped per channel
        for b in self.bars:
            self.bar_plot.removeItem(b)
        self.bars = []
        n_ch = len(d["chans"])
        width = 0.6 if n_ch == 1 else 0.38
        allv = []
        for k, c in enumerate(d["chans"]):
            hs = [h for h in c["res"].harmonics if h.available]
            if hs:
                allv += [h.dbc for h in hs]
        base = 10 * math.floor((min(min(allv, default=-40), -40) - 10) / 10)
        for k, c in enumerate(d["chans"]):
            hs = [h for h in c["res"].harmonics if h.available]
            if not hs:
                continue
            off = 0 if n_ch == 1 else (k - 0.5) * width
            orders = np.array([h.order for h in hs], float) + off
            vals = np.array([h.dbc for h in hs])
            brushes = [pg.mkBrush("#bbbbbb" if h.near_noise else CH_COLORS[c["ch"]]) for h in hs]
            bar = pg.BarGraphItem(x=orders, height=vals - base, y0=base, width=width,
                                  brushes=brushes, pen=pg.mkPen("k", width=0.5))
            self.bar_plot.addItem(bar)
            self.bars.append(bar)
        if allv:
            self.bar_plot.setYRange(base, max(0, max(allv) + 5), padding=0)
        nmax = len(res0.harmonics) + 1
        self.bar_plot.setXRange(1.4, nmax + 0.6, padding=0)
        step = 1 if nmax <= 16 else 2 if nmax <= 30 else 5
        self.bar_plot.getAxis("bottom").setTicks(
            [[(n, str(n)) for n in range(2, nmax + 1, step)]])

        # time view: a few periods of each channel
        fs = d["fs"]
        for ch in (0, 1):
            if ch not in present:
                self.time_curves[ch].setData([], [])
                continue
            x = present[ch]["x"]
            n = int(min(len(x), max(64, round(4 * fs / res0.f0))))
            t = np.arange(n) / fs
            span = t[-1] if n > 1 else 1
            div, tu = (1e-6, "µs") if span < 1e-3 else (1e-3, "ms") if span < 1 else (1, "s")
            self.time_curves[ch].setData(t / div, x[:n])
            self.time_plot.setLabel("bottom", "Time", units=tu)
        self.time_plot.setLabel("left", "Input", units="V")
        self.time_plot.enableAutoRange()

    def _on_mouse(self, pos):
        if self.last is None or not self.spec_plot.sceneBoundingRect().contains(pos):
            return
        xv = self.spec_vb.mapSceneToView(pos).x()
        fq = 10 ** xv if self.logx.isChecked() else xv
        units = self.units.currentText()
        parts = []
        for c in self.last["chans"]:
            res = c["res"]
            k = int(round(fq / res.df))
            if not 1 <= k < len(res.freqs):
                return
            lvl = _db(res.spectrum_vrms[k]) - self._ref_level(res)
            parts.append(f"CH{c['ch'] + 1} {lvl:.2f} {units}" if len(self.last["chans"]) > 1
                         else f"{lvl:.2f} {units}")
            fk, df = res.freqs[k], res.df
        self.cursor_label.setText(f"Cursor:  {fmt_freq(fk)}   {'   '.join(parts)}"
                                  f"   (bin {df:.4g} Hz)")

    # ------------------------------------------------------------------ export
    def export_csv(self):
        if self.last is None:
            QMessageBox.information(self, "Nothing to export", "Measure first, then export.")
            return
        import settings_store
        folder = self._export_dir or settings_store.default_folder()
        path, _ = QFileDialog.getSaveFileName(self, "Export FFT result",
                                              os.path.join(folder, "fft.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            self.write_csv(path)
        except PermissionError as e:
            QMessageBox.warning(self, "Export failed",
                                f"Could not write {path}:\nthe file is open in another program "
                                f"(e.g. Excel) or write-protected. Close it and try again.\n\n{e}")
            return
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Export failed", f"Could not write {path}:\n{e}")
            return
        self._export_dir = os.path.dirname(path)
        theme.saved_status(self.status, path)

    def write_csv(self, path):
        """Write the last result with the settings it was measured with (not the tab's
        current ones, which may have been changed since)."""
        d = self.last
        if d is None:
            raise ValueError("No result yet: measure first.")
        c = d.get("cfg") or self.last_cfg
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["# FFT analysis", time.strftime("%Y-%m-%d %H:%M:%S")])
            w.writerows(dut_rows(getattr(self, "setup", None), c is not None and bool(c.simulate)))
            w.writerow(["parameter", "value", "unit"])
            if c is not None:
                if c.source == "gen":
                    w.writerow(["Source", f"internal generator, {c.waveform.lower()}", ""])
                    w.writerow(["Generator frequency", d["f_gen"], "Hz"])
                    w.writerow(["Generator amplitude", c.amplitude, "V pk"])
                else:
                    w.writerow(["Source", "external", ""])
                w.writerow(["Coupling", "AC" if c.coupling_ac else "DC", ""])
                w.writerow(["Acquisition", "automatic" if c.auto_acq else "manual", ""])
                w.writerow(["THD+N bandwidth (set)", c.bandwidth if c.bandwidth else "Nyquist",
                            "Hz" if c.bandwidth else ""])
                w.writerow(["THD+N low edge (set)", c.f_low, "Hz"])
                w.writerow(["Simulated", "yes" if c.simulate else "no", ""])
            w.writerow(["Resolution", d["bits"], "bit"])
            w.writerow(["Sample rate", d["fs"], "Sa/s"])
            for ch in d["chans"]:
                res, name = ch["res"], f"CH{ch['ch'] + 1}"
                w.writerow([])
                w.writerow(["# Channel", name])
                w.writerow(["Range", ch["range"], "V"])
                w.writerow(["Input clipped", "yes" if ch["clipped"] else "no", ""])
                for pname, val, unit in res.summary():
                    w.writerow([pname, f"{val:.10g}" if isinstance(val, float) else val, unit])
                # vrms_v / dbc / percent: noise-corrected; an upper limit where status says so
                w.writerow(["channel", "order", "frequency_hz", "vrms_v", "dbc", "percent",
                            "status", "lobe_vrms_v", "lobe_noise_vrms_v"])
                w.writerow([name, 1, f"{res.f0:.10g}", f"{res.v1_rms:.10g}", "0", "100",
                            "fundamental", "", ""])
                for h in res.harmonics:
                    if h.available:
                        w.writerow([name, h.order, f"{h.freq:.10g}", f"{h.vrms:.10g}",
                                    f"{h.dbc:.4f}", f"{h.pct:.6g}",
                                    "upper limit (not above noise)" if h.upper_limit
                                    else "near noise floor" if h.near_noise else "ok",
                                    f"{h.vrms_raw:.10g}", f"{h.noise_vrms:.10g}"])
                    else:
                        w.writerow([name, h.order, f"{h.freq:.10g}", "", "", "", h.note,
                                    "", ""])
                if res.mains_lines:
                    w.writerow([])
                    w.writerow(["# Mains", name, "measured" if res.mains_found
                                else "no hum line above the noise: nominal used",
                                f"{(res.mains if res.mains_found else res.mains_nominal):.6g}",
                                "Hz"])
                    w.writerow(["channel", "kind", "k", "frequency_hz", "vrms_v", "dbv", "dbc",
                                "status"])
                    for m in res.mains_lines:
                        kind = "hum k x mains" if m.kind == "hum" else "sideband f0 + k x mains"
                        if m.available:
                            w.writerow([name, kind, m.k, f"{m.freq:.6g}", f"{m.vrms:.6g}",
                                        f"{_db(m.vrms):.2f}", f"{_db(m.vrms / res.v1_rms):.2f}",
                                        ("upper limit (not above noise)" if m.upper_limit
                                         else "ok") + (f"; {m.note}" if m.note else "")])
                        else:
                            w.writerow([name, kind, m.k, f"{m.freq:.6g}", "", "", "", m.note])


def _db(v):
    return 20 * math.log10(v) if v > 0 else -300.0


def _shown_v(h):
    """Level of a component as it shows in the spectrum (raw lobe power)."""
    return h.vrms_raw if h.vrms_raw == h.vrms_raw else h.vrms


def h2_of(res):
    """The second harmonic of a result, or None when it is not measured (above the band or
    Nyquist)."""
    h = next((h for h in res.harmonics if h.order == 2), None)
    return h if h is not None and h.available else None


def mains_tile(res):
    """(value, sub-line) of the Hum & supply tile: the hum lines above the noise in total,
    the two strongest of them, and the strongest supply sideband pair."""
    if not res.mains_lines:
        return "–", "not analysed"
    hum = [m for m in res.hum_lines if m.available and not m.upper_limit]
    sb = [m for m in res.sidebands if m.available and not m.upper_limit]
    if hum:
        top = sorted(hum, key=lambda m: -m.vrms)[:2]
        value = fmt_volt(res.hum_vrms)
        sub = f"{_db(res.hum_vrms / res.v1_rms):.1f} dBc · " + ", ".join(
            f"{m.freq:.0f} Hz {_db(m.vrms):.1f} dBV" for m in top)
    else:
        value, sub = '<span style="color:#666666">none</span>', "no hum line above the noise"
    if sb:
        best = max(sb, key=lambda m: m.vrms)
        sub += f" · f0±{abs(best.freq - res.f0):.0f} Hz {_db(best.vrms / res.v1_rms):.1f} dBc"
    return value, sub


def mains_tip(res):
    """Tooltip text: every line and sideband."""
    if not res.mains_lines:
        return "mains lines not analysed"
    head = (f"mains {res.mains:.3f} Hz (measured)" if res.mains_found else
            f"mains {res.mains_nominal:g} Hz (nominal: no line above the noise)")
    rows = []
    for m in res.mains_lines:
        what = f"{m.freq:.1f} Hz" if m.kind == "hum" else \
            f"f0 {'+' if m.k > 0 else '−'} {abs(m.k)} × mains ({m.freq:.1f} Hz)"
        if not m.available:
            rows.append(f"  {what}: {m.note}")
        else:
            lvl = (f"{_db(m.vrms):.1f} dBV" if m.kind == "hum" else
                   f"{_db(m.vrms / res.v1_rms):.1f} dBc")
            rows.append(f"  {what}: {'< ' if m.upper_limit else ''}{lvl}")
    mixed = [m for m in res.sidebands if m.note.startswith("may include")]
    foot = ("\nThe sidebands lie within a lobe of a mains harmonic (f0 close to a multiple of "
            "the mains): each may include hum there. The Hum & noise tab measures the hum "
            "lines alone (no signal).") if mixed else ""
    return (head + ". Hum lines (k × mains) and supply sidebands (f0 ± k × mains, ripple on "
            "the supply modulating the signal):\n" + "\n".join(rows) + foot)


def _limit(text, sign, on):
    """A tile value that is only a limit: grey, with '<' or '>'."""
    sign = {"<": "&lt;", ">": "&gt;"}.get(sign, sign)      # the tiles are rich text
    return f'<span style="color:#666666">{sign} {text}</span>' if on else text


def theme_color(c):
    """The colour as the current theme shows it (dark theme maps the light palette)."""
    try:
        import theme
        return theme.map_color(c)
    except Exception:
        return c


def main():
    import sys
    from PySide6.QtWidgets import QApplication, QMainWindow
    pg.setConfigOptions(antialias=True, background="w", foreground="k")
    app = QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("HS3 FFT analysis")
    tab = ThdTab()
    win.setCentralWidget(tab)
    win.resize(1250, 780)
    win.closeEvent = lambda e: (tab.shutdown(), e.accept())
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
