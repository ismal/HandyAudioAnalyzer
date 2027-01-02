"""
IMD tab: two-tone intermodulation distortion (SMPTE, DIN, CCIF / DFD); analysis in imd_analysis.py.

The generator plays one arbitrary buffer (262 144 points at 3.125 MSa/s, so 11.92 Hz per
buffer) holding both tones; the scope captures 131 072 points at 97.66 kSa/s, 16 bit. Both come
from the HS3's one clock, so every tone and product sits exactly on a known frequency.

Wiring
  Stereo     generator to both amplifier inputs (T-piece); left output → CH1, right → CH2.
  Reference  one channel: generator to the amplifier input and to CH1; its output → CH2. The
             products already in the generator's signal are taken out (SMPTE / DIN).
"""

import array
import csv
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import bode_hs3
import imd_analysis as ia
import theme
from levels import PowerSpin
from dut_info import dut_rows
from hs3_common import Aborted, driver_error
from power_tab import MAX_STEP, LogAxis, fmt_pct_axis, fmt_w
from scope_tab import CH_COLORS
from thd_tab import HS3_RANGES
from si_units import fmt_freq

OWNER = "IMD"
FA = 3.125e6               # generator sample rate: 50 MHz / 16
N_BUF = 262144             # generator buffer (its maximum)
FS = 97656.25              # scope sample rate (16 bit): 50 MHz / 512
N_REC = 131072             # scope record: 1.34 s, 16 buffers, 0.75 Hz bins
N_PROBE = 32768            # shorter record for the gain measurement
PROBE_VPK = 0.05           # generator peak for the gain measurement
PROBE_GAIN = 100.0         # … lower where a gain up to this could pass Max. output power (R24-02);
PROBE_SHARE = 0.25         # where it still gives more, down to this share of that power,
PROBE_TRIES = 4            # this often at most
RESOLUTION = 16
SETTLE = 0.5               # seconds after a level change
CLIP_FRACTION = 0.99
SWEEP_STOP = 0.10          # a power sweep ends once the IMD passes 10 % and has risen by
SWEEP_RISE = 1.05          # this from its lowest: clipping; crossover distortion falls (DS27-3)
POWER_MARGIN = 1.2         # an output peak (equivalent sine) above 1.2 × Max. output power is
                           # re-levelled (review HIS10-2): 0.8 dB, as compression near clipping
                           # lowers the small f2 the level comes from more than the peak (up to
                           # 1.13 × in the simulated amplifier); +6 dB more gain at f1 gave 3.2 ×
POWER_TRIES = 3            # re-levels down per result, then the run stops
COMP_SLOPE = 0.35          # a raise that gives less than this share of its dB at the output:
                           # the amplifier is at its limit, more drive only overloads it
COMP_STEP = 1.05           # raises smaller than this are not judged (noise, drift)
GAIN_AT = 0.005            # the gain holds for a drive this close to the one it was read at
MIN_GAIN = 0.1             # gain at the reference tone below this: no signal
NO_SIGNAL = 0.01           # a channel below 1 % (−40 dB) of the louder one, or of what gain
                           # MIN_GAIN gives, has no signal (review HIS10-3; power_tab's FFT9-2)
MODES = ["Stereo (both outputs)", "Reference (CH1 = input)"]
METHOD_KEYS = list(ia.METHODS)


def fmt_val(v, ok):
    """'0.123 % (−58.2 dB)', with '<' for an upper limit."""
    lt = "" if ok else "< "
    p = ia.pct(v)
    ps = f"{p:.3f}" if p < 1 else f"{p:.2f}"
    return f"{lt}{ps} % ({ia.db(v):.1f} dB)"


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
class ImdHS3(bode_hs3.HS3):
    """bode_hs3.HS3 (both channels, DC, block mode) with the generator in arbitrary mode."""

    def __init__(self):
        super().__init__(RESOLUTION)
        try:
            lt = self.lt
            self.gen.signal_type = lt.ST_ARBITRARY
            self.gen.frequency_mode = lt.FM_SAMPLERATE
            self.gen.frequency = FA
            self.fa = self.gen.frequency
        except Exception:
            self.close()            # the worker never gets dev to close: don't leave it claimed
            raise

    def load(self, buf):
        self.gen.set_data(array.array("f", np.asarray(buf, dtype=np.float32)))

    def start(self, amplitude):
        self.gen.amplitude = amplitude
        self.gen.offset = 0
        self.gen.output_enable = True
        self.gen.start()


class SimImd:
    """Simulated: the generator with a little 2nd-order distortion of its own (≈ 0.1 % SMPTE at
    1 V pk, like the HS3), and the stereo tube amplifier of the THD vs power tab (gain ~20, soft
    clipping, H2; the right channel with more H2)."""

    GEN_H2 = 6e-4          # per volt

    def __init__(self, cfg):
        self.cfg = cfg
        self.fa = FA
        self.rng = np.random.default_rng()
        self.rng_v = [8.0, 8.0]
        self.buf = np.zeros(N_BUF)
        self.amp = 0.0
        self.should_stop = None

    def ranges(self, ch):
        return list(HS3_RANGES)

    def set_range(self, ch, r):
        self.rng_v[ch] = min(x for x in HS3_RANGES if x >= r * 0.9999)
        return self.rng_v[ch]

    def load(self, buf):
        self.buf = np.asarray(buf, dtype=float)

    def start(self, amplitude):
        self.amp = amplitude

    def set_amplitude(self, a):
        self.amp = a

    @staticmethod
    def amplifier(x, ch):
        gain, vmax, h2 = (20.0, 12.0, 0.04) if ch == 0 else (18.5, 11.0, 0.09)
        y = vmax * np.tanh(gain * x / vmax)
        return y + h2 * y * y / vmax

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        time.sleep(min(n / fs, 0.15))
        t0 = self.rng.uniform(0, N_BUF / self.fa)
        idx = ((t0 + np.arange(n) / fs) * self.fa).astype(np.int64) % N_BUF
        x = self.amp * self.buf[idx]
        x = x + self.GEN_H2 * x * x
        if self.cfg.reference:
            ys = [x, self.amplifier(x, 0)]
        else:
            ys = [self.amplifier(x, 0), self.amplifier(x, 1)]
        out = []
        tm = np.arange(n) / fs
        for ch, y in enumerate(ys):
            y = y - y.mean() + self.rng.normal(0, 0.3e-3, n)
            y = y + 0.4e-3 * np.cos(2 * np.pi * 50.0 * tm + self.rng.uniform(0, 6.3))
            r = self.rng_v[ch]
            q = 2 * r / 2 ** RESOLUTION
            out.append(np.clip(np.round(y / q) * q, -r, r - q))
        return fs, out[0], out[1]

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class _LoadChanged(Exception):
    """The Amplifier-tab Load changed during a run: stop with a clear status."""


class ImdWorker(QThread):
    level = Signal(float, float, float)     # generator V pk, gain, equivalent-sine power
    # sent before each level, what holds the drive below the target: "" (nothing, or the
    # generator limit), "peak" (the peak cap, HIS10-2) or "comp" (the amplifier, SH24-2)
    held = Signal(str)
    result = Signal(object)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._lock = threading.Lock()
        self._new_limit = None
        self._pending_max_power = None
        self._pending_power = None
        self._pending_load = None
        self._load_error = ""
        self._amp = None                 # generator V pk currently applied
        self._probe_amp = PROBE_VPK      # the first level driven, lower at a low Max. power
        self._gain = None                # latest gain estimate (for retargeting)
        self._gain_amp = 0.0             # … and the V pk it was read at (review DS25-1)
        self._base_power = None          # None: follow cfg.power; sweep: level power
        self._level_index = 0
        self._need_relevel = False       # target changed: gain must be re-measured
        self._comp_cap = math.inf        # V pk above which more drive gives no more output
        # output peak (peak_equivalent) per generator volt, the larger output's: the drive
        # is held where it reaches Max. output power (review HIS10-2)
        self._peak_gain = None
        self._tones = None               # (frequencies, index of f_ref, crest or None)
        self._dead = []                  # channels with no signal in the last result (HIS10-3)

    def stop(self):
        self._stop = True

    def set_gen_limit(self, lim):
        """Generator limit lowered while the run continues (Amplifier tab): adopted before
        the next step/capture and the generator lowered at once (review BOD5-2/FFT5-1)."""
        self.set_limits(gen_limit=lim)

    def set_limits(self, gen_limit=None, max_power=None, load=None, power=None):
        """Current Amplifier-tab settings pushed from the GUI thread while a run is active
        (HIS7-3). Adopted thread-safely before the next step/wait/capture: Max. output
        power and the target power retarget the generator, and a changed Load stops the
        run (as PowerSweepWorker does) because powers would mix two loads."""
        with self._lock:
            if gen_limit is not None:
                self._new_limit = float(gen_limit)
            if max_power is not None:
                self._pending_max_power = float(max_power)
            if power is not None:
                self._pending_power = float(power)
            if load is not None:
                self._pending_load = float(load)

    def _set_amp(self, dev, amp):
        dev.set_amplitude(amp)
        self._amp = amp
        return amp

    def _max_power(self):
        return getattr(self.cfg, "max_power", math.inf)

    def _target_power(self, base_power):
        c = self.cfg
        p = c.power if base_power is None else base_power
        return min(float(p), self._max_power())

    def _outs(self):
        return [1] if self.cfg.reference else [0, 1]

    def _peak_cap(self, want):
        """Generator V pk above which the output's peak (the tones together, as an equivalent
        sine) would pass Max. output power: the tab levels on f2 (multitone: the tone
        nearest 1 kHz), so with more gain at f1 a 1.5 W target peaked at 4.9 W (review
        HIS10-2). inf while the peak at `want` stays within POWER_MARGIN of it (a flat
        amplifier: the peak is the target's), else the drive that puts the peak at Max.
        output power."""
        c = self.cfg
        mx, g = self._max_power(), self._peak_gain
        if not g or not math.isfinite(mx) or (want * g) ** 2 / 2 / c.load <= POWER_MARGIN * mx:
            return math.inf
        return math.sqrt(2 * mx * c.load) / g

    def _drive_for(self, gain, base_power):
        """Generator V pk for the target power at this gain, within the generator limit, the
        peak cap (review HIS10-2) and what the amplifier follows (SH24-2)."""
        c = self.cfg
        want = math.sqrt(2 * self._target_power(base_power) * c.load) / gain
        return min(want, self._peak_cap(want), c.gen_limit, self._comp_cap)

    def _held(self, gain, base_power, amp):
        """(at the generator limit, "peak" / "comp" / "": held by the peak cap or by the
        amplifier's own limit) for a drive `amp` below the one the target needs."""
        c = self.cfg
        want = math.sqrt(2 * self._target_power(base_power) * c.load) / gain
        if want <= amp * 1.0005:
            return False, ""
        cap = self._peak_cap(want)
        if cap < c.gen_limit and cap < want and amp >= cap * 0.999:
            return False, "peak"
        if self._comp_cap < min(want, c.gen_limit) and amp >= self._comp_cap * 0.999:
            return False, "comp"
        if amp < c.gen_limit * 0.99:            # a limit just raised: followed next (DS26-2)
            return False, ""
        return True, ""

    def _emit_level(self, amp, gain, p, base_power):
        """The level, preceded by whether the output's peak at Max. output power (not the
        generator limit) holds the drive: a capped run read "Generator limit" while it
        measured at 1.3 of 12 V pk (review HIS10-2 verifier)."""
        self.held.emit(self._held(gain, base_power, amp)[1])
        self.level.emit(amp, gain, p)

    @staticmethod
    def _peak(tones, x, crest):
        """A channel's output peak (V): the tones together (peak_equivalent), but never more
        than the peak captured. The tones alone over-read a compressing amplifier: levelled
        on f2, which compresses most, its f1 grows while the real peak stays at the target
        (review HIS10-2). The sample peak alone over-reads an asymmetric one (H2)."""
        return min(ia.peak_equivalent(tones, crest), float(np.max(np.abs(x))))

    def _levels(self, xs, fs):
        """Per channel (reference tone amplitude, output peak) from a capture (HIS10-2)."""
        freqs, i_ref, crest = self._tones
        out = []
        for x in xs:
            a = np.abs(ia.phasors(x, fs, freqs))
            out.append((float(a[i_ref]), self._peak(a, x, crest)))
        return out

    def _set_peak_gain(self, lv, driven):
        if driven > 0:
            self._peak_gain = max(lv[ch][1] for ch in self._outs()) / driven

    @staticmethod
    def _check_ch1(v0, driven, a_ref, f_ref):
        """Reference mode: CH1 carries the generator itself, so it reads the generator's tone.
        Far below it the lead is off: the gain CH2 ÷ CH1 was a ratio to noise (65 000), the
        generator went to 60 µV and the result was labelled 1 W (review HIS10-3)."""
        if v0 < 0.5 * driven * a_ref:
            raise RuntimeError(
                f"Hardly any signal at CH1 ({v0 * 1e3:.3f} mV at {fmt_freq(f_ref)} for "
                f"{driven * a_ref * 1e3:.2f} mV pk from the generator). In Reference mode the "
                "generator goes to the amplifier input and to CH1: check the wiring.")

    def _no_signal(self, v, drive):
        """Channels with hardly any signal in a result, from the reference tone (v per
        channel; drive: the generator's own amplitude of that tone): an output below 0.1 mV,
        or below NO_SIGNAL (1 %) of the louder output or of what the gain floor MIN_GAIN
        gives (a lead off, a dead channel, pickup on an open input; a quieter but live
        channel, a low-gain amplifier or f2 crushed by clipping stay well above it); in
        Reference mode CH1 below half the generator's tone. Their noise read as ~1000 % IMD,
        "Done", and ended a power sweep at its first level "past clipping" (review HIS10-3,
        as HIS9-1)."""
        outs = self._outs()
        dead = [0] if self.cfg.reference and v[0] < 0.5 * drive else []
        floor = NO_SIGNAL * max(max(v[ch] for ch in outs), MIN_GAIN * drive)
        return dead + [ch for ch in outs if v[ch] < 1e-4 or v[ch] < floor]

    def _note(self):
        """The final status's note for channels without signal (review HIS10-3)."""
        if not self._dead:
            return ""
        return (" · ⚠ Hardly any signal at " + ", ".join(f"CH{ch + 1}" for ch in self._dead)
                + " (check the wiring)")

    def _adopt_pending(self):
        """Move the pending limits into cfg and detect a Load change. Raises _LoadChanged
        so the run stops at the next adoption point, without emitting a stale-load point."""
        with self._lock:
            lim = self._new_limit
            max_power = self._pending_max_power
            power = self._pending_power
            load = self._pending_load
            self._pending_max_power = None
            self._pending_power = None
            self._pending_load = None
        c = self.cfg
        old_target = self._target_power(self._base_power) if self._gain else None
        raised = lim is not None and lim > c.gen_limit
        if lim is not None:
            c.gen_limit = lim
        if max_power is not None:
            c.max_power = max_power
            if hasattr(c, "power"):
                c.power = min(c.power, max_power)
            # clamp the remaining sweep levels to the new Max. output power
            levels = getattr(c, "levels", None) if getattr(c, "sweep", False) else None
            if levels:
                for i in range(min(self._level_index, len(levels)), len(levels)):
                    levels[i] = min(levels[i], max_power)
        if power is not None and hasattr(c, "power"):
            c.power = min(float(power), self._max_power())
        if old_target is not None:
            new_target = self._target_power(self._base_power)
            if abs(new_target - old_target) > 1e-9 * max(1.0, abs(old_target),
                                                         abs(new_target)):
                # the drive was only clamped with the old gain: re-level with a fresh
                # gain measurement before averaging a new point at this target
                self._need_relevel = True
            if raised and self._amp is not None and \
                    self._drive_for(self._gain, self._base_power) > self._amp * 1.0005:
                # the limit held the drive: on up to the power wanted. It stayed where it
                # was, and the amplifier was said to compress (review DS26-2)
                self._need_relevel = True
        if load is not None and not self._load_error:
            old = getattr(c, "load", None)
            if old is not None and abs(load - old) > 1e-9 * max(1.0, abs(old), abs(load)):
                self._load_error = (f"load changed from {old:g} Ω to {load:g} Ω "
                                   "(Amplifier tab): measurement stopped, start again")
        if self._load_error:
            raise _LoadChanged(self._load_error)

    def _adopt_limit(self, dev):
        self._adopt_pending()
        c = self.cfg
        if dev is not None and self._amp is not None and self._amp > c.gen_limit:
            self._set_amp(dev, c.gen_limit)
        # a lowered Max. output power / target lowers the applied drive at once (also where
        # the output's peak would pass it, review HIS10-2)
        if dev is not None and self._amp is not None and self._gain:
            want = self._drive_for(self._gain, self._base_power)
            if self._amp > want * 1.0005:
                self._set_amp(dev, want)

    def _wait(self, dev, seconds, stop):
        """As hs3_common.wait, but adopts a lowered generator limit during the wait."""
        end = time.monotonic() + seconds
        while True:
            if stop():
                raise Aborted
            self._adopt_limit(dev)
            rem = end - time.monotonic()
            if rem <= 0:
                return
            time.sleep(min(rem, 0.02))

    def _capture(self, dev, n, rng, autorange=True):
        for attempt in range(7):
            self._adopt_limit(dev)
            fs, x1, x2 = dev.acquire(FS, n)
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
        clip = [float(np.max(np.abs(x))) >= CLIP_FRACTION * rng[ch]
                for ch, x in enumerate((x1, x2))]
        return fs, (np.asarray(x1, float), np.asarray(x2, float)), clip

    def _gain_capture(self, dev, rng, stop):
        """The gain (probe) capture: (fs, xs, the generator amplitude actually driven during
        it). The gain must be divided by that amplitude, not by one re-read afterwards: a
        limit lowered during the capture made the gain too high (31.6 for 19.8), so the power
        read high and the generator-limit warning was lost (review HIS9-2, as step_tab's
        HIS8-1). If the drive changed while capturing (_capture adopts a lowered limit before
        each acquire, without settling), settle and capture again at the new level."""
        for _ in range(5):
            driven = self._amp
            fs, xs, _ = self._capture(dev, N_PROBE, rng)
            self._adopt_limit(dev)
            if self._amp == driven:
                return fs, xs, driven
            self._wait(dev, 0.05 if self.cfg.simulate else SETTLE, stop)
        raise RuntimeError("The generator limit kept changing while the gain was measured. "
                           "Start again once it is set.")

    def _level_to(self, dev, amp, gain, base_power, a_ref, f_ref, rng, stop, force=False):
        """Ramp the generator to the peak the target power needs, at most MAX_STEP (4x) per
        step, correcting the gain from the measured f_ref tone (review FHI4-3). The target
        is recomputed from the adopted Max. output power / target at every step; after a
        target change the gain is re-measured at the new level before returning (HIS7-3).
        A raise the output hardly follows (COMP_SLOPE) ends the climb at the level before it:
        an amplifier that can't give the power was driven on to the generator limit, 12 V
        for one that clips at 0.6 V (review SH24-2).
        Returns (amp, gain)."""
        c = self.cfg
        last = None                      # (drive, reference tone at the output) read here
        force_left = 8 if (force or self._need_relevel) else 0
        self._need_relevel = False
        for _ in range(16):
            self._adopt_limit(dev)
            if self._need_relevel:
                self._need_relevel = False
                force_left = max(force_left, 4)
            amp = self._amp
            # the target at this gain, within the generator limit and below the drive at
            # which the output's peak passes Max. output power (review HIS10-2)
            want = self._drive_for(gain, base_power)
            nxt = min(want, max(amp, self._probe_amp) * MAX_STEP)
            need = abs(nxt - amp) > amp * 0.0005
            # … and the gain read at this drive, not at a higher one that was taken back: the
            # power shown was up to 2.6 x too low (review DS25-1, DS25-2)
            if not need and force_left <= 0 and abs(nxt - self._gain_amp) <= GAIN_AT * nxt:
                return nxt, gain
            if force_left > 0:
                force_left -= 1
            amp = self._set_amp(dev, nxt)
            self._wait(dev, 0.05 if c.simulate else SETTLE, stop)
            self._adopt_limit(dev)
            # the gain over the amplitude driven during the capture (review HIS9-2)
            fs, xs, driven = self._gain_capture(dev, rng, stop)
            amp = self._amp
            lv = self._levels(xs, fs)
            v = [r for r, _ in lv]
            if c.reference:
                self._check_ch1(v[0], driven, a_ref, f_ref)         # HIS10-3
                g = v[1] / max(v[0], 1e-12)
            else:
                g = max(v) / (driven * a_ref)
            out = v[1] if c.reference else max(v)
            if last and driven >= last[0] * COMP_STEP and out > 0 and (
                    math.log(out / last[1]) < COMP_SLOPE * math.log(driven / last[0])):
                # back to it and the gain read again; after a large step to half way (in
                # dB) first, which is compared with that level again
                near = driven <= 1.5 * last[0]
                self._comp_cap = min(self._comp_cap,
                                     last[0] if near else math.sqrt(driven * last[0]))
                if near:
                    last = None
            elif out > 0:
                last = driven, out
            if g > 0:
                gain = g
                self._gain, self._gain_amp = gain, driven
                self._set_peak_gain(lv, driven)                     # HIS10-2
                if force_left > 0:
                    new_nxt = min(self._drive_for(gain, base_power),
                                  max(amp, self._probe_amp) * MAX_STEP)
                    if abs(new_nxt - amp) <= amp * 0.0005:
                        return amp, gain
        if self._drive_for(gain, base_power) > amp * 1.02:
            self._comp_cap = amp         # the gain fell at every raise: it won't get there
        return amp, gain

    def run(self):
        c = self.cfg
        dev = None
        stop = lambda: self._stop                     # noqa: E731
        try:
            self.status.emit("Opening instrument…")
            dev = SimImd(c) if c.simulate else ImdHS3()
            dev.should_stop = stop
            if self._stop:                          # Stop while opening: don't start the generator
                raise Aborted
            multi = c.method == "multitone"
            if multi:
                counts = ia.multitone_plan(dev.fa, N_BUF)
                buf, a_tone, crest = ia.multitone_buffer(counts, N_BUF)
                step = dev.fa / N_BUF
                f_ref = min(counts, key=lambda k: abs(k * step - 1000.0)) * step
                a_ref = a_tone
                comps, freqs, f1a, f2a = None, None, counts[0] * step, counts[-1] * step
                tone_f = np.array([k * step for k in counts])
                self._tones = (tone_f, int(np.argmin(np.abs(tone_f - f_ref))), crest)
            else:
                _, f1, f2, ratio = ia.METHODS[c.method]
                # the products kept clear of the mains harmonics: SMPTE on 60 Hz (DSP9-3),
                # DIN and CCIF on 50 Hz mains (review DSP10-2)
                c1, c2, f1a, f2a = ia.plan(f1, f2, dev.fa, N_BUF,
                                           mains=getattr(c, "mains", None))
                buf, a1, a2 = ia.two_tone_buffer(c1, c2, ratio, N_BUF)
                comps = ia.components(c.method, f1a, f2a)
                freqs = [a * f1a + b * f2a for _, a, b in comps]
                f_ref, a_ref, crest, counts = f2a, a2, None, None
                self._tones = (np.array([f1a, f2a]), 1, None)
            dev.load(buf)
            rng = [dev.set_range(0, 8), dev.set_range(1, 8)]

            # level: gain at a tone with a small signal, then the equivalent sine of the power
            self.status.emit("Measuring the gain…")
            self._adopt_limit(dev)                  # a limit lowered while opening applies to
            if self._stop:                          # the probe too; Stop during opening must
                raise Aborted                       # not start the generator (review FHI6-3)
            probe = min(PROBE_VPK, c.gen_limit,
                        math.sqrt(self._max_power() * c.load) / PROBE_GAIN)
            self._probe_amp = min(PROBE_VPK, max(probe, 1e-9))
            dev.start(probe)
            self._amp = probe
            self._adopt_limit(dev)
            self._wait(dev, 0.05 if c.simulate else SETTLE, stop)
            # the amplitude driven during the capture, not one re-read after a limit lowered
            # meanwhile (review HIS9-2)
            for k in range(PROBE_TRIES):
                fs, xs, probe = self._gain_capture(dev, rng, stop)
                lv = self._levels(xs, fs)
                top = max(lv[ch][1] for ch in self._outs()) ** 2 / 2 / c.load
                if not top > POWER_MARGIN * self._max_power():
                    break
                # the small level itself gives too much: down at once, and the gain read
                # again there (review R24-02)
                if k == PROBE_TRIES - 1:
                    raise RuntimeError(
                        f"The output gives {fmt_w(top)}, above the max. output power "
                        f"{fmt_w(self._max_power())} (Amplifier tab), with the generator down "
                        f"to {probe * 1e3:.2g} mV pk: turn the volume down.")
                self._set_amp(dev, probe * math.sqrt(PROBE_SHARE * self._max_power() / top))
                self._probe_amp = self._amp
                self._wait(dev, 0.05 if c.simulate else SETTLE, stop)
            v = [r for r, _ in lv]
            if c.reference:
                # a CH1 lead off made the gain a ratio to noise (review HIS10-3)
                self._check_ch1(v[0], probe, a_ref, f_ref)
                gain = v[1] / max(v[0], 1e-12)
            else:
                gain = max(v) / (probe * a_ref)
            if gain < MIN_GAIN or max(v) < 1e-4:
                raise RuntimeError(
                    f"Hardly any signal at the output ({max(v) * 1e3:.2f} mV at "
                    f"{fmt_freq(f_ref)} for {probe * 1e3:.0f} mV pk from the generator). "
                    "Check the wiring, and that the amplifier is on.")

            self._gain, self._gain_amp = gain, probe
            self._set_peak_gain(lv, probe)          # the output peak per volt (HIS10-2)
            levels = c.levels if c.sweep else [c.power]
            total = len(levels) * c.averages
            w = ia.bh4(N_REC)
            amp = probe                             # generator peak the gain probe used
            vpk_eq, at_limit, p_act = 0.0, False, 0.0
            target_power = 0.0
            base_power = None
            prev_target = None
            lowest = math.inf                       # the sweep's lowest IMD so far
            self._base_power = None

            def recut(dev):
                """Adopt a lowered limit / Max. output power / target; if it changed the
                generator or the target, report the real level."""
                nonlocal amp, at_limit, p_act, vpk_eq, target_power
                old_amp, old_lim = amp, c.gen_limit
                old_target = target_power
                self._adopt_limit(dev)
                target_power = self._target_power(base_power)
                vpk_eq = math.sqrt(2 * target_power * c.load)
                want = self._drive_for(gain, base_power)        # peak cap: HIS10-2
                if self._amp is not None and self._amp > want * 1.0005:
                    self._set_amp(dev, want)        # lowered Max. output power / target
                if self._amp is not None:
                    amp = min(self._amp, c.gen_limit)
                if c.gen_limit != old_lim and abs(amp - self._gain_amp) > GAIN_AT * amp:
                    self._need_relevel = True       # the gain is that of the higher drive
                if amp != old_amp or c.gen_limit != old_lim or target_power != old_target:
                    at_limit = (vpk_eq / gain > c.gen_limit * 1.0001
                                and self._peak_cap(vpk_eq / gain) >= c.gen_limit)
                    p_act = (amp * gain) ** 2 / 2 / c.load
                    self._emit_level(amp, gain, p_act, base_power)

            for li in range(len(levels)):
                if self._stop:
                    break
                self._level_index = li
                if c.sweep:
                    base_power = levels[li]
                    self._base_power = base_power
                    self._adopt_limit(dev)
                    # the remaining levels were clamped to a lowered Max. output power:
                    # stop once the limit has been measured (no duplicate points)
                    # (also when the limit has been raised again since: the levels stay cut,
                    # as "Sweep to" does, and the same power was measured again and again,
                    # review DS22-2)
                    mx = self._max_power()
                    tp = self._target_power(base_power)
                    if prev_target is not None and abs(tp - prev_target) <= 1e-6 * max(
                            abs(tp), 1e-12):
                        self.status.emit(
                            f"Done: power limit {fmt_w(tp)} reached"
                            + ("." if mx <= tp * (1 + 1e-6) else
                               " (Max. output power was lowered to it during the sweep; start "
                               "again for the higher levels).") + self._note())
                        return
                else:
                    base_power = None
                    self._base_power = None
                    self._adopt_limit(dev)
                if self._amp is not None:
                    amp = min(self._amp, c.gen_limit)
                target_power = self._target_power(base_power)
                vpk_eq = math.sqrt(2 * target_power * c.load)
                amp, gain = self._level_to(dev, amp, gain, base_power, a_ref, f_ref,
                                           rng, stop)
                self._gain = gain
                self._adopt_limit(dev)
                target_power = self._target_power(base_power)
                vpk_eq = math.sqrt(2 * target_power * c.load)
                want = self._drive_for(gain, base_power)        # peak cap: HIS10-2
                amp = min(amp, want, c.gen_limit)
                amp = self._set_amp(dev, amp)
                at_limit = (vpk_eq / gain > c.gen_limit * 1.0001
                            and self._peak_cap(vpk_eq / gain) >= c.gen_limit)
                p_act = (amp * gain) ** 2 / 2 / c.load
                self._emit_level(amp, gain, p_act, base_power)
                if c.sweep:
                    self.status.emit(f"Level {li + 1} of {len(levels)}: {fmt_w(p_act)}…")
                self._wait(dev, 0.05 if c.simulate else SETTLE, stop)
                recut(dev)
                fs, xs, clip = self._capture(dev, N_PROBE, rng)
                recut(dev)

                rnd = 0
                while not self._stop:
                    if self._need_relevel:
                        # Max. output power / target changed: re-level with a fresh gain
                        # measurement before capturing the next result
                        self._need_relevel = False
                        amp, gain = self._level_to(dev, amp, gain, base_power, a_ref,
                                                   f_ref, rng, stop, force=True)
                        self._gain = gain
                        self._adopt_limit(dev)
                        target_power = self._target_power(base_power)
                        vpk_eq = math.sqrt(2 * target_power * c.load)
                        want = self._drive_for(gain, base_power)    # HIS10-2
                        amp = min(amp, want, c.gen_limit)
                        amp = self._set_amp(dev, amp)
                        at_limit = (vpk_eq / gain > c.gen_limit * 1.0001
                                    and self._peak_cap(vpk_eq / gain) >= c.gen_limit)
                        p_act = (amp * gain) ** 2 / 2 / c.load
                        self._emit_level(amp, gain, p_act, base_power)
                    rnd += 1
                    if not c.sweep:
                        self.status.emit("Measuring…" if rnd == 1 else
                                         f"Measuring (round {rnd})…")
                    # Discard and restart a partial average if the applied amplitude changed
                    # in the middle (review LIM6-9): all captures of a result are then at
                    # one generator level and the point's labels describe that level.
                    overs = 0
                    while True:
                        caps = {0: [], 1: []}
                        spec = [np.zeros(N_REC // 2 + 1), np.zeros(N_REC // 2 + 1)]
                        clipped = [False, False]
                        peak_p = [0.0, 0.0]
                        amp_avg = None
                        restart = False
                        for k in range(c.averages):
                            recut(dev)              # adopt a lowered limit before the capture
                            a0 = amp
                            if amp_avg is not None and a0 != amp_avg:
                                restart = True
                                break
                            fs, xs, clip = self._capture(dev, N_REC, rng, autorange=False)
                            recut(dev)
                            if amp != a0:
                                restart = True       # limit changed during the capture
                                break
                            amp_avg = a0
                            pk = [0.0, 0.0]
                            for ch in (0, 1):
                                sp = np.fft.rfft(xs[ch] * w)
                                if not multi:
                                    caps[ch].append(ia.phasors(xs[ch], fs, freqs, w))
                                    tones = caps[ch][-1][:2]
                                else:
                                    # the tones sit on their own bins (whole buffers)
                                    tones = sp[np.rint(self._tones[0] * N_REC / fs)
                                               .astype(int)] * (2 / w.sum())
                                pk[ch] = self._peak(tones, xs[ch], crest)
                                peak_p[ch] = max(peak_p[ch], pk[ch] ** 2 / 2 / c.load)
                                spec[ch] += np.abs(sp) ** 2
                                clipped[ch] = clipped[ch] or clip[ch]
                            # every capture's output peak against Max. output power: the
                            # level comes from f2 alone (review HIS10-2)
                            mx = self._max_power()
                            over = [ch for ch in self._outs()
                                    if pk[ch] ** 2 / 2 / c.load > POWER_MARGIN * mx]
                            if over:
                                overs += 1
                                ch = max(over, key=lambda k: pk[k])
                                if overs > POWER_TRIES:
                                    raise RuntimeError(
                                        f"The tones together peaked at {pk[ch]:.3g} V pk "
                                        f"({fmt_w(pk[ch] ** 2 / 2 / c.load)} equivalent sine) "
                                        f"at CH{ch + 1}, above the max. output power of the "
                                        f"Amplifier tab ({fmt_w(mx)}), also after lowering "
                                        f"the generator {POWER_TRIES} times: measurement "
                                        "stopped, generator off.")
                                # lower the drive to put the peak at Max. output power and
                                # measure again there
                                self._peak_gain = pk[ch] / a0
                                self._set_amp(dev, min(self._drive_for(gain, base_power), a0))
                                self._wait(dev, 0.05 if c.simulate else SETTLE, stop)
                                restart = True
                                break
                            self.progress.emit(li * c.averages + k + 1, total)
                        if not restart:
                            break
                    if self._need_relevel:
                        # the target changed during the captures: re-level and redo the
                        # average at the corrected amplitude
                        self._need_relevel = False
                        amp, gain = self._level_to(dev, amp, gain, base_power, a_ref,
                                                   f_ref, rng, stop, force=True)
                        self._gain = gain
                        self._adopt_limit(dev)
                        target_power = self._target_power(base_power)
                        vpk_eq = math.sqrt(2 * target_power * c.load)
                        want = self._drive_for(gain, base_power)    # HIS10-2
                        amp = min(amp, want, c.gen_limit)
                        amp = self._set_amp(dev, amp)
                        at_limit = (vpk_eq / gain > c.gen_limit * 1.0001
                                    and self._peak_cap(vpk_eq / gain) >= c.gen_limit)
                        p_act = (amp * gain) ** 2 / 2 / c.load
                        self._emit_level(amp, gain, p_act, base_power)
                        continue
                    chans = {}
                    scale = 2 / w.sum()
                    for ch in (0, 1):
                        pw = spec[ch] / c.averages * scale ** 2
                        chans[ch] = dict(spectrum=np.sqrt(pw), clip=clipped[ch],
                                         range=rng[ch])
                    if multi:
                        for ch in (0, 1):
                            mt = ia.multitone_results(
                                chans[ch]["spectrum"] ** 2, fs, dev.fa, N_BUF, counts,
                                c.averages, mains=c.mains)
                            chans[ch].update(mt=mt, res=mt["res"], ref_amp=mt["ref"],
                                             as_read=mt["td_raw"])
                            # the power is that of the tone the level is set on: the mean of
                            # them all, mostly treble, is lower with the roll-off of any output
                            # transformer, and read as the generator's limit (review DS27-1)
                            i = int(np.argmin(np.abs(mt["tone_f"] - f_ref)))
                            lvl = float(mt["tone_amp"][i])
                            chans[ch].update(level_amp=lvl,
                                             p_eq=(lvl / a_tone) ** 2 / 2 / c.load)
                    else:
                        # Reference mode subtracts the input (CH1) from the output, so both
                        # need one time base: CH1's. In stereo each channel is lined up on
                        # its own tone phases (only magnitudes are used), so a dead or noisy
                        # left channel can't smear the right one's average (review IMD-R3-1).
                        for ch in (0, 1):
                            timing = caps[0] if c.reference else None
                            m, se = ia.average(ia.align(caps[ch], comps, timing))
                            chans[ch].update(mean=m, se=se, raw_mean=m)
                        if c.reference:
                            m, se = ia.subtract_input(comps, chans[1]["mean"], chans[1]["se"],
                                                      chans[0]["mean"], chans[0]["se"])
                            # 2·f1, 3·f1 are corrected only for a flat gain (DSP8-3)
                            flat = ia.gain_flat(chans[1]["mean"], chans[0]["mean"])
                            chans[1].update(mean=m, se=se, harm_subtracted=flat)
                        for ch in (0, 1):
                            cc = chans[ch]
                            mags, ok = ia.magnitudes(cc["mean"], cc["se"], c.averages)
                            v2 = abs(cc["raw_mean"][1])
                            cc.update(mags=mags, ok=ok, ref_amp=v2, level_amp=v2,
                                      res=ia.results(c.method, comps, mags, ok),
                                      as_read=ia.results(c.method, comps, np.abs(cc["mean"]),
                                                         ok)[ia.MAIN[c.method]][0],
                                      p_eq=(v2 / a2) ** 2 / 2 / c.load)
                    recut(dev)
                    if self._need_relevel or (amp_avg is not None and amp != amp_avg):
                        # the limit / target changed after the last capture: redo the
                        # average at the new level instead of labelling old captures
                        continue
                    key = ia.MAIN[c.method]
                    if amp_avg is None:
                        amp_avg = amp
                    target_power = self._target_power(base_power)
                    vpk_eq = math.sqrt(2 * target_power * c.load)
                    # labels describe the captures actually averaged (review LIM6-9); the
                    # same 0.05 % tolerance as _level_to's "there" test. Held by the
                    # output's peak at Max. output power is not the generator limit
                    # (review HIS10-2).
                    at_limit, capped = self._held(gain, base_power, amp_avg)
                    # the power and the gain of these captures, not of the last levelling read
                    # (review DS25-1)
                    v_ref = [chans[ch]["level_amp"] for ch in (0, 1)]
                    g_avg = (v_ref[1] / max(v_ref[0], 1e-12) if c.reference else
                             max(v_ref) / max(amp_avg * a_ref, 1e-12)) or gain
                    p_act = (amp_avg * g_avg) ** 2 / 2 / c.load
                    self.held.emit(capped)
                    self.level.emit(amp_avg, g_avg, p_act)
                    # channels with hardly any signal: no IMD, not in the sweep's stop
                    # test (review HIS10-3)
                    dead = self._no_signal([chans[ch]["ref_amp"] for ch in (0, 1)],
                                           amp_avg * a_ref)
                    if 0 in dead and c.reference:
                        # the CH1 lead came off during the run: CH2's result would keep the
                        # generator's products and the gain comes from CH1 (review HIS10-3)
                        self._check_ch1(chans[0]["ref_amp"], amp_avg, a_ref, f_ref)
                    self._dead = dead
                    for ch in (0, 1):
                        chans[ch].update(no_signal=ch in dead, p_peak=peak_p[ch])
                    point = dict(power=target_power, vpk=amp_avg, at_limit=at_limit,
                                 p=[chans[ch]["p_eq"] for ch in (0, 1)],
                                 main=[chans[ch]["res"][key] for ch in (0, 1)],
                                 clip=[chans[ch]["clip"] for ch in (0, 1)],
                                 dead=dead, power_capped=capped == "peak",
                                 compressed=capped == "comp", p_peak=list(peak_p),
                                 max_power=self._max_power())
                    self.result.emit(dict(
                        run=c.run, simulate=bool(c.simulate), method=c.method, comps=comps,
                        freqs=freqs, f1=f1a, f2=f2a,
                        fs=fs, spec_f=np.fft.rfftfreq(N_REC, 1 / fs), chans=chans,
                        averages=c.averages, round=rnd, crest=crest, counts=counts,
                        point=point, level_index=li, n_levels=len(levels), dead=dead))
                    if c.sweep or not c.repeat:
                        break
                if c.sweep and not self._stop:
                    outs = self._outs()
                    live = [ch for ch in outs if ch not in point["dead"]]
                    if not live:
                        self.status.emit("Done" + self._note())
                        return
                    # the products as read, not the upper limits shown for those in the noise:
                    # at a low level with 2 averages these pass 10 % on a clean amplifier, and
                    # the sweep ended there (external review, point 8)
                    v = max(chans[ch]["as_read"] for ch in live)
                    # CH1 too in reference mode: it is taken out of CH2 (R23-08)
                    if any(point["clip"]):
                        where = " and ".join(f"CH{ch + 1}" for ch in (0, 1)
                                             if point["clip"][ch])
                        self.status.emit(f"Done: the HS3 input clipped at {fmt_w(p_act)} "
                                         f"({where})."
                                         + self._note())
                        return
                    # output tubes biased cold give their most at low power: on while it
                    # falls (review DS27-3)
                    if v > SWEEP_STOP and li and v > SWEEP_RISE * lowest:
                        self.status.emit(
                            f"Done: {ia.pct(v):.1f} % at {fmt_w(p_act)}, past clipping"
                            + ("" if lowest <= SWEEP_STOP else
                               " (above 10 % at every level: crossover distortion too?)")
                            + "." + self._note())
                        return
                    lowest = min(lowest, v)
                    if point["power_capped"]:
                        # the tones together reach Max. output power: the next levels
                        # would be held at the same peak (review HIS10-2)
                        self.status.emit(
                            f"Done: power limit {fmt_w(self._max_power())} reached at "
                            f"{fmt_w(p_act)}: the tones together peak at it (gain higher "
                            "at f1, or compression near clipping)." + self._note())
                        return
                    if point["compressed"]:
                        self.status.emit(
                            f"Done: the amplifier compresses at {fmt_w(p_act)}: more drive "
                            "gives hardly more output." + self._note())
                        return
                    if at_limit:
                        self.status.emit(f"Done: generator limit reached at {fmt_w(p_act)}."
                                         + self._note())
                        return
                prev_target = target_power
            self.status.emit("Stopped" if self._stop else "Done" + self._note())
        except Aborted:
            self.status.emit("Stopped")
        except _LoadChanged as e:
            self.status.emit(f"Stopped: {e}")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()                         # ramps the generator down, output off


def sweep_levels(p_from, p_to, per_decade):
    """Powers from p_from to p_to, log-spaced, per_decade per decade (both ends included)."""
    p_from, p_to = min(p_from, p_to), max(p_from, p_to)
    if p_to <= p_from * 1.0001:
        return [p_from]
    n = max(1, int(math.ceil(math.log10(p_to / p_from) * per_decade)))
    return [p_from * (p_to / p_from) ** (i / n) for i in range(n + 1)]


class _MethodCombo(QComboBox):
    """The Method box: also finds a method by its label of an older version, so a settings
    file saved before the Multitone label was corrected still selects Multitone
    (settings_store restores a choice by its text; review DSP8-2)."""

    def findText(self, text, *args):
        return super().findText(ia.OLD_LABELS.get(text, text), *args)


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class ImdTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None
        self.worker = None
        self._old_worker = None           # the previous run's worker (review HIS10-9)
        self._capped = False              # the peak cap holds the drive (HIS10-2 verifier)
        self._holding = False
        self._run = 0
        self.cfg = None
        self.last = None
        self.level = None
        self._detail = ""                 # the single-level detail line (FHI6-5)

        # ---- settings ----
        self.method = _MethodCombo()
        for k in METHOD_KEYS:
            self.method.addItem(ia.METHODS[k][0], k)
        self.method.setToolTip(
            "SMPTE: 60 Hz + 7 kHz at 4:1, sidebands of 7 kHz (the HS3 plays 59.6 + 6997.6 Hz;\n"
            "on 60 Hz mains 71.5 + 6997.6 Hz, so hum and ripple miss the products).\n"
            "DIN: 250 Hz + 8 kHz at 4:1 (250.3 + 7998.9 Hz; on 50 Hz mains 214.6 + 7998.9 Hz,\n"
            "for the same reason). Both show output-transformer and power-supply\n"
            "modulation. CCIF / DFD: 19 + 20 kHz at equal level: high-frequency non-linearity,\n"
            "the products fall at 1 kHz and around the tones (19 002 + 20 003 Hz; on 50 Hz\n"
            "mains 19 002 + 19 991 Hz, so the 1 kHz product misses 20 × 50 Hz).\n"
            "Multitone: 27 equal tones from about 36 Hz to 17 kHz, like music, on a set\n"
            "where no tone sits on a difference product or a 3rd harmonic of the others:\n"
            "every product between them counts (total distortion, split into even and odd\n"
            "order). Stereo mode only.")
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Stereo: generator to both inputs, left output → CH1, right → CH2.\n"
            "Reference: one channel; generator to its input and to CH1, its output → CH2. The\n"
            "generator's own products (≈ 0.1 % SMPTE) are subtracted: use it below ~0.3 %.\n"
            "Its own 2·f1 and 3·f1 only when the gain is flat from f1 to f2.\n"
            "SMPTE and DIN only.")
        self.power = PowerSpin()
        self.power.setRange(0.01, 100)
        self.power.setDecimals(2)
        self.power.setValue(1.0)
        self.power.setSuffix(" W")
        self.power.setToolTip("Level as the power of a sine with the same peak (IEC): the two\n"
                              "tones together reach the peak of that sine. Set from a gain\n"
                              "measurement first; limited on the Amplifier tab.")
        self.averages = QSpinBox()
        self.averages.setRange(1, 32)
        self.averages.setValue(4)
        self.averages.setToolTip("Captures of 1.34 s averaged as complex numbers (lined up on the\n"
                                 "tones): noise and hum fall with √averages, the products stay.\n"
                                 "With 1 there is no scatter to test against: every product is then\n"
                                 "an upper limit, not a measured value. Use 2 or more to see\n"
                                 "which products are really there.")
        self.sweep = QCheckBox("Sweep the power (IMD vs power)")
        self.sweep.setToolTip("Measure at a series of levels, from the output power above up\n"
                              "to the end power, and plot the IMD against the power. Ends\n"
                              "early above 10 % IMD once it rises (past clipping), at the\n"
                              "generator limit or when the HS3 input clips.")
        self.sweep_to = PowerSpin()
        self.sweep_to.setRange(0.01, 100)
        self.sweep_to.setDecimals(2)
        self.sweep_to.setValue(10.0)
        self.sweep_to.setSuffix(" W")
        self.sweep_to.setToolTip("Highest power of the sweep (equivalent sine; limited on the\n"
                                 "Amplifier tab).")
        self.per_decade = QSpinBox()
        self.per_decade.setRange(2, 20)
        self.per_decade.setValue(5)
        self.per_decade.setToolTip("Levels per decade of power (5: 1, 1.6, 2.5, 4, 6.3, 10 W).")
        self.repeat = QCheckBox("Repeat until Stop")
        self.repeat.setToolTip("Measure again and again: watch the IMD while adjusting bias or\n"
                               "balance.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Method", self.method)
        form.addRow("Mode", self.mode)
        form.addRow(self.sweep)
        form.addRow("Output power", self.power)
        form.addRow("Sweep to", self.sweep_to)
        form.addRow("Levels / decade", self.per_decade)
        form.addRow("Averages", self.averages)
        form.addRow(self.repeat)
        self.form = form
        self.sweep.toggled.connect(self._sweep_changed)
        form.addRow(self.simulate)
        box = QGroupBox("Measurement")
        box.setLayout(form)
        for w in (self.method, self.mode):
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(12)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.mode.currentIndexChanged.connect(self._method_changed)

        self.wiring = QLabel()
        self.wiring.setWordWrap(True)

        self.start_btn = QPushButton("Measure")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("Save CSV…")
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn.clicked.connect(self.save_csv)
        row1 = QHBoxLayout()
        row1.addWidget(self.start_btn)
        row1.addWidget(self.stop_btn)
        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)

        self.table = QTableWidget(0, 3)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        left = QVBoxLayout()
        left.addWidget(self.wiring)
        left.addWidget(box)
        left.addLayout(row1)
        left.addWidget(self.save_btn)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(self.table)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)

        # ---- plots ----
        self.zoom = pg.PlotWidget()
        self.full = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.full.setLogMode(x=True, y=False)
        for p in (self.zoom, self.full):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(55)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.setLabel("left", "dB re f2")
        self.zoom.getAxis("bottom").enableAutoSIPrefix(False)
        self.zoom.setLabel("bottom", "Frequency", units="Hz")
        self.full.setLabel("bottom", "Frequency")
        self.curves, self.marks, self.fcurves = {}, {}, {}
        for ch in (0, 1):
            pen = pg.mkPen(CH_COLORS[ch], width=1)
            self.curves[ch] = self.zoom.plot(pen=pen)
            self.fcurves[ch] = self.full.plot(pen=pen)
            self.fcurves[ch].setClipToView(True)
            self.marks[ch] = pg.ScatterPlotItem(size=9, pen=pg.mkPen(CH_COLORS[ch], width=1.5),
                                                brush=None)
            self.zoom.addItem(self.marks[ch])
        self.fmarks = {}
        for ch in (0, 1):
            self.fmarks[ch] = pg.ScatterPlotItem(size=7, pen=pg.mkPen(CH_COLORS[ch], width=1.2),
                                                 brush=None)
            self.full.addItem(self.fmarks[ch])
        # IMD vs power
        self.sweep_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_w),
                                                   "left": LogAxis("left", fmt_pct_axis)})
        self.sweep_plot.setLogMode(x=True, y=True)
        self.sweep_plot.showGrid(x=True, y=True, alpha=0.3)
        self.sweep_plot.getAxis("left").setWidth(55)
        self.sweep_plot.setLabel("bottom", "Output power (equivalent sine)")
        self.scurves, self.slimits = {}, {}
        for ch in (0, 1):
            self.scurves[ch] = self.sweep_plot.plot(
                pen=pg.mkPen(CH_COLORS[ch], width=2), symbol="o", symbolSize=6,
                symbolPen=pg.mkPen(CH_COLORS[ch]), symbolBrush=CH_COLORS[ch])
            self.slimits[ch] = pg.ScatterPlotItem(size=9, symbol="t1", brush=None,
                                                  pen=pg.mkPen(CH_COLORS[ch], width=1.5))
            self.sweep_plot.addItem(self.slimits[ch])
        self.sweep_plot.setVisible(False)
        self.points = []
        self.key = QLabel(" ")
        self.key.setTextFormat(Qt.RichText)
        right = QVBoxLayout()
        right.addWidget(self.zoom, 3)
        right.addWidget(self.full, 2)
        right.addWidget(self.sweep_plot, 3)
        right.addWidget(self.key)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self._method_changed()
        self._sweep_changed()

    # ------------------------------------------------------------------ setup
    def _load(self):
        return self.setup.load_ohm() if self.setup is not None else 8.0

    def update_from_setup(self):
        if self.setup is not None:
            max_w = max(0.01, self.setup.max_power_w())
            self.power.setMaximum(max_w)            # clamps the box to the new maximum
            self.sweep_to.setMaximum(max_w)
            if self.is_running():
                lim_fn = getattr(self.setup, "gen_limit_vpk", None)
                setter = getattr(self.worker, "set_gen_limit", None)
                if callable(lim_fn) and callable(setter):
                    setter(lim_fn())
                # a lowered Max. output power / changed Load reaches the running worker
                # (HIS7-3); the target power follows the clamped spin box
                limits = getattr(self.worker, "set_limits", None)
                if callable(limits):
                    kw = dict(max_power=max_w,
                              power=min(self.power.value(), max_w))
                    load_fn = getattr(self.setup, "load_ohm", None)
                    if callable(load_fn):
                        kw["load"] = load_fn()
                    limits(**kw)

    def _method_key(self):
        return self.method.currentData()

    def _reference(self):
        return self.mode.currentIndex() == 1

    def _sweep_changed(self):
        on = self.sweep.isChecked()
        for w in (self.sweep_to, self.per_decade):
            w.setVisible(on)
            self.form.labelForField(w).setVisible(on)
        self.form.labelForField(self.power).setText("Sweep from" if on else "Output power")
        self.repeat.setEnabled(not on and not self.is_running())
        self._layout_plots()

    def _layout_plots(self):
        multi = self._method_key() == "multitone"
        sweep = self.sweep.isChecked()
        self.zoom.setVisible(not multi)
        self.full.setVisible(multi or not sweep)
        self.sweep_plot.setVisible(sweep)

    def _method_changed(self):
        ccif = self._method_key() in ("ccif", "multitone")
        if ccif and self._reference():
            self.mode.setCurrentIndex(0)        # re-enters with stereo
            return
        self.mode.model().item(1).setEnabled(not ccif)
        if hasattr(self, "sweep_plot"):
            self._layout_plots()
        if self._reference():
            self.wiring.setText(
                "<b>Wiring</b> (one channel): generator → the amplifier input <b>and</b> CH1; "
                "its output (on the load) → CH2.")
        else:
            self.wiring.setText(
                "<b>Wiring</b>: generator → both amplifier inputs (T-piece); left output → "
                "CH1, right output → CH2, each on its load.")
        self._update_key()
        if self.last is not None and (self.last.get("method") != self._method_key()
                                      or self.last.get("reference") != self._reference()):
            self._clear_result()                # the old result belongs to other settings

    def _clear_result(self, note="Settings changed: measure again"):
        """A Method/Mode change makes the previous table and plots meaningless (SMPTE rows
        under CCIF, a two-tone spectrum under Multitone): clear them (review FHI4-6). Start
        clears them too, so a run that fails or is stopped before its first result does not
        leave the previous one on screen, unmarked (review HIS8-4)."""
        self.last = None
        self.points = []
        self.level = None
        self._detail = ""
        self.save_btn.setEnabled(False)
        self.table.clear()
        self.table.setRowCount(0)
        for ch in (0, 1):
            self.curves[ch].setData([], [])
            self.fcurves[ch].setData([], [])
            self.marks[ch].setData([])
            self.fmarks[ch].setData([])
            self.scurves[ch].setData([], [])
            self.slimits[ch].setData([])
        multi = self._method_key() == "multitone"
        self.full.setLabel("left", "dB re one tone" if multi else "dB re f2")
        self.zoom.setLabel("left", "dB re f2")
        if note:
            self.status.setText(note)

    def _update_key(self):
        names = (("Input (CH1)", "Output (CH2)") if self._reference()
                 else ("Left (CH1)", "Right (CH2)"))
        self.key.setText("&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{CH_COLORS[ch]}'>—— {names[ch]}</span>"
            for ch in (0, 1)) + ("&nbsp;&nbsp;&nbsp;○ products clearly above the noise"
                                 if self._method_key() == "multitone" else
                                 "&nbsp;&nbsp;&nbsp;○ products (△ in the noise: upper limit)"))

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        s = self.setup
        self._run += 1
        max_power = s.max_power_w() if s is not None else 100.0
        power = min(self.power.value(), max_power)
        cfg = SimpleNamespace(
            run=self._run, method=self._method_key(), reference=self._reference(),
            power=power, max_power=max_power, load=self._load(),
            gen_limit=s.gen_limit_vpk() if s is not None else 12.0,
            averages=self.averages.value(),
            repeat=self.repeat.isChecked() and not self.sweep.isChecked(),
            sweep=self.sweep.isChecked(),
            levels=sweep_levels(self.power.value(), self.sweep_to.value(),
                                self.per_decade.value()),
            mains=(s.mains_hz() if s is not None and hasattr(s, "mains_hz") else 0) or 50.0,
            simulate=self.simulate.isChecked())
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.cfg = cfg
        # a failed or stopped run must not leave the old result to see or save: clear the
        # table, spectra and IMD-vs-power curves (the latter on every start, FHI6-8; all
        # of it, review HIS8-4)
        self._clear_result(note=None)
        self.progress.setRange(0, cfg.averages * (len(cfg.levels) if cfg.sweep else 1))
        self.progress.setValue(0)
        # keep the previous worker alive: its signals still queued then carry it as sender()
        # and are dropped (review HIS10-9, as amp_tab's AMP9-7)
        self._old_worker = self.worker
        self.worker = ImdWorker(cfg)
        self._capped = False
        self.worker.held.connect(lambda h, r=cfg.run: self._on_held(r, h))
        self.worker.level.connect(lambda v, g, p, r=cfg.run: self._on_level(r, v, g, p))
        self.worker.result.connect(self._on_result)
        self.worker.progress.connect(lambda i, n, r=cfg.run: self._on_progress(r, i, n))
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
            if not self.worker.wait(10000):
                return
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.method, self.mode, self.power, self.averages, self.repeat,
                  self.simulate, self.sweep, self.sweep_to, self.per_decade):
            w.setEnabled(not running)
        if not running:
            self.repeat.setEnabled(not self.sweep.isChecked())

    def _stale_sender(self):
        """A signal from a worker that is no longer self.worker: the previous run's
        `finished`, still queued when Start made a new worker, would release the new run's
        HS3 guard and enable its controls (review HIS10-9, AMP9-7's pattern). A direct call
        (no sender) counts."""
        w = self.sender()
        return w is not None and w is not self.worker

    def _on_status(self, text):
        if not self._stale_sender():
            self.status.setText(text)

    def _on_progress(self, run, i, n):
        if run == self._run:
            self.progress.setMaximum(n)
            self.progress.setValue(i)

    def _on_failed(self, msg):
        if self._stale_sender():
            return
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "IMD measurement failed", msg)

    def _on_finished(self):
        if self._stale_sender():
            return
        self._release()
        self._set_running(False)
        self.save_btn.setEnabled(self.last is not None)
        st = self.status.text()
        if st == "Stopping…":
            st = "Stopped"
        r = self.last
        if r is not None and self._detail and self.cfg is not None and not self.cfg.sweep:
            # _fill_table's detail line was overwritten by the worker's final "Done": apply
            # it here, once the final status is in (review FHI6-5), before the worker's
            # "· ⚠ Hardly any signal" note (HIS10-3)
            base, sep, note = st.partition(" · ⚠")
            st = base.split("  (")[0].rstrip() + "  " + self._detail + sep + note
        pt = (r or {}).get("point") or {}
        self.clipped_points = int(r is not None and any(c["clip"] for c in r["chans"].values()))
        if self.clipped_points:                 # the test sequence stops on it
            st += "  ⚠ clipped: lower the power."
        elif r is not None and self.cfg is not None:
            if not self.cfg.sweep and self.level is not None and pt.get("power_capped"):
                # held where the tones together peak at Max. output power: not the
                # generator limit (review HIS10-2). The cause is named neutrally: a flat
                # amplifier compressing near clipping also gets here (HIS10-2 verifier)
                want, got = self.cfg.power, self.level[2]
                peaks = pt.get("p_peak") or [0.0, 0.0]
                ch = max(self._sweep_channels(), key=lambda k: peaks[k])
                st += (f"  ⚠ power limit: the tones together peak at the max. output power "
                       f"({fmt_w(pt.get('max_power', peaks[ch]))} equivalent sine) at "
                       f"CH{ch + 1}, so the level was held at {got:.3g} W instead of "
                       f"{want:g} W (gain higher at f1, or compression near clipping).")
            elif not self.cfg.sweep and self.level is not None and pt.get("compressed"):
                st += (f"  ⚠ the amplifier compresses: {self.level[2]:.3g} W instead of "
                       f"{self.cfg.power:g} W, more drive gives hardly more output: lower "
                       "the power.")
            elif not self.cfg.sweep and self.level is not None:
                # as crosstalk (XT-1): the worker's "Measuring…" / "Done" overwrote
                # _on_level's warning, so a run held back by the generator limit ended
                # "Done" and the sequence passed the step at the wrong power (IMD-R3-2)
                want, got = self.cfg.power, self.level[2]
                if got < want * 0.98 and not pt.get("at_limit", True):
                    st += (f"  ⚠ {got:.3g} W instead of {want:g} W: the output changed after the "
                           "level was set (volume, warming up?). Measure again.")
                elif got < want * 0.98:
                    st += (f"  ⚠ generator limit: {got:.3g} W instead of {want:g} W: "
                           "raise the generator limit or lower the power.")
            elif self.cfg.sweep and (
                    "generator limit reached" in st
                    or (self.points and self.points[-1].get("at_limit"))):
                # a sweep stopped at the generator limit gets the warning marker too
                # (review FHI6-7), so the sequence marks the step "check"
                st += ("  ⚠ generator limit: the sweep stopped at the generator limit: "
                       "raise the generator limit or lower the power.")
        self.status.setText(st)

    def _on_held(self, run, capped):
        if run == self._run:
            self._capped = capped

    def _on_level(self, run, vpk, gain, p):
        if run != self._run:
            return
        self.level = (vpk, gain, p)
        if not self.cfg.sweep and p < self.cfg.power * 0.98:
            if self._capped == "comp":
                self.status.setText(
                    f"The amplifier compresses: {p:.3g} W instead of {self.cfg.power:g} W. "
                    "Measuring…")
            elif self._capped:
                # held by the output's peak, not the generator (review HIS10-2 verifier)
                self.status.setText(
                    "Power limit: the tones together peak at the max. output power, "
                    f"{p:.3g} W instead of {self.cfg.power:g} W. Measuring…")
            else:
                self.status.setText(f"Generator limit: {p:.3g} W instead of "
                                    f"{self.cfg.power:g} W. Measuring…")

    # ------------------------------------------------------------------ results
    def _on_result(self, r):
        if r["run"] != self._run:
            return
        self.last = r
        self.last["reference"] = self.cfg.reference
        self.last["level"] = self.level
        self.last["sweep"] = self.cfg.sweep
        if self.cfg.sweep:
            pt = dict(r["point"])
            pt["gen_vpk"] = self.level[0] if self.level else float("nan")
            self.points.append(pt)
            self._draw_sweep()
        self.last["points"] = list(self.points)
        self._draw()
        self._fill_table()
        self.save_btn.setEnabled(True)

    def _ref_mag(self, r, ch):
        return r["chans"][ch]["ref_amp"]          # f2, or the mean tone (multitone)

    def _sweep_channels(self):
        return [1] if self.cfg is not None and self.cfg.reference else [0, 1]

    def _draw_sweep(self):
        method = self.last["method"] if self.last else self._method_key()
        names = {"total": "IMD total (rms)", "td": "Total distortion"}
        label = names[ia.MAIN[method]] + (" (DFD)" if method == "ccif" else "")
        self.sweep_plot.setLabel("left", label + " (%)")
        for ch in (0, 1):
            if ch not in self._sweep_channels():
                self.scurves[ch].setData([], [])
                self.slimits[ch].setData([])
                continue
            # a level where the channel had no signal is left out (review HIS10-3)
            pts = [(p["p"][ch], 100 * p["main"][ch][0], p["main"][ch][1])
                   for p in self.points if p["p"][ch] > 0 and p["main"][ch][0] > 0
                   and ch not in (p.get("dead") or ())]
            xs = [x for x, y, ok in pts]
            ys = [y for x, y, ok in pts]
            self.scurves[ch].setData(xs, ys,
                                     pen=pg.mkPen(CH_COLORS[ch], width=2),
                                     symbolPen=pg.mkPen(CH_COLORS[ch]),
                                     symbolBrush=CH_COLORS[ch])
            lim = [dict(pos=(math.log10(x), math.log10(y))) for x, y, ok in pts if not ok]
            self.slimits[ch].setData(lim, pen=pg.mkPen(CH_COLORS[ch],
                                                       width=1.5), brush=None)

    def _draw(self, rezoom=True):
        """rezoom=False (a theme change) keeps the user's zoom (review HIS8-5, as Hum's
        FHI4-10)."""
        r = self.last
        if ia.kind(r["method"]) == "multitone":
            self._draw_multitone(rezoom)
            return
        self.zoom.setLabel("left", "dB re f2")
        self.full.setLabel("left", "dB re f2")
        f = r["spec_f"]
        smpte = ia.kind(r["method"]) == "smpte"
        if smpte:
            lo, hi = r["f2"] - 4.6 * r["f1"], r["f2"] + 4.6 * r["f1"]
        else:
            lo, hi = 3 * r["f1"] - 2 * r["f2"] - 800, 3 * r["f2"] - 2 * r["f1"] + 800
        sel = (f >= lo) & (f <= hi)
        for ch in (0, 1):
            c = r["chans"][ch]
            ref = max(self._ref_mag(r, ch), 1e-12)
            spec_db = 20 * np.log10(np.maximum(c["spectrum"], 1e-12) / ref)
            self.curves[ch].setData(f[sel], spec_db[sel])
            pos = f > 0
            self.fcurves[ch].setData(f[pos], spec_db[pos])
            # products outside the zoom (CCIF's d2 at f2 − f1, SMPTE's 2·f1 and 3·f1) are
            # marked on the full plot (log x)
            pts, fpts = [], []
            for i, ((lab, a, b), fr) in enumerate(zip(r["comps"], r["freqs"])):
                if i < 2 or ch in (r.get("dead") or ()):     # no products: HIS10-3
                    continue
                y, sym = ia.db(c["mags"][i] / ref), "o" if c["ok"][i] else "t1"
                if lo <= fr <= hi:
                    pts.append(dict(pos=(fr, y), symbol=sym))
                elif fr > 0:
                    fpts.append(dict(pos=(math.log10(fr), y), symbol=sym))
            self.marks[ch].setData(pts, pen=pg.mkPen(CH_COLORS[ch], width=1.5),
                                   brush=None)
            self.fmarks[ch].setData(fpts, pen=pg.mkPen(CH_COLORS[ch],
                                                       width=1.2), brush=None)
        if rezoom:
            self.zoom.setXRange(lo, hi, padding=0.02)
            self.full.setXRange(math.log10(20), math.log10(r["fs"] / 2), padding=0.01)
            self.zoom.setYRange(-130, 5, padding=0)
            self.full.setYRange(-130, 20, padding=0)    # f1 is 12 dB above f2 (4:1)
        self._update_key()

    def _draw_multitone(self, rezoom=True):
        r = self.last
        f = r["spec_f"]
        pos = f > 0
        self.full.setLabel("left", "dB re one tone")
        for ch in (0, 1):
            c = r["chans"][ch]
            mt = c["mt"]
            ref = max(mt["ref"], 1e-12)
            spec_db = 20 * np.log10(np.maximum(c["spectrum"], 1e-12) / ref)
            self.fcurves[ch].setData(f[pos], spec_db[pos])
            self.curves[ch].setData([], [])
            self.marks[ch].setData([])
            sig = mt["prod_sig"]
            pts = [dict(pos=(math.log10(fr), ia.db(a / ref)), symbol="o")
                   for fr, a in zip(mt["prod_f"][sig], mt["prod_amp"][sig])
                   if ch not in (r.get("dead") or ())]                  # HIS10-3
            self.fmarks[ch].setData(pts, pen=pg.mkPen(CH_COLORS[ch],
                                                      width=1.2), brush=None)
        if rezoom:
            self.full.setXRange(math.log10(15), math.log10(min(r["fs"] / 2, 25000)),
                                padding=0.01)
            self.full.setYRange(-140, 10, padding=0)
        self._update_key()

    def _fill_table(self):
        r = self.last
        ref = r["reference"]
        # reference mode: the output with the generator's products taken out, and the
        # generator's own (the input) for comparison
        heads = ["", "Output (CH2)", "Generator (CH1)"] if ref else ["", "Left (CH1)",
                                                                     "Right (CH2)"]
        chs = [1, 0] if ref else [0, 1]
        rows = []
        multi = ia.kind(r["method"]) == "multitone"
        if multi:
            rows = [("TD total", "td"), ("Even order", "even"), ("Odd order", "odd"),
                    ("Noise (band)", "noise"), ("TD + noise", "tdn")]
        elif ia.kind(r["method"]) == "smpte":
            rows = [("Total (rms)", "total"), ("Arithmetic sum", "arith"),
                    ("d2  f2 ± f1", "d2"), ("d3  f2 ± 2·f1", "d3"), ("d4  f2 ± 3·f1", "d4"),
                    ("d5  f2 ± 4·f1", "d5"), ("2·f1 re f1", "2f1"), ("3·f1 re f1", "3f1")]
            if ref and not r["chans"][1].get("harm_subtracted", False):
                # the generator's own 2·f1 and 3·f1 are not taken out unless the gain is
                # flat from f1 to f2 (review DSP8-3)
                rows[-2:] = [("2·f1 re f1 (incl. generator)", "2f1"),
                             ("3·f1 re f1 (incl. generator)", "3f1")]
        else:
            rows = [("DFD total", "total"), ("d2  f2 − f1 (DFD)", "d2"),
                    ("d3  2f1−f2, 2f2−f1", "d3"), ("d5  3f1−2f2, 3f2−2f1", "d5"),
                    ("d2 CCIF (re one tone)", "ccif_d2")]
        self.table.clear()
        self.table.setColumnCount(len(heads))
        self.table.setHorizontalHeaderLabels(heads)
        self.table.setRowCount(len(rows) + 2)
        bold = QFont()
        bold.setBold(True)
        tips = {"td": "Total distortion: every product between the tones, noise taken out,\n"
                      "re the total power of the tones",
                "even": "Products on even multiples of the buffer step: 2nd, 4th … order\n"
                        "(sums and differences of two tones)",
                "odd": "Products between the tones on odd multiples: 3rd, 5th … order",
                "noise": "Noise 20 Hz – 20 kHz (hum lines not counted: Hum & noise tab)",
                "tdn": "Total distortion and noise together"}
        dead = r.get("dead") or ()
        for i, (lab, key) in enumerate(rows):
            it = QTableWidgetItem(lab)
            if multi and key in tips:
                it.setToolTip(tips[key])
            if i == 0:
                it.setFont(bold)
            self.table.setItem(i, 0, it)
            for j, ch in enumerate(chs):
                v, ok = r["chans"][ch]["res"][key]
                # a channel without signal has no IMD, only its noise (review HIS10-3)
                it = QTableWidgetItem("no signal" if ch in dead else fmt_val(v, ok))
                if i == 0:
                    it.setFont(bold)
                self.table.setItem(i, j + 1, it)
        n = len(rows)
        if multi:
            it = QTableWidgetItem(f"Each of {len(r['counts'])} tones")
            it.setToolTip(f"{len(r['counts'])} tones of equal level, crest factor "
                          f"{20 * math.log10(r['crest']):.1f} dB (a sine: 3.0 dB)")
            self.table.setItem(n, 0, it)
            self.table.setItem(n + 1, 0, QTableWidgetItem("Products > noise"))
            for j, ch in enumerate(chs):
                mt = r["chans"][ch]["mt"]
                self.table.setItem(n, j + 1, QTableWidgetItem(f"{mt['ref']:.3g} V pk"))
                self.table.setItem(n + 1, j + 1, QTableWidgetItem(
                    f"{int(mt['prod_sig'].sum())} of {mt['n_prod']}"))
        else:
            self.table.setItem(n, 0, QTableWidgetItem(f"f1 = {r['f1']:.1f} Hz"))
            self.table.setItem(n + 1, 0, QTableWidgetItem(f"f2 = {r['f2']:.1f} Hz"))
            for j, ch in enumerate(chs):
                m = r["chans"][ch]["raw_mean"]
                self.table.setItem(n, j + 1, QTableWidgetItem(f"{abs(m[0]):.3f} V pk"))
                self.table.setItem(n + 1, j + 1, QTableWidgetItem(f"{abs(m[1]):.3f} V pk"))
        self.table.resizeRowsToContents()
        h = self.table.horizontalHeader().height() + 2 * self.table.frameWidth()
        self.table.setFixedHeight(h + sum(self.table.rowHeight(i)
                                          for i in range(self.table.rowCount())))
        lvl = r.get("level")
        if lvl and not r.get("sweep"):
            vpk, gain, p = lvl
            # built here and applied by _on_finished after the worker's final status
            # (review FHI6-5)
            self._detail = (f"({p:.3g} W equivalent sine, generator {vpk:.3f} V pk, "
                            f"gain {20 * math.log10(max(gain, 1e-9)):.1f} dB, "
                            f"{r['averages']} captures)")
        else:
            self._detail = ""

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "key"):
            self._update_key()
            if self.last is not None:
                self._draw(rezoom=False)        # recolour only: keep the zoom (HIS8-5)
                if self.points:
                    self._draw_sweep()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def save_csv(self):
        r = self.last
        if r is None:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, "Save IMD", os.path.join(settings_store.default_folder(), "imd.csv"),
            "CSV (*.csv)")
        if not path:
            return
        names = ("input CH1", "output CH2") if r["reference"] else ("left CH1", "right CH2")
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), r.get("simulate", False)))
                # a sweep leaves its last level in `level`: name it instead of nan
                # (review FHI4-5)
                lvl = r.get("level") or (float("nan"),) * 3
                last = "last level: " if r.get("sweep") else ""
                w.writerow(["# IMD", ia.METHODS[r["method"]][0], time.strftime("%Y-%m-%d %H:%M:%S"),
                            "reference" if r["reference"] else "stereo",
                            f"{last}power {lvl[2]:.4g} W", f"{last}generator {lvl[0]:.4g} V pk",
                            f"averages {r['averages']}"])
                if ia.kind(r["method"]) == "multitone":
                    w.writerow(["# tones", len(r["counts"]),
                                f"crest factor {20 * math.log10(r['crest']):.2f} dB"])
                    w.writerow(["channel", "component", "freq_hz", "v_pk", "db_re_one_tone",
                                "above_noise"])
                    for ch in (0, 1):
                        mt = r["chans"][ch]["mt"]
                        ref = max(mt["ref"], 1e-12)
                        for fr, a in zip(mt["tone_f"], mt["tone_amp"]):
                            w.writerow([names[ch], "tone", fr, a, ia.db(a / ref), "yes"])
                        for fr, a, sig in zip(mt["prod_f"], mt["prod_amp"], mt["prod_sig"]):
                            w.writerow([names[ch], "product", fr, a, ia.db(a / ref),
                                        "yes" if sig else "no"])
                else:
                    w.writerow(["channel", "component", "freq_hz", "v_pk", "db_re_f2",
                                "measured"])
                    for ch in (0, 1):
                        c = r["chans"][ch]
                        ref = max(abs(c["raw_mean"][1]), 1e-12)
                        for i, ((lab, a, b), fr) in enumerate(zip(r["comps"], r["freqs"])):
                            w.writerow([names[ch], lab.replace("−", "-").replace("·", "*"),
                                        fr, c["mags"][i], ia.db(c["mags"][i] / ref),
                                        "yes" if c["ok"][i] else "upper limit"])
                w.writerow([])
                # input_clipped: as in the sweep's rows below; in reference mode CH1 is part of
                # the output's result (review R24-15)
                w.writerow(["channel", "result", "percent", "db", "measured", "input_clipped"])
                dead = r.get("dead") or ()
                for ch in (0, 1):
                    for key, (v, ok) in r["chans"][ch]["res"].items():
                        # reference mode takes the generator's products out of the output,
                        # but not its own 2·f1 and 3·f1 (review DSP8-3)
                        if (r["reference"] and key in ("2f1", "3f1")
                                and not r["chans"][1].get("harm_subtracted", False)):
                            key += " (incl. generator)"
                        # a channel without signal: its noise, not IMD (review HIS10-3)
                        w.writerow([names[ch], key, ia.pct(v), ia.db(v),
                                    "no signal" if ch in dead else
                                    "yes" if ok else "upper limit",
                                    "yes" if r["chans"][ch].get("clip") or r["reference"]
                                    and r["chans"][0].get("clip") else "no"])
                pts = r.get("points") or []
                if r.get("sweep") and pts:
                    key = ia.MAIN[r["method"]]
                    w.writerow([])
                    w.writerow(["# IMD vs power", key, "(the last level's spectrum above)"])
                    w.writerow(["channel", "power_w", "generator_v_pk", f"{key}_percent",
                                f"{key}_db", "measured", "input_clipped"])
                    for p in pts:
                        for ch in (0, 1):
                            v, ok = p["main"][ch]
                            w.writerow([names[ch], p["p"][ch], p["gen_vpk"], ia.pct(v),
                                        ia.db(v), "no signal" if ch in (p.get("dead") or ())
                                        else "yes" if ok else "upper limit",
                                        "yes" if p["clip"][ch] or r["reference"]
                                        and p["clip"][0] else "no"])
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
