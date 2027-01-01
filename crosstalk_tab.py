"""
Crosstalk tab: how much of one channel leaks into the other, against frequency.

Wiring (one direction at a time; amplifier on, dummy loads on both outputs):

    AWG ─► driven channel's input          the other input shorted (or 0 Ω-terminated)
    driven output    ─► CH1
    undriven output  ─► CH2

Crosstalk = V(CH2) / V(CH1), from the Bode transfer measurement (bode_hs3.measure_point:
sine fit with the mains-hum terms fitted away), averaged as complex numbers. Fitting at the
known frequency is synchronous detection, so the amplifier's own noise at the undriven output
averages out and crosstalk reads down to about −100 dB. Hum exactly at the test frequency does
not: a point on a mains harmonic is measured a few Hz beside it (bode_hs3.clear_of_mains). With
several averages the scatter of the complex readings gives each point's noise floor: a point
not clearly above it is drawn as an upper limit (▽ "below ...").

Three stored curves: Left → Right, Right → Left, and the HS3's own floor (generator to CH1,
CH2 shorted), which is the limit of the measurement.
"""

import cmath
import csv
import html
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QVBoxLayout, QWidget,
)

import bode_hs3
import theme
from levels import PowerSpin
from dut_info import dut_rows, sim_of
from hs3_common import Aborted, driver_error
from power_tab import LogAxis, fmt_w
from scope_tab import CH_COLORS
from si_units import fmt_freq, parse_freq

OWNER = "Crosstalk"
DIRECTIONS = ["Left → Right", "Right → Left", "HS3 floor"]
FLOOR_COLOR = "#7f7f7f"
GEN_FMIN, GEN_FMAX = 1.0, 2e6
LEVEL_F = 1e3            # frequency of the gain measurement that sets the generator level
LEVEL_PROBE_VPK = 0.05   # generator level for that measurement …
LEVEL_PROBE_GAIN = 100.0  # … lower where a gain up to this could pass Max. output power (R26-03)
FALSE_MEASURED = 0.00135  # chance that a point of pure noise is called measured (as the FFT tab)
REPORT_FREQS = (100.0, 1e3, 10e3)


def db(x):
    return 20 * math.log10(max(abs(x), 1e-15))


# --------------------------------------------------------------------------- #
# Maths
# --------------------------------------------------------------------------- #
def average_complex(values):
    """Mean of complex readings and its standard error (0 for a single reading)."""
    v = np.asarray(values, dtype=complex)
    m = complex(v.mean())
    if len(v) < 2:
        return m, 0.0
    se = math.sqrt(float(np.sum(np.abs(v - m) ** 2)) / (len(v) - 1) / len(v))
    return m, se


def significance(n):
    """Standard errors |mean| must exceed, with n readings, to count as measured. The scatter
    is estimated from the same n readings, so for noise |mean|²/SE² follows F(2, 2(n−1)), not
    χ²: P(> k²) = (1 + k²/(n−1))^−(n−1). A fixed 3 SE called 10 % of noise points measured
    at n = 2 and 1.6 % at 4; this gives FALSE_MEASURED: k = 27 at n = 2, 4.9 at 4, 3.3 at 8,
    2.6 for many readings."""
    return math.sqrt((n - 1) * (FALSE_MEASURED ** (-1 / (n - 1)) - 1))


def crosstalk_point(values):
    """(dB, phase °, measured?) from complex CH2/CH1 readings. When the mean is not clearly
    above its own scatter the value is noise: the result is the upper limit
    significance(n) × standard error and measured is False. A single reading has no scatter
    to judge it by and counts as measured."""
    m, se = average_complex(values)
    if se > 0:
        k = significance(len(values))
        if abs(m) < k * se:
            # the true magnitude can add to the noise: |m| + k·SE, not k·SE alone
            # (which understated the bound by up to 6 dB at n = 2; review BIC6-8)
            return db(abs(m) + k * se), None, False
    return db(m), math.degrees(cmath.phase(m)), True


RELEVEL_TOL = 0.06      # driven output within ±6 % (±0.5 dB) of the target: no re-level
RELEVEL_TRIES = 3
GAIN_RETRIES = 5        # attempts to measure the gain at one generator level


def generator_level(target_w, load, gain, gen_limit):
    """Generator V pk for target_w into load at the driven output, given the gain
    (output V pk / generator V pk). Returns (V pk, power actually reached)."""
    vpk = math.sqrt(2 * target_w * load) / gain
    if vpk > gen_limit:
        vpk = gen_limit
    return vpk, (vpk * gain) ** 2 / 2 / load


NO_SIGNAL_ERR = 0.1     # CH1 below 10 % of the target level: no signal (review BIC8-2)
RELEVEL_STEP = 2.0      # one re-level changes the generator level by at most 2× (BIC8-2)


def no_signal_message(f, v1):
    return (f"No signal on CH1 at {f:.0f} Hz ({v1 * 1e3:.2f} mV pk): sweep stopped, "
            "generator off. CH1 belongs on the driven output: check the probe and that "
            "the amplifier is on.")


def relevel_amplitude(amp, err, v1, amp_avg, c):
    """Next generator V pk after reading err = v1 / target at amp (review BIC8-2): one
    step changes the level by at most RELEVEL_STEP, and the result never exceeds the
    generator limit or the level that gives Max. output power into the load at the gain
    just measured (v1 / amp_avg)."""
    ratio = min(max(1.0 / err, 1.0 / RELEVEL_STEP), RELEVEL_STEP)
    new = min(amp * ratio, c.gen_limit)
    max_w = getattr(c, "max_power", None)
    if max_w and amp_avg and v1 > 0:
        gain_f = v1 / amp_avg
        new = min(new, math.sqrt(2 * max_w * c.load) / gain_f)
    return new


AT_CAP_TOL = 0.01        # a generator within 1 % of a cap is at it (a rounded readback)


def low_cause(amp_avg, err, v1, c):
    """Why a point stayed below its target after re-levelling (review BIC10-7: the status
    named the generator limit for every low point). A cap is named only when the generator
    was at it and the level the target needs at the gain just measured (amp_avg / err) is
    above it: the generator limit ("gen") or the level that gives Max. output power at that
    gain ("max"). A cap merely below the need while the generator was well under it did
    not hold the point: raising it changes nothing (BIC10-7 verification). Else "tries":
    the re-levels per point (RELEVEL_TRIES, at most RELEVEL_STEP each) ran out where the
    gain falls steeply."""
    need = amp_avg / err
    caps = [("gen", c.gen_limit)]
    max_w = getattr(c, "max_power", None)
    if max_w and v1 > 0:
        caps.append(("max", math.sqrt(2 * max_w * c.load) * amp_avg / v1))
    for name, cap in sorted(caps, key=lambda t: t[1]):
        if need > cap * (1 + 1e-3) and amp_avg >= cap * (1 - AT_CAP_TOL):
            return name
    return "tries"


LOW_CAUSE_TEXT = {
    "gen": "generator limit where the gain falls): raise the generator limit or lower the "
           "power.",
    "max": "held at Max. output power at the gain measured there): lower the power or raise "
           "Max. output power.",
    "tries": "the gain falls faster than the re-levelling per point follows; the generator "
             "was below its limit): the crosstalk there is at a lower power.",
}


POWER_MARGIN = 1.05     # a capture above 1.05 × Max. output power is re-levelled (BIC9-4),
                        # the allowance THD vs power and THD vs frequency use
POWER_TRIES = 3         # re-levels down after captures above it, per point, then stop


def over_max_power(vpk, c):
    """True when a capture's driven output (V pk on CH1) is above Max. output power,
    v1² / 2R > POWER_MARGIN × Max. (review BIC9-4: the tab never checked it)."""
    max_w = getattr(c, "max_power", None)
    return bool(max_w) and vpk * vpk / 2 / c.load > POWER_MARGIN * max_w


def over_power_message(f, vpk, c):
    return (f"{fmt_freq(f)}: output {fmt_w(vpk * vpk / 2 / c.load)} above the max. output "
            f"power {fmt_w(c.max_power)} (Amplifier tab) after re-levelling: sweep stopped, "
            "generator off.")


def start_level(amp, gain_hi, c):
    """Generator V pk to start a new frequency at (review BIC9-4): the level of the
    frequency before, but never above the level that gives Max. output power (the target
    power without one) at the highest gain seen so far. A level raised out of a roll-off
    was carried on to where the gain rises again: 2.9 W at 29 Hz with Max. 1.5 W."""
    max_w = getattr(c, "max_power", None) or c.power
    if gain_hi and gain_hi > 0 and max_w > 0:
        return min(amp, math.sqrt(2 * max_w * c.load) / gain_hi)
    return amp


def interp_db(points, f):
    """Crosstalk in dB at f, linear in log f, from measured points; None outside."""
    pts = sorted((p["freq"], p["db"]) for p in points if not p["clip"])
    if len(pts) < 2 or not pts[0][0] * 0.98 <= f <= pts[-1][0] * 1.02:
        return None
    return float(np.interp(math.log10(f), [math.log10(p[0]) for p in pts],
                           [p[1] for p in pts]))


# --------------------------------------------------------------------------- #
# Simulation: a stereo tube amplifier (26 dB gain) and the HS3 itself
# --------------------------------------------------------------------------- #
def sim_crosstalk(f, direction):
    """Capacitive coupling rising 6 dB/octave (−80 dB at 1 kHz Left → Right, 4 dB worse
    Right → Left) plus a shared power supply below ~40 Hz (−62 dB); the HS3 floor is
    capacitive at −115 dB at 1 kHz."""
    s = 1j * f / 1e3
    if direction == 2:
        return 10 ** (-115 / 20) * s
    cap = 10 ** (-80 / 20) * s * (1.0 if direction == 0 else 1.6)
    return cap + 10 ** (-62 / 20) / (1 + 1j * f / 40.0)


class SimCrosstalk(bode_hs3.Simulated):
    """The driven channel: ×20 at mid band, −3 dB at 8 Hz and 50 kHz."""

    def __init__(self, direction, resolution=12):
        super().__init__(noise=60e-6, hum=0.3e-3, resolution=resolution)
        self.direction = direction
        self._a = 0.0

    def amp_gain(self, f):
        if self.direction == 2:
            return 1.0
        return 20.0 * abs(1 / ((1 + 8.0 / (1j * f)) * (1 + 1j * f / 50e3)))

    def transfer_h(self, f):
        return sim_crosstalk(f, self.direction)

    def start_generator(self, f, amplitude):
        self._a = amplitude
        super().start_generator(f, amplitude * self.amp_gain(f))
        return f

    def set_frequency(self, f):
        super().set_frequency(f)
        self.amp = self._a * self.amp_gain(f)
        return f

    def set_amplitude(self, a):
        self._a = a
        self.amp = a * self.amp_gain(self.f)
        return a


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class CrosstalkWorker(QThread):
    point = Signal(dict)
    progress = Signal(int, int)
    status = Signal(str)
    level = Signal(float, float, float)       # generator V pk, gain, power at the output
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._lock = threading.Lock()    # pending settings, adopted atomically (BIC7-10)
        self._new_limit = None
        self._new_power = None           # pending (max power W, target power W or None)
        self._pending_load = None        # pending Amplifier-tab load (BIC7-4)
        self._load_error = ""
        self._amp = None                 # generator V pk currently applied
        self._amp_seq = 0                # counts changes of the applied amplitude

    def stop(self):
        self._stop = True

    def set_gen_limit(self, lim):
        """Generator limit lowered while the sweep runs (Amplifier tab): adopted before the
        next capture/step and the generator lowered at once (review BOD5-2/FFT5-1)."""
        with self._lock:
            self._new_limit = float(lim)

    def set_load(self, load):
        """Amplifier-tab load changed while the sweep runs (review BIC7-4)."""
        with self._lock:
            self._pending_load = float(load)

    def set_max_power(self, max_w, target_w=None):
        """Max. output power lowered while the sweep runs, and the target power after the
        power box was clamped to it (review LIM6-10). Guarded by the same lock as
        _adopt_power so a concurrent update cannot be lost (review BIC7-10)."""
        with self._lock:
            self._new_power = (float(max_w), None if target_w is None else float(target_w))

    def _set_amp(self, dev, amp):
        r = dev.set_amplitude(amp)
        # the instrument may read back a rounded value; keep the requested ceiling so a
        # rounded-up readback does not make the limit check write to it on every capture
        new = amp if r is None else min(float(r), amp)
        if new != self._amp:
            self._amp_seq += 1
        self._amp = new
        return self._amp

    def _adopt_limit(self, dev):
        with self._lock:
            lim = self._new_limit
        if lim is None:
            return
        if lim != self.cfg.gen_limit:
            self.cfg.gen_limit = lim
        if dev is not None and self._amp is not None and self._amp > lim:
            self._set_amp(dev, lim)

    def _adopt_power(self, dev, state):
        """Adopt a lowered Max. output power (and the target power if the box was clamped):
        recompute the output target and lower the generator at once (review LIM6-10).
        Reading and clearing the pending tuple is one locked operation (review BIC7-10).
        The level applied now is scaled by the change of the output target and never
        raised (review BIC10-3): it was set to the level from the 1 kHz gain, which raised
        the generator where the gain is above it (3.3 W at a +6 dB peak after Max. output
        power went from 1.5 to 0.9 W)."""
        with self._lock:
            pending = self._new_power
            self._new_power = None
        if pending is None:
            return
        max_w, target_w = pending
        c = self.cfg
        if hasattr(c, "max_power"):
            c.max_power = max_w
        if target_w is None:
            target_w = min(c.power, max_w)
        target_w = min(float(target_w), max_w)
        if target_w == c.power:
            return
        c.power = target_w
        if state["gain"] is not None:
            vpk, _ = generator_level(c.power, c.load, state["gain"], c.gen_limit)
            new_target = min(vpk, c.gen_limit) * state["gain"]
            old_target = state["target"]
            g_pt = state.get("g_pt")
            if dev is not None and self._amp is not None and new_target > 0:
                if g_pt:
                    # the gain measured at this frequency gives the level of the new target
                    # here; a level a lowered generator limit already holds below it is
                    # kept, not scaled down a second time (BIC10-3 verification)
                    new = min(self._amp, new_target / g_pt)
                elif new_target < old_target:
                    # no capture at this frequency yet: the output scales with the level,
                    # so the same ratio brings the point to the new target, wherever the
                    # gain is. The stale target also counts a lowered generator limit a
                    # second time (0.1 -> 0.05 V pk), so the level of the new target at
                    # the highest gain seen is a floor that keeps a level the limit
                    # already holds (BIC10-3 re-verification). The level here may have
                    # been bounded by start_level for the old Max. output power, not the
                    # old target: the ratio alone left 0.75 W with Max. lowered to 0.5 W
                    # at a gain already seen, so cap it at start_level's bound for the new
                    # Max. (c.max_power is already lowered above; BIC10-3 verification)
                    new = self._amp * new_target / old_target
                    g_hi = state.get("g_hi")
                    if g_hi and g_hi > 0:
                        new = max(new, new_target / g_hi)
                    new = min(self._amp, start_level(new, g_hi, c))
                else:
                    new = self._amp
                if new < self._amp:
                    self._set_amp(dev, new)
            state["target"] = new_target

    def _adopt_load(self):
        """Adopt a changed Amplifier-tab load. A change mid-sweep stops the sweep with a
        clear message instead of mixing two loads in one curve (review BIC7-4)."""
        with self._lock:
            load = self._pending_load
            self._pending_load = None
        if load is None or self._load_error:
            return
        c = self.cfg
        old = getattr(c, "load", None)
        if old is None:
            c.load = load
        elif abs(load - old) > 1e-9 * max(1.0, abs(old), abs(load)):
            self._load_error = (f"load changed from {old:g} Ω to {load:g} Ω "
                                "(Amplifier tab): sweep stopped, start again")

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            dev = SimCrosstalk(c.direction, c.resolution) if c.simulate else bode_hs3.HS3(c.resolution)
            if c.simulate:
                dev.mains = getattr(c, "mains", 0) or dev.mains
            c.mains_cleared = True                  # measure_point: see clear_of_mains below
            if self._stop:                          # stopped while opening (BIC7-8)
                self.status.emit("Stopped")
                return
            rng = [dev.set_range(0, 8), dev.set_range(1, 0.8)]
            dev.set_generator_trigger(False)
            state = {"gain": None, "target": 0.0}

            def adopt():
                old, old_target = self._amp, state["target"]
                self._adopt_load()
                if not self._load_error:
                    self._adopt_limit(dev)
                    self._adopt_power(dev, state)
                if (self._amp != old or state["target"] != old_target) \
                        and state["gain"] is not None and not self._load_error:
                    # the level at the 1 kHz gain the start level was set from (what the
                    # summary and the end status compare with the power), not the level
                    # applied at this frequency × that gain: a level scaled down at a gain
                    # peak read as a generator limit (review BIC10-3)
                    vpk = min(state["target"] / state["gain"], c.gen_limit)
                    p = (vpk * state["gain"]) ** 2 / 2 / c.load
                    self.level.emit(vpk, state["gain"], p)
                return self._amp

            def should_stop():
                adopt()                 # before every capture inside measure_point
                return self._stop or bool(self._load_error)

            def wait_here(seconds):
                adopt()
                end = time.monotonic() + seconds
                while True:
                    adopt()
                    if self._stop or self._load_error:
                        raise Aborted
                    rem = end - time.monotonic()
                    if rem <= 0:
                        return
                    time.sleep(min(rem, 0.02))

            dev.should_stop = should_stop

            # level: measure the gain at 1 kHz with a small signal, then aim at the power
            self.status.emit("Measuring the gain…")
            adopt()                      # limits / load lowered while opening
            if self._stop:
                self.status.emit("Stopped")
                return
            if self._load_error:
                self.status.emit(self._load_error)
                return
            probe = min(LEVEL_PROBE_VPK, c.gen_limit,
                        math.sqrt(c.max_power * c.load) / LEVEL_PROBE_GAIN)
            if self._stop:               # stopped during the setup above (BIC7-8)
                self.status.emit("Stopped")
                return
            dev.start_generator(LEVEL_F, probe)
            self._amp = probe
            self._amp_seq += 1
            wait_here(0.03 if c.simulate else 0.3)
            gain = over_v = None
            r = {"vin_pk": 0.0}
            for _ in range(GAIN_RETRIES):
                adopt()
                if self._stop or self._load_error:
                    raise Aborted
                seq0 = self._amp_seq
                over_v = None
                r = bode_hs3.measure_point(dev, LEVEL_F, c, rng)
                if self._amp_seq != seq0:
                    # the generator level changed during the capture: its vin_pk belongs
                    # to another (or a mixed) level; measure the gain again there (BIC7-11)
                    wait_here(0.03 if c.simulate else 0.3)
                    continue
                if over_max_power(r["vin_pk"], c):
                    # the 50 mV probe already drove the output above Max. output power (a
                    # high gain, a low limit): lower the generator to the output power at
                    # this gain and measure the gain again within the limit (BIC9-4)
                    over_v = r["vin_pk"]
                    vpk, _ = generator_level(min(c.power, c.max_power), c.load,
                                             r["vin_pk"] / self._amp, c.gen_limit)
                    self._set_amp(dev, min(vpk, self._amp))
                    wait_here(0.03 if c.simulate else 0.3)
                    continue
                gain = r["vin_pk"] / self._amp
                break
            if gain is None and over_v is not None:
                raise RuntimeError(over_power_message(LEVEL_F, over_v, c))
            if gain is None:
                raise RuntimeError(
                    "The generator level kept changing while measuring the gain; start "
                    "again.")
            if gain < 0.1:
                raise RuntimeError(
                    f"Hardly any signal on CH1 ({r['vin_pk'] * 1e3:.1f} mV pk for "
                    f"{self._amp * 1e3:.0f} mV pk from the generator). CH1 belongs on "
                    "the driven output; is the amplifier on?")
            adopt()
            if self._load_error:
                raise Aborted
            vpk, _ = generator_level(c.power, c.load, gain, c.gen_limit)
            vpk = self._set_amp(dev, min(vpk, c.gen_limit))
            state["gain"] = gain
            state["g_hi"] = gain                  # highest gain seen: bounds each start (BIC9-4)
            state["target"] = vpk * gain          # V pk at the driven output to hold
            p_act = (vpk * gain) ** 2 / 2 / c.load
            self.level.emit(vpk, gain, p_act)

            def measure(f_act):
                """Average the complex readings, discarding a partial average if the applied
                amplitude changed in the middle (review LIM6-9): all captures of one point
                are then at one generator level. Returns (hs, v1, clip, caps, amp)."""
                overs = 0
                while True:
                    hs, v1, clip, caps = [], 0.0, False, 0
                    amp_avg = None
                    restart = False
                    while len(hs) < c.averages:
                        adopt()
                        if self._stop or self._load_error:
                            raise Aborted
                        a0 = self._amp
                        seq0 = self._amp_seq
                        if amp_avg is not None and a0 != amp_avg:
                            restart = True
                            break
                        r = bode_hs3.measure_point(dev, f_act, c, rng)
                        adopt()
                        if self._amp != a0 or self._amp_seq != seq0:
                            # the limit changed during the capture: it straddles two levels
                            restart = True
                            break
                        amp_avg = a0
                        if r.get("dead_ch1") or not (math.isfinite(r["gain_db"])
                                                     and math.isfinite(r["phase_deg"])):
                            # nothing on CH1: no ratio, and the re-level would drive
                            # the generator to its limit (review BIC8-2)
                            raise RuntimeError(no_signal_message(f_act, r["vin_pk"]))
                        if not r["clip_ch1"] and a0 > 0:
                            # the gain here, for a Max. output power lowered while this
                            # point is measured (BIC10-3 verification)
                            state["g_pt"] = r["vin_pk"] / a0
                        if over_max_power(r["vin_pk"], c):
                            # above Max. output power (the gain here is above any seen
                            # before, e.g. a resonance): lower the generator to the target
                            # at the gain just measured and measure the point again there;
                            # still above after POWER_TRIES: stop (review BIC9-4)
                            overs += 1
                            if overs > POWER_TRIES:
                                raise RuntimeError(over_power_message(f_act, r["vin_pk"], c))
                            v = r["vin_pk"]
                            err = v / state["target"] if state["target"] > 0 else RELEVEL_STEP
                            self._set_amp(dev, relevel_amplitude(a0, err, v, a0, c))
                            wait_here(0.03 if c.simulate else 0.05 + 3.0 / f_act)
                            restart = True
                            break
                        hs.append(10 ** (r["gain_db"] / 20)
                                  * cmath.exp(1j * math.radians(r["phase_deg"])))
                        v1 += r["vin_pk"]
                        clip = clip or r["clip_ch1"] or r["clip_ch2"]
                        caps += r["captures"]
                    if not restart:
                        return hs, v1 / len(hs), clip, caps, amp_avg

            self.status.emit("Sweeping…")
            for i, f in enumerate(c.freqs):
                adopt()
                if self._load_error:
                    raise Aborted
                if self._stop:
                    break
                # a level raised out of a roll-off is not carried on to where the gain may
                # be higher: lower it first, at the old frequency (review BIC9-4)
                start = start_level(self._amp, state["g_hi"], c)
                if start < self._amp:
                    self._set_amp(dev, start)
                state["g_pt"] = None              # no gain measured at this frequency yet
                # off a mains harmonic, where the hum would read as crosstalk (TS19-1); the
                # ends of the sweep outwards, so that it still spans what was asked for
                f_set = bode_hs3.clear_of_mains(
                    dev, f, c, -1 if i == 0 else 1 if i == len(c.freqs) - 1 else 0)
                f_act = dev.set_frequency(f_set)
                wait_here(0.03 if c.simulate else 0.05 + 5.0 / f_act)
                # the gain falls at the band edges: re-level each frequency to the same
                # output power (the crosstalk is relative, but the supply coupling is not)
                attempt = retargets = 0
                while attempt < RELEVEL_TRIES:
                    adopt()
                    if self._load_error:
                        raise Aborted
                    target_before = state["target"]
                    hs, v1, clip, caps, amp_avg = measure(f_act)
                    if amp_avg:
                        state["g_hi"] = max(state["g_hi"], v1 / amp_avg)
                    adopt()
                    if self._load_error:
                        raise Aborted
                    if state["target"] != target_before and not clip and retargets < 3:
                        # Max. output power lowered during this measurement: the point
                        # was measured at the old target; measure it again at the new one
                        retargets += 1
                        continue
                    err = v1 / state["target"] if state["target"] > 0 else 1.0
                    # what CH1 gives at the drive in use, not the target: with the generator
                    # limit lowered to a tenth it read "No signal on CH1" (review OD23-5)
                    expected = min(state["target"], (amp_avg or self._amp) * state["g_hi"])
                    if clip or c.direction == 2 or abs(err - 1) <= RELEVEL_TOL \
                            or attempt == RELEVEL_TRIES - 1:
                        break
                    if v1 < NO_SIGNAL_ERR * expected:
                        # CH1 reads a small fraction of the level it read at 1 kHz: a
                        # slipped probe, not a roll-off; never chase it (review BIC8-2)
                        raise RuntimeError(no_signal_message(f_act, v1))
                    new = relevel_amplitude(self._amp, err, v1, amp_avg, c)
                    if abs(new - self._amp) <= 1e-3 * self._amp:   # at a limit
                        break
                    self._set_amp(dev, new)
                    wait_here(0.03 if c.simulate else 0.05 + 3.0 / f_act)
                    attempt += 1
                adopt()
                if self._load_error:
                    raise Aborted
                if self._stop:
                    break
                why = None
                if not clip and c.direction != 2 and amp_avg and state["target"] > 0:
                    err = v1 / state["target"]
                    if 0 < err < 1 - RELEVEL_TOL:
                        # what held the point below the target, for the end status: the
                        # generator limit, Max. output power or the re-levels (BIC10-7)
                        why = low_cause(amp_avg, err, v1, c)
                xt_db, phase, measured = crosstalk_point(hs)
                m, se = average_complex(hs)
                self.point.emit(dict(
                    dir=c.direction, run=c.run, freq=f_act,
                    asked=f if f_set != f else None, db=xt_db, phase=phase,
                    measured=measured, H=m, se=se, v1=v1, gen_vpk=amp_avg,
                    power=v1 * v1 / 2 / c.load, load=c.load, clip=clip,
                    captures=caps, range1=rng[0], range2=rng[1], low_cause=why))
                self.progress.emit(i + 1, len(c.freqs))
            if self._load_error:
                self.status.emit(self._load_error)
            else:
                self.status.emit("Stopped" if self._stop else "Done")
        except Aborted:
            self.status.emit(self._load_error or "Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()                         # ramps the generator down, output off


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class CrosstalkTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None                 # the Amplifier tab, set by the main window
        self.worker = None
        self._holding = False
        self._runs = {}                  # dir -> number of its latest sweep
        self._run_count = 0
        self.data = {0: [], 1: [], 2: []}  # direction -> points
        self.levels = {}                   # direction -> (gen V pk, gain, power)
        self.meta = {0: None, 1: None, 2: None}  # direction -> settings of its sweep
        self.cfg = None

        # ---- settings ----
        self.direction = QComboBox()
        self.direction.addItems(DIRECTIONS)
        self.direction.setToolTip(
            "Left → Right: Left driven, CH1 on the Left output, CH2 on the Right output.\n"
            "Right → Left: the other way round. HS3 floor: generator straight to CH1, CH2\n"
            "shorted: the limit of the measurement. Each sweep replaces its own curve.")
        self.power = PowerSpin()
        self.power.setRange(0.01, 100)
        self.power.setDecimals(2)
        self.power.setValue(1.0)
        self.power.setSuffix(" W")
        self.power.setToolTip("Output power of the driven channel into its load. The generator\n"
                              "level is set from a gain measurement at 1 kHz first. Limited by\n"
                              "Max. output power and the generator limit (Amplifier tab).")
        self.fstart = QLineEdit("20")
        self.fstop = QLineEdit("20k")
        for w in (self.fstart, self.fstop):
            w.setToolTip("Hz, e.g. 20, 1k, 20k")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 30)
        self.ppd.setValue(6)
        self.ppd.setToolTip("Points per decade (log-even)")
        self.averages = QSpinBox()
        self.averages.setRange(1, 32)
        self.averages.setValue(4)
        self.averages.setToolTip("Measurements averaged per frequency (complex). Noise falls with\n"
                                 "√averages; with 2 or more, points in the noise are shown as an\n"
                                 "upper limit (▽).")
        self.resolution = QComboBox()
        self.resolution.addItems(["12", "14", "16"])
        self.resolution.setCurrentText("14")
        self.resolution.setToolTip("14 bit (max 3.125 MSa/s) suits 20 Hz – 100 kHz.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Direction", self.direction)
        form.addRow("Output power", self.power)
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Points / decade", self.ppd)
        form.addRow("Averages", self.averages)
        form.addRow("Resolution (bit)", self.resolution)
        form.addRow(self.simulate)
        box = QGroupBox("Sweep")
        box.setLayout(form)

        wiring = QLabel(
            "<b>Wiring</b>: generator → the driven channel's input, the other input "
            "<b>shorted</b>; dummy loads on both outputs.<br>Driven output → CH1, "
            "the other output → CH2.")
        wiring.setWordWrap(True)

        self.start_btn = QPushButton("Start sweep")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("Save CSV…")
        self.save_btn.setEnabled(False)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setToolTip("Remove all stored curves")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn.clicked.connect(self.save_csv)
        self.clear_btn.clicked.connect(self.clear)
        row1 = QHBoxLayout()
        row1.addWidget(self.start_btn)
        row1.addWidget(self.stop_btn)
        row2 = QHBoxLayout()
        row2.addWidget(self.save_btn)
        row2.addWidget(self.clear_btn)
        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        sum_box = QGroupBox("Result")
        QVBoxLayout(sum_box).addWidget(self.summary)

        left = QVBoxLayout()
        left.addWidget(wiring)
        left.addWidget(box)
        left.addLayout(row1)
        left.addLayout(row2)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(sum_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)

        # ---- plot ----
        self.plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.plot.setLogMode(x=True, y=False)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.getAxis("left").setWidth(60)
        self.plot.setLabel("left", "Crosstalk", units="dB")
        self.plot.getAxis("left").enableAutoSIPrefix(False)
        self.plot.setLabel("bottom", "Frequency")
        colors = (CH_COLORS[0], CH_COLORS[1], FLOOR_COLOR)
        self.curves, self.limits = {}, {}
        for d in (0, 1, 2):
            style = Qt.DashLine if d == 2 else Qt.SolidLine
            pen = pg.mkPen(colors[d], width=2, style=style)
            self.curves[d] = self.plot.plot(pen=pen, symbol="o", symbolSize=5,
                                            symbolBrush=colors[d])
            self.limits[d] = pg.ScatterPlotItem(symbol="t", size=9, pen=pg.mkPen(colors[d]),
                                                brush=None)
            self.plot.addItem(self.limits[d])
        self.cursor = QLabel(" ")
        self.cursor.setStyleSheet("font-family: Consolas, monospace;")
        self.plot.scene().sigMouseMoved.connect(self._on_mouse)
        right = QVBoxLayout()
        right.addWidget(self.plot, 1)
        self.key = QLabel()
        self.key.setTextFormat(Qt.RichText)
        self._key_text, self._hovering = " ", False
        right.addWidget(self.key)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self.update_from_setup()

    # ------------------------------------------------------------------ setup
    def _load(self):
        return self.setup.load_ohm() if self.setup is not None else 8.0

    def update_from_setup(self):
        if self.setup is not None:
            max_w = max(0.01, self.setup.max_power_w())
            self.power.setMaximum(max_w)            # clamps the box to the new maximum
            if self.is_running():
                lim_fn = getattr(self.setup, "gen_limit_vpk", None)
                setter = getattr(self.worker, "set_gen_limit", None)
                if callable(lim_fn) and callable(setter):
                    setter(lim_fn())
                # a lowered Max. output power: the worker follows the clamped target power
                # (review LIM6-10)
                pwr_setter = getattr(self.worker, "set_max_power", None)
                if callable(pwr_setter):
                    pwr_setter(max_w, self.power.value())
                # the load the captures are measured at: the worker stops on a change
                # instead of mixing two loads (review BIC7-4)
                load_fn = getattr(self.setup, "load_ohm", None)
                load_setter = getattr(self.worker, "set_load", None)
                if callable(load_fn) and callable(load_setter):
                    load_setter(load_fn())
        self._update_summary()

    # ------------------------------------------------------------------ run
    def _freqs(self):
        f0, f1 = parse_freq(self.fstart.text()), parse_freq(self.fstop.text())
        if not GEN_FMIN <= f0 < f1 <= GEN_FMAX:
            raise ValueError(f"Need {fmt_freq(GEN_FMIN)} ≤ start < stop ≤ {fmt_freq(GEN_FMAX)}.")
        n = max(2, int(round(math.log10(f1 / f0) * self.ppd.value())) + 1)
        return list(np.geomspace(f0, f1, n))

    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        try:
            freqs = self._freqs()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        s = self.setup
        cfg = SimpleNamespace(
            freqs=freqs, direction=self.direction.currentIndex(), power=self.power.value(),
            max_power=s.max_power_w() if s is not None else 100.0,
            load=self._load(), gen_limit=s.gen_limit_vpk() if s is not None else 12.0,
            averages=self.averages.value(), resolution=int(self.resolution.currentText()),
            simulate=self.simulate.isChecked(), mode="transfer",
            mains=s.mains_hz() if s is not None else 50.0, record_length=10000, periods=20)
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self._run_count += 1
        cfg.run = self._runs[cfg.direction] = self._run_count
        self.cfg = cfg
        self.data[cfg.direction] = []
        self.levels.pop(cfg.direction, None)
        self.meta[cfg.direction] = dict(load=cfg.load, simulate=bool(cfg.simulate))
        self._redraw()
        self.progress.setRange(0, len(freqs))
        self.progress.setValue(0)
        self.worker = CrosstalkWorker(cfg)
        self.worker.point.connect(self._on_point)
        self.worker.level.connect(
            lambda v, g, p, d=cfg.direction, r=cfg.run: self._on_level(d, r, v, g, p))
        self.worker.progress.connect(lambda i, n: self.progress.setValue(i))
        self.worker.status.connect(self.status.setText)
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
        self.clear_btn.setEnabled(not running)
        for w in (self.direction, self.power, self.fstart, self.fstop, self.ppd,
                  self.averages, self.resolution, self.simulate):
            w.setEnabled(not running)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Crosstalk sweep failed", msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        self.save_btn.setEnabled(any(self.data.values()))
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        pts = self.data[self.cfg.direction] if self.cfg else []
        self.clipped_points = sum(1 for p in pts if p["clip"])   # the test sequence stops on it
        if "load changed" in self.status.text():
            return                         # the status already says why it stopped
        if any(p["clip"] for p in pts):
            self.status.setText(self.status.text() + "  ⚠ some points clipped: lower the "
                                "power.")
        elif self.cfg and self.cfg.direction != 2:
            # against the power asked for, not the one the generator limit allowed: the
            # worker's "Sweeping…" / "Done" overwrote _on_level's warning, so a capped sweep
            # ended "Done" and the sequence marked the step done at the wrong power
            want = self.cfg.power
            got = self.levels.get(self.cfg.direction, (0, 0, want))[2]
            low = [p for p in pts if p.get("power") and p["power"] < want * 10 ** -0.1]
            if got < want * 0.98:
                self.status.setText(
                    self.status.text() + f"  ⚠ generator limit: {got:.3g} W instead of "
                    f"{want:g} W: raise the generator limit or lower the power.")
            elif low:
                # name what held each point low, as the worker recorded it: the generator
                # limit was blamed also when the re-levels per point ran out with the
                # generator at 0.8 V pk of 12 (review BIC10-7). A point without a recorded
                # cause was below a target the generator limit already lowered.
                text = self.status.text()
                for cause in ("gen", "max", "tries"):
                    n = sum(1 for p in low if (p.get("low_cause") or "gen") == cause)
                    if n:
                        text += (f"  ⚠ {n} point(s) more than 1 dB below the power ("
                                 + LOW_CAUSE_TEXT[cause])
                self.status.setText(text)

    def clear(self):
        self._runs = {}
        self.data = {0: [], 1: [], 2: []}
        self.levels = {}
        self.meta = {0: None, 1: None, 2: None}
        self._redraw()
        self.save_btn.setEnabled(False)

    # ------------------------------------------------------------------ results
    def _on_level(self, d, run, vpk, gain, p):
        if run != self._runs.get(d):
            return
        self.levels[d] = (vpk, gain, p)
        want = self.cfg.power if self.cfg is not None else self.power.value()
        if p < want * 0.98:
            self.status.setText(f"Generator limit: {p:.3g} W instead of "
                                f"{want:g} W. Sweeping…")
        self._update_summary()

    def _on_point(self, p):
        # a point still queued from an earlier sweep of this direction (cleared or measured
        # again since) is dropped; the last point of the previous direction is kept
        if p["run"] != self._runs.get(p["dir"]):
            return
        self.data[p["dir"]].append(p)
        self._redraw()

    def _redraw(self):
        for d in (0, 1, 2):
            pts = [p for p in self.data[d] if not p["clip"]]
            self.curves[d].setData([p["freq"] for p in pts], [p["db"] for p in pts])
            lim = [p for p in pts if not p["measured"]]
            self.limits[d].setData([math.log10(p["freq"]) for p in lim], [p["db"] for p in lim])
        self._update_summary()

    def _fmt_db(self, pts, f):
        good = sorted((p for p in pts if not p["clip"]), key=lambda p: p["freq"])
        v = interp_db(good, f)
        if v is None:
            return None
        # the limit flag comes from the non-clipped points that bracket f (an exact point
        # keeps its own): an interpolated value is an upper limit if either is (BIC6-7,
        # as FHI4-8 in the frequency tab)
        exact = next((p for p in good if abs(p["freq"] - f) <= 1e-9 * f), None)
        if exact is not None:
            lim = not exact["measured"]
        else:
            fs = [p["freq"] for p in good]
            i = int(np.searchsorted(fs, f))
            lo, hi = max(i - 1, 0), min(i, len(good) - 1)
            lim = not (good[lo]["measured"] and good[hi]["measured"])
        return f"{'&lt; ' if lim else ''}{v:.1f} dB"  # rich text

    def _update_key(self):
        colors = (CH_COLORS[0], CH_COLORS[1], FLOOR_COLOR)
        self._set_key("&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{colors[d]}'>{'– – ' if d == 2 else '——'}"
            f" {DIRECTIONS[d]}</span>" for d in (0, 1, 2)) + "&nbsp;&nbsp;&nbsp;▽ in the noise "
            "(upper limit)")

    def _set_key(self, html):
        self._key_text = html
        self._hovering = False
        self.key.setText(html)
        self.key.setVisible(bool(html.strip()))

    def _update_summary(self):
        if hasattr(self, "key"):
            self._update_key()
        lines = []
        colors = (CH_COLORS[0], CH_COLORS[1], FLOOR_COLOR)
        for d in (0, 1, 2):
            pts = self.data[d]
            if not pts:
                continue
            col = colors[d]
            head = f"<b style='color:{col}'>{DIRECTIONS[d]}</b>"
            if d in self.levels:
                vpk, gain, pw = self.levels[d]
                head += (f" <span style='color:#666666'>({pw:.3g} W" +
                         (f", gain {db(gain):.1f} dB" if d != 2 else "") + ")</span>")
            lines.append(head)
            for f in REPORT_FREQS:
                t = self._fmt_db(pts, f)
                if t:
                    lines.append(f"&nbsp;&nbsp;{fmt_freq(f)}: {t}")
            band = [p for p in pts if not p["clip"] and p["measured"]
                    and 20 * 0.98 <= p["freq"] <= 20e3 * 1.02]
            if band and d != 2:
                w = max(band, key=lambda p: p["db"])
                lines.append(f"&nbsp;&nbsp;worst 20 Hz – 20 kHz: {w['db']:.1f} dB at "
                             f"{fmt_freq(w['freq'])}")
        floor = interp_db(self.data[2], 1e3)
        for d in (0, 1):
            v = interp_db(self.data[d], 1e3)
            if v is not None and floor is not None and v - floor < 10:
                lines.append(f"⚠ {DIRECTIONS[d]} is within 10 dB of the HS3 floor at 1 kHz: "
                             "the real crosstalk may be lower.")
        if any(not p["measured"] for d in (0, 1, 2) for p in self.data[d]):
            lines.append("<span style='color:#666666'>▽ / &lt; : in the noise, an upper limit</span>")
        note = bode_hs3.moved_note([p for d in (0, 1, 2) for p in self.data[d]])
        if note:
            lines.append(f"<span style='color:#666666'>{note}</span>")
        self.summary.setText("<br>".join(lines))

    def _on_mouse(self, pos):
        if not self.plot.sceneBoundingRect().contains(pos):
            if self._hovering:
                self._hovering = False
                self.key.setText(self._key_text)
                self.key.setVisible(bool(self._key_text.strip()))
            return
        x = 10 ** self.plot.getPlotItem().vb.mapSceneToView(pos).x()
        parts = []
        for d in (0, 1, 2):
            pts = [p for p in self.data[d] if not p["clip"]]     # those drawn (review OD25-6)
            if not pts:
                continue
            p = min(pts, key=lambda p: abs(math.log10(p["freq"] / x)))
            parts.append(f"{DIRECTIONS[d]} {fmt_freq(p['freq'])}: "
                         f"{'< ' if not p['measured'] else ''}{p['db']:.1f} dB")
        text = "   ".join(parts) or " "
        self.cursor.setText(text)               # kept for compatibility, not shown
        self._hovering = True
        self.key.setText(html.escape(text))     # rich text: "<" ate the rest (review DS22-1)
        self.key.setVisible(True)

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "summary"):
            self._update_summary()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def save_csv(self):
        if not any(self.data.values()):
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, "Save crosstalk", os.path.join(settings_store.default_folder(),
                                                 "crosstalk.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                sims = {DIRECTIONS[d]: bool((self.meta.get(d) or {}).get("simulate"))
                        for d in (0, 1, 2) if self.data[d]}
                w.writerows(dut_rows(getattr(self, "setup", None), sim_of(sims)))
                # the load the stored captures were measured at, not the current setup
                loads = []
                for d in (0, 1, 2):
                    if self.data[d]:
                        m = self.meta.get(d)
                        loads.append((d, m["load"] if m and "load" in m else self._load()))
                head = ["# Crosstalk", time.strftime("%Y-%m-%d %H:%M:%S")]
                if loads and len({l for _, l in loads}) == 1:
                    head.append(f"load {loads[0][1]:g} ohm")
                elif loads:
                    head.append("load " + ", ".join(
                        f"{DIRECTIONS[d]}: {l:g} ohm" for d, l in loads))
                else:
                    head.append(f"load {self._load():g} ohm")
                w.writerow(head)
                w.writerow(["direction", "power_w", "gen_vpk", "freq_hz", "crosstalk_db",
                            "phase_deg", "measured", "std_error_db", "driven_vpk", "clipped"])
                for d in (0, 1, 2):
                    vpk, gain, pw = self.levels.get(d, (float("nan"),) * 3)
                    for p in self.data[d]:
                        w.writerow([DIRECTIONS[d].replace("→", "->"), p.get("power", pw),
                                    p.get("gen_vpk", vpk), p["freq"],
                                    p["db"], "" if p["phase"] is None else p["phase"],
                                    "yes" if p["measured"] else "upper limit",
                                    db(p["se"]) if p["se"] else "", p["v1"],
                                    "yes" if p["clip"] else "no"])
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
