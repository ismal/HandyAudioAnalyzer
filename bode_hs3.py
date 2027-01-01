"""
Stepped-sine Bode plot analyzer for a TiePie Handyscope HS3 (with built-in AWG).

Wiring
------
    HS3 AWG out ──┬──────────────► DUT input
                  │                  │
                  └──► CH1 (ref)     DUT output ──► CH2 (response)

CH1 measures the signal actually arriving at the DUT, so the AWG's 50 Ω output
impedance and cable effects cancel out: H(f) = CH2 / CH1.

Method
------
For every frequency the generator plays a sine, we wait for the DUT to settle,
capture both channels simultaneously in block mode, and fit
    x(t) = a*cos(2*pi*f*t) + b*sin(2*pi*f*t) + c
to each channel by least squares (a digital lock-in). The complex ratio of the
two fits gives gain and phase. Harmonics and noise are largely rejected.

Install
-------
    pip install python-libtiepie numpy matplotlib
plus the TiePie WinUSB driver (v10+) for the HS3.

Usage
-----
    python bode_hs3.py --fstart 10 --fstop 1e6 --points 60 --amplitude 1
    python bode_hs3.py --simulate            # no hardware: simulated RC low-pass
"""

import argparse
import csv
import math
import sys
import time

import numpy as np

from hs3_common import (CAPTURE_GRACE_S, GENERATOR_STUCK, HS3_FS_MAX, Aborted, close_instrument,
                        generator_off, generator_stuck, halt, hw_range, note_serial, probe_factors, real_limits)
from si_units import fmt_freq


# --------------------------------------------------------------------------- #
# Signal analysis
# --------------------------------------------------------------------------- #
def _fit_sine(x, fs, f, hum=()):
    """Least-squares sine fit: (phasor, residual rms)."""
    n = len(x)
    t = np.arange(n) / fs
    w = 2 * np.pi * f * t
    cols = [np.cos(w), np.sin(w), np.ones(n)]
    for fh in hum:
        wh = 2 * np.pi * fh * t
        cols += [np.cos(wh), np.sin(wh)]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    a, b = coef[0], coef[1]
    resid = x - A @ coef
    sigma = float(np.sqrt(np.mean(resid * resid))) if n else 0.0
    return complex(a, -b), sigma


def sine_fit(x, fs, f, hum=()):
    """Least-squares fit of a sine at known frequency f. Returns complex phasor
    (amplitude * exp(j*phase)), using the cosine as 0° reference.
    `hum`: other frequencies (mains harmonics) fitted as well, so they don't leak into
    the result; only pass ones that are resolvable (see hum_terms)."""
    return _fit_sine(x, fs, f, hum)[0]


# Documented Bode CSV column order (the manual's order first, then the stereo keys, mode,
# calibration columns and the remaining extras); unknown keys follow (review BOD6-4/SH7-9).
RESULT_KEY_ORDER = (
    "freq_hz", "gain_db", "phase_deg", "vin_pk", "vout_pk",
    "fs", "range_ch1", "range_ch2", "captures", "clip_ch1", "clip_ch2",
    "gain2_db", "phase2_deg", "vout2_pk",
    "mode",
    "calibrated", "cal_range_differs", "cal_probe_differs",
    "aliased", "trigger_timeouts", "trigger_failed", "cal_incomplete",
    "noise_only_ch1", "noise_only_ch2",
)


HUM_HARMONICS = 5          # mains harmonics considered: 50…250 Hz (60…300 Hz)


HUM_CLEAR = 1.43           # record bins between a point and a mains harmonic (clear_of_mains):
                           # there the hum fitted at the nominal mains frequency leaks into the
                           # reading least when the real one is a few hundredths of a hertz off
                           # (tan πd = πd: 0.1 % of it at 0.05 Hz off, against 2 … 4 % at
                           # exactly one bin, where the fit changes nothing)
HUM_FIT_SEP = 0.5          # clear_of_mains() points: a harmonic this far away is fitted
HUM_TOP = 800.0            # Hz: above it hum is small, and mostly too close to separate


def point_rate(dev, f, args):
    """The sample rate measure_point records f at: `periods` periods in `record_length`
    samples, but never more than the instrument can do and, on the HS3, on its rate grid.
    None: no clear rate (clear_rate)."""
    fs_max = dev.sample_rate_max
    return clear_rate(f, min(f * args.record_length / args.periods, fs_max),
                      args.record_length, fs_max if getattr(dev, "rate_grid", False) else None)


def clear_of_mains(dev, f, args, side=0):
    """f, or the frequency next to it where the mains hum can be separated from the reading
    (review TS19-1). On a mains harmonic it cannot: the generator and the mains both run on,
    so their phase difference stays the same for seconds, and hum neither averages out nor
    shows as scatter (it read as "measured" crosstalk, up to 35 dB too high). A point within
    HUM_CLEAR record bins of a harmonic goes to that distance from it (at the rate the
    instrument really sets; half way to the next harmonic where they are closer), to the
    nearer side, or the lower (side < 0) or upper one (side > 0). Rising frequencies stay in
    order. Above the frequency where the harmonics are less than two bins apart (500 … 780 Hz)
    no record of this length separates them: f as it is, as above HUM_TOP."""
    mains = getattr(args, "mains", 50.0)
    if not mains:
        return f

    def room(x):
        return x <= HUM_TOP and mains >= 2 * record_bin(x)

    def record_bin(x):
        fs = point_rate(dev, x, args)
        return fs / args.record_length if fs else math.inf

    def need(x):                              # Hz from the harmonic, for a point at x
        return min(HUM_CLEAR * record_bin(x), mains / 2)

    fh = max(1, round(f / mains)) * mains
    if not room(f) or abs(f - fh) >= 0.999 * need(f):
        return f
    found = []
    for s in (-1, 1):
        x = f
        for _ in range(12):                   # the bin depends on the frequency it goes to
            last, x = x, fh + s * need(x)
        # between two steps of the rate grid it goes back and forth: the farther one
        x = fh + s * max(abs(last - fh), abs(x - fh))
        if s < 0 or room(x):
            found.append((s * side < 0, abs(x - f), x))
    return min(found)[2]


MOVED_SHOWN = 4            # moved_note(): frequencies listed at most


def moved_note(points):
    """A line for the Result box: the points (dicts) clear_of_mains() moved, from "asked" to
    "freq", the frequency really used; "" without any."""
    moved = sorted({(p["asked"], p["freq"]) for p in points if p.get("asked")})
    if not moved:
        return ""
    more = f" and {len(moved) - MOVED_SHOWN} more" if len(moved) > MOVED_SHOWN else ""
    return ("Moved off the mains hum: "
            + ", ".join(f"{a:.4g} → {fmt_freq(f)}" for a, f in moved[:MOVED_SHOWN]) + more)


def hum_terms(f, fs, n, mains, cleared=False):
    """Mains harmonics to fit next to f, and whether f lies too close to one to separate
    it within this record (then only averaging captures helps).
    Resolvable means at least 1.5 bins (1.5 / record time) away from f.
    cleared: f went through clear_of_mains(), so every harmonic up to the next one above f
    is fitted, and at least up to the 6th (300 / 360 Hz), from HUM_FIT_SEP bins on."""
    if not mains:
        return [], False
    T = n / fs
    last, sep = HUM_HARMONICS, 1.5
    if cleared:
        last, sep = HUM_HARMONICS + 1, HUM_FIT_SEP
        if f <= HUM_TOP and mains * T >= 2:         # the harmonics around f are resolved too
            last = max(last, math.ceil(f / mains) + 1)
    terms, near = [], False
    for k in range(1, last + 1):
        fh = k * mains
        if fh >= fs / 2:
            break
        if abs(fh - f) * T >= sep:
            if abs(fh - f) * T < 40:        # far-away hum barely leaks: skip, keeps it cheap
                terms.append(fh)
        else:
            near = True
    return terms, near


def gain_db(H):
    return 20 * math.log10(max(abs(H), 1e-12))


def unwrap_deg(phases, freqs=None, ref_hz=1e3, top=90.0, skip=None):
    """Unwrap a phase curve (degrees) and shift it by a whole number of turns so the
    point nearest ref_hz lies in (top - 360°, top]: up to 90°, where no amplifier has its
    mid-band phase. With the cut at 180° an inverting one read +180° or -180° there
    depending on its own small phase shift (review OD21-4).
    Points without a phase (NaN: a dead input or a failed trigger, DSP7-3/DSP7-10) are
    left as NaN and do not disturb the unwrapping or the turn of the other points. Neither do
    the points marked in skip (a mask: clipped, not drawn), which get the turn nearest to the
    point before them (review R27-09)."""
    raw = np.asarray(phases, dtype=float)
    out = np.full(len(raw), np.nan)
    ok = np.isfinite(raw)
    if skip is not None and np.any(ok & ~np.asarray(skip, bool)):
        some = ok & ~np.asarray(skip, bool)
        out[some] = unwrap_deg(raw[some], None if freqs is None or len(raw) != len(freqs)
                               else np.asarray(freqs, float)[some], ref_hz, top)
        near = out[some][0]
        for i in np.flatnonzero(ok):
            if not some[i]:
                out[i] = raw[i] + 360.0 * round((near - raw[i]) / 360.0)
            near = out[i]
        return out
    if not ok.any():
        return out
    ph = np.degrees(np.unwrap(np.radians(raw[ok])))
    if freqs is None or len(raw) != len(freqs):
        i = 0
    else:
        lf = np.log10(np.maximum(np.asarray(freqs, float)[ok], 1e-12))
        i = int(np.argmin(np.abs(lf - math.log10(ref_hz))))
    out[ok] = ph - 360.0 * math.ceil((ph[i] - top) / 360.0)
    return out


# --------------------------------------------------------------------------- #
# Hardware backend
# --------------------------------------------------------------------------- #


class HS3:
    rate_grid = True                  # the driver sets sample_rate_max / 2^k

    def __init__(self, resolution=12, probe=True, probes=None):
        import libtiepie
        self.lt = libtiepie
        self.should_stop = None            # set by the caller: callable, True = abort
        # probe / attenuator factors (Amplifier tab): ranges and data in volts at the tip.
        # probe=False for a tab with its own probe setting (Bias & balance). A sweep can
        # pass its own snapshot (`probes`) so a probe change mid-sweep cannot mix factors
        # (review BOD7-3).
        if probes is not None:
            self.k = (float(probes[0]), float(probes[1]))
        else:
            self.k = probe_factors() if probe else (1.0, 1.0)

        libtiepie.device_list.update()
        self.scp = self.gen = None
        self.serial = None
        busy = []
        for item in libtiepie.device_list:
            if item.can_open(libtiepie.DEVICETYPE_OSCILLOSCOPE) and \
               item.can_open(libtiepie.DEVICETYPE_GENERATOR):
                self.serial = item.serial_number
                try:
                    self.scp = item.open_oscilloscope()
                    self.gen = item.open_generator()
                    note_serial(self.gen, self.serial)
                except Exception:
                    close_instrument(self)
                    raise
                print(f"Opened {item.name}  (serial {item.serial_number})")
                break
            busy.append(f"{item.name} (serial {item.serial_number})")
        if self.scp is None:
            if busy:
                raise RuntimeError(
                    f"{', '.join(busy)} is connected but in use by another program "
                    "(another analyzer window or a test script). Close it and try again.")
            raise RuntimeError(
                "No TiePie instrument found.\n"
                "• Another program (a second analyzer window or a test script) may be "
                "using the HS3: while it does, the HS3 is invisible to everyone else. "
                "Close it, or wait a moment, and try again.\n"
                "• Otherwise check that the HS3 is plugged in and the TiePie WinUSB "
                "driver is installed.")

        try:
            scp = self.scp
            scp.measure_mode = libtiepie.MM_BLOCK
            scp.resolution = resolution
            scp.pre_sample_ratio = 0
            for ch in scp.channels:
                ch.enabled = True
                ch.coupling = libtiepie.CK_DCV
                ch.range = 8
                ch.trigger.enabled = False
            # No trigger source enabled + timeout 0 -> capture starts immediately.
            # Both channels are sampled simultaneously, so the CH2/CH1 phase is
            # valid without any trigger.
            scp.trigger.timeout = 0

            # one still running (a switch-off that failed before) goes off before anything
            # is written to it, or the instrument is not used (review R25-08)
            if not generator_off(self.gen):
                raise RuntimeError(GENERATOR_STUCK)
            self.gen.signal_type = libtiepie.ST_SINE
            self.gen.offset = 0
        except Exception:
            close_instrument(self)          # don't leave the HS3 claimed
            raise

    @property
    def sample_rate_max(self):
        """What the HS3 really sets at the current resolution (the driver's own
        sample_rate_max is twice that at 14 and 16 bit)."""
        scp = self.scp
        if getattr(self, "_fs_max_res", None) != scp.resolution:
            self._fs_max_res = scp.resolution
            self._fs_max = real_limits(scp)[0]
        return self._fs_max

    def ranges(self, ch):
        return sorted(r * self.k[ch] for r in self.scp.channels[ch].ranges)

    def set_range(self, ch, r):
        c = self.scp.channels[ch]
        c.range = hw_range(c.ranges, r, self.k[ch])
        return self.scp.channels[ch].range * self.k[ch]

    def start_generator(self, f, amplitude):
        self.gen.frequency = f
        self.gen.amplitude = amplitude
        self.gen.output_enable = True
        self.gen.start()
        return self.gen.frequency          # actual (rounded) frequency

    def set_frequency(self, f):
        self.gen.frequency = f
        return self.gen.frequency

    def set_amplitude(self, a):
        self.gen.amplitude = a
        return self.gen.amplitude

    def set_generator_trigger(self, on):
        """Stereo mode: start every capture at the start of a generator period, so the
        phase of each channel is measured against the generator's own sine."""
        for t in self.scp.trigger_inputs:
            t.enabled = bool(on) and "new period" in t.name.lower()
        if on and not any(t.enabled for t in self.scp.trigger_inputs):
            raise RuntimeError("This instrument has no 'Generator new period' trigger, "
                               "needed for stereo mode.")
        self.scp.trigger.timeout = 0 if not on else 1.0

    def set_trigger_timeout(self, seconds):
        self.scp.trigger.timeout = seconds

    def acquire(self, fs, n):
        scp = self.scp
        scp.sample_rate = fs
        scp.record_length = n
        fs = scp.sample_rate               # read back actual values
        # the record, the wait for a trigger and the driver's time: past that the instrument
        # has stopped answering, with the generator still on (second external review, R23-05)
        trig = getattr(getattr(scp, "trigger", None), "timeout", 0) or 0
        deadline = time.monotonic() + n / max(fs, 1e-9) + max(trig, 0) + CAPTURE_GRACE_S
        scp.start()
        while not scp.is_data_ready:
            if self.should_stop is not None and self.should_stop():
                halt(scp)
                raise Aborted
            if time.monotonic() > deadline:
                halt(scp)
                raise RuntimeError(
                    f"The HS3 delivered no data {CAPTURE_GRACE_S:g} s after the end of the "
                    "record: measurement stopped. Start again; if it persists, unplug and "
                    "reconnect the HS3.")
            time.sleep(0.005)
        # a trigger that timed out starts the record anywhere in the generator's period:
        # its phase is not valid in stereo mode (measure_point counts these)
        self.last_timeout = bool(getattr(scp, "is_timeout_triggered", False)) and any(
            t.enabled for t in scp.trigger_inputs)
        data = scp.get_data()
        return fs, np.asarray(data[0]) * self.k[0], np.asarray(data[1]) * self.k[1]

    def close(self):
        return close_instrument(self)


# --------------------------------------------------------------------------- #
# Simulated backend (RC low-pass, fc = 10 kHz) for testing without hardware
# --------------------------------------------------------------------------- #
SIM_GAP_S = 15e-3          # simulated time from one capture to the next (up to a period more)
SIM_HUM = ((1, 1.0, 0.7), (2, 0.5, 2.1), (4, 0.15, 4.0), (6, 0.07, 5.2))
                           # hum: (harmonic, amplitude re `hum`, phase at clock 0), the mains
                           # and the ripple of a full-wave rectifier


class Simulated:
    """The generator and the mains run on between the captures, as on the instrument (`clock`,
    simulated seconds: SIM_GAP_S and the record per capture, never the real time). At a mains
    harmonic their phase difference then stays the same from capture to capture; with a new
    random hum phase for each one, hum averaged out here but not on the HS3 (review
    TS19-1)."""
    rate_grid = False                 # a simulator that sets the rate it is asked for

    def __init__(self, fc=10e3, noise=2e-3, hum=0.0, mains=50.0, gain=1.0, resolution=12):
        # the HS3-10's real maximum rate at this resolution (10 M / 3.125 M / 195.3 kSa/s)
        self.resolution = int(resolution)
        self.sample_rate_max = HS3_FS_MAX.get(resolution, HS3_FS_MAX[12])
        self.fc, self.noise = fc, noise
        self.hum, self.mains, self.gain = hum, mains, gain   # V peak at mains (SIM_HUM)
        self.rng = np.random.default_rng(0)
        self.clock = 0.0                  # s since the mains phases below
        self.turns = 0.0                  # generator phase at `clock`, in turns
        self.f = 1e3
        self.amp = 1.0
        self.rng_v = [8.0, 8.0]
        self.stereo = False
        self.dc = (0.0, 0.0)              # V DC on the inputs
        self.should_stop = None

    def set_generator_trigger(self, on):
        self.stereo = bool(on)

    def transfer_h(self, f):
        """The simulated device's response (transfer mode: CH2 / CH1)."""
        return self.gain / (1 + 1j * f / self.fc)

    def set_trigger_timeout(self, seconds):
        pass

    def ranges(self, ch):
        return [0.2, 0.4, 0.8, 2, 4, 8, 20, 40, 80]

    def set_range(self, ch, r):
        self.rng_v[ch] = min(x for x in self.ranges(ch) if x >= r)
        return self.rng_v[ch]

    def start_generator(self, f, amplitude):
        self.f, self.amp = f, amplitude
        return f

    def set_frequency(self, f):
        self.f = f
        return f

    def set_amplitude(self, a):
        self.amp = a
        return a

    def _run_on(self, seconds):
        """The generator and the mains run on for `seconds` (simulated)."""
        self.clock += seconds
        self.turns = (self.turns + self.f * seconds) % 1.0

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        fs = min(fs, self.sample_rate_max)
        H = self.transfer_h(self.f)
        self._run_on(SIM_GAP_S)
        # on to a random generator phase, or in stereo mode to the start of its period
        start = 0.0 if self.stereo else (self.f * self.rng.uniform(0, 1)) % 1.0
        self.clock += ((start - self.turns) % 1.0) / self.f
        self.turns = start
        self.rng.uniform(0, 1, 2)             # not used: keeps the noise of a seeded run
        t = np.arange(n) / fs
        tm = self.clock + t                   # mains is not locked to the HS3
        w = 2 * np.pi * (self.f * t + self.turns)
        self._run_on(n / fs)
        if self.stereo:                       # CH1, CH2 = two amplifier outputs
            # coupling capacitors (8 / 10 Hz); CH2 0.9x the gain, narrower, with a 2nd-order
            # high-frequency roll-off (Q = 1, +1.25 dB peak) like a marginal feedback loop
            s = 1j * self.f
            H = H * (s / 8.0) / (1 + s / 8.0)
            f2 = 0.6 * self.fc
            H2 = (0.9 * self.gain * (s / 10.0) / (1 + s / 10.0)
                  / (1 - (self.f / f2) ** 2 + s / f2))
            x1 = self.amp * abs(H) * np.sin(w + np.angle(H))
            x2 = self.amp * abs(H2) * np.sin(w + np.angle(H2))
        else:
            x1 = self.amp * np.cos(w)
            x2 = self.amp * abs(H) * np.cos(w + np.angle(H))
        out = []
        for ch, x in enumerate((x1, x2)):
            r = self.rng_v[ch]
            x = x + self.rng.normal(0, self.noise, n) + self.dc[ch]
            if self.hum:
                x = x + self.hum * sum(a * np.cos(2 * np.pi * k * self.mains * tm + p)
                                       for k, a, p in SIM_HUM)
            q = 2 * r / 2 ** self.resolution                 # resolution-bit quantisation
            out.append(np.clip(np.round(x / q) * q, -r, r))
        return fs, out[0], out[1]

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Sweep
# --------------------------------------------------------------------------- #
CLIP_FRACTION = 0.99       # a peak this close to full scale counts as clipped
HUM_AVERAGES = 8           # captures averaged when f can't be separated from mains hum
DROPOUT = 5.0              # … a capture so far above it beside one below: the signal went
DEAD_INPUT_SIGMAS = 8.0    # |CH1 phasor| below this many fit standard errors: dead input
TIMEOUT_RETRIES = 4        # stereo: timed-out captures skipped, with this many retries
MIN_VALID_FRACTION = 0.5   # stereo: fewer valid captures than this of n_avg -> invalid
RERANGE_MAX = 2            # an averaged point whose later capture clips (the range was set from
                           # the first one; hum near f adds at a new phase each time) is measured
                           # again on the next larger range, at most this many times


def autorange(dev, ch, peak, current):
    """Return a better range for a measured peak, or None if current is fine
    (also None when clipping on the largest range: nothing better exists)."""
    rs = dev.ranges(ch)
    if peak >= 0.95 * current:                       # clipping -> go up
        bigger = [r for r in rs if r > current]
        return bigger[0] if bigger else None
    fitting = [r for r in rs if r >= peak * 1.25]   # ~20 % headroom
    best = fitting[0] if fitting else rs[-1]
    return best if best < current else None


NYQ_CLEAR = 3.0            # record cycles f must keep from a multiple of fs/2


def nyquist_clear(f, fs, n):
    """Cycles over an n-sample record between f and the nearest multiple of fs/2. There
    f aliases onto DC or onto fs/2, where the sine fit's sin column vanishes (or its cos
    column equals the DC one): within about a cycle the fit is singular (review BODE-R1)."""
    u = 2 * f / fs
    return abs(u - round(u)) * n / 2


def clear_rate(f, fs, n, fs_max=None):
    """A sample rate ≤ fs at which f keeps NYQ_CLEAR cycles from every multiple of fs/2
    (fs itself when it already does). Only matters when fs is held at the instrument's
    maximum: f near or above half of it (14 bit 1.5625 MHz, 16 bit 97.66 kHz …).

    fs_max: the instrument's maximum rate. The HS3 sets one of fs_max / 2^k (diana's
    grid_rate), not the requested rate, so the answer is a rate the device will really
    set; None when no such rate is clear (review DSP4-2). Without fs_max the exact
    clearing rate is returned, for a device that sets what it is asked."""
    if fs_max is None:
        if nyquist_clear(f, fs, n) >= NYQ_CLEAR:
            return fs
        k = round(2 * f / fs)
        return 2 * f / (k + 2 * (NYQ_CLEAR + 1) / n)
    r = float(fs_max)
    while r > fs:                       # the largest rate the device can still set
        r /= 2
    for _ in range(60):                 # its grid: fs_max / 2^k (60 halvings is plenty)
        if r <= 0:
            break
        if nyquist_clear(f, r, n) >= NYQ_CLEAR:
            return r
        r /= 2
    return None


def _acquire(dev, fs, n):
    stop = getattr(dev, "should_stop", None)
    if stop is not None and stop():
        raise Aborted
    return dev.acquire(fs, n)


def stereo_rate(f, fs):
    """Refuse a stereo point above half its sample rate fs."""
    if f > fs / 2:
        raise RuntimeError(
            f"{f / 1e3:.6g} kHz is above half the sample rate used for it at this resolution "
            f"({fs / 2e3:.6g} kHz): in stereo mode the phase cannot be measured "
            "there. Use 12 bit for high frequencies, or a lower stop frequency.")


def measure_point(dev, f, args, rng_state):
    """Transfer mode: H = CH2 / CH1. Stereo mode (args.mode == 'stereo'): CH1 and CH2
    each against an ideal sine of the set amplitude, starting at the generator period.
    Result keys clip_ch1 / clip_ch2: that channel was clipped (even on its largest
    range), so the point is not valid."""
    stereo = getattr(args, "mode", "transfer") == "stereo"
    mains = getattr(args, "mains", 50.0)
    n = args.record_length
    fs_max = dev.sample_rate_max
    grid = fs_max if getattr(dev, "rate_grid", False) else None
    fs = point_rate(dev, f, args)
    if fs is None:
        raise RuntimeError(
            f"{f / 1e3:.6g} kHz cannot be measured at {fs_max / 1e3:.6g} kSa/s: every "
            "rate the instrument sets at this resolution is a multiple of half the "
            "sample rate, where the sine fit is singular. Use 12 bit, or skip this "
            "frequency.")
    if stereo:
        # above half the sample rate the generator-period trigger's jitter of up to a
        # sample is more than half a period: the phase is lost (review BODE-R1). The rate of
        # this point, not the highest one: just below half of that the sine fit is singular,
        # and the next clear rate is up to 128 times lower (external review, point 9)
        stereo_rate(f, fs)
        dev.set_trigger_timeout(max(0.2, 3.0 / f))     # wait at most ~3 periods

    for attempt in range(7):                         # autorange iterations
        fs_act, x1, x2 = _acquire(dev, fs, n)
        if nyquist_clear(f, fs_act, n) < NYQ_CLEAR:  # the instrument's own rate: move it
            if attempt == 6:
                raise RuntimeError(
                    f"The instrument set {fs_act / 1e3:.6g} kSa/s for {f / 1e3:.6g} kHz, "
                    "where the sine fit is singular: no clear rate was found. Use 12 "
                    "bit, or skip this frequency.")
            nxt = clear_rate(f, fs_act, n, grid)     # (it may round to its rate grid)
            if nxt is None:
                raise RuntimeError(
                    f"{f / 1e3:.6g} kHz cannot be measured at {fs_max / 1e3:.6g} kSa/s: "
                    "every rate the instrument sets at this resolution is a multiple of "
                    "half the sample rate. Use 12 bit, or skip this frequency.")
            fs = nxt if nxt < 0.999 * fs else 0.98 * fs
            continue
        if stereo:
            stereo_rate(f, fs_act)
        if attempt == 6:                             # ranges changed every time: use this one
            break
        changed = False
        for ch, x in enumerate((x1, x2)):
            new = autorange(dev, ch, np.max(np.abs(x)), rng_state[ch])
            if new is not None:
                rng_state[ch] = dev.set_range(ch, new)
                changed = True
        if not changed:
            break

    clip = [False, False]
    silent = [0, 0]                         # captures with nothing but noise at CH1, CH2
    best = [0.0, 0.0]                       # the clearest one, against that limit

    def fit(x1, x2):
        """Both phasors and CH1's residual; counts a channel with no signal (OD25-7)."""
        (p1, s1), (p2, s2) = (_fit_sine(x, fs_act, f, hum) for x in (x1, x2))
        for ch, (p, s) in enumerate(((p1, s1), (p2, s2))):
            least = max(DEAD_INPUT_SIGMAS * s * math.sqrt(2.0 / max(len(x1), 1)),
                        1e-9 * max(float(rng_state[ch]), 1e-12))
            silent[ch] += abs(p) <= least
            best[ch] = max(best[ch], abs(p) / least)
        return p1, p2, s1

    def noise_only(r):
        """The captures of a point in which a channel had no signal: a dead channel or a lead
        off, or one that comes and goes, whose averaged level is too low (review OD25-7).
        A weak signal near the limit in every capture is neither."""
        r.update({f"noise_only_ch{ch + 1}": int(n) for ch, n in enumerate(silent)
                  if n and (n >= r["captures"] or best[ch] > DROPOUT)})
        return r

    def check_clip(x1, x2):
        for ch, x in enumerate((x1, x2)):
            if np.max(np.abs(x)) >= CLIP_FRACTION * rng_state[ch]:
                clip[ch] = True

    reranges = [0]

    def rerange(x1, x2):
        """A capture after the first of an averaged point clipped: the next larger range for
        that channel (when there is one, at most RERANGE_MAX times a point), and True: the
        point is measured again from a new first capture. The ranges were set from the
        autorange captures only, and hum near f adds at a new phase in each capture: 20-30 mV
        pk of 50 Hz hum at a 50 Hz point clipped 2-4 of 12 sweeps (review FL16-3)."""
        if reranges[0] >= RERANGE_MAX:
            return False
        up = False
        for ch, x in enumerate((x1, x2)):
            if np.max(np.abs(x)) >= CLIP_FRACTION * rng_state[ch]:
                bigger = [r for r in dev.ranges(ch) if r > rng_state[ch]]
                if bigger:
                    rng_state[ch] = dev.set_range(ch, bigger[0])
                    up = True
        if up:
            reranges[0] += 1
            clip[0] = clip[1] = False
        return up

    def first_capture():
        """A new first capture after a re-range (itself re-ranged when it clips)."""
        while True:
            out = _acquire(dev, fs, n)
            if not rerange(out[1], out[2]):
                return out

    hum, near = hum_terms(f, fs_act, n, mains, getattr(args, "mains_cleared", False))
    check_clip(x1, x2)
    p1, p2, sigma1 = fit(x1, x2)
    if stereo:
        # the generator-period trigger jitters by up to a sample: average more captures
        # when a sample is a larger part of a period (f/fs), and near mains hum
        jitter_deg = 360.0 * f / fs_act
        n_avg = 1 if jitter_deg < 1 else min(64, int(math.ceil((jitter_deg / 1.0) ** 2 / 4)))
        n_avg = max(n_avg, HUM_AVERAGES if near else 1,
                    1 if f < 20e3 else 4 if f < 100e3 else 16 if f < 500e3
                    else 32 if f < 1.5e6 else 64)
        n_avg = min(n_avg, 64)
        while True:
            # skip timed-out captures (they start at a random point of the period, so their
            # phase and their contribution to the phasor mean are meaningless; DSP7-3)
            valid = []
            timeouts = 1 if getattr(dev, "last_timeout", False) else 0
            if not timeouts:
                valid.append((p1, p2))
            attempts = 1
            max_attempts = n_avg + TIMEOUT_RETRIES
            again = False
            while len(valid) < n_avg and attempts < max_attempts:
                fs_act, x1, x2 = _acquire(dev, fs, n)
                attempts += 1
                if rerange(x1, x2):
                    again = True
                    break
                check_clip(x1, x2)
                if getattr(dev, "last_timeout", False):
                    timeouts += 1
                    continue
                valid.append(fit(x1, x2)[:2])
            if not again:
                break
            fs_act, x1, x2 = first_capture()
            check_clip(x1, x2)
            silent[:] = 0, 0
            p1, p2, _ = fit(x1, x2)
        need = max(1, int(math.ceil(n_avg * MIN_VALID_FRACTION)))
        failed = len(valid) < need
        # average magnitudes and circular phases separately: averaging phasors of
        # jittered captures would shrink the amplitude by sinc(π f/fs) (DSP7-2)
        if valid:
            nv = len(valid)
            mag1 = sum(abs(a) for a, _ in valid) / nv
            mag2 = sum(abs(b) for _, b in valid) / nv
            u1 = sum((a / abs(a) for a, _ in valid if abs(a) > 0), complex(0.0))
            u2 = sum((b / abs(b) for _, b in valid if abs(b) > 0), complex(0.0))
            p1 = mag1 * np.exp(1j * np.angle(u1)) if abs(u1) > 0 else complex(0.0)
            p2 = mag2 * np.exp(1j * np.angle(u2)) if abs(u2) > 0 else complex(0.0)
            g = args.amplitude * np.exp(-0.5j * np.pi)  # ideal sine (cosine = 0° reference)
            H1, H2 = p1 / g, p2 / g
            gain1, phase1 = gain_db(H1), math.degrees(np.angle(H1))
            gain2, phase2 = gain_db(H2), math.degrees(np.angle(H2))
            vout, vout2 = abs(p1), abs(p2)
            if failed:
                # too few valid captures: no gain or phase (left out, trigger_failed)
                gain1 = phase1 = gain2 = phase2 = float("nan")
        else:
            p1 = p2 = complex(0.0)
            gain1 = phase1 = gain2 = phase2 = vout = vout2 = float("nan")
        r = {
            "freq_hz": f,
            "gain_db": gain1,
            "phase_deg": phase1,
            "gain2_db": gain2,
            "phase2_deg": phase2,
            "vin_pk": args.amplitude,
            "vout_pk": vout,
            "vout2_pk": vout2,
            "fs": fs_act,
            "range_ch1": rng_state[0],
            "range_ch2": rng_state[1],
            "captures": len(valid),
            "clip_ch1": clip[0],
            "clip_ch2": clip[1],
            "trigger_timeouts": timeouts,
            "aliased": f > fs_act / 2,
        }
        if failed:
            r["trigger_failed"] = True
        return noise_only(r)

    def ratio(p1, p2):
        return p2 / p1 if abs(p1) > 0 else complex(0.0)

    # transfer mode: captures start at a random generator phase, so average the ratio
    n_avg = HUM_AVERAGES if near else 1
    while True:
        H = ratio(p1, p2)
        vin, vout = abs(p1), abs(p2)
        again = False
        for _ in range(n_avg - 1):
            fs_act, x1, x2 = _acquire(dev, fs, n)
            if rerange(x1, x2):
                again = True
                break
            check_clip(x1, x2)
            q1, q2, _ = fit(x1, x2)
            H += ratio(q1, q2)
            vin, vout = vin + abs(q1), vout + abs(q2)
        if not again:
            break
        fs_act, x1, x2 = first_capture()
        check_clip(x1, x2)
        silent[:] = 0, 0
        p1, p2, sigma1 = fit(x1, x2)
    H, vin, vout = H / n_avg, vin / n_avg, vout / n_avg
    # a dead / disconnected CH1 gives only the fit's noise: do not turn it into a huge
    # random ratio (or the old fixed -240 dB phasor) (DSP7-10)
    se1 = sigma1 * math.sqrt(2.0 / max(len(x1), 1))
    dead = vin <= max(DEAD_INPUT_SIGMAS * se1,
                      1e-9 * max(float(rng_state[0]), 1e-12))
    if dead:
        return {
            "freq_hz": f,
            "gain_db": float("nan"),
            "phase_deg": float("nan"),
            "vin_pk": vin,
            "vout_pk": vout,
            "fs": fs_act,
            "range_ch1": rng_state[0],
            "range_ch2": rng_state[1],
            "captures": n_avg,
            "clip_ch1": clip[0],
            "clip_ch2": clip[1],
            "aliased": f > fs_act / 2,
            "dead_ch1": True,
        }
    return noise_only({
        "freq_hz": f,
        "gain_db": gain_db(H),
        "phase_deg": math.degrees(np.angle(H)),
        "vin_pk": vin,
        "vout_pk": vout,
        "fs": fs_act,
        "range_ch1": rng_state[0],
        "range_ch2": rng_state[1],
        "captures": n_avg,
        "clip_ch1": clip[0],
        "clip_ch2": clip[1],
        # above half the sample rate: measured through aliasing (both channels alike, so
        # the ratio holds), but not resolved - a 12-bit sweep is the better measurement
        "aliased": f > fs_act / 2,
    })


def sweep(dev, args):
    freqs = np.geomspace(args.fstart, args.fstop, args.points)
    results = []
    try:                    # from here on: a failing start must not leave the generator on
        if args.fstop > dev.sample_rate_max / 2:             # (review BODE-R1)
            print(f"Warning: above {dev.sample_rate_max / 2:.6g} Hz (half the sample rate at "
                  f"{args.resolution} bit) the points are measured through aliasing; "
                  "use --resolution 12 for high frequencies.")
        rng_state = [dev.set_range(0, 8), dev.set_range(1, 8)]
        f_act = dev.start_generator(freqs[0], args.amplitude)
        for i, f in enumerate(freqs):
            f_act = dev.set_frequency(f)
            # settle: fixed delay plus a few periods (matters at low f)
            time.sleep(args.settle + args.settle_periods / f_act)
            r = measure_point(dev, f_act, args, rng_state)
            results.append(r)
            clip = " CLIPPED" if r["clip_ch1"] or r["clip_ch2"] else ""
            print(f"[{i + 1:3d}/{len(freqs)}] {f_act:12.2f} Hz  "
                  f"{r['gain_db']:8.2f} dB  {r['phase_deg']:8.2f} deg  "
                  f"(Vin {r['vin_pk']:.3f} Vpk, ranges {r['range_ch1']}/{r['range_ch2']} V)"
                  + clip)
    finally:
        if dev.close() is False:            # main() then exits with 1 (R23-12)
            print(f"WARNING: {GENERATOR_STUCK}", file=sys.stderr)

    # unwrap phase across the sweep so it doesn't jump at +-180°
    ph = unwrap_deg([r["phase_deg"] for r in results], [r["freq_hz"] for r in results])
    for r, p in zip(results, ph):
        r["phase_deg"] = float(p)
    return results


def save_csv(results, path, comments=()):
    """Results as CSV; `comments`: rows written first ('# Device', …). The columns are every
    key that occurs in any result, globally in RESULT_KEY_ORDER (then unknown keys in
    first-seen order). A dead input or a failed trigger leaves empty cells, not "nan": the
    point stays in the file as a gap (review FL24-6)."""
    rows = [{k: "" if isinstance(v, float) and not math.isfinite(v) else v
             for k, v in r.items()} for r in results]
    present = {k for r in rows for k in r}
    keys = [k for k in RESULT_KEY_ORDER if k in present]
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(comments)
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def plot(results, path, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = [r["freq_hz"] for r in results]
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    a1.semilogx(f, [r["gain_db"] for r in results], "o-", ms=3)
    a1.set_ylabel("Gain (dB)")
    a1.grid(True, which="both", alpha=0.3)
    a2.semilogx(f, [r["phase_deg"] for r in results], "o-", ms=3, color="C1")
    a2.set_ylabel("Phase (°)")
    a2.set_xlabel("Frequency (Hz)")
    a2.grid(True, which="both", alpha=0.3)
    fig.suptitle("Bode plot – TiePie Handyscope HS3")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
    if show:
        plt.show()


def main():
    # the help draws the wiring with characters that a redirected output (cp1252 on Windows)
    # does not have: a traceback instead of the help (review SH23-3)
    for out in (sys.stdout, sys.stderr):
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fstart", type=float, default=10)
    p.add_argument("--fstop", type=float, default=1e6,
                   help="HS3 AWG goes up to 2 MHz")
    p.add_argument("--points", type=int, default=50)
    p.add_argument("--amplitude", type=float, default=1.0, help="AWG amplitude, V peak")
    p.add_argument("--record-length", type=int, default=10000)
    p.add_argument("--periods", type=float, default=20,
                   help="target number of periods per capture")
    p.add_argument("--settle", type=float, default=0.02, help="fixed settle time, s")
    p.add_argument("--settle-periods", type=float, default=5)
    p.add_argument("--mains", type=float, default=50, help="mains frequency (50 or 60 Hz)")
    p.add_argument("--resolution", type=int, default=12, choices=[12, 14, 16])
    p.add_argument("--out", default="bode")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--simulate", action="store_true",
                   help="use a simulated 10 kHz RC low-pass instead of the HS3")
    args = p.parse_args()

    if args.fstop > 2e6 and not args.simulate:
        sys.exit("The HS3 generator only goes up to 2 MHz.")

    dev = Simulated(resolution=args.resolution) if args.simulate else HS3(args.resolution)
    if args.simulate:
        args.settle = args.settle_periods = 0
    results = sweep(dev, args)
    save_csv(results, args.out + ".csv")
    print(f"Saved {args.out}.csv")
    plot(results, args.out + ".png", show=not args.no_show)
    if generator_stuck():
        sys.exit(1)


if __name__ == "__main__":
    main()
