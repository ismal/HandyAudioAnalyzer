"""
THD vs frequency tab: distortion of both channels across the audio band at one output power, and
the power bandwidth (the largest power at a THD level, per frequency).

Wiring as for the gain test: generator to both amplifier inputs, each output on its load to
CH1 / CH2. The measurement itself is the THD vs power tab's (power_tab.PowerSweepWorker):

  THD at fixed power  for each frequency the generator is re-levelled until the louder channel
                      is within 3 % of the target power (the gain changes with frequency), then
                      THD, THD+N, H2 and H3 of both channels are measured.
  Power bandwidth     for each frequency a power ramp (as on the THD vs power tab) up to the
                      THD level; the power where THD crosses it is interpolated. An output
                      transformer shows as power falling away at low frequencies.

Test frequencies are nudged (by at most 4 %) so that as little mains hum as possible falls
into the sums of their harmonics; where some still does, the point is marked.
"""

import csv
import html
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox,
    QVBoxLayout, QWidget,
)

import theme
from levels import PowerSpin
from dut_info import dut_rows
from hs3_common import Aborted, driver_error, wait
from power_tab import (CHANNEL_CHOICES, EXPANDING, FOLLOW_FRAC, FOLLOW_MIN, LIMIT_AIM,
                       LIMIT_RISE, MAINS_TOP, MAX_STEP,
                       PROBE_VRMS, THD_STOP_ORDER, band_for,
                       check_probe_gain, QUANTITIES, LogAxis, PowerSweepWorker,
                       SimAmp, check_band, check_band_low, dead_channels, finite_max,
                       fmt_pct, fmt_pct_axis, fmt_w, hum_share, mains_bins,
                       no_signal_reason, no_thd_stop, nominal_acquisition,
                       power_at_thd, power_below_start, power_below_thd, over_power,
                       thd_unresolved)
from si_units import fmt_freq, parse_freq
from thd_tab import CH_COLORS, NOMINAL_RATES, Hs3Backend

OWNER = "THD vs frequency"
MODES = ["THD at fixed power", "Power bandwidth"]
THD_LEVELS = (1.0, 3.0, 5.0, 10.0)
LEVEL_TOL = 0.03          # re-level until within 3 % of the target power
LEVEL_TRIES = 4           # corrections at the target (steps held back by MAX_STEP don't count)
LEVEL_STEPS_MAX = 12      # all levelling steps of a frequency (10 mV to 12 V pk takes 6)
# after a step that gave under half the rise asked for (in dB), the next asks at most 2x the
# power, not MAX_STEP**2: a stuck output then shows at a small drive (review FFT10-3)
FOLLOW_STEP = 2.0
LIMIT_FROM = LIMIT_AIM / LIMIT_RISE      # near Max. output power: from this share of it on
REPORT_FREQS = (20.0, 1e3, 20e3)
REF_COLOR = "#7f7f7f"
# the nudge off the mains lines (review DS19-2): lines weighted 1 at 1 and 2 x mains, then
# falling as 1/k (heaters and the transformer's field, then the rectifier's ripple); a
# frequency will do when it lets in 3 % of the strongest line
HUM_WEIGHT = np.minimum(1.0, 2.0 / np.arange(1, MAINS_TOP + 1))
HUM_OK = 0.03
MAX_SHIFT = 0.04          # a test frequency is nudged by at most 4 %
NAN = float("nan")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def mains_clearance(f, mains, n_harm=5):
    """Smallest distance (Hz) between a harmonic n·f (n = 1 … n_harm) and a mains line k·mains."""
    d = float("inf")
    for n in range(1, n_harm + 1):
        x = n * f
        d = min(d, abs(x - round(x / mains) * mains))
    return d


def hum_let_in(f, mains, band=None, n_harm=10):
    """Mains hum that counts as harmonics H2 ... Hn at each test frequency of the array f,
    relative to the strongest line (HUM_WEIGHT): the lines within reach of the harmonics'
    sums at the bin width the sweep will use there (review DS19-2)."""
    df = np.array([fs / n for _, fs, n in (
        nominal_acquisition(g, n_harm, 65536, math.inf if band is None else band)
        for g in f)])
    p = hum_share(mains_bins(f, mains, df, n_harm)) * HUM_WEIGHT ** 2
    return np.sqrt(p.sum(axis=(1, 2)))


def avoid_mains(f, mains, need=2.0, n_harm=5, max_shift=MAX_SHIFT, lo=None, hi=None, hum=None):
    """f, nudged by at most max_shift so that its first harmonics stay `need` Hz away from the
    mains lines and, with hum (a function: hum let in at each of an array of frequencies),
    that at most HUM_OK of the hum falls into its harmonics (only matters below a few
    hundred Hz). The closest frequency that does it, or the best one found. With lo/hi, only
    candidates inside [lo, hi] are used: boundary points are nudged inward, not out of the
    requested range (review FHI6-2)."""
    lo = -math.inf if lo is None else lo
    hi = math.inf if hi is None else hi
    tol = 1e-9 * max(1.0, abs(f))
    if hum is None and mains_clearance(f, mains, n_harm) >= need:
        return f
    cands = [f] + [min(max(g, lo), hi) for k in range(1, 401) for s in (1, -1)
                   for g in [f * (1 + s * max_shift * k / 400)] if lo - tol <= g <= hi + tol]
    dist = [mains_clearance(g, mains, n_harm) for g in cands]
    if max(dist) < need:
        return cands[int(np.argmax(dist))]
    cands = np.array([g for g, d in zip(cands, dist) if d >= need])
    if hum is None:
        return float(cands[0])
    h = hum(cands)
    ok = np.flatnonzero(h <= HUM_OK)
    return float(cands[ok[0] if len(ok) else int(np.argmin(h))])


def freq_grid(f0, f1, ppd, mains, band=None, n_harm=10):
    """Log-even frequencies from f0 to f1, nudged off the mains lines, but never outside
    [f0, f1]; a point whose H3 (H2) lies in the THD+N band is not nudged so far that it
    leaves it (review FHI6-2, DS19-1)."""
    n = max(2, int(round(math.log10(f1 / f0) * ppd)) + 1)
    out = []

    def hum(g):
        return hum_let_in(g, mains, band, n_harm)

    for f in np.geomspace(f0, f1, n):
        hi = f1
        for order in (THD_STOP_ORDER, 2):
            if band is not None and order * f <= band:
                hi = min(hi, band / order)
        # above half the highest mains line looked at (plus the nudge) no harmonic meets one
        near = 2 * f * (1 - MAX_SHIFT) < MAINS_TOP * mains + 100
        out.append(avoid_mains(float(f), mains, lo=f0, hi=hi, hum=hum if near else None))
    return out


def h2_only(p, ch):
    """Only H2 of this point lies in the THD+N band: its THD says nothing about H3 and
    above, where a push-pull amplifier distorts (review DS19-1)."""
    return p.get("n_avail", (0, 0))[ch] == 1


def hum_marked(p, ch):
    """The THD of this point may read high from mains hum in a harmonic (review DS19-2)."""
    return bool(p.get("hum", (False, False))[ch])


def thd_note(p, ch):
    """What to say behind a point's THD: '' for a plain one."""
    notes = ["H2 only"] * h2_only(p, ch) + ["may include hum"] * hum_marked(p, ch)
    return f" ({', '.join(notes)})" if notes else ""


def run_powers(c):
    """(lowest, highest) power a fixed-power run was levelled to: the worker records it
    per point, as Max. output power lowered mid-run lowers the target; before the first
    point, the requested power within Max. output power (review FFT8-2)."""
    rp = getattr(c, "run_powers", None)
    if rp:
        return rp
    p = min(c.power, c.max_power)
    return p, p


def fmt_run_powers(lo, hi, fmt=None):
    """'1 W' or '0.97–1 W'; with fmt (e.g. fmt_w) each end formatted by it."""
    if fmt is not None:
        return fmt(lo) if math.isclose(lo, hi, rel_tol=1e-9) else f"{fmt(lo)}–{fmt(hi)}"
    return f"{lo:g} W" if math.isclose(lo, hi, rel_tol=1e-9) else f"{lo:g}–{hi:g} W"


OVERSHOOT_STOP = 2.0    # × Max. output power at the first look at a frequency: the run ends
BOUND_TOL = 1.1         # a bound this close to the line between two points does not refute it


def bandwidth_edges(points, ch, ref_f=1e3, drop=0.5):
    """Lowest and highest frequency where the power at the THD level is still `drop` (−3 dB)
    of its value at ref_f (interpolated in log-log). Returns (p_ref, f_lo, f_hi); f_lo / f_hi
    None when the power does not fall that far inside the sweep, or the points do not tell
    where (bandwidth_range does)."""
    p_ref, lo, hi = bandwidth_range(points, ch, ref_f, drop)
    return p_ref, lo and lo[0], hi and hi[0]


def bandwidth_range(points, ch, ref_f=1e3, drop=0.5):
    """(p_ref, low edge, high edge), each edge (f, near, far): f interpolated, or None; near:
    the last frequency going out from ref_f that shows the −3 dB power; far: the next one that
    shows less, None when there is none in the sweep. (None, None, None) without p_ref.
    A point whose level was not found is a bound: above the level from the ramp's first point
    on (p["below"]: the power at the level is below that; review DPF-3), or not reached
    (p["above"]: it is above that). f is None too where a bound contradicts the line between
    its neighbours, or where the power at `near` is only known to be more than a bound
    (review R27-08), and p_ref is None where that happens around ref_f (review R26-05)."""
    real = sorted((p["freq"], p["pmax"][ch]) for p in points
                  if p["pmax"][ch] is not None and p["pmax"][ch] > 0)
    if len(real) < 2 or not real[0][0] <= ref_f <= real[-1][0]:
        return None, None, None
    p_ref = 10 ** float(np.interp(math.log10(ref_f), np.log10([p[0] for p in real]),
                                  np.log10([p[1] for p in real])))
    bounds = [(p["freq"], _below(p, ch), None if _below(p, ch) else _above(p, ch))
              for p in points if p["pmax"][ch] is None]

    def refuted(a, b):
        """A bound between the points a and b (frequency, power) contradicts their line."""
        for f, top, least in bounds:
            if min(a[0], b[0]) < f < max(a[0], b[0]):
                k = math.log(f / a[0]) / math.log(b[0] / a[0])
                line = a[1] * (b[1] / a[1]) ** k
                if top and top * BOUND_TOL < line or least and least > line * BOUND_TOL:
                    return True
        return False

    if refuted(max(q for q in real if q[0] <= ref_f), min(q for q in real if q[0] >= ref_f)):
        return None, None, None
    target = p_ref * drop
    # (frequency, highest and lowest power possible at the level)
    seen = sorted([(f, p, p) for f, p in real]
                  + [(f, top or math.inf, least or 0.0) for f, top, least in bounds])

    def edge(out):
        near, exact = (ref_f, p_ref), True      # from the reference itself (review R26-04)
        for f, top, least in out:
            if top < target or top == target and top != least:
                far = f, top
                if not exact or refuted(near, far):
                    return None, near[0], f
                k = math.log(target / near[1]) / math.log(far[1] / near[1])
                return near[0] * (f / near[0]) ** k, near[0], f
            if least >= target:
                near, exact = (f, least), top == least
        return None, near[0], None

    return (p_ref, edge([q for q in seen[::-1] if q[0] < ref_f]),
            edge([q for q in seen if q[0] > ref_f]))


def edge_text(edge, last, upper):
    """A −3 dB frequency for the Result box; last: the sweep's last frequency on that side."""
    f, near, far = edge
    if f is not None:
        return fmt_freq(f)
    if far is not None:
        return f"between {fmt_freq(min(near, far))} and {fmt_freq(max(near, far))}"
    return f"{'&gt;' if upper else '&lt;'} {fmt_freq(near)}" + (
        "" if near == last else " (not known further out)")


def _around(points, ch, f):
    """Whether channel ch has a power at the level on both sides of f."""
    fs = [p["freq"] for p in points if p["pmax"][ch]]
    return len(fs) >= 2 and min(fs) <= f <= max(fs)


def _above(p, ch):
    """Power bandwidth point: the level was not reached -> the highest power at which THD was
    seen to be below it (the power at the level is above it), else None."""
    return (p.get("above") or (None, None))[ch]


def _below(p, ch):
    """Power bandwidth point: THD above the level from the ramp's first point on -> that
    point's power (the power at the level is below it), else None."""
    return (p.get("below") or (None, None))[ch]


MISS_CAUSES = (("an input clipped", "an input clipped"),
               ("output no longer", "the output no longer followed the drive"),
               ("power limit", "power limit"), ("output ", "power limit"), ("generator limit", "generator limit"),
               ("no THD", "no harmonic in the band"), ("load changed", "load changed"))


def miss_cause(p, ch):
    """Why the ramp of Power bandwidth point p ended before channel ch reached the THD
    level, for the Result box. Every such end was put down to the "power or generator
    limit", also one ended by the other channel at Max. THD (3.94 W of 15 W) or by a
    clipped input (review FFT10-2)."""
    r = str(p.get("reason", ""))
    if r.startswith("THD limit"):
        others = [o for o in p["chs"] if o != ch]
        ramp = p.get("ramp") or []
        if others and ramp:
            t = ramp[-1]["thd"]
            hi = max(others, key=lambda o: t[o] if t[o] == t[o] else -1.0)
            if t[hi] == t[hi] and not t[ch] >= t[hi]:
                return f"CH{hi + 1} reached Max. THD first"
        elif others:
            return "the other channel reached Max. THD first"
        return "Max. THD reached"
    for start, text in MISS_CAUSES:
        if r.startswith(start):
            return text
    return "power or generator limit"


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class FreqSweepWorker(PowerSweepWorker):
    """point: dict per frequency. Fixed power: the _measure dict. Power bandwidth: freq and
    pmax[ch] (W at the THD level, None = not reached) plus the ramp's last point."""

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
            if c.mode == 0:
                reason = self._with_overshoot(self._fixed_power(dev, rates))
            else:
                reason = self._power_bandwidth(dev, rates)
            self.status.emit("Stopped" if self._stop else f"Done — {reason}")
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

    def _settle(self, dev, seconds):
        """Wait for settling, lowering the generator at once when the Amplifier tab lowers
        its limit meanwhile (uses this module's wait, which tests patch)."""
        def should_stop():
            self._adopt_gen_limit(dev)
            return self._stopping()
        wait(seconds, should_stop)

    # ---- THD at fixed power
    def _dead_stop(self, p, chs, dead, f, max_p):
        """The end of the run on channels without signal; too much power on the other one is
        said as well, and ends a test sequence as such (review R24-01)."""
        self.safety_stop = over_power(p, chs, max_p)
        return f"⚠ {fmt_freq(f)}: " + "; ".join(
            filter(None, (self.safety_stop, no_signal_reason(dead))))

    _overshoot = None              # (power, frequency, Max. output power) of the highest one

    def _with_overshoot(self, reason):
        """The end of the run with the highest power that a gain peak gave at half the level
        of the frequency before, until the level was lowered: nothing said so (R27-04)."""
        if self._overshoot is None or reason == self.safety_stop:
            return reason
        pw, f, max_p = self._overshoot
        return ("" if reason.startswith("⚠") else "⚠ ") + (
            f"{reason}; {fmt_w(pw)} for a moment at {fmt_freq(f)}, where the gain is higher "
            f"(max. output power {fmt_w(max_p)})")

    def _limit_reason(self, p, f):
        """Stop reason when a measured point lies above the Amplifier tab's current limits
        (a limit lowered meanwhile), '' when it is within them."""
        c = self.cfg
        chs = list(c.channels)
        pw = max(p["power"][ch] for ch in chs)
        if pw > c.max_power * 1.05:
            return (f"{fmt_freq(f)}: output {fmt_w(pw)} above the max. output power "
                    f"{fmt_w(c.max_power)} (Amplifier tab)")
        if finite_max(p["thd"][ch] for ch in chs) > c.max_thd:
            return (f"{fmt_freq(f)}: THD above the {c.max_thd:g} % limit (Amplifier tab): "
                    "lower the power")
        return ""

    def _fixed_power(self, dev, rates):
        c = self.cfg
        chs = list(c.channels)
        gain = self._gain = None
        off = 0                                         # points still off the set power
        n_follow = 0                    # points where the output no longer followed (FFT10-3)
        gen_limited_any = False
        vin = PROBE_VRMS
        rng = [dev.set_range(0.8, ch) for ch in chs]   # kept from frequency to frequency
        # last point whose power/THD limits are checked (review FFT7-1): the internal
        # gain probe and half-level capture are left out, so a very low Max. output power
        # lets levelling continue downwards from the probe instead of aborting with no point
        last_p = None
        for i, f in enumerate(c.freqs):
            if self._stop:
                return "stopped"
            self._adopt_gen_limit(dev)
            if self._load_error:
                return self._load_error
            if last_p is not None:
                why = self._limit_reason(last_p, last_p["freq"])
                if why:
                    return why
            fs = self._acquisition(dev, rates, f)
            settle = 0.3 + 5.0 / f
            prelevel = None                    # first levelling step, from measured power
            if gain is None:                           # first frequency: small level, gain
                lim = self._adopt_gen_limit(dev)
                vin = self._probe_vin(lim)
                f_act, vin = self._start_drive(dev, f, vin)
                self._settle(dev, settle)
                if self._load_error:
                    return self._load_error
                self._label = (i, "gain at a small level")
                p, why = self._measure_probe(dev, f_act, fs, rng, vin, settle)
                if why:
                    return why
                lim = getattr(c, "gen_limit", math.inf)
                # p["vin"] is the drive the captures were really taken at; never relabel
                # them with a limit lowered after the capture (review LIM6-4)
                vin = p["vin"]
                # one channel far below the other: no signal there; its noise read as THD
                # 200 % and the run ended "lower the power" (review FFT9-2). '⚠': without
                # it the sequence recorded the step as a clean "done" (review FFT10-1)
                dead = dead_channels(p, chs)
                if dead:
                    return f"⚠ {fmt_freq(f_act)}: {no_signal_reason(dead)}"
                gain = max(p["v1"][ch] for ch in chs) / vin
                check_probe_gain(gain)
                self._gain = gain
            else:
                # the gain at the new frequency may be higher (a peak, a resonance): level
                # down to half first (at most ¼ of the power at the same gain), then measure
                lim = self._adopt_gen_limit(dev)
                if self._load_error:
                    return self._load_error
                # … nor above the last level where that lies below the 10 mV probe: a very low
                # Max. output power (review R24-02)
                vin = min(max(vin / 2, min(PROBE_VRMS, vin)), lim / math.sqrt(2))
                max_p = c.max_power                 # the limit this step is driven under
                vin = self._set_drive(dev, vin)
                f_act = self._set_freq(dev, f)
                self._settle(dev, settle)
                if self._load_error:
                    return self._load_error
                vin = self._drive_vin(dev, vin)
                self._label = (i, "gain at half the level")
                p = self._measure(dev, f_act, fs, rng, vin)
                lim = self._adopt_gen_limit(dev)
                if self._load_error:
                    return self._load_error
                vin = p["vin"]
                # no signal on a channel: far below the other one or below what this drive
                # gives at the last gain (both outputs dead read as THD 180 %, "lower the
                # power"); the point is not plotted and the run ends (review FFT9-2)
                dead = dead_channels(p, chs, gain * vin)
                if dead:
                    return self._dead_stop(p, chs, dead, f_act, c.max_power)    # (FFT10-1)
                # a gain peak: this level may be above Max. output power already. The run goes
                # on from a lower one and says so at its end; far above it, it ends here
                # (review R27-04)
                pw0, max_p = finite_max(p["power"][ch] for ch in chs), max(max_p, c.max_power)
                if pw0 > max_p * 1.05 and (self._overshoot is None
                                           or pw0 > self._overshoot[0]):
                    self._overshoot = pw0, f_act, max_p
                if pw0 > max_p * OVERSHOOT_STOP:
                    self.safety_stop = (
                        f"{fmt_freq(f_act)}: output {fmt_w(pw0)} above the max. output power "
                        f"{fmt_w(max_p)} (Amplifier tab) at half the level of the frequency "
                        "before: the gain rises steeply here")
                    return self.safety_stop
                g = max(p["v1"][ch] for ch in chs) / vin
                if g > 0:
                    gain = g
                    self._gain = gain
                # The measured power of this half-level capture sets the first levelling
                # step. The gain read from it can be wrong after a gain step (a clipped
                # capture compresses it, or no fundamental is found and the old gain is
                # used), and the capture itself may already be over the target or a limit:
                # from an over-driven one never step up (review FHI4-2).
                target_p = min(c.power, c.max_power)
                pw0 = finite_max(p["power"][ch] for ch in chs)
                if pw0 > 0 and math.isfinite(pw0) and target_p > 0:
                    over = (any(p["clip"]) or pw0 > c.max_power * 1.05
                            or any(t == t and t > c.max_thd for t in p["thd"])
                            or pw0 > target_p * (1 + LEVEL_TOL))
                    step = math.sqrt(target_p / pw0)
                    # may be below the 10 mV probe level: a very low Max. output power
                    # needs levelling downwards from the probe (review FFT7-1 follow-up)
                    prelevel = vin * min(step, MAX_STEP if not over else 1.0)
            # drive and power of the capture before: does the output still follow the drive?
            # An output stage or limiter at its end with THD still low was levelled on and
            # each frequency started higher, up to the generator limit (12 V pk for a flat
            # 2 W; review FFT10-3, as FFT9-5 on the power ramp). Levelling ends there, the
            # point is off target, and the next frequency starts from follow_vin, the last
            # drive that still raised the output
            prev_vin, prev_power = vin, finite_max(p["power"][ch] for ch in chs)
            stuck, no_follow, follow_vin = 0, False, vin
            slow = False                        # last step compressed: small next step
            limited = False
            tries = 0
            expanding = False                   # the gain rose over the last step
            for _step in range(LEVEL_STEPS_MAX):
                was_pk = self._applied_pk
                lim = self._adopt_gen_limit(dev)
                if self._load_error:
                    return self._load_error
                if self._applied_pk < was_pk:
                    # lowered at once to a new limit (generator or Max. output power)
                    vin = self._applied_pk / math.sqrt(2)
                # a limit lowered meanwhile: don't drive deeper past one the last point
                # already exceeded (review FFT7-1, as PowerSweepWorker._sweep)
                if last_p is not None:
                    why = self._limit_reason(last_p, last_p["freq"])
                    if why:
                        return why
                g0 = self._gen_clamps
                target_p = min(c.power, c.max_power)
                if target_p <= 0:
                    return f"power limit {fmt_w(c.max_power)} reached"
                want = math.sqrt((min(target_p, LIMIT_AIM * c.max_power) if expanding
                                  else target_p) * c.load) / gain
                if _step == 0 and prelevel is not None:
                    vin = prelevel
                else:
                    # past a step that gave under half the rise asked for, ask at most
                    # FOLLOW_STEP x the power: x16 steps took a stuck 2 W output from 0.8 to
                    # 6 V pk and to the 12 V pk generator limit before two of them had shown
                    # it (review FFT10-3)
                    vin = min(want, vin * (math.sqrt(FOLLOW_STEP) if slow else MAX_STEP))
                # near Max. output power at most LIMIT_RISE x the power a step, as the power
                # ramp: a gain that rises with level (cold bias) went from a quarter of it to
                # 5 to 20 % above it in one, a safety stop (review DS23-8)
                if prev_power > 0 and math.isfinite(prev_power) and prev_vin > 0:
                    top = max(LIMIT_FROM * c.max_power, LIMIT_RISE * prev_power)
                    vin = min(vin, prev_vin * math.sqrt(top / prev_power))
                held = vin < want * 0.999          # held back by MAX_STEP: a step on the way
                limited = vin * math.sqrt(2) > lim * (1 + 1e-9)
                if limited:
                    vin = lim / math.sqrt(2)
                needed_vin = vin
                vin = self._set_drive(dev, vin)
                if self._load_error:
                    return self._load_error
                if vin < needed_vin * (1 - 1e-9):
                    # the limit was lowered just before applying
                    if (needed_vin * math.sqrt(2) > getattr(c, "gen_limit", math.inf)
                            * (1 + 1e-9) or self._gen_clamps > g0):
                        limited = True
                self._settle(dev, settle)
                if self._load_error:
                    return self._load_error
                lim = self._adopt_gen_limit(dev)
                applied_vin = (self._applied_pk / math.sqrt(2)
                               if self._applied_pk > 0 else vin)
                if applied_vin < vin * (1 - 1e-9):
                    # lowered while settling (to the generator limit or to Max. output
                    # power): the generator is at the new drive now (review FFT7-2)
                    vin = applied_vin
                    if self._gen_clamps > g0:
                        limited = True
                target_p = min(c.power, c.max_power)
                if target_p <= 0:
                    return f"power limit {fmt_w(c.max_power)} reached"
                self._label = (i, f"levelling to {fmt_w(target_p)}, step {_step + 1}")
                max_p = c.max_power                 # the limit this step is driven under
                p = self._measure(dev, f_act, fs, rng, vin)
                lim = self._adopt_gen_limit(dev)
                if self._load_error:
                    return self._load_error
                if p["vin"] * math.sqrt(2) > lim * (1 + 1e-9):
                    # lowered after the captures finished: keep the drive the point was
                    # measured at (p["vin"]) and end as generator-limited (review LIM6-4)
                    limited = True
                elif self._gen_clamps > g0:
                    limited = True              # lowered during the capture (restarted)
                vin = p["vin"]
                dead = dead_channels(p, chs, gain * vin)      # (review FFT9-2)
                if dead:
                    return self._dead_stop(p, chs, dead, f_act, max(max_p, c.max_power))
                pw = max(p["power"][ch] for ch in chs)
                target_p = min(c.power, c.max_power)
                if target_p <= 0:
                    return f"power limit {fmt_w(c.max_power)} reached"
                g = max(p["v1"][ch] for ch in chs) / vin
                if g > 0:
                    gain = g
                    self._gain = gain
                last_p = p
                # a step that asked FOLLOW_MIN x the power or more and gave under FOLLOW_FRAC
                # of that rise in dB did not follow; two in a row end the levelling (FFT10-3)
                asked = (vin / prev_vin) ** 2 if prev_vin > 0 else 1.0
                slow = False
                if (asked >= FOLLOW_MIN and prev_power > 0 and math.isfinite(prev_power)
                        and math.isfinite(pw)):
                    stuck = 0 if pw / prev_power >= asked ** FOLLOW_FRAC else stuck + 1
                    slow = pw / prev_power < asked ** 0.5           # (review FFT10-3)
                    expanding = pw / prev_power > asked ** (1 + EXPANDING)
                if not stuck:
                    follow_vin = vin
                prev_vin, prev_power = vin, pw
                if abs(pw / target_p - 1) <= LEVEL_TOL or any(p["clip"]):
                    break
                if pw > c.max_power * 1.05:
                    break
                # past Max. THD on the way to the set power: stop here, as the power ramp
                # does at every step. Levelling on played up to 4 more steps ever deeper
                # into clipping (15.8 % -> 32 % at 20 Hz; review DPF3-2). The THD check
                # after the loop then ends the sweep
                if finite_max(p["thd"][ch] for ch in chs) > c.max_thd:
                    break
                # once the output did not follow at a frequency, one such step is enough at
                # the next ones: two more doubled the drive at each of them again. Checked
                # before the generator limit: a confirming step clamped there was labelled
                # 'generator limit' only, and the next frequency needed two more (FFT10-3)
                if stuck >= (1 if n_follow else 2):
                    no_follow = True
                    break
                if limited:
                    break
                # only real tries at the target count: from the 10 mV probe the steps held
                # back by MAX_STEP used up all tries, and the first frequency of a high
                # power ended 12-18 % low (review DPF-4)
                if not held:
                    tries += 1
                    if tries >= LEVEL_TRIES:
                        break
            target_p = min(c.power, c.max_power)
            p["target"] = target_p
            p["gen_limited"] = limited
            p["power_ratio"] = pw / target_p if target_p > 0 else float("inf")
            p["off_target"] = (not limited and target_p > 0
                               and abs(pw / target_p - 1) > LEVEL_TOL)
            p["no_follow"] = no_follow          # levelling ended there (review FFT10-3)
            off += p["off_target"]
            n_follow += no_follow
            gen_limited_any = gen_limited_any or limited
            # the powers the points were really levelled to: Max. output power lowered
            # mid-run changes the target, and the tab's CSV header, reference label and
            # mismatch check must show that, not the requested power (review FFT8-2)
            lo, hi = getattr(c, "run_powers", None) or (target_p, target_p)
            c.run_powers = (min(lo, target_p), max(hi, target_p))
            self.point.emit(p)
            last_p = p
            vin = min(vin, follow_vin)          # the next frequency starts from it (FFT10-3)
            if limited and self._limit_lowered:
                return (f"⚠ {fmt_freq(f_act)}: generator limit {c.gen_limit:g} V pk "
                        "reached")
            if pw > c.max_power * 1.05:
                self.safety_stop = (f"{fmt_freq(f_act)}: output {fmt_w(pw)} above the max. "
                                    f"output power {fmt_w(c.max_power)} (Amplifier tab)")
                return self.safety_stop
            if any(p["clip"]):
                return f"{fmt_freq(f_act)}: an input clipped"
            if finite_max(p["thd"][ch] for ch in chs) > c.max_thd:
                return (f"{fmt_freq(f_act)}: THD above the {c.max_thd:g} % limit (Amplifier "
                        "tab): lower the power")
        # the powers the points were levelled to, as the CSV header and the reference key:
        # the last target alone hid a part of the run at another power (review FFT9-4)
        msg = f"{len(c.freqs)} frequencies at {fmt_run_powers(*run_powers(c), fmt=fmt_w)}"
        notes = []
        if off:
            notes.append(f"{off} of them more than {100 * LEVEL_TOL:g} % off it")
        if n_follow:
            notes.append(f"output no longer followed the drive at {n_follow} of them")  # FFT10-3
        if gen_limited_any:
            notes.append(f"generator limit {c.gen_limit:g} V pk reached")
        if notes:
            msg = f"⚠ {msg}, " + ", ".join(notes)
        return msg

    _label = None                  # (index, step) of the measurement in hand: status line

    def _measure(self, dev, f, fs, rng, vin):
        """One status line when a measurement starts and one when it is done: at 20 Hz it
        takes 10-20 s (2 s captures for the range and the averages), and the first
        frequency also needs a gain measurement and a few levelling steps before its
        point is plotted. Without them the status stood still for a minute or more."""
        c = self.cfg
        chs = list(c.channels)
        where = fmt_freq(f)
        if self._label is not None:
            i, what = self._label
            where = f"{where} ({i + 1} of {len(c.freqs)}), {what}"
        self.status.emit(f"{where}: measuring…")
        p = super()._measure(dev, f, fs, rng, vin)
        if p is not None:
            # no harmonic inside the band: no THD. Harmonics all under the noise still give
            # a THD, as an upper limit (thd_limit); the plotted harmonics are NaN then, so
            # they can't tell the two apart (review DPF-2)
            for ch in p["chs"]:
                if not p["n_avail"][ch]:
                    p["thd"][ch] = float("nan")
            # '–' / '< x' as the table: "THD nan %" at every step at 12 kHz (FFT10-4)
            self.status.emit(f"{where}: " + ", ".join(
                f"CH{ch + 1} {fmt_w(p['power'][ch])} THD "
                f"{fmt_pct(p['thd'][ch], p['thd_limit'][ch])}{thd_note(p, ch)}" for ch in chs))
        return p

    # ---- power bandwidth
    def _thd_done(self, p, chs):
        """The ramp of a frequency ends when every channel is past the THD level, or one is
        past Max. THD of the Amplifier tab. Channels without a THD (no harmonic in the band)
        are left out; with no THD at all the ramp ends too, or it went on to Max. power
        with nothing to stop it (review DPF3-1). Returns the reason, '' to go on."""
        c = self.cfg
        thd = [t for t in (p["thd"][ch] for ch in chs) if t == t]
        if not thd:
            return no_thd_stop(p, chs)
        if max(thd) > c.max_thd:
            return f"THD limit {c.max_thd:g} % reached" + self._only_bound(p, chs)
        # an upper limit above the level does not show that the level is reached: noise alone
        # ended the ramp at its first step (review R24-06)
        lim = p.get("thd_limit", (False, False))
        if min(thd) > c.level and not any(lim[ch] for ch in chs if p["thd"][ch] > c.level):
            return f"THD level {c.level:g} % reached"
        return ""

    def _on_step(self, p):
        self._ramp.append(p)                       # levelling steps too: real measurements
        # the highest THD, '–' when no channel has one, not "THD nan %" (review FFT10-4)
        lims = p.get("thd_limit", [False, False])
        thd, lim = max(((p["thd"][ch], lims[ch]) for ch in p["chs"]
                        if p["thd"][ch] == p["thd"][ch]), default=(NAN, False))
        self.status.emit(f"{fmt_freq(p['freq'])}: {fmt_w(max(p['power'][ch] for ch in p['chs']))}"
                         f", THD {fmt_pct(thd, lim)}")

    def _power_bandwidth(self, dev, rates):
        c = self.cfg
        chs = list(c.channels)
        reasons = []
        warns = []
        for i, f in enumerate(c.freqs):
            if self._stop:
                return "stopped"
            self._ramp = []
            reason = self._sweep(dev, rates, 0 if i == 0 else 1, f)
            pmax, below = [None, None], [None, None]
            for ch in chs:
                pmax[ch] = power_at_thd(self._ramp, ch, c.level)
                if pmax[ch] is None:
                    # above the level at every point: the power at the level is below the
                    # lowest one measured, not "not reached" (review DPF-3)
                    below[ch] = power_below_start(self._ramp, ch, c.level)
            last = self._ramp[-1] if self._ramp else None
            # no_signal: the channels without signal that ended the ramp; finite_max: a
            # step that lost such a channel holds NaN for it (review FFT9-2). above: the
            # highest power that shows a THD below the level, where it was not reached: a
            # clipped record or an upper limit above the level shows none (review R25-04)
            self.point.emit(dict(freq=last["freq"] if last else f, pmax=pmax, below=below,
                                 noise=[ch in chs and thd_unresolved(self._ramp, ch, c.level)
                                        for ch in (0, 1)],
                                 chs=chs, reason=reason, ramp=self._ramp,
                                 no_signal=list(self.dead_chs),
                                 above=[power_below_thd(self._ramp, ch, c.level)
                                        if ch in chs and pmax[ch] is None else None
                                        for ch in (0, 1)],
                                 reached=[finite_max((q["power"][ch] for q in self._ramp),
                                                     default=0)
                                          if ch in chs else None for ch in (0, 1)]))
            reasons.append(reason)
            if reason.startswith("load changed"):
                return f"⚠ {reason}"
            if self.safety_stop or (self._limit_lowered
                                    and reason.startswith("generator limit")):
                return f"⚠ {fmt_freq(f)}: {reason}"
            # a ramp stopped by a limit warns in the final status too, also when the limit
            # was already in force at Start (review FFT7-3), and so does one stopped by a
            # channel without signal or an output that no longer follows (FFT9-2, FFT9-5),
            # or by a clipped input: that one ended in a plain "Done" (FFT10-2)
            if reason.startswith(("generator limit", "power limit", "THD limit", "No signal",
                                  "output no longer", "an input clipped")):
                warns.append(f"{fmt_freq(f)}: {reason}")
        if warns:
            return f"⚠ {len(c.freqs)} frequencies, " + "; ".join(warns)
        return f"{len(c.freqs)} frequencies"


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class FreqTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None
        self.worker = None
        self._holding = False
        self._run = 0
        self.points = []
        self.mode_of_points = 0
        self.reference = None             # (mode, points) kept for comparison
        self.ref_settings = None          # settings the reference was measured with
        self.open_timeout = 15.0
        self.cfg = None

        # ---- settings ----
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "THD at fixed power: THD, THD+N, H2 and H3 of both channels across the band, each\n"
            "frequency re-levelled to the same output power.\n"
            "Power bandwidth: per frequency the power where THD reaches the chosen level; the\n"
            "output transformer shows at both ends.")
        self.fstart = QLineEdit("20")
        self.fstop = QLineEdit("20k")
        for w in (self.fstart, self.fstop):
            w.setToolTip("Hz, e.g. 20, 1k, 20k (10 Hz … 40 kHz)")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 20)
        self.ppd.setValue(6)
        self.ppd.setToolTip("Frequencies per decade (log-even, nudged off the mains lines)")
        self.power = PowerSpin()
        self.power.setRange(0.001, 100)
        self.power.setDecimals(3)
        self.power.setValue(1.0)
        self.power.setSuffix(" W")
        self.power.setToolTip("THD at fixed power: the output power of the louder channel at\n"
                              "every frequency.")
        self.level = QComboBox()
        for v in THD_LEVELS:
            self.level.addItem(f"{v:g} %", v)
        self.level.setToolTip("Power bandwidth: the THD level that defines the maximum power.\n"
                              "Never above Max. THD of the Amplifier tab.")
        self.p_start = PowerSpin()
        self.p_start.setRange(0.001, 10)
        self.p_start.setDecimals(3)
        self.p_start.setValue(0.1)
        self.p_start.setSuffix(" W")
        self.p_start.setToolTip("Power bandwidth: each frequency's ramp starts here.")
        self.pppd = QSpinBox()
        self.pppd.setRange(3, 20)
        self.pppd.setValue(8)
        self.pppd.setToolTip("Power bandwidth: power steps per decade of the ramp.")
        self.channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            self.channel.addItem(name, chs)
        self.n_harm = QSpinBox()
        self.n_harm.setRange(3, 20)
        self.n_harm.setValue(10)
        self.n_harm.setToolTip("Harmonics included in THD (H2 … Hn). Above ~2 kHz the high ones\n"
                               "fall outside the band and are left out.")
        self.n_avg = QSpinBox()
        self.n_avg.setRange(1, 16)
        self.n_avg.setValue(2)
        self.bandwidth = QLineEdit("80k")
        self.bandwidth.setToolTip(
            "Upper band edge for THD and THD+N (Hz). 80 kHz, so that at high\n"
            "test frequencies the harmonics above 20 kHz still count: H3 up\n"
            "to a test frequency of a third of it. Power bandwidth needs H3\n"
            "at every frequency (40 kHz: 120k); at fixed power, points with\n"
            "H2 only are marked, and above half of it there is no THD.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Mode", self.mode)
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Frequencies / decade", self.ppd)
        self._row_power = ("Output power", self.power)
        form.addRow(*self._row_power)
        form.addRow("THD level", self.level)
        form.addRow("Ramp start power", self.p_start)
        form.addRow("Ramp steps / decade", self.pppd)
        form.addRow("Channels", self.channel)
        form.addRow("Harmonics", self.n_harm)
        form.addRow("Averages", self.n_avg)
        form.addRow("THD+N band high", self.bandwidth)
        form.addRow(self.simulate)
        self.form = form
        box = QGroupBox("Sweep")
        box.setLayout(form)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.level.currentIndexChanged.connect(self._mode_changed)     # empty plot's title

        self.limits = QLabel()
        self.limits.setWordWrap(True)

        self.show_q = {}
        row = QHBoxLayout()
        for key, name, _ in QUANTITIES:
            cb = QCheckBox(name)
            cb.setChecked(key in ("thd", "h2", "h3"))
            cb.toggled.connect(self._redraw)
            self.show_q[key] = cb
            row.addWidget(cb)
        self.show_box = QGroupBox("Show")
        self.show_box.setLayout(row)

        self.start_btn = QPushButton("Start sweep")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.ref_btn = QPushButton("Keep as reference")
        self.ref_btn.setEnabled(False)
        self.ref_btn.setToolTip("Keep this sweep on the plot (grey, dashed) to compare the next\n"
                                "one with, e.g. after changing tubes. Click again to clear.")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.export_btn.clicked.connect(self.export_csv)
        self.ref_btn.clicked.connect(self._toggle_reference)
        r1 = QHBoxLayout()
        r1.addWidget(self.start_btn)
        r1.addWidget(self.stop_btn)
        r2 = QHBoxLayout()
        r2.addWidget(self.export_btn)
        r2.addWidget(self.ref_btn)
        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.acq_label = QLabel("")
        self.acq_label.setWordWrap(True)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        sum_box = QGroupBox("Result")
        QVBoxLayout(sum_box).addWidget(self.summary)
        wiring = QLabel("<b>Wiring</b>: generator to both amplifier inputs (T-piece); each "
                        "output on its load to CH1 / CH2 — as for the gain test.")
        wiring.setWordWrap(True)

        left = QVBoxLayout()
        for w in (wiring, box, self.limits, self.show_box):
            left.addWidget(w)
        left.addLayout(r1)
        left.addLayout(r2)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(self.acq_label)
        left.addWidget(sum_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        theme.fit_column(scroll)

        # ---- plot ----
        self.left_axis = LogAxis("left", fmt_pct_axis)
        self.plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq),
                                             "left": self.left_axis})
        self.plot.setLogMode(x=True, y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.getAxis("left").setWidth(70)
        self.plot.setLabel("bottom", "Frequency")
        self.curves = []
        self.cursor = QLabel(" ")
        self.cursor.setStyleSheet("font-family: Consolas, monospace;")
        self.plot.scene().sigMouseMoved.connect(self._on_mouse)
        self.key = QLabel(" ")
        self.key.setTextFormat(Qt.RichText)
        self._key_text, self._hovering = " ", False
        right = QVBoxLayout()
        right.addWidget(self.plot, 1)
        right.addWidget(self.key)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self._mode_changed()
        self.update_from_setup()
        for w in (self.fstart, self.fstop):
            w.editingFinished.connect(self._fit_empty)
        self._fit_empty()
        self._redraw()                          # axis title and key before a sweep

    # ------------------------------------------------------------------ setup
    def _limits(self):
        s = self.setup
        if s is None:
            return 8.0, 15.0, 10.0, 12.0, 50.0
        return s.load_ohm(), s.max_power_w(), s.max_thd_pct(), s.gen_limit_vpk(), s.mains_hz()

    def update_from_setup(self):
        load, max_p, max_thd, gen_lim, _ = self._limits()
        self.power.setMaximum(max(0.001, max_p))
        self.limits.setText(f"<span style='color:#666666'>Amplifier tab: load {load:g} Ω · max. "
                            f"{max_p:g} W · max. THD {max_thd:g} % · generator ≤ {gen_lim:g} V pk"
                            "</span>")
        if self.setup is not None:
            self._push_limits(load=load, max_power=max_p, max_thd=max_thd, gen_limit=gen_lim)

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

    def _fit_empty(self, f0=None, f1=None):
        """Without measured points, show the sweep's frequencies (the default view of an
        empty log plot is 1 ... 10 Hz) and a usual range of THD or power. A sweep keeps
        the frequency range; the y range follows the data from its first point on."""
        if f0 is None:
            if self.points or self.is_running():
                return
            try:
                f0, f1 = parse_freq(self.fstart.text()), parse_freq(self.fstop.text())
            except ValueError:
                return
            if not 0 < f0 < f1:
                return
        self.plot.setXRange(math.log10(f0), math.log10(f1), padding=0.03)
        if self.mode.currentIndex() == 0:
            self.plot.setYRange(math.log10(0.01), math.log10(10), padding=0.03)
        else:
            self.plot.setYRange(math.log10(0.01), math.log10(max(0.1, self._limits()[1] * 2)),
                                padding=0.03)

    def _mode_changed(self, *_):
        fixed = self.mode.currentIndex() == 0
        for w, on in ((self.power, fixed), (self.level, not fixed), (self.p_start, not fixed),
                      (self.pppd, not fixed)):
            w.setVisible(on)
            self.form.labelForField(w).setVisible(on)
        self.show_box.setVisible(fixed)
        if hasattr(self, "plot"):
            if not self.points and not self.is_running():
                # the axis title and tick format follow mode_of_points: without points it
                # follows the combo, or Power bandwidth showed a W range as "Distortion"
                # with % ticks (review DPF3-6)
                self.mode_of_points = self.mode.currentIndex()
                self._redraw()
            self._fit_empty()

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        load, max_p, max_thd, gen_lim, mains = self._limits()
        try:
            f0, f1 = parse_freq(self.fstart.text()), parse_freq(self.fstop.text())
            if not 10 <= f0 < f1 <= 40e3:
                raise ValueError("Need 10 Hz ≤ start < stop ≤ 40 kHz.")
            bw = parse_freq(self.bandwidth.text())
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        mode = self.mode.currentIndex()
        level = self.level.currentData()
        if mode == 1 and level > max_thd:
            QMessageBox.warning(self, "Invalid settings", f"The THD level {level:g} % is above "
                                f"Max. THD ({max_thd:g} %) on the Amplifier tab.")
            return
        if mode == 1 and self.p_start.value() >= max_p:
            QMessageBox.warning(self, "Invalid settings", "The ramp start power is above the "
                                "power limit (Amplifier tab).")
            return
        freqs = freq_grid(f0, f1, self.ppd.value(), mains, band=bw, n_harm=self.n_harm.value())
        if mode == 1:
            # power bandwidth ramps the power up until THD reaches the level: without H3 in
            # the band a push-pull amplifier's clipping does not show, and nothing stops the
            # ramp (review DPF3-1, DS19-1). At fixed power the set power bounds the drive;
            # there such points are marked "H2 only", or have no THD
            try:
                check_band(freqs, bw)
            except ValueError as e:
                QMessageBox.warning(self, "Invalid settings", str(e))
                return
        try:
            check_band_low(freqs, bw, n_harm=self.n_harm.value(), record_length=65536,
                           rates=NOMINAL_RATES)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        self._run += 1
        cfg = SimpleNamespace(
            run=self._run, mode=mode, freqs=freqs,
            channels=list(self.channel.currentData()), power=min(self.power.value(), max_p),
            level=level, p_start=self.p_start.value(), ppd=self.pppd.value(),
            n_harm=self.n_harm.value(), n_avg=self.n_avg.value(), bandwidth=bw,
            record_length=65536, load=load, max_power=max_p, max_thd=max_thd,
            gen_limit=gen_lim, mains=mains, simulate=self.simulate.isChecked(),
            open_timeout=self.open_timeout)
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.cfg = cfg
        self.points = []
        self.mode_of_points = mode
        # no acquisition line or Export / reference of the previous sweep during this run
        # (review FFT7-5)
        self.acq_label.setText("")
        self.export_btn.setEnabled(False)
        self.ref_btn.setEnabled(False)
        self.progress.setRange(0, len(cfg.freqs))
        self.progress.setValue(0)
        self.progress.setFormat("%v of %m frequencies")
        self._redraw()
        self._fit_empty(cfg.freqs[0], cfg.freqs[-1])
        self.worker = FreqSweepWorker(cfg)
        self.worker.point.connect(lambda p, r=cfg.run: self._on_point(r, p))
        self.worker.status.connect(self.status.setText)
        self.worker.info.connect(self.acq_label.setText)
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
        for w in (self.mode, self.fstart, self.fstop, self.ppd, self.power, self.level,
                  self.p_start, self.pppd, self.channel, self.n_harm, self.n_avg,
                  self.bandwidth, self.simulate):
            w.setEnabled(not running)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "THD vs frequency sweep failed", msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        self.export_btn.setEnabled(bool(self.points))
        self.ref_btn.setEnabled(bool(self.points) or self.reference is not None)
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")

    # ------------------------------------------------------------------ results
    def _on_point(self, run, p):
        if run != self._run:
            return
        self.points.append(p)
        self.progress.setValue(len(self.points))
        self._redraw()
        if len(self.points) == 1:                      # the y range from the data on
            self.plot.enableAutoRange(axis="y")

    def _toggle_reference(self):
        if self.reference is not None:
            self.reference = None
            self.ref_settings = None
            self.ref_btn.setText("Keep as reference")
        elif self.points:
            self.reference = (self.mode_of_points, list(self.points))
            self.ref_settings = self._settings_snapshot()
            self.ref_btn.setText("Clear reference")
        self.ref_btn.setEnabled(bool(self.points) or self.reference is not None)
        self._redraw()

    def _settings_snapshot(self):
        """The settings a kept reference was measured with (review FHI4-7)."""
        c = self.cfg
        if c is None:
            return None
        lo, hi = run_powers(c)
        s = dict(mode=c.mode, power=lo, level=c.level, n_harm=c.n_harm,
                 n_avg=c.n_avg, bandwidth=c.bandwidth, load=getattr(c, "load", None))
        if not math.isclose(lo, hi, rel_tol=1e-9):
            s["power_hi"] = hi                  # Max. output power changed mid-run
        return s

    def _reference_text(self):
        s = self.ref_settings
        if not s:
            return "reference"
        head = (fmt_run_powers(s["power"], s.get("power_hi", s["power"]))
                if s["mode"] == 0 else f"THD {s['level']:g} %")
        if s.get("load"):                       # named, not a mismatch: 4 Ω against 8 Ω at
            head += f" into {s['load']:g} Ω"    # the same power is a comparison (DS23-3)
        return (f"reference ({head}, H2–H{s['n_harm']}, {s['n_avg']} avg, "
                f"band {fmt_freq(s['bandwidth'])})")

    def _reference_mismatch(self):
        """True when the current run's settings differ from the reference's."""
        s, c = self.ref_settings, self.cfg
        if not s or c is None or self.reference is None:
            return False
        keys = ("n_harm", "n_avg", "bandwidth") + (() if s["mode"] == 0 else ("level",))
        if any(getattr(c, k) != s[k] for k in keys):
            return True
        if s["mode"] == 0:
            # the powers really run at, not the requested one (review FFT8-2)
            ref = (s["power"], s.get("power_hi", s["power"]))
            return any(not math.isclose(a, b, rel_tol=1e-9)
                       for a, b in zip(run_powers(c), ref))
        return False

    def _series(self, mode, points):
        """[(ch, key, xs, ys, lims, h2)] for the plot; lims: THD point is an upper limit; h2:
        only H2 of it is in the band."""
        out = []
        chs = sorted({ch for p in points for ch in p["chs"]})
        for ch in chs:
            if mode == 0:
                for key, _, _ in QUANTITIES:
                    if not self.show_q[key].isChecked():
                        continue
                    xs, ys, lims, h2 = [], [], [], []
                    for p in points:
                        v = (p[key][ch] if key in ("thd", "thdn")
                             else p["h"][ch].get(int(key[1])))
                        if v is not None and np.isfinite(v) and v > 0:
                            xs.append(p["freq"])
                            ys.append(v)
                            lims.append(key == "thd" and bool(p.get("thd_limit", [0, 0])[ch]))
                            h2.append(key == "thd" and h2_only(p, ch))
                    out.append((ch, key, xs, ys, lims, h2))
            else:
                pts = [(p["freq"], p["pmax"][ch]) for p in points if p["pmax"][ch]]
                out.append((ch, "pmax", [a for a, _ in pts], [b for _, b in pts],
                            [False] * len(pts), [False] * len(pts)))
        return out

    def _redraw(self, *_):
        for c in self.curves:
            self.plot.removeItem(c)
        self.curves = []
        mode = self.mode_of_points
        self.left_axis.fmt = fmt_pct_axis if mode == 0 else fmt_w
        level = self.cfg.level if self.cfg is not None and self.points else \
            self.level.currentData()              # empty plot: the level set (DPF3-6)
        self.plot.setLabel("left", "Distortion" if mode == 0 else
                           f"Power at {level:g} % THD")
        styles = {k: s for k, _, s in QUANTITIES}
        styles["pmax"] = Qt.SolidLine
        if self.reference is not None and self.reference[0] == mode:
            for ch, key, xs, ys, _, _ in self._series(mode, self.reference[1]):
                c = self.plot.plot(xs, ys, pen=pg.mkPen(REF_COLOR, width=1.5,
                                                        style=Qt.DashLine))
                self.curves.append(c)
        for ch, key, xs, ys, lims, h2 in self._series(mode, self.points):
            col = CH_COLORS[ch]
            width = 2.5 if key in ("thd", "pmax") else 1.5
            # hollow: THD below the noise, an upper limit; triangle: THD of H2 only (DS19-1)
            c = self.plot.plot(xs, ys, pen=pg.mkPen(col, width=width, style=styles[key]),
                               symbol=["t1" if b else "o" for b in h2]
                               if key in ("thd", "pmax") else None,
                               symbolSize=[9 if b else 5 for b in h2],
                               symbolBrush=[pg.mkBrush(None) if lim else pg.mkBrush(col)
                                            for lim in lims],
                               symbolPen=col)
            self.curves.append(c)
        self._update_key()
        self._update_summary()

    def _update_key(self):
        parts = []
        chs = sorted({ch for p in self.points for ch in p["chs"]}) or [0, 1]
        for ch in chs:
            col = CH_COLORS[ch]
            parts.append(f"<span style='color:{col}'>■ CH{ch + 1}</span>")
        if self.mode_of_points == 0:
            parts.append("—— THD &nbsp;– – THD+N &nbsp;···· H2 &nbsp;–·– H3")
            if any(h2_only(p, ch) for p in self.points for ch in p["chs"]):
                parts.append("▲ THD of H2 only")
        if self.reference is not None and self.reference[0] == self.mode_of_points:
            text = self._reference_text()
            if self._reference_mismatch():
                text = "reference from other settings: " + text[len("reference ("):-1]
            parts.append(f"<span style='color:{REF_COLOR}'>– – {text}</span>")
        self._set_key("&nbsp;&nbsp;&nbsp;".join(parts))

    def _set_key(self, html):
        """The key under the plot; hidden while it has no text (it takes a line of height)."""
        self._key_text = html
        self._hovering = False
        self.key.setText(html)
        self.key.setVisible(bool(html.strip()))

    def _interp(self, xs, ys, f):
        # the ends of a sweep are nudged by up to MAX_SHIFT: with 60 Hz mains the first point
        # is at 20.8 Hz, and there was no "THD at 20 Hz" (review DS19-2)
        if len(xs) < 2 or not xs[0] * (1 - MAX_SHIFT) <= f <= xs[-1] * (1 + MAX_SHIFT):
            return None
        f = min(max(f, xs[0]), xs[-1])
        return 10 ** float(np.interp(math.log10(f), np.log10(xs), np.log10(ys)))

    @staticmethod
    def _interp_limit(pts, f):
        """True when the value at f is an upper limit: an exact point keeps its own flag, an
        interpolated one is a limit if either bracketing point is (review FHI4-8)."""
        for p in pts:
            if abs(p[0] - f) <= 1e-9 * f:
                return bool(p[2])
        fs = [p[0] for p in pts]
        i = int(np.searchsorted(fs, f))
        lo = max(i - 1, 0)
        hi = min(i, len(pts) - 1)
        return bool(pts[lo][2] or pts[hi][2])

    def _update_summary(self):
        lines = []
        mode = self.mode_of_points
        chs = sorted({ch for p in self.points for ch in p["chs"]})
        for ch in chs:
            col = CH_COLORS[ch]
            lines.append(f"<b style='color:{col}'>CH{ch + 1}</b>")
            if mode == 0:
                pts = [(p["freq"], p["thd"][ch], bool(p.get("thd_limit", [0, 0])[ch]),
                        h2_only(p, ch), hum_marked(p, ch))
                       for p in self.points if np.isfinite(p["thd"][ch]) and p["thd"][ch] > 0]
                xs, ys = [q[0] for q in pts], [q[1] for q in pts]

                def note(f):                    # as thd_note, between points from either
                    n = [t for t, j in (("H2 only", 3), ("may include hum", 4))
                         if self._interp_limit([(q[0], q[1], q[j]) for q in pts], f)]
                    return f" ({', '.join(n)})" if n else ""

                for f in REPORT_FREQS:
                    v = self._interp(xs, ys, f)
                    if v is not None:
                        lim = self._interp_limit(pts, f)
                        lines.append(f"&nbsp;&nbsp;THD at {fmt_freq(f)}: "
                                     f"{'&lt; ' if lim else ''}{v:.3g} %{note(f)}")
                if any(not np.isfinite(p["thd"][ch]) for p in self.points):
                    lines.append("&nbsp;&nbsp;(no THD where no harmonic is in the band)")
                if any(q[2] for q in pts):
                    lines.append("&nbsp;&nbsp;(hollow / &lt;: THD below the noise, an upper "
                                 "limit)")
                if pts:
                    fw, vw, lw = max(pts, key=lambda q: q[1])[:3]
                    lines.append(f"&nbsp;&nbsp;highest: {'&lt; ' if lw else ''}{vw:.3g} % at "
                                 f"{fmt_freq(fw)}{note(fw)}")
                    pw = [p["power"][ch] for p in self.points if np.isfinite(p["power"][ch])]
                    lines.append(f"&nbsp;&nbsp;power {fmt_w(min(pw))} … {fmt_w(max(pw))}")
            else:
                c_level = self.cfg.level
                p_ref, lo, hi = bandwidth_range(self.points, ch)
                if p_ref is None and _around(self.points, ch, 1e3):
                    lines.append("&nbsp;&nbsp;⚠ no −3 dB frequencies: the power at 1 kHz is not "
                                 "known (the level was not found at a frequency next to it)")
                if p_ref is not None:
                    lines.append(f"&nbsp;&nbsp;{fmt_w(p_ref)} at 1 kHz")
                    ends = [p["freq"] for p in self.points]
                    lines.append("&nbsp;&nbsp;−3 dB (half power): "
                                 f"{edge_text(lo, min(ends), False)} … "
                                 f"{edge_text(hi, max(ends), True)}")
                low = [p for p in self.points if _below(p, ch)]
                if low:
                    lines.append(f"&nbsp;&nbsp;above {c_level:g} % from the ramp start at "
                                 f"{len(low)} frequencies ("
                                 + ", ".join(f"{fmt_freq(p['freq'])} &lt; {fmt_w(_below(p, ch))}"
                                             for p in low[:4]) + (" …" if len(low) > 4 else "")
                                 + "): lower the ramp start power")
                # a ramp ended by a channel without signal is not "not reached" for either
                # channel: the Result box says so below (review FFT9-2)
                noisy = [p for p in self.points if p.get("noise", (0, 0))[ch]]
                if noisy:                                                # (review R24-06)
                    lines.append(f"&nbsp;&nbsp;⚠ {c_level:g} %: not known at {len(noisy)} "
                                 "frequencies ("
                                 + ", ".join(fmt_freq(p["freq"]) for p in noisy[:4])
                                 + (" …" if len(noisy) > 4 else "")
                                 + "): the noise hides the harmonics at every level")
                miss = [p for p in self.points if p["pmax"][ch] is None and p not in noisy
                        and not _below(p, ch) and p.get("reason") != "stopped"
                        and not str(p.get("reason", "")).startswith("No signal")]
                if miss:
                    top = max(_above(p, ch) or 0 for p in miss)
                    shown = (f"up to {fmt_w(top)}: " if top else "no point tells: ")
                    # the reasons the ramps really ended (FFT9-5, FFT10-2)
                    why = ", ".join(dict.fromkeys(miss_cause(p, ch) for p in miss))
                    lines.append(f"&nbsp;&nbsp;⚠ {c_level:g} % not reached at {len(miss)} "
                                 f"frequencies ({shown}{why})")
        h2 = [p["freq"] for p in self.points
              if mode == 0 and any(h2_only(p, ch) for ch in p["chs"])]
        if h2:                                                          # (review DS19-1)
            lines.append(f"⚠ H2 only (▲) at {len(h2)} frequencies from {fmt_freq(min(h2))}: "
                         "H3 lies above the THD+N band, so THD can read far too low there. For "
                         f"H3 set THD+N band high to {fmt_freq(band_for(max(h2)))}")
        hum = [p["freq"] for p in self.points
               if mode == 0 and any(hum_marked(p, ch) for ch in p["chs"])]
        if hum:                                                         # (review DS19-2)
            lines.append("⚠ may include hum: at " + ", ".join(fmt_freq(f) for f in hum[:4])
                         + (" …" if len(hum) > 4 else "") + " a mains line lies too close to "
                         "a harmonic to tell them apart, so THD can read high there")
        if mode == 0 and any(p.get("gen_limited") for p in self.points):
            lines.append("⚠ generator limit: some frequencies below the set power")
        if mode == 0 and self.cfg is not None:
            # low frequencies: the longest record can't give fs >= 2 x band with the
            # fundamental clear of DC, THD+N there covers less (review DPF3-3)
            narrow = [(p["freq"], finite_max(p.get("f_high", [NAN, NAN])[ch] for ch in p["chs"]))
                      for p in self.points]
            narrow = [(f, b) for f, b in narrow if b < 0.999 * self.cfg.bandwidth]
            if narrow:
                fl, bl = min(narrow, key=lambda q: q[1])
                lines.append(f"THD+N band below {fmt_freq(self.cfg.bandwidth)} at "
                             f"{len(narrow)} frequencies up to "
                             f"{fmt_freq(max(f for f, _ in narrow))} ({fmt_freq(bl)} at "
                             f"{fmt_freq(fl)}): the record is too short there")
        if mode == 1:
            nothd = [p for p in self.points if str(p.get("reason", "")).startswith("no THD")]
            if nothd:
                lines.append(f"⚠ no THD at {len(nothd)} frequencies (no harmonic in the band): "
                             "ramp stopped there")
            nosig = [p for p in self.points if str(p.get("reason", "")).startswith("No signal")]
            if nosig:
                dead = sorted({ch for p in nosig for ch in p.get("no_signal", ())})
                lines.append(
                    f"⚠ no signal on {' and '.join(f'CH{ch + 1}' for ch in dead) or 'a channel'}"
                    f" at {len(nosig)} frequencies ("
                    + ", ".join(fmt_freq(p["freq"]) for p in nosig[:4])
                    + (" …" if len(nosig) > 4 else "") + "): ramp stopped there, check the "
                    "wiring")
        off = [p for p in self.points if p.get("off_target")] if mode == 0 else []
        if off:
            lines.append(f"⚠ not levelled to within {100 * LEVEL_TOL:g} % of the set power: "
                         + ", ".join(f"{fmt_freq(p['freq'])} ({100 * (p['power_ratio'] - 1):+.0f} %)"
                                     for p in off[:4]) + (" …" if len(off) > 4 else ""))
        stuck = [p for p in self.points if p.get("no_follow")] if mode == 0 else []
        if stuck:                                                       # (review FFT10-3)
            lines.append(f"⚠ output no longer followed the drive at {len(stuck)} frequencies ("
                         + ", ".join(f"{fmt_freq(p['freq'])} "
                                     f"{fmt_w(finite_max(p['power'][ch] for ch in p['chs']))}"
                                     for p in stuck[:4]) + (" …" if len(stuck) > 4 else "")
                         + "): the output is at its limit there, lower the power")
        self.summary.setText("<br>".join(lines))

    def _on_mouse(self, pos):
        if not self.plot.sceneBoundingRect().contains(pos) or not self.points:
            if self._hovering:                  # leave: the key comes back
                self._hovering = False
                self.key.setText(self._key_text)
                self.key.setVisible(bool(self._key_text.strip()))
            return
        x = 10 ** self.plot.getPlotItem().vb.mapSceneToView(pos).x()
        p = min(self.points, key=lambda q: abs(math.log10(q["freq"] / x)))
        parts = [fmt_freq(p["freq"])]
        for ch in p["chs"]:
            if self.mode_of_points == 0:
                h = p["h"][ch]
                lim = bool(p.get("thd_limit", [0, 0])[ch])
                # '–' for no value (no harmonic in the band, one under the noise): it read
                # "THD nan %" (review FFT10-4)
                parts.append(f"CH{ch + 1} {fmt_w(p['power'][ch])} THD "
                             f"{fmt_pct(p['thd'][ch], lim)}{thd_note(p, ch)} "
                             f"THD+N {fmt_pct(p['thdn'][ch])} H2 {fmt_pct(h.get(2, NAN))} "
                             f"H3 {fmt_pct(h.get(3, NAN))}")
            else:
                v, b = p["pmax"][ch], _below(p, ch)
                parts.append(f"CH{ch + 1} " + (fmt_w(v) if v else f"< {fmt_w(b)}" if b else
                                               "no signal" if ch in p.get("no_signal", ())
                                               else "–" if p.get("no_signal")
                                               else "not known (noise)"
                                               if p.get("noise", (0, 0))[ch]
                                               else f"> {fmt_w(_above(p, ch))}"
                                               if _above(p, ch) else "not known (clipped)"))
        text = "   ".join(parts)
        self.cursor.setText(text)               # kept for compatibility, not shown
        self._hovering = True                   # the nearest-point readout takes the key line
        self.key.setText(html.escape(text))     # rich text: "<" ate the rest (review DS22-1)
        self.key.setVisible(True)

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "summary"):
            self._redraw()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        if not self.points:
            return
        import settings_store
        name = "thd_vs_frequency.csv" if self.mode_of_points == 0 else "power_bandwidth.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export", os.path.join(settings_store.default_folder(), name), "CSV (*.csv)")
        if not path:
            return
        c = self.cfg
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), c.simulate))
                w.writerow(["# " + MODES[self.mode_of_points], time.strftime("%Y-%m-%d %H:%M:%S"),
                            f"load {c.load:g} ohm",
                            f"power {fmt_run_powers(*run_powers(c))}"
                            if self.mode_of_points == 0
                            else f"THD level {c.level:g} %"])
                if self.mode_of_points == 0:
                    w.writerow(["freq_hz", "channel", "vin_rms", "vout_rms", "power_w",
                                "thd_pct", "thdn_pct", "h2_pct", "h3_pct", "h4_pct", "h5_pct",
                                "clipped", "gen_limited", "off_target", "thd_upper_limit",
                                "thdn_band_hz", "harmonics_in_thd", "may_include_hum"])
                    for p in self.points:
                        for ch in p["chs"]:
                            h = p["h"][ch]
                            top = p.get("n_avail", (0, 0))[ch] + 1      # H2 ... Htop
                            # the band THD+N was measured over: below the set band at low
                            # frequencies, where the record is too short (review DPF3-3)
                            band = p.get("f_high", [None, None])[ch]
                            w.writerow([p["freq"], f"CH{ch + 1}", p["vin"], p["v1"][ch],
                                        p["power"][ch], p["thd"][ch], p["thdn"][ch],
                                        *(h.get(k, "") for k in (2, 3, 4, 5)),
                                        "yes" if p["clip"][ch] else "no",
                                        "yes" if p.get("gen_limited") else "no",
                                        "yes" if p.get("off_target") else "no",
                                        "yes" if p.get("thd_limit", [0, 0])[ch] else "no",
                                        "" if band is None or band != band else f"{band:.0f}",
                                        "" if top < 2 else "H2" if top == 2 else f"H2-H{top}",
                                        "yes" if hum_marked(p, ch) else "no"])
                else:
                    # level_below_w: THD above the level from the ramp's first point on; the
                    # power at the level is below this. level_above_w: not reached, and THD
                    # still below the level at this power
                    w.writerow(["freq_hz", "channel", "power_at_level_w", "level_below_w",
                                "level_above_w", "highest_power_w", "ramp_end"])
                    for p in self.points:
                        for ch in p["chs"]:
                            w.writerow([p["freq"], f"CH{ch + 1}",
                                        p["pmax"][ch] if p["pmax"][ch] else "",
                                        _below(p, ch) or "", _above(p, ch) or "",
                                        p["reached"][ch], p["reason"]])
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
