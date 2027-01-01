"""
Output impedance tab: Zout and damping factor of an amplifier channel by current injection.

Wiring (one channel at a time, amplifier on, its input shorted, dummy load connected):

    AWG out ──┬──────────► CH1                       (V1: generator side)
              └── Rs ──┬─► CH2                       (V2: amplifier output)
                       └── amplifier output ── dummy load R_L ── ground

The generator pushes a current I = (V1 − V2) / Rs into the output node, so the node
impedance (the amplifier's Zout in parallel with the load) is Z_node = V2 / I =
Rs·H / (1 − H) with H = V2 / V1, and Zout = 1 / (1/Z_node − 1/R_L). H comes from the Bode
transfer measurement (bode_hs3.measure_point: sine fit with mains-hum terms), complex, so
Zout has its phase too. Damping factor = nominal load / |Zout|. A point on a mains harmonic is
measured a few Hz beside it, where the hum can be separated (bode_hs3.clear_of_mains).

Two loads (method 1, as in many audio analyzers): the amplifier is driven at its input,
its output measured on load R1, then on R2 (the user swaps them when asked). With the
outputs relative to the same input, H1 and H2: Zout = (H2 − H1) / (H1/R1 − H2/R2).

Each sweep is stored as "Left" or "Right", so both channels can be compared. A speaker
impedance curve (a file, or a typical two-way model) gives the response the amplifier would
have on that speaker, relative to its response on the nominal resistive load.
"""

import cmath
import csv
import math
import os
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QVBoxLayout, QWidget,
)

import bode_hs3
import theme
from wiring_sketch import ZoutSketch
from dut_info import dut_rows, sim_of
from bode_refs import (Points, _looks_numeric, _number, lines_unit, number_format,
                       read_text)
from hs3_common import GENERATOR_STUCK, Aborted, driver_error, generator_off, wait
from power_tab import LogAxis
from scope_tab import CH_COLORS
from si_units import fmt_freq, parse_freq

OWNER = "Output impedance"
CHANNELS = ["Left", "Right"]
GEN_FMIN, GEN_FMAX = 1.0, 2e6
OPEN_Y = 1e-4          # |1/Z_node − 1/R_L| below this (S): Zout above ~10 kΩ, "open"
NODE_MAX_RS = 10.0     # |Z_node| above 10 × Rs: hardly any current flows, nothing to measure
OPEN_LOAD = 20.0       # Zout above 20 × the load can't be told from no amplifier at all
OPEN_R2_MAX_VPK = 0.25  # two loads: an open R2 above this generator level is refused
CH2_SIGNAL_MIN = 2e-5  # |v2| below this fraction of |v1|: no signal at CH2 (dead/swapped)
AMP_MIN = 0.01         # smallest generator level the UI offers (V pk)
GEN_MAX_VPK = 12.0     # largest generator level (V pk)
RS_MIN = 10.0          # smallest series resistor Rs (Ω): less injects too much current
MAX_INJECT_A_PK = 0.1  # injection: largest current Amplitude / (Rs + Znode) allowed, A pk
TWO_LOADS_MAX_VPK = 1.0  # two loads drives the amplifier input: largest safe level, V pk
TWO_LOADS_R1_MIN = 2.0    # two loads: smallest sane R1, Ω (less is a near short)
TWO_LOADS_MAX_GAIN = 20.0  # assumed voltage gain when deriving the cap from Max. power
TWO_LOADS_POWER_MARGIN = 0.9  # two loads: over Max. power, drive 0.9 × the level that fits
TWO_LOADS_POWER_TRIES = 3  # two loads: lowerings at one frequency before the sweep stops
TWO_LOADS_CH2_MIN = 1e-3  # two loads: CH2 (amplifier output) below this × CH1: no signal
MIN_LOAD_RATIO = 0.25  # two loads: R2 below this × R1 is a near short, refused
REPORT_FREQS = (20.0, 1e3, 20e3)
METHODS = ["Injection (series resistor)", "Two loads"]
INJECTION, TWO_LOADS = 0, 1
SPEAKERS = ["None", "Typical 2-way 8 Ω (model)", "From file…"]
SAME_OUTPUT = 0.002    # |H2/H1 − 1| below this nearly everywhere: the load was not changed


def fmt_ohm(z):
    if z is None or not math.isfinite(z):
        return "open"
    for k, unit in ((1e6, "MΩ"), (1e3, "kΩ"), (1, "Ω"), (1e-3, "mΩ")):
        # the unit from the rounded value, and never 1e+03 of one (review OD19-3)
        s = f"{z / k:.3g}"
        if abs(float(s)) >= 1 or unit == "mΩ":
            return f"{s if abs(float(s)) < 1000 else f'{z / k:.0f}'} {unit}"


def fmt_df(df):
    if df is None or not math.isfinite(df):
        return "–"
    return f"{df:.3g}"


def floor_to_decimals(v, decimals=2):
    """v rounded DOWN to a widget's number of decimals (so a maximum never exceeds v)."""
    q = 10 ** decimals
    return math.floor(v * q + 1e-7) / q


def injection_max_amplitude(rs):
    """Largest injection amplitude whose worst-case injected current Amplitude / Rs
    (the node impedance is taken as 0) is at most MAX_INJECT_A_PK."""
    return min(GEN_MAX_VPK, MAX_INJECT_A_PK * rs)


def two_load_max_amplitude(r1, max_power=None, r2=None):
    """Largest generator amplitude for two loads (V pk): at most TWO_LOADS_MAX_VPK and,
    when the Amplifier tab's Max. output power is known, the input that would give that
    power into the lower of R1 and R2 at a conservative ×20 assumed gain (review BIC7-7).
    Sweep 2 drives R2 at the same amplitude, and R2 may be down to R1/4: the cap from R1
    alone allowed up to 4× Max. output power there (review BIC8-5). R2 = 0 is open."""
    cap = TWO_LOADS_MAX_VPK
    r = float(r1)
    if r2 is not None and r2 > 0:
        r = min(r, float(r2))
    if max_power is not None and r > 0:
        cap = min(cap, math.sqrt(2.0 * float(max_power) * r) / TWO_LOADS_MAX_GAIN)
    return cap


def method_max_amplitude(method, rs, r1=None, max_power=None, r2=None):
    """Largest generator amplitude for a method (V pk), from its safety limits."""
    if method == TWO_LOADS:
        if r1 is None:
            return TWO_LOADS_MAX_VPK
        return two_load_max_amplitude(r1, max_power, r2)
    return injection_max_amplitude(rs)


# --------------------------------------------------------------------------- #
# Maths
# --------------------------------------------------------------------------- #
def node_impedance(H, rs):
    """Impedance at the injection node from H = V2/V1 and the series resistor Rs (Ω).
    None when H is 1 (no current flows: nothing connected)."""
    H = complex(H)
    if abs(1 - H) < 1e-9:
        return None
    return rs * H / (1 - H)


def output_impedance(H, rs, load):
    """Amplifier output impedance from H, Rs and the dummy load (Ω; 0 or None = no load).
    None ("open") when it cannot be measured: hardly any current into the node (H near 1,
    e.g. CH2 wired straight to the generator), or Zout more than 20 × the load (the
    amplifier off or not connected: the node is the load alone)."""
    zn = node_impedance(H, rs)
    if zn is None:
        return None
    if zn == 0:
        return 0j
    if abs(zn) > NODE_MAX_RS * rs:
        return None
    y = 1 / zn - (1 / load if load else 0)
    if abs(y) < max(OPEN_Y, 1 / (OPEN_LOAD * load) if load else 0):
        return None
    return 1 / y


def two_load_impedance(H1, H2, r1, r2):
    """Output impedance from the output on load r1 (H1) and on r2 (H2), both relative to
    the same input (complex). r2 0 or None = no load (open). None when the two outputs
    cannot give one (both loads' terms cancel)."""
    H1, H2 = complex(H1), complex(H2)
    den = H1 / r1 - (H2 / r2 if r2 else 0)
    if abs(den) < 1e-15:
        return None
    return (H2 - H1) / den


def ch2_signal(v1, v2, min_ratio=CH2_SIGNAL_MIN):
    """True when CH2 carries a usable signal: |v2| at least min_ratio × |v1|. A dead
    or swapped channel reads noise (H ≈ 1e-5) and used to give a few mΩ of Zout with a
    damping factor in the thousands, instead of "no signal at CH2". Two loads uses
    TWO_LOADS_CH2_MIN: CH2 is the amplifier output there, and the noise of a dead CH2 is
    ~1e-4 of the small input level (review BIC9-5)."""
    return abs(v2) >= min_ratio * max(abs(v1), 1e-12)


def speaker_model(f):
    """A typical two-way 8 Ω speaker: voice coil 6 Ω with 0.15 mH, bass resonance at 45 Hz
    (about 45 Ω), a crossover bump near 2.5 kHz."""
    s = f / 45.0 - 45.0 / f
    x = f / 2500.0 - 2500.0 / f
    return (6.0 + 2j * math.pi * f * 0.15e-3 + 40.0 / (1 + 1j * 3.0 * s)
            + 4.0 / (1 + 1j * 1.5 * x))


def _speaker_cells(ln):
    """(cells, comma_decimal) of a line of a speaker file: "20 6.1 -3", "20;6,1;-3",
    "20,6.1,-3", "20, 6.1, -3", "20\\t6,1": spaces, tabs and semicolons separate (a comma
    inside a cell is then a decimal comma), else commas."""
    cells = [c.strip(",") for c in ln.replace(";", " ").replace("\t", " ").split()]
    if len(cells) >= 2:
        return cells, True
    return next(csv.reader([ln]), []), False        # a quoted cell keeps its comma


def load_speaker(path):
    """A speaker impedance file: frequency (Hz), |Z| (Ω) and, optionally, phase (°) per line
    (.zma / .txt / .csv as written by REW, ARTA, LIMP, DATS and others: spaces, tabs,
    commas or semicolons; lines that do not start with numbers are skipped, but a header
    in kHz counts: review OD24-3). Returns
    (sorted list (bode_refs.Points) of (f, complex Z), has_phase)."""
    lines = [ln.strip() for ln in read_text(path).splitlines()]
    # the first line of two numbers: a title may start with a figure, '8 ohm woofer' (OD25-5)
    first = next((i for i, ln in enumerate(lines)
                  if len(two := _speaker_cells(ln)[0][:2]) == 2 and all(map(_looks_numeric, two))),
                 len(lines))
    unit = lines_unit(lines[:first])
    # a line starting with '"' may be a quoted comma-separated row ("1,000",6.1,-3): kept,
    # it is skipped below when it does not start with numbers (review SH10-2)
    lines = [ln for ln in lines if ln and ln[0] not in "*#;!'"]
    rows = [_speaker_cells(ln) for ln in lines]

    def data_cells(kind, first=0):
        # the cells read (frequency, |Z|, phase; from `first`) of the data lines (frequency
        # and |Z| shaped like numbers) of one kind: a 'Datum 16.12.2026' line tells nothing
        # about the numbers (review SH10-3), nor does a fourth column such as a time '15.30'
        return [c for cells, cd in rows if cd == kind and len(cells) >= 2 and
                _looks_numeric(cells[0]) and _looks_numeric(cells[1]) for c in cells[first:3]]

    # '20.000' is 20000 only in a file that really uses decimal commas, decided per file from
    # its data lines: a .zma written with '%.3f' ('20.000 45.125') read 20 kHz, 45 kΩ (SH9-1);
    # '1,000' is 1000 in a file that writes decimal points ('1,000 6.1 -3' read 1 Hz, SH10-2)
    fmt = {kind: number_format(data_cells(kind), kind, data_cells(kind, 1),
                               [cells[0] for cells, cd in rows if cd == kind and len(cells) >= 2
                                and _looks_numeric(cells[0]) and _looks_numeric(cells[1])])
           for kind in (True, False)}
    # |Z| and phase: '1,000' grouped only when the |Z| and phase cells write decimal points,
    # not in a comma-separated file of quoted decimal commas ("6,125" read 6125 ohm) nor when
    # only the frequencies have a point ('20.5;6,125;-12,500') (SH10-2 verification)
    out, has_phase = Points(), True
    for cells, comma_decimal in rows:
        dot_groups, comma_groups, value_groups = fmt[comma_decimal]
        try:
            f = _number(cells[0], comma_decimal, dot_groups, comma_groups) * unit
            m = _number(cells[1], comma_decimal, dot_groups, value_groups)
        except (ValueError, IndexError):
            if len(cells) >= 2 and re.match(r"[-+]?[.,]?\d", cells[0]):
                out.skipped += 1                 # (review OD21-1)
            continue
        try:
            ph = _number(cells[2], comma_decimal, dot_groups, value_groups)
        except (ValueError, IndexError):
            ph, has_phase = 0.0, False
        if f > 0 and m > 0:
            out.append((f, m * cmath.exp(1j * math.radians(ph))))
    if len(out) < 2:
        raise ValueError("No frequency / impedance lines found.")
    out.sort(key=lambda t: t[0])
    return out, has_phase


def speaker_at(curve, f):
    """Speaker impedance at f from a curve (callable, or list of (f, Z)): |Z| interpolated
    in log f / log |Z|, the phase linearly. None outside the curve."""
    if callable(curve):
        return complex(curve(f))
    fs = [c[0] for c in curve]
    if not fs[0] * 0.98 <= f <= fs[-1] * 1.02:
        return None
    lf = math.log10(f)
    lfs = np.log10(fs)
    mag = 10 ** np.interp(lf, lfs, np.log10([abs(c[1]) for c in curve]))
    ph = np.interp(lf, lfs, np.unwrap([cmath.phase(c[1]) for c in curve]))
    return complex(mag * cmath.exp(1j * ph))


def speaker_response_db(zout, zs, r_nom):
    """Level on the speaker relative to the level on the nominal resistive load (dB), for
    an amplifier with output impedance zout."""
    if zout is None or zs is None:
        return None
    return 20 * math.log10(abs(zs / (zs + zout))) - 20 * math.log10(abs(r_nom / (r_nom + zout)))


def h_from_point(r):
    """Complex H from a Bode transfer result."""
    return 10 ** (r["gain_db"] / 20) * cmath.exp(1j * math.radians(r["phase_deg"]))


def interp_abs(points, f, key="zout"):
    """|value| at f, linear in log f / log |Z|, from stored points; None outside or open."""
    pts = sorted((p["freq"], abs(p[key])) for p in points
                 if p.get(key) is not None and not p.get("clip"))
    if len(pts) < 2 or not pts[0][0] * 0.98 <= f <= pts[-1][0] * 1.02:
        return None
    fs, zs = np.log10([p[0] for p in pts]), np.log10([max(p[1], 1e-9) for p in pts])
    return float(10 ** np.interp(math.log10(f), fs, zs))


# --------------------------------------------------------------------------- #
# Simulated amplifier for the injection set-up
# --------------------------------------------------------------------------- #
def sim_zout(f, channel):
    """A tube amplifier's output impedance: about 1 Ω (Left) / 1.4 Ω (Right) mid-band,
    rising at low frequencies (less feedback, transformer primary) and at high
    frequencies (leakage inductance)."""
    r0 = 1.0 if channel == 0 else 1.4
    return r0 * (1 + 1.5 / (1 + 1j * f / 15.0)) + 2j * math.pi * f * 4e-6


class SimInjection(bode_hs3.Simulated):
    """bode_hs3.Simulated in transfer mode with H = Z_node / (Rs + Z_node)."""

    def __init__(self, rs, load, channel, resolution=12):
        super().__init__(noise=0.3e-3, resolution=resolution)
        self.rs, self.load, self.channel = rs, load, channel

    def transfer_h(self, f):
        z = sim_zout(f, self.channel)
        zn = z if not self.load else z * self.load / (z + self.load)
        return zn / (self.rs + zn)


class SimTwoLoad(bode_hs3.Simulated):
    """bode_hs3.Simulated in transfer mode: a ×20 amplifier (4 Hz … 60 kHz) with the tube
    output impedance of sim_zout on `load` (changed by the worker when the loads swap)."""

    def __init__(self, load, channel, resolution=12):
        super().__init__(noise=0.3e-3, resolution=resolution)
        self.load, self.channel = load, channel

    def transfer_h(self, f):
        s = 1j * f
        g = 20 * (s / 4) / (1 + s / 4) / (1 + s / 60e3)
        z = sim_zout(f, self.channel)
        return g * (self.load / (self.load + z) if self.load else 1)


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class ZoutWorker(QThread):
    point = Signal(dict)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)
    swap = Signal(float, float)        # two loads: change R1 for R2, then call proceed()

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._go = threading.Event()
        self._new_amp = None
        self._restart_point = False
        self._power_cap = None          # two loads: cap from the measured output power (BIC9-3)
        self._power_what = self._power_note = ""
        self._ch2_seen = False          # two loads: CH2 has shown the output (BIC10-2)
        self._asked = None

    def stop(self):
        self._stop = True

    def proceed(self):
        self._go.set()

    def set_amplitude(self, amplitude):
        """Generator limit lowered while the sweep runs (Amplifier tab): apply it at the
        next capture / frequency, lowering the drive at once if it was above it. Never
        raised in a running sweep (review SH22-1)."""
        self._new_amp = min(float(amplitude), self.cfg.amplitude)

    def set_gen_limit(self, lim):
        """The Amplifier tab's generator limit changed: adopt it and lower the drive if
        the worker's current amplitude is above it (review LIM6-1)."""
        self.cfg.gen_limit = float(lim)
        cur = self._new_amp if self._new_amp is not None else self.cfg.amplitude
        self._new_amp = self._limit(cur)

    def set_max_power(self, max_power):
        """Max. output power changed: update the two-load cap and lower the drive when
        the new cap is below the current amplitude (review BIC7-7)."""
        self.cfg.max_power = float(max_power)
        cur = self._new_amp if self._new_amp is not None else self.cfg.amplitude
        self._new_amp = self._limit(cur)

    def _limit(self, a):
        """Safe generator amplitude: the method's own cap, the HS3 limit and gen_limit."""
        c = self.cfg
        a = min(float(a), GEN_MAX_VPK,
                method_max_amplitude(c.method, c.rs, getattr(c, "r1", None),
                                     getattr(c, "max_power", None),
                                     getattr(c, "r2", None)))
        lim = getattr(c, "gen_limit", None)
        if lim is not None:
            a = min(a, float(lim))
        if self._power_cap is not None:
            a = min(a, self._power_cap)
        return a

    def _check_power(self, dev, f, v2, sweep):
        """Two loads (review BIC9-3): the generator cap from Max. output power assumes a ×20
        gain; a ×60 amplifier got 9× Max. output power. The measured output v2 (V pk) gives
        v2²/(2·R) on the load of this sweep and, in sweep 1, v2²/(2·R2) predicted for sweep 2
        (the same output voltage). Above Max. output power the drive is lowered to fit
        (TWO_LOADS_POWER_MARGIN) and True is returned: measure the point again. RuntimeError
        when even AMP_MIN would be too much."""
        c = self.cfg
        pmax = getattr(c, "max_power", None)
        loads = ([("into R1 =", c.r1), ("predicted into R2 =", c.r2)] if sweep == 1 else
                 [("into R2 =", c.r2)])
        loads = [(name, r) for name, r in loads if r]          # R2 open: no power
        if pmax is None or not pmax > 0 or not math.isfinite(v2) or not loads:
            return False
        p, name, r = max((v2 ** 2 / (2.0 * r), name, r) for name, r in loads)
        if p <= pmax:
            return False
        a0 = c.amplitude
        gain = v2 / a0 if a0 > 0 else float("inf")
        a = a0 * math.sqrt(pmax / p) * TWO_LOADS_POWER_MARGIN
        what = (f"{p:.3g} W {name} {r:g} Ω at {fmt_freq(f)} (measured gain ×{gain:.3g}) "
                f"is above Max. output power ({pmax:g} W)")
        if a < AMP_MIN:
            raise RuntimeError(
                f"Two loads stopped: {what} even at the lowest generator level "
                f"({AMP_MIN:g} V pk). Check Max. output power on the Amplifier tab and the "
                "amplifier's gain (volume control).")
        self._power_cap = a if self._power_cap is None else min(self._power_cap, a)
        a = self._limit(a0)
        c.amplitude = a
        dev.set_amplitude(a)
        self._power_what = what
        self._power_note = (f"{what}: generator lowered to {a:.3g} V pk. Set the Amplitude "
                            f"to {floor_to_decimals(a):g} V pk or less.")
        self.status.emit(f"⚠ {self._power_note}")
        return True

    def _check_ch2(self, r, f):
        """Two loads, sweep 1 (review BIC10-2): Max. output power is checked on CH2, the
        amplifier output, so with CH2 dead a ×60 amplifier ran the whole first sweep at 7×
        Max. output power before the BIC9-5 stop. Until CH2 has shown a signal, a capture
        without one stops the run at once (against CH1, or the generator level when CH1 is
        dead too). A CH2 lost later in the sweep is marked per point as before."""
        if self._ch2_seen:
            return
        c = self.cfg
        v1 = r["vin_pk"] if cmath.isfinite(h_from_point(r)) else c.amplitude
        if ch2_signal(v1, r["vout_pk"], TWO_LOADS_CH2_MIN):
            self._ch2_seen = True
            return
        raise RuntimeError(
            f"No signal at CH2 in sweep 1 (load R1 = {c.r1:g} Ω, {fmt_freq(f)}): check the "
            "CH2 probe and ground, and that CH2 is on the amplifier output. Without it the "
            "output cannot be checked against Max. output power, so the sweep stopped at its "
            "first measurement.")

    def _take_new_amp(self, dev=None):
        """Adopt a pending amplitude now; True when the applied amplitude changed."""
        a = self._new_amp
        if a is None:
            return False
        a = self._limit(a)
        if a != self.cfg.amplitude:
            self.cfg.amplitude = a
            if dev is not None:
                dev.set_amplitude(a)
            return True
        return False

    def _abort_check(self, dev):
        """should_stop for wait() and measure_point: stop on request, or abort the point
        when the amplitude changed (the loop redoes it at the new level, BIC7-6)."""
        if self._stop:
            return True
        if self._take_new_amp(dev):
            self._restart_point = True
            return True
        return False

    def _sweep(self, dev, rng, power_sweep=None):
        """One sweep: (f, H, v1, v2, clip, captures) per frequency; ends early on Stop.
        self._asked: the frequency asked for, for a point moved off a mains harmonic.
        power_sweep (two loads: 1 or 2): each capture's output is checked against Max. output
        power and the point measured again at a lowered level when above it (review BIC9-3),
        at the capture, not after all Averages of the point (review BIC10-4); in sweep 1 a
        dead CH2 stops the run at once (_check_ch2, review BIC10-2)."""
        c = self.cfg
        for i, f_asked in enumerate(c.freqs):
            # off a mains harmonic, where the hum would read as output (TS19-1), at the same
            # frequency in both sweeps; the ends outwards, so the sweep spans what was asked
            f = bode_hs3.clear_of_mains(
                dev, f_asked, c, -1 if i == 0 else 1 if i == len(c.freqs) - 1 else 0)
            self._asked = f_asked if f != f_asked else None
            lowered = 0
            while True:
                if self._stop:
                    return
                self._restart_point = False
                self._take_new_amp(dev)
                f_act = dev.set_frequency(f)
                over = False
                try:
                    wait(0.03 if c.simulate else 0.05 + 5.0 / f_act,
                         lambda: self._abort_check(dev))
                    H, v1, v2, clip, caps = 0j, 0.0, 0.0, False, 0
                    for _ in range(c.averages):
                        if self._take_new_amp(dev):
                            self._restart_point = True
                            raise Aborted
                        r = bode_hs3.measure_point(dev, f_act, c, rng)
                        if self._take_new_amp(dev):
                            self._restart_point = True
                            raise Aborted
                        if power_sweep == 1:
                            self._check_ch2(r, f_act)
                        # every capture: with Averages 16 a ×60 amplifier ran 16 captures at
                        # 6× Max. output power before the check after the point (BIC10-4)
                        if power_sweep and self._check_power(dev, f_act, r["vout_pk"],
                                                             power_sweep):
                            over = True
                            break
                        H += h_from_point(r)
                        v1, v2 = v1 + r["vin_pk"], v2 + r["vout_pk"]
                        clip = clip or r["clip_ch1"] or r["clip_ch2"]
                        caps += r["captures"]
                except Aborted:
                    if self._stop:
                        return
                    if not self._restart_point:
                        raise
                    continue
                if self._take_new_amp(dev):
                    continue
                if over:
                    lowered += 1                   # bounded: no endless re-measuring
                    if lowered > TWO_LOADS_POWER_TRIES:
                        raise RuntimeError(
                            f"Two loads stopped: {self._power_what} even after lowering "
                            f"the generator {TWO_LOADS_POWER_TRIES} times. Check Max. output "
                            "power on the Amplifier tab and the amplifier's gain.")
                    continue
                yield f_act, H / c.averages, v1 / c.averages, v2 / c.averages, clip, caps
                break

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            two = c.method == TWO_LOADS
            if two and c.r1 < TWO_LOADS_R1_MIN - 1e-9:
                raise RuntimeError(
                    f"R1 = {c.r1:g} Ω is too low a load for two loads (a near short; "
                    f"minimum {TWO_LOADS_R1_MIN:g} Ω).")
            if c.simulate:
                dev = (SimTwoLoad(c.r1, c.channel, c.resolution) if two else
                       SimInjection(c.rs, c.load, c.channel, c.resolution))
            else:
                dev = bode_hs3.HS3(c.resolution)
            if self._stop:                          # stopped while opening (BIC7-8)
                self.status.emit("Stopped")
                return
            if c.simulate:
                dev.mains = getattr(c, "mains", 0) or dev.mains
            c.mains_cleared = True                  # measure_point: see clear_of_mains
            dev.should_stop = lambda: self._abort_check(dev)   # Stop / new amplitude
            # injection: CH2 sees a few mV; two loads: CH1 the small input, CH2 the output
            rng = ([dev.set_range(0, 0.8), dev.set_range(1, 8)] if two else
                   [dev.set_range(0, 8), dev.set_range(1, 0.8)])
            dev.set_generator_trigger(False)
            self._take_new_amp()
            c.amplitude = self._limit(c.amplitude)
            if self._stop:                          # stopped during the setup above
                self.status.emit("Stopped")
                return
            dev.start_generator(c.freqs[0], c.amplitude)
            n = len(c.freqs)
            if not two:
                self.status.emit("Sweeping…")
                for i, (f_act, H, v1, v2, clip, caps) in enumerate(self._sweep(dev, rng)):
                    # a dead CH1 gives a NaN H: "no signal at CH1", not a NaN Zout that
                    # passes the `is None` checks and reads "open" (review BIC8-3)
                    no1 = not cmath.isfinite(H)
                    dead = not no1 and not ch2_signal(v1, v2)
                    self.point.emit(dict(
                        ch=c.channel, run=c.run, freq=f_act, asked=self._asked, H=H,
                        v1=v1, v2=v2,
                        znode=None if no1 else node_impedance(H, c.rs),
                        zout=None if dead or no1 else output_impedance(H, c.rs, c.load),
                        no_ch1=no1, no_ch2=dead, clip=clip, captures=caps,
                        range1=rng[0], range2=rng[1]))
                    self.progress.emit(i + 1, n)
            else:
                self.status.emit(f"Sweep 1 of 2, load R1 = {c.r1:g} Ω…")
                first = []
                for i, m in enumerate(self._sweep(dev, rng, power_sweep=1)):
                    first.append(m)
                    self.progress.emit(i + 1, 2 * n)
                live = [m for m in first if cmath.isfinite(m[1])]
                if not self._stop and live and not any(
                        ch2_signal(m[2], m[3], TWO_LOADS_CH2_MIN) for m in live):
                    # a dead CH2 on R1 gave a plausible Zout ≈ R2 (review BIC9-5): stop
                    # before the load swap instead of measuring sweep 2 for nothing
                    raise RuntimeError(
                        f"No signal at CH2 in sweep 1 (load R1 = {c.r1:g} Ω): check the CH2 "
                        "probe and ground, and that CH2 is on the amplifier output.")
                if not self._stop:
                    # no signal while the loads are swapped (a tube amplifier must not run
                    # open with signal); asked in the GUI, which calls proceed() or stop()
                    if c.simulate:
                        dev.amp = 0.0
                    elif not generator_off(dev.gen):
                        raise RuntimeError(GENERATOR_STUCK)      # no swap under signal
                    self.status.emit(f"Generator off: change the load to R2 = "
                                     f"{c.r2:g} Ω" if c.r2 else "Generator off: remove the load")
                    self.swap.emit(c.r1, c.r2)
                    while not self._go.wait(0.1):
                        if self._stop:
                            raise Aborted
                    if c.simulate:
                        dev.load = c.r2
                    if self._stop:                     # stopped before sweep 2 (BIC7-8)
                        raise Aborted
                    self._take_new_amp()               # a limit change while waiting
                    c.amplitude = self._limit(c.amplitude)
                    if self._stop:
                        raise Aborted
                    dev.start_generator(c.freqs[0], c.amplitude)
                    try:
                        wait(0.03 if c.simulate else 0.5,
                             lambda: self._abort_check(dev))     # the amplifier settles
                    except Aborted:
                        if self._stop or not self._restart_point:
                            raise
                        self._restart_point = False
                    self.status.emit(f"Sweep 2 of 2, load R2 = {c.r2:g} Ω…" if c.r2 else
                                     "Sweep 2 of 2, no load…")
                    for i, (f_act, H2, v1, v2, clip, caps) in enumerate(
                            self._sweep(dev, rng, power_sweep=2)):
                        f1, H1, v1a, v2a, clip1, caps1 = first[i]
                        no1 = not (cmath.isfinite(H1) and cmath.isfinite(H2))  # BIC8-3
                        # CH2 in both sweeps: a dead CH2 on R1 gave Zout ≈ R2 (BIC9-5)
                        dead = not no1 and not (ch2_signal(v1, v2, TWO_LOADS_CH2_MIN) and
                                                ch2_signal(v1a, v2a, TWO_LOADS_CH2_MIN))
                        self.point.emit(dict(
                            ch=c.channel, run=c.run, freq=f_act, asked=self._asked, H=H2,
                            H1=H1, v1=v1, v2=v2, v2_r1=v2a, znode=None,
                            zout=(None if dead or no1
                                  else two_load_impedance(H1, H2, c.r1, c.r2)),
                            no_ch1=no1, no_ch2=dead, clip=clip or clip1,
                            captures=caps + caps1,
                            range1=rng[0], range2=rng[1]))
                        self.progress.emit(n + i + 1, 2 * n)
            # the drive lowered for Max. output power: said with the result (BIC9-3)
            self.status.emit("Stopped" if self._stop else
                             f"Done  ⚠ {self._power_note}" if self._power_note else "Done")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()                         # ramps the generator down, output off


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class ZoutTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None                 # the Amplifier tab, set by the main window
        self.worker = None
        self._holding = False
        self._runs = {}                  # ch -> number of its latest sweep
        self._run_count = 0
        self.data = {0: [], 1: []}        # channel -> points
        self.meta = {0: None, 1: None}    # channel -> how its sweep was measured
        self.cfg = None
        self._speaker = None              # None, callable model, or list of (f, Z)
        self._speaker_name = ""
        self._swap_box = None
        self._amp_by_method = {INJECTION: 2.0, TWO_LOADS: 0.1}

        # ---- settings ----
        self.method = QComboBox()
        self.method.addItems(METHODS)
        self.method.setToolTip(
            "Injection: the amplifier's input shorted, a small current pushed into its output\n"
            "through Rs; one sweep, no load switching (recommended).\n"
            "Two loads: the amplifier driven at its input, its output measured on R1, then on\n"
            "R2 (you are asked to swap them, with the generator off).")
        self.channel = QComboBox()
        self.channel.addItems(CHANNELS)
        self.channel.setToolTip("The channel being measured; its sweep replaces the stored one.\n"
                                "Measure Left, rewire, then Right: both stay on the plot.")
        self.rs = QDoubleSpinBox()
        self.rs.setRange(RS_MIN, 1000)
        self.rs.setDecimals(2)
        self.rs.setValue(22.0)
        self.rs.setSuffix(" Ω")
        self.rs.setToolTip("Series resistor between the generator and the amplifier output\n"
                           "(10–47 Ω, ≥ 1 W; at least 10 Ω). Enter its value measured with a\n"
                           "multimeter: the result scales with it. The generator level is\n"
                           f"limited so the injected current stays under {MAX_INJECT_A_PK * 1e3:g} mA pk.")
        self.load = QDoubleSpinBox()
        self.load.setRange(0, 1000)
        self.load.setDecimals(2)
        self.load.setValue(8.0)
        self.load.setSuffix(" Ω")
        self.load.setSpecialValueText("none")
        self.load.setToolTip("The dummy load on the amplifier output during the measurement,\n"
                             "measured with a multimeter (0 = none). It is taken out of the\n"
                             "result, so Zout is the amplifier alone.")
        self.r1 = QDoubleSpinBox()
        self.r1.setRange(TWO_LOADS_R1_MIN, 1000)
        self.r1.setDecimals(2)
        self.r1.setValue(8.0)
        self.r1.setSuffix(" Ω")
        self.r1.setToolTip(f"Load for the first sweep, measured with a multimeter (at\n"
                           f"least {TWO_LOADS_R1_MIN:g} Ω: a lower load is a near short).")
        self.r2 = QDoubleSpinBox()
        self.r2.setRange(0, 1000)
        self.r2.setDecimals(2)
        self.r2.setValue(16.0)
        self.r2.setSuffix(" Ω")
        self.r2.setSpecialValueText("none (open)")
        self.r2.setToolTip("Load for the second sweep, measured with a multimeter. Two loads\n"
                           "a factor 2 apart (8 and 16 Ω, 4 and 8 Ω) are safe for a tube\n"
                           "amplifier; R2 below R1/4 (a near short) is refused; 'none' is\n"
                           "refused above 0.25 V pk (a tube amplifier must not run open\n"
                           "with signal).")
        self.fstart = QLineEdit("20")
        self.fstop = QLineEdit("100k")
        for w in (self.fstart, self.fstop):
            w.setToolTip("Hz, e.g. 20, 1k, 100k")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 30)
        self.ppd.setValue(6)
        self.ppd.setToolTip("Points per decade (log-even)")
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(AMP_MIN, GEN_MAX_VPK)
        self.amplitude.setDecimals(2)
        self.amplitude.setValue(2.0)
        self.amplitude.setSuffix(" V pk")
        # a lowered generator limit clamps the amplitude box: the running worker follows
        self.amplitude.valueChanged.connect(self._on_amplitude_changed)
        self.rs.valueChanged.connect(self._apply_amplitude_limits)
        self.r1.valueChanged.connect(self._apply_amplitude_limits)
        self.r2.valueChanged.connect(self._apply_amplitude_limits)   # BIC8-5
        self.averages = QSpinBox()
        self.averages.setRange(1, 16)
        self.averages.setValue(2)
        self.averages.setToolTip("Measurements averaged per frequency (complex). The amplifier's\n"
                                 "own noise is at the output too: average more if the curve is\n"
                                 "noisy. Hum does not average out: a point on a mains harmonic\n"
                                 "is measured beside it.")
        self.resolution = QComboBox()
        self.resolution.addItems(["12", "14", "16"])
        self.resolution.setCurrentText("14")
        self.resolution.setToolTip("14 bit (max 3.125 MSa/s) suits 20 Hz – 100 kHz. 16 bit is\n"
                                   "too slow (195 kSa/s) above ~10 kHz.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        self.form = form
        form.addRow("Method", self.method)
        form.addRow("Channel", self.channel)
        form.addRow("Series resistor Rs", self.rs)
        form.addRow("Dummy load", self.load)
        form.addRow("Load R1", self.r1)
        form.addRow("Load R2", self.r2)
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Points / decade", self.ppd)
        form.addRow("Amplitude", self.amplitude)
        form.addRow("Averages", self.averages)
        form.addRow("Resolution (bit)", self.resolution)
        form.addRow(self.simulate)
        box = QGroupBox("Sweep")
        box.setLayout(form)

        self.wiring = wiring = QLabel()
        wiring.setWordWrap(True)
        self.sketch = sketch = ZoutSketch()

        self.start_btn = QPushButton("Start sweep")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("Save CSV…")
        self.save_btn.setEnabled(False)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setToolTip("Remove both stored channels")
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
        sl = QVBoxLayout(sum_box)
        sl.addWidget(self.summary)

        # the speaker file's path, saved with the settings. Created before the choice below,
        # so a settings load reads the curve first and "File: name" is then one of the
        # choices (without the path a saved file choice could not be restored). Never shown.
        self.speaker_file = QLineEdit(self)
        self.speaker_file.hide()
        self.speaker_file.editingFinished.connect(self._on_speaker_file)
        self.speaker = QComboBox()
        self.speaker.addItems(SPEAKERS)
        self.speaker.setToolTip(
            "Predicted response on a real speaker: the level on the speaker relative to the\n"
            "level on the nominal resistive load (Amplifier tab), from the measured Zout.\n"
            "From file: frequency, |Z| and phase per line (.zma / .txt / .csv from REW, ARTA,\n"
            "LIMP, DATS …). The model is a typical two-way 8 Ω speaker.")
        self.speaker.activated.connect(self._on_speaker)
        # a settings load sets the index without 'activated': the curve follows the index
        self.speaker.currentIndexChanged.connect(self._on_speaker_index)
        spk_box = QGroupBox("On a speaker")
        spl = QVBoxLayout(spk_box)
        spl.addWidget(self.speaker)

        left = QVBoxLayout()
        for w in (wiring, sketch, box):
            left.addWidget(w)
        left.addLayout(row1)
        left.addLayout(row2)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(sum_box)
        left.addWidget(spk_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)

        # ---- plots ----
        self.zplot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq),
                                              "left": LogAxis("left", fmt_ohm)})
        self.pplot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.zplot.setLogMode(x=True, y=True)
        self.pplot.setLogMode(x=True, y=False)
        self.pplot.setXLink(self.zplot)
        self.splot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.splot.setLogMode(x=True, y=False)
        self.splot.setXLink(self.zplot)
        self.splot.setLabel("left", "On the speaker", units="dB")
        self.splot.getAxis("left").enableAutoSIPrefix(False)
        self.splot.setLabel("bottom", "Frequency")
        self.splot.hide()
        for p in (self.zplot, self.pplot, self.splot):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(70)
        self.zplot.setLabel("left", "|Zout|")
        self.pplot.setLabel("left", "Phase of Zout", units="°")
        self.pplot.getAxis("left").enableAutoSIPrefix(False)
        self.pplot.setLabel("bottom", "Frequency")
        self.legend = self.zplot.addLegend(offset=(-10, 10))
        self.zcurves, self.pcurves = {}, {}
        for ch in (0, 1):
            pen = pg.mkPen(CH_COLORS[ch], width=2)
            self.zcurves[ch] = self.zplot.plot(pen=pen, symbol="o", symbolSize=5,
                                               symbolBrush=CH_COLORS[ch], name=CHANNELS[ch])
            self.pcurves[ch] = self.pplot.plot(pen=pen, symbol="o", symbolSize=5,
                                               symbolBrush=CH_COLORS[ch])
        self.scurves = {ch: self.splot.plot(pen=pg.mkPen(CH_COLORS[ch], width=2))
                        for ch in (0, 1)}
        self.cursor = QLabel(" ")
        self.cursor.setStyleSheet("font-family: Consolas, monospace;")
        for p in (self.zplot, self.pplot, self.splot):
            p.scene().sigMouseMoved.connect(lambda pos, p=p: self._on_mouse(p, pos))
        right = QVBoxLayout()
        right.addWidget(self.zplot, 3)
        right.addWidget(self.pplot, 2)
        right.addWidget(self.splot, 2)
        right.addWidget(self.cursor)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self.method.currentIndexChanged.connect(self._on_method)
        self._method_shown = INJECTION
        self._on_method()
        self.update_from_setup()

    # ------------------------------------------------------------------ method
    def _on_method(self, *_):
        m = self.method.currentIndex()
        if m != self._method_shown:                   # each method keeps its own level
            self._amp_by_method[self._method_shown] = self.amplitude.value()
            self._method_shown = m
            self._apply_amplitude_limits()
            self.amplitude.setValue(self._amp_by_method[m])
        else:
            self._apply_amplitude_limits()
        two = m == TWO_LOADS
        for w in (self.rs, self.load):
            self.form.setRowVisible(w, not two)
        for w in (self.r1, self.r2):
            self.form.setRowVisible(w, two)
        if two:
            self.wiring.setText(
                "<b>Wiring</b> (one channel at a time): amplifier on, generator → its "
                "<b>input</b> and CH1; its output on load R1 → CH2. After the first sweep the "
                "generator goes off and you are asked to change the load to R2.")
            self.sketch.set_two_loads(True)
            self.amplitude.setToolTip(
                "Generator level at the amplifier input: small, so the output stays well\n"
                "below clipping on both loads (0.1 V pk is about 1 W from a ×20 amplifier\n"
                f"into 8 Ω). Capped at {TWO_LOADS_MAX_VPK:g} V pk and, from Max. output\n"
                f"power and the lower of R1 and R2 (a ×{TWO_LOADS_MAX_GAIN:g} gain assumed),\n"
                "lower still: the amplifier is driven at its input directly (sweep 2 at\n"
                "the same level on R2). Limited on the Amplifier tab. The measured output\n"
                "is checked too: above Max. output power the level is lowered to fit.")
        else:
            self.wiring.setText(
                "<b>Wiring</b> (one channel at a time): amplifier on, its <b>input shorted</b>, "
                "dummy load on the output.<br>Generator → CH1, and through Rs → amplifier "
                "output → CH2.")
            self.sketch.set_two_loads(False)
            self.amplitude.setToolTip(
                "Generator level. 2 V pk through 22 Ω into an 8 Ω load is about\n"
                "87 mA pk into the output (tens of mV at the output), harmless for\n"
                "the amplifier. More gives less noise; limited on the Amplifier tab\n"
                f"and to {MAX_INJECT_A_PK * 1e3:g} mA pk (amplitude ≤ {MAX_INJECT_A_PK:g} × Rs).")

    # ------------------------------------------------------------------ setup
    def _nominal(self):
        return self.setup.load_ohm() if self.setup is not None else 8.0

    def _gen_limit(self):
        return (self.setup.gen_limit_vpk() if self.setup is not None else GEN_MAX_VPK)

    def _apply_amplitude_limits(self, *_):
        """Clamp the amplitude box to the generator limit, the method cap (injection
        current / two-load level), rounded DOWN to the box's decimals, and push any
        lowering to a running sweep (review LIM6-1, BIC6-1, BIC6-4)."""
        lim = self._gen_limit()
        maxp = self.setup.max_power_w() if self.setup is not None else None
        cap = min(GEN_MAX_VPK, float(lim), method_max_amplitude(
            self.method.currentIndex(), self.rs.value(), self.r1.value(), maxp,
            self.r2.value()))
        top = max(self.amplitude.minimum(),
                  floor_to_decimals(cap, self.amplitude.decimals()))
        before = self.amplitude.value()
        self.amplitude.blockSignals(True)
        self.amplitude.setMaximum(top)
        self.amplitude.blockSignals(False)
        changed = self.amplitude.value() != before
        if self.worker is not None and self.worker.isRunning():
            if hasattr(self.worker, "set_gen_limit"):
                self.worker.set_gen_limit(lim)
            if maxp is not None and hasattr(self.worker, "set_max_power"):
                self.worker.set_max_power(maxp)
            cur = getattr(getattr(self.worker, "cfg", None), "amplitude", 0.0)
            if changed or cur > float(lim) or cur > method_max_amplitude(
                    self.method.currentIndex(), self.rs.value(), self.r1.value(), maxp,
                    self.r2.value()):
                if hasattr(self.worker, "set_amplitude"):
                    self.worker.set_amplitude(self.amplitude.value())

    def update_from_setup(self):
        if self.setup is not None:
            self._apply_amplitude_limits()
        self._redraw()                          # the speaker curve too: Load (review OD21-5)

    def _on_amplitude_changed(self, value):
        """The Amplifier tab lowered the generator limit mid-run: lower the generator too."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_amplitude(value)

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
        method = self.method.currentIndex()
        amp = self.amplitude.value()
        if method == INJECTION:
            rs = self.rs.value()
            if amp > MAX_INJECT_A_PK * rs + 1e-9:
                # the current into the powered amplifier's output is about
                # Amplitude / (Rs + Znode); worst case (Znode = 0) is Amplitude / Rs
                QMessageBox.warning(
                    self, "Unsafe injected current",
                    f"Amplitude {amp:g} V pk through Rs = {rs:g} Ω would inject up to "
                    f"{amp / rs * 1e3:.3g} mA pk into the amplifier output (limit "
                    f"{MAX_INJECT_A_PK * 1e3:g} mA pk). Lower the amplitude to "
                    f"{injection_max_amplitude(rs):g} V pk or less, or raise Rs.")
                return
        if method == TWO_LOADS:
            r1, r2 = self.r1.value(), self.r2.value()
            if r1 < TWO_LOADS_R1_MIN - 1e-9:
                QMessageBox.warning(
                    self, "Invalid load",
                    f"R1 = {r1:g} Ω is too low a load for two loads: it is a near short. "
                    f"Use at least {TWO_LOADS_R1_MIN:g} Ω (e.g. 4 and 8 Ω, or 8 and 16 Ω).")
                return
            maxp = self.setup.max_power_w() if self.setup is not None else None
            cap = two_load_max_amplitude(r1, maxp, r2)
            if amp > cap + 1e-9:
                rlo = min(r1, r2) if r2 > 0 else r1
                which = "R2" if r2 > 0 and r2 < r1 else "R1"
                QMessageBox.warning(
                    self, "Amplitude too high",
                    f"Two loads drives the amplifier's input directly: {amp:g} V pk is too "
                    f"high (a ×{TWO_LOADS_MAX_GAIN:g} amplifier into {which} = {rlo:g} Ω "
                    f"would be driven at {amp * TWO_LOADS_MAX_GAIN:g} V pk). Keep the "
                    f"amplitude at {cap:g} V pk or less (derived from Max. output power and "
                    "the lower of R1 and R2; 0.1 V pk is about 1 W from a ×20 amplifier "
                    "into 8 Ω).")
                return
            if r2 > 0 and r2 < MIN_LOAD_RATIO * r1:
                QMessageBox.warning(
                    self, "Invalid load",
                    f"R2 = {r2:g} Ω is a near short next to R1 = {r1:g} Ω: it would load the "
                    "amplifier far too heavily. Use two loads a factor 2 apart (8 and 16 Ω, "
                    "4 and 8 Ω), or 'none' (open) at a low level.")
                return
            if abs(r1 - r2) < 0.05 * r1:
                QMessageBox.warning(self, "Invalid settings",
                                    "R1 and R2 must differ (e.g. 8 and 16 Ω): Zout comes from "
                                    "the difference between the two outputs.")
                return
            if r2 == 0 and amp > OPEN_R2_MAX_VPK:
                # sweep 2 restarts the generator at the same level with no load on the
                # output: a tube amplifier must not be driven that way (review BAL4-1)
                QMessageBox.warning(
                    self, "Unsafe open load",
                    f"R2 = none (open) at {amp:g} V pk: a tube amplifier must not be driven "
                    f"with no load. Set R2, or lower the amplitude to "
                    f"{OPEN_R2_MAX_VPK:g} V pk or less.")
                return
        cfg = SimpleNamespace(
            method=method, r1=self.r1.value(), r2=self.r2.value(),
            freqs=freqs, channel=self.channel.currentIndex(), rs=self.rs.value(),
            load=self.load.value(), amplitude=amp,
            max_power=self.setup.max_power_w() if self.setup is not None else None,
            gen_limit=self._gen_limit(),
            averages=self.averages.value(), resolution=int(self.resolution.currentText()),
            simulate=self.simulate.isChecked(), mode="transfer",
            mains=self.setup.mains_hz() if self.setup is not None else 50.0,
            record_length=10000, periods=20)
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self._run_count += 1
        cfg.run = self._runs[cfg.channel] = self._run_count
        self.cfg = cfg
        self.data[cfg.channel] = []
        self.meta[cfg.channel] = dict(method=method, rs=cfg.rs, load=cfg.load, r1=cfg.r1,
                                      r2=cfg.r2, simulate=bool(cfg.simulate))
        self._redraw()
        self.cursor.setText(" ")
        self.progress.setRange(0, len(freqs) * (2 if method == TWO_LOADS else 1))
        self.progress.setValue(0)
        self.worker = ZoutWorker(cfg)
        self.worker.point.connect(self._on_point)
        self.worker.progress.connect(lambda i, n: self.progress.setValue(i))
        self.worker.status.connect(self.status.setText)
        self.worker.failed.connect(self._on_failed)
        self.worker.swap.connect(self._on_swap)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def stop(self):
        if self.is_running():
            self.worker.stop()
            self.status.setText("Stopping…")
        self._close_swap_box()

    def _on_swap(self, r1, r2):
        """Two loads: the first sweep is done and the generator is off."""
        todo = (f"Change the load on the amplifier output to R2 = {r2:g} Ω" if r2 else
                "Remove the load from the amplifier output")
        box = QMessageBox(QMessageBox.Information, "Change the load",
                          f"The first sweep (R1 = {r1:g} Ω) is done and the generator is off."
                          f"\n\n{todo}, then click OK for the second sweep.",
                          QMessageBox.Ok | QMessageBox.Cancel, self)
        box.setWindowModality(Qt.WindowModal)
        box.finished.connect(lambda res, box=box: self._swap_answer(box, res))
        self._swap_box = box
        box.open()

    def _swap_answer(self, box, res):
        if box is not self._swap_box:
            return
        self._swap_box = None
        if self.is_running():
            if box.standardButton(box.clickedButton()) == QMessageBox.Ok:
                self.worker.proceed()
            else:
                self.stop()

    def _close_swap_box(self):
        box, self._swap_box = self._swap_box, None
        if box is not None:
            box.done(0)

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
        for w in (self.method, self.channel, self.rs, self.load, self.r1, self.r2, self.fstart,
                  self.fstop, self.ppd, self.amplitude, self.averages, self.resolution,
                  self.simulate):
            w.setEnabled(not running)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Output impedance sweep failed", msg)

    def _on_finished(self):
        self._close_swap_box()
        self._release()
        self._set_running(False)
        self.save_btn.setEnabled(any(self.data.values()))
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        pts = self.data[self.cfg.channel] if self.cfg else []
        self.clipped_points = sum(1 for p in pts if p["clip"])   # the test sequence stops on it
        lost = [p for p in pts if p.get("no_ch2")]
        no1 = [p for p in pts if p.get("no_ch1")]
        if no1:
            # NaN points are not results: say so instead of "Done" alone (review BIC8-3)
            self.status.setText(self.status.text() + f"  ⚠ no signal at CH1 at {len(no1)} "
                                f"of {len(pts)} point(s), left out: check the CH1 probe "
                                "and ground, and the generator connection.")
        elif lost:
            self.status.setText(self.status.text() + f"  ⚠ no signal at CH2 at {len(lost)} "
                                "point(s): check the CH2 probe and ground, and that the "
                                "amplifier output is connected.")
        elif pts and self.cfg.method == TWO_LOADS and sum(
                abs(p["H"] / p["H1"] - 1) < SAME_OUTPUT for p in pts if p.get("H1")
                and not p.get("no_ch1")) > 0.8 * len(pts):
            self.status.setText(self.status.text() + "  ⚠ the output hardly changed between "
                                "the two sweeps: was the load changed to R2?")
        elif pts and all(p["zout"] is None for p in pts):
            self.status.setText(self.status.text() + "  ⚠ Zout reads open everywhere: is the "
                                "amplifier on and connected to Rs and CH2?")
        elif any(p["clip"] for p in pts):
            self.status.setText(self.status.text() + "  ⚠ some points clipped: lower the "
                                "amplitude.")

    def clear(self):
        self._runs = {}
        self.data = {0: [], 1: []}
        self.meta = {0: None, 1: None}
        self._redraw()
        self.cursor.setText(" ")                 # (review OD25-6)
        self.save_btn.setEnabled(False)

    # ------------------------------------------------------------------ results
    def _on_point(self, p):
        # a point still queued from an earlier sweep of this channel (cleared or measured
        # again since) is dropped; the last point of the previous channel is kept
        if p["run"] != self._runs.get(p["ch"]):
            return
        self.data[p["ch"]].append(p)
        self._redraw()

    def _redraw(self):
        nom = self._nominal()
        for ch in (0, 1):
            pts = [p for p in self.data[ch] if p["zout"] is not None and not p["clip"]]
            self.zcurves[ch].setData([p["freq"] for p in pts], [abs(p["zout"]) for p in pts])
            self.pcurves[ch].setData([p["freq"] for p in pts],
                                     [math.degrees(cmath.phase(p["zout"])) for p in pts])
            sp = self._speaker_points(ch, nom)
            self.scurves[ch].setData([f for f, _ in sp], [d for _, d in sp])
        self.splot.setVisible(self._speaker is not None)
        self._update_summary()

    # ------------------------------------------------------------------ speaker
    def _speaker_points(self, ch, nom):
        """(f, dB on the speaker re the nominal load) for channel ch's valid points."""
        if self._speaker is None:
            return []
        out = []
        for p in self.data[ch]:
            if p["zout"] is None or p["clip"]:
                continue
            d = speaker_response_db(p["zout"], speaker_at(self._speaker, p["freq"]), nom)
            if d is not None:
                out.append((p["freq"], d))
        return out

    def _on_speaker_index(self, idx):
        """None and the model follow the combo however it is set (a click or a settings
        load); a file is read in _on_speaker / _on_speaker_file, which set the index after."""
        if idx == 0:
            self._speaker, self._speaker_name = None, ""
        elif idx == 1:
            self._speaker, self._speaker_name = speaker_model, "typical 2-way 8 Ω (model)"
        else:
            return
        self.speaker_file.setText("")
        self._redraw()

    def _on_speaker(self, idx):
        if idx == 2:
            import settings_store
            path, _ = QFileDialog.getOpenFileName(
                self, "Speaker impedance", settings_store.default_folder(),
                "Impedance (*.zma *.txt *.csv *.frd *.dat);;All files (*)")
            if not path:
                self._restore_speaker_choice()
                return
            try:
                curve, has_phase = load_speaker(path)
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Speaker impedance", f"Could not read {path}:\n{e}")
                self._restore_speaker_choice()
                return
            self.set_speaker(curve, os.path.basename(path), has_phase, path)

    def _on_speaker_file(self):
        """A settings load gave the speaker file's path: read the curve again."""
        path = self.speaker_file.text().strip()
        if not path:
            return                         # no file: the saved choice (None / model) follows
        try:
            curve, has_phase = load_speaker(path)
        except (OSError, ValueError) as e:
            self.speaker_file.setText("")
            self.status.setText(f"Speaker impedance {path} not read: {e}")
            return
        self.set_speaker(curve, os.path.basename(path), has_phase, path)

    def set_speaker(self, curve, name, has_phase=True, path=""):
        """Use a speaker impedance curve (list of (f, complex Z)) for the predicted response;
        path (if from a file) is saved with the settings so the choice can be restored."""
        self._speaker, self._speaker_name = curve, name
        self.speaker.setItemText(2, f"File: {name}")
        self.speaker.setCurrentIndex(2)
        self.speaker_file.setText(path)
        said = [f"⚠ {curve.note}"] if getattr(curve, "note", "") else []       # (OD21-1)
        if not has_phase:                           # both (review OD22-6)
            said.append("no phase column, taken as 0°: the predicted response is only "
                        "approximate")
        if said:
            self.status.setText(f"{name}: {'; '.join(said)}.")
        self._redraw()

    def _restore_speaker_choice(self):
        self.speaker.setCurrentIndex(0 if self._speaker is None else
                                     1 if callable(self._speaker) else 2)

    def _update_summary(self):
        nom = self._nominal()
        lines = []
        for ch in (0, 1):
            pts = self.data[ch]
            if not pts:
                continue
            col = CH_COLORS[ch]
            m = self.meta.get(ch) or {}
            how = ("" if not m else
                   f" · two loads {m['r1']:g} / {m['r2']:g} Ω" if m["method"] == TWO_LOADS and m["r2"]
                   else f" · two loads {m['r1']:g} Ω / open" if m["method"] == TWO_LOADS
                   else f" · Rs {m['rs']:g} Ω")
            lines.append(f"<b style='color:{col}'>{CHANNELS[ch]}</b>"
                         f"<span style='color:#666666'>{how}</span>")
            no1 = [p for p in pts if p.get("no_ch1")]
            if no1:
                lines.append(f"&nbsp;&nbsp;<b>⚠ no signal at CH1</b> at {len(no1)} point(s), "
                             "left out: check the CH1 probe and the generator connection")
            lost = [p for p in pts if p.get("no_ch2")]
            if lost:
                lines.append(f"&nbsp;&nbsp;<b>⚠ no signal at CH2</b> at {len(lost)} point(s): "
                             "check the CH2 probe and ground, and the amplifier output")
            for f in REPORT_FREQS:
                z = interp_abs(pts, f)
                if z is not None:
                    lines.append(f"&nbsp;&nbsp;{fmt_freq(f)}: {fmt_ohm(z)} · DF {fmt_df(nom / z)}")
            band = [abs(p["zout"]) for p in pts if p["zout"] is not None and not p["clip"]
                    and 20 * 0.98 <= p["freq"] <= 20e3 * 1.02]
            if band:
                lines.append(f"&nbsp;&nbsp;20 Hz – 20 kHz: {fmt_ohm(min(band))} … "
                             f"{fmt_ohm(max(band))}")
            sp = [d for f, d in self._speaker_points(ch, nom) if 19.6 <= f <= 20.4e3]
            if sp:
                lines.append(f"&nbsp;&nbsp;On the speaker: {min(sp):+.2f} … {max(sp):+.2f} dB "
                             f"({max(sp) - min(sp):.2f} dB p-p)")
        z0 = interp_abs(self.data[0], 1e3)
        z1 = interp_abs(self.data[1], 1e3)
        if z0 and z1:
            lines.append(f"Right / Left at 1 kHz: {z1 / z0:.2f}×")
        if lines:
            lines.append(f"<span style='color:#666666'>DF = {nom:g} Ω (Amplifier tab) ÷ |Zout|</span>")
            if self._speaker is not None:
                lines.append(f"<span style='color:#666666'>Speaker: {self._speaker_name}; level "
                             f"re the {nom:g} Ω resistor</span>")
            note = bode_hs3.moved_note(self.data[0] + self.data[1])
            if note:
                lines.append(f"<span style='color:#666666'>{note}</span>")
        self.summary.setText("<br>".join(lines))

    def _on_mouse(self, plot, pos):
        if not plot.sceneBoundingRect().contains(pos):
            return
        x = 10 ** plot.getPlotItem().vb.mapSceneToView(pos).x()
        parts = []
        for ch in (0, 1):
            # the points drawn: a clipped one is no value (review OD25-6)
            pts = [p for p in self.data[ch] if p["zout"] is not None and not p["clip"]]
            if not pts:
                continue
            p = min(pts, key=lambda p: abs(math.log10(p["freq"] / x)))
            z = p["zout"]
            d = (speaker_response_db(z, speaker_at(self._speaker, p["freq"]), self._nominal())
                 if self._speaker is not None else None)
            parts.append(f"{CHANNELS[ch]} {fmt_freq(p['freq'])}: {fmt_ohm(abs(z))} "
                         f"{math.degrees(cmath.phase(z)):+.0f}° DF {fmt_df(self._nominal() / abs(z))}"
                         + (f" spk {d:+.2f} dB" if d is not None else ""))
        self.cursor.setText("   ".join(parts) or " ")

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
            self, "Save output impedance", os.path.join(settings_store.default_folder(),
                                                        "output_impedance.csv"), "CSV (*.csv)")
        if not path:
            return
        nom = self._nominal()
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                sims = {CHANNELS[ch]: bool((self.meta.get(ch) or {}).get("simulate"))
                        for ch in (0, 1) if self.data[ch]}
                w.writerows(dut_rows(getattr(self, "setup", None), sim_of(sims)))
                w.writerow(["# Output impedance", time.strftime("%Y-%m-%d %H:%M:%S"),
                            f"nominal {nom:g} ohm"])
                for ch in (0, 1):                 # each sweep's own settings
                    m = self.meta.get(ch)
                    if not self.data[ch] or not m:
                        continue
                    if m["method"] == TWO_LOADS:
                        w.writerow([f"# {CHANNELS[ch]}: two loads", f"R1 {m['r1']:g} ohm",
                                    f"R2 {m['r2']:g} ohm" if m["r2"] else "R2 open"])
                    else:
                        w.writerow([f"# {CHANNELS[ch]}: injection", f"Rs {m['rs']:g} ohm",
                                    f"load {m['load']:g} ohm"])
                spk = self._speaker is not None
                if spk:
                    w.writerow([f"# speaker: {self._speaker_name}",
                                "speaker_db = level on the speaker re the nominal resistor"])
                w.writerow(["channel", "freq_hz", "zout_ohm", "zout_phase_deg", "damping_factor",
                            "znode_ohm", "h_db", "h_deg", "h1_db", "h1_deg", "v1_pk", "v2_pk",
                            "clipped"] + (["speaker_db"] if spk else []))
                for ch in (0, 1):
                    for p in self.data[ch]:
                        z, zn, H, H1 = p["zout"], p["znode"], p["H"], p.get("H1")
                        d = (speaker_response_db(z, speaker_at(self._speaker, p["freq"]), nom)
                             if spk else None)
                        # a point without CH1 signal is marked, not written as NaN
                        # (review BIC8-3)
                        h_ok = cmath.isfinite(H)
                        h1_ok = bool(H1) and cmath.isfinite(H1)
                        w.writerow([CHANNELS[ch], p["freq"],
                                    "no CH1 signal" if p.get("no_ch1") else
                                    abs(z) if z is not None else "open",
                                    math.degrees(cmath.phase(z)) if z is not None else "",
                                    nom / abs(z) if z else "",
                                    abs(zn) if zn is not None else "",
                                    20 * math.log10(max(abs(H), 1e-15)) if h_ok else "",
                                    math.degrees(cmath.phase(H)) if h_ok else "",
                                    20 * math.log10(max(abs(H1), 1e-15)) if h1_ok else "",
                                    math.degrees(cmath.phase(H1)) if h1_ok else "",
                                    p["v1"], p["v2"], "yes" if p["clip"] else "no"]
                                   + ([d if d is not None else ""] if spk else []))
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
