"""
Feedback loop tab: the loop gain T(f) of an amplifier's global feedback loop and its stability
margins, measured with the loop opened at the feedback resistor's secondary end or with the
loop closed (series injection, divider foot; Wiring selector), and the compensation / load
what-if computed from the measured T (analysis in loop_gain.py).

Closed-loop wirings (see loop_gain's docstring for the maths): series injection, a 1:1
transformer's secondary between the secondary tap (Y, CH2) and Rfb's end (X, CH1), the
generator on its primary, T = −Vy/Vx; the divider foot, the end of Rk away from the cathode
lifted from ground with R_keep 47 Ω to ground, the generator and CH1 on it, CH2 on the
secondary tap, T = X/(1 − X) with X = −H·Zk/Zfb from Rk, Rfb and Cfb as entered (recomputed
from each point's H when they change). The levelling works on the injected level (X, Vx − Vy,
the foot) with |Vy/injected| = |T|, |T/(1 + T)|, |Zfb/Zk|·|T/(1 + T)| (drive_gain).

Wiring (power off and the capacitors discharged before rewiring; only for amplifiers with an
output transformer - an OTL or a DC-coupled global loop must not be opened this way):

    V1 cathode ──┬──[Rfb || Cfb]──┬── X ◄── HS3 generator (offset 0 V)
                 │                ├──────► CH1  Vx
                [Rk]        [R_keep 47 Ω]
                 │                │
                gnd              gnd
    secondary tap (Rfb lifted) ──┬──────────► CH2  Vy
              [dummy load (|| C under test), or open]
    secondary common ────────────┴── gnd = HS3 ground
    amplifier input shorted (or its normal source impedance)

T = −Vy/Vx = −CH2/CH1 (closed loop = A/(1 + T); with negative feedback T is real and positive
at mid-band). A full sweep: an idle check with the generator off (an amplifier that
oscillates on its own with the loop open stops the run), 1 kHz (or the sweep end nearest it)
at 5 mV pk (no signal at CH1, none at CH2, clipping: the run stops with the reason), up to the
stop frequency, down to the start frequency, then points bisecting every crossover and ±180°
crossing
(loop_gain.refine_points, two passes). At each point the injected level is chosen so the
amplifier output stays near the Vy target, Vx = Vy target / |T| of the neighbouring point
(2 mV … Vx max at X), and measured again lower when the output is over twice the target,
clipped or distorted (three times at one point stop the run); an output above Vy max (or
above Max. output power into the load, Amplifier tab) stops the run at once. Half the level
answers two questions: a residual at CH2 that keeps its volts is hum, noise or an oscillation
(which stops the run), not distortion; a reading far below the output expected, or after a
point without CH2, that does not fall is hum on a lead that is off, not the output. A slow
wander of the output (below 20 Hz) is not counted as a residual while it is smaller than the
target. The generator stays on between points and ramps down at the end, also on Stop.
Resolution per band:
16 bit up to 60 kHz, 14 bit up to 1 MHz, 12 bit above. Points without a valid T (no signal
at CH1 or CH2) are NaN: left out of the margins; three in a row without CH1, or without CH2
(whose output is then not watched, and never measured again higher), stop the run. A point on
a mains harmonic (50, 100 Hz …), where a floating lead's hum passes for a signal, does not end
such a row nor set the next point's level higher.

Live trim repeats 12 points from fc_HF/3 to 3·f180_HF of the last full sweep until Stop and
shows PM, GM and Ms (against the full sweep) while a trimmer is turned or Cfb changed.

What-if (computed, nothing is driven): new Rfb / Cfb, a plate step network, another load
(R, R ∥ C, C alone, open, a Zobel, a speaker curve) with the secondary's source impedance Zs
from two runs at different loads (this sweep and a stored reference), or from the Bias &
balance tab's output transformer model and the tubes' plate resistance; the predicted T′, its
margins against the measured ones, the closed-loop change (on the Bode tab's sweep when
there is one) and the square wave (from the Square & stability tab's last record, else
"loop only"). Suggest Cfb searches E12 values 0 … 1 nF over a set of loads.
From the Bode tab: lower bounds of the margins from the closed-loop peak, and T from an
open-loop and a closed-loop reference sweep (T = H_ol/H_cl − 1).
"""

import cmath
import csv
import math
import os
import threading
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QThread, Signal
from PySide6.QtGui import QFont, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QStackedWidget, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

import bode_hs3
import loop_gain as lg
import step_analysis as sa
import theme
from bode_refs import RefSlot, valid_points
from dut_info import dut_rows
from hs3_common import HS3_FS_MAX, Aborted, driver_error, probe_factors, wait
from power_tab import LogAxis
from si_units import fmt_freq, parse_freq

OWNER = "Feedback loop"
GEN_FMIN, GEN_FMAX = 1.0, 2e6
GEN_MAX_VPK = 12.0          # the HS3 generator's own maximum
GEN_MIN_VPK = 1e-4          # lowest generator amplitude the worker sets
F_REF = lg.F_REF            # mid-band reference: the first point, polarity, feedback amount
FIRST_VX = 5e-3             # V pk at X for the first point (1 kHz)
VX_MIN = 2e-3               # V pk at X: the lowest injected level of the levelling …
VX_MIN_RELEVEL = 2e-4       # … and of a re-level (an output still too high)
VY_HIGH = 2.0               # output above this × the target: measured again lower
DIP_SPAN = 10 ** 0.35       # dip_t(): this far back, and
DIP_SLOPE = 30.0            # dB per decade: |T| falling faster may be a dip
VY_LOW = math.sqrt(2.0)     # output below target / this (−3 dB): measured once more, higher
RELEVEL_TRIES = 3           # lowerings at one point before the run stops
DEAD_IN_ROW = 3             # points in a row without a signal at CH1 (or CH2) stop the run
MIN_T_FIRST_DB = -26.0      # |T(1 kHz)| below this: no loop gain at CH2 (dead / not connected)
MID_BAND = 10.0             # a first point within this factor of 1 kHz is mid-band: the −26 dB
                            # test applies there too; farther out |T| may be small (FL13-3/4)
KDIV_STEP = 2.0             # the generator scale moves at most this factor per point once a
                            # reading set it (a lead coming off mid-point; review FL13-1)
LOST_STEP = 0.5             # each point in a row without CH2 signal (lead off?) scales the next
                            # point's drive by this, as |T| may rise unwatched (lead off near a
                            # resonance gave 2.2 × target at 3–5 points per decade)
CH2_MIN = 2e-5              # Vy below this × Vx (or CH2_FLOOR_V): no signal at CH2
CH2_FLOOR_V = 1e-5
CH2_SEEN = 10.0             # a point without CH2 signal counts towards the DEAD_IN_ROW stop only
                            # when the output expected from the last valid T is this many times
                            # CH2's floor; below it is a band end under the noise, left out
                            # (review FL12-1)
DIST_MAX = 0.10             # CH2 fit residual above this share of the fundamental: distorted
DIST_MIN_V = 0.02           # … checked from this output level up (V pk; below it only for an
                            # oscillation, OSC_LINE_V; review FL18-1)
OPEN_VY_MAX = 0.5           # V rms: highest Vy target with the load open (small signal only)
KDIV_GUESS = 0.48           # X / generator before the first point: 50 Ω into R_keep 47 Ω
GEN_R = 50.0                # Ω, the HS3 generator's output resistance (simulator)
R_KEEP = 47.0               # Ω, R_keep from X to ground (simulator)
REFINE_PASSES = 2           # bisection passes after the sweep …
REFINE_MAX = 30             # … with at most this many points each
TRIM_AT = ((3, 1.15), (2, 1.15))        # … and up to so many more at the f180 and the fc of the
                            # passes before, as long as they are this near to the present one:
                            # a resonance there lies between the sweep's points (FL25-1)
TRIM_NEW = 1.005            # a crossing this near to a point of the pass has its point
TRIM_CROSS = 3              # fc: so many places where |T| crosses 1 get these points (FL27-4)
TRIM_BEYOND = 0.35          # a new point above the sweep's end: so much of its level first (FL27-1)
TRIM_MOVED = 1.05           # f180 this far from the sweep's: a full sweep has to tell
TRIM_POINTS = 12            # live trim: points per pass, fc_HF/3 … 3·f180_HF
RES16_F_MAX = 60e3          # 16 bit up to here (195 kSa/s) …
RES14_F_MAX = 1e6           # … 14 bit up to here (3.125 MSa/s), 12 bit above
LF_SLOW = 20.0              # below: 10 settling periods, 10-period records
IDLE_FS, IDLE_N = 10e6, 65536   # idle check: 12 bit, 6.5 ms of CH2
IDLE_RANGE = 2.0            # V, CH2 range of the idle check
RECORD_N = 10000            # samples per capture (as the Bode tab)
SIM_SETTLE = 0.005          # s per point in Simulate
CFB_LOAD_CS = (0.1e-6, 0.22e-6, 0.47e-6, 1e-6, 2.2e-6)   # Suggest Cfb: C across the load …
CFB_C_ALONE = 0.47e-6                                     # … and a capacitor alone
WHATIF_PPD = 48             # what-if grid: the measured T interpolated onto this many points
                            # per decade, the network / load factors exact on it (a load
                            # resonance is sharper than the sweep's grid)

MODES = ["Full sweep", "Live trim"]
WIRINGS = ["Loop opened at the Rfb end", "Series injection (transformer)",
           "Divider foot (no transformer)"]
OPEN_W, SERIES_W, FOOT_W = range(3)
KDIV_GUESSES = (KDIV_GUESS, 0.9, KDIV_GUESS)   # injected level / generator before the 1st point
DRIVE_NAMES = ("at X", "injected", "at the foot")
DRIVE_LABELS = ("Vx max", "Injection max", "Vf max")
FIRST_VY = 10 * FIRST_VX    # V pk: the first point aims at this output (|T| taken as 10), at
                            # most half the Vy target (first_vy; review FL11-6)
T_GUESS = 10.0
GAIN_MAX = 40.0             # the largest plausible |Vy / injected level| at a first point far
                            # above mid-band: |T| with the loop opened (32 dB), the closed loop's
                            # peaking |T/(1 + T)| near the HF crossover with a C across the load
                            # (up to ~17 seen). The blind retry of such a point is sized for it
                            # (reviews FL14-1, XC14-1)
RETRY_VY_MIN = 0.3 * math.sqrt(2)   # V pk (0.3 V rms, the default target): that retry
                            # aims at VY_HIGH × the larger of the target and this at GAIN_MAX,
                            # never above Vy max; twice 0.3 V rms is small signal for any
                            # amplifier. For the target alone it was no higher than the first
                            # point's own level up to 0.106 V rms: never made (review FL15-3)
MIX_RATIO = 2.0             # an averaged point whose captures' CH2 amplitudes differ by more than
                            # this (or one of them without signal) is a lead that came off or back
                            # during it: a mix (reviews FL13-1, FL14-2) …
MIX_HUM_SEP = 0.5           # … tested only where no mains harmonic is within this many bins of f:
                            # nearer, the hum is in f's own term of each capture (review FL15-1)
DIST_HUM_HARMONICS = 6      # the distortion residual fits mains hum up to this harmonic (300 Hz,
                            # 360 Hz), however far from f: hum is not distortion (review XC14-2) …
DIST_HUM_SEP = 0.1          # … and however near, down to this many bins (1 / record time) from f
DIST_HARM_K = 3             # … but not one within DIST_HARM_SEP bins of f's 2nd … this harmonic:
DIST_HARM_SEP = 0.5         # that is the distortion itself (clipping at 100 Hz: its 3rd is 300 Hz;
DIST_HUM_KEEP = 2           # review FL15-2). The mains fundamental and 2nd harmonic (heaters, the
                            # rectifier's ripple: the strongest hum) are always fitted
KEEP_EXP = 0.5              # A reading in doubt is measured again at half the level: the
                            # generator's signal and the distortion it makes fall with it, what
                            # else is in CH2 (hum, noise, an oscillation) keeps its volts.
                            # Kept: it fell by less than the level ratio to this power, halfway
                            # in dB between the two (0.71 at half the level; review FL18-1)
HUM_LEVEL_SPAN = 4.0        # the hum verdict of a stop: only over readings at levels this far
HUM_DIST_MAX = 1.0          # apart, from a residual no larger than the output (review FL17-2)
OSC_LINE_V = 5e-3           # V rms at CH2's input: a line in the residual from here up that
                            # keeps its volts is an oscillation (half the idle check's
                            # OSC_WARN; the HS3's own lines are about 1 mV). Hum that stays
                            # stops the run only from DIST_MAX of the Vy target up; below it is
                            # as at a band end (reviews FL18-1/3/4). Spread noise only from the
                            # target itself up: as large as the output it moves T by 1 % (one
                            # part in the root of RECORD_N; review FL19-3)
LINE_SPAN = 0.02            # a line: the strongest cluster this wide (share of the band). It
                            # holds nearly all of an oscillation …
LINE_MIN = 0.045            # … and at least this share of what is off the harmonics: 3-3.7 %
                            # of white noise is in its strongest cluster, 5 % and more of an
                            # oscillation that swings by ±50 kHz (review FL19-3)
SIDE_K = 2                  # supply ripple on the amplifier's gain: lines at f ± 1 … this ×
                            # the mains. They belong to the output and fall with it: no
                            # oscillation (review FL19-4). No more of them: at a low f an
                            # oscillation may alias there
SLOW_F = sa.MB_BAND[1]      # Hz: below this an output wanders with the mains voltage (or it
                            # motorboats). That is no harmonic of f and no RF oscillation: no
                            # part of the residual while it is smaller than the Vy target
                            # (what falls on f's own harmonics still is; review FL18-1)
SLOW_TAPER = 7.0            # … as far as it explains what the spectrum (tapered: Hann) shows less
                            # of than the fit: a ramp has 4 × its share in the spectrum, a pop at
                            # an end of the record, which the taper hides, 8 × and more
MASK_BINS = 2.5             # the residual's spectrum (Hann): a line at a known frequency is
                            # within this many bins of it …
MAINS_TOL = 5e-3            # the real mains is at most this share off nominal (0.25 Hz; mostly
                            # some hundredths of a hertz: real_mains; review XC18-3) …
MAINS_PARTS = (1.0, 2.0, 5.0)   # s: looked for in this much of a longer record first …
MAINS_WOB = 3e-4            # … and moves by less than this within a record: a mains harmonic
                            # is also within this share of its frequency. Wider, up to half of
                            # the band at 1 Hz is 'hum', and an oscillation that aliases there
DRIFT_SEP = 1.5             # bins a mains harmonic is clear of f's to show the real mains
MAINS_K, MAINS_LOW = 60, 20     # mains harmonics looked for (3 kHz: rectifier buzz); those
                            # above MAINS_LOW, weak, do not claim a harmonic of f …
LONE_PERIODS = 10           # a record of fewer mains periods than this does not separate the
                            # mains harmonics (± MASK_BINS each): all below 3 kHz was hum, an
                            # oscillation there too. One line is told from them by its frequency:
LONE_OFF = 0.25             # this many bins …
LONE_TOL = 1e-3             # … and this share of it away from every mains harmonic,
LONE_REST = 0.05            # and pure: one sine leaves no more than this share of the power
                            # within MASK_BINS of it (review FL20-2)
OWN_K = 50                  # … of which this many are looked for
CH2_DOUBT = 0.5             # A reading below this × the output the last valid T expects, after
                            # a point without CH2, or with no valid T yet (the first point:
                            # 1 kHz is a mains harmonic, and buzz of 0.2 mV there read as
                            # |T| = −25 dB; review FL19-1) may be hum on a floating tip,
                            # whatever its frequency (the mains is not exactly 50 Hz: what the
                            # fit leaves of it leaks into other points). It is checked at half the
                            # level, and so is the reading kept (_follows; reviews FL17-1,
                            # FL18-2, XC18-1)
CH2_UP = 1.5                # … which is raised by at most this (or to the level at which the
                            # last valid T expects the target)
CH2_XTALK = 3e-3            # a reading below this × the expected output is what couples from
                            # the generator into a floating tip (it follows the level): no
                            # signal at CH2. No loop falls 50 dB in one step (four poles: 27 dB
                            # at 3 points per decade, an OPT's notch 34 dB). From a few tenths
                            # of a pF up it is above this and passes as an output
CH2_OVER = 5.0              # a reading that did not follow the level, off the mains harmonics,
                            # counts as lost only with this × as much expected: below that it
                            # is a band end where the hum's leakage hides the output
FOLLOW_SHARE = 0.93         # CH2 follows the generator: this share of the readings' power is
                            # one and the same CH2/CH1 at every level …
FOLLOW_SHARE_1 = 0.97       # … and this where no output is expected yet and the residual is
FOLLOW_BURIED = 2.0         # more than this × the reading (V rms), as on a floating tip (3-12 ×;
                            # a real output with 30 % of buzz on f: up to 2 ×). Hum there need
                            # not have another phase in the next reading: 1 kHz is the 20th
                            # harmonic of a mains some hundredths of a hertz off nominal and
                            # turns by a few degrees. A line that stands still has a share of
                            # 0.93 over three readings and 0.91 over five, and passed when it
                            # also read 10 % less at half the level; for 0.97 it must be about
                            # 25 % less, both times (review FL19-1)
FOLLOW_HUM_S2 = 0.15        # … or, where hum may be in f's own term (an averaged point), this
FOLLOW_HUM_COH = 0.3        # share goes with the level squared (S² of S² + H²) and this one is
                            # in phase with CH1: an output as large as the hum passes (review
                            # FL18-6), hum alone that drifts does not
FIRST_PROBE = 16.0          # series injection / divider foot: a first point away from mid-band is
                            # measured at 1/this of its level first, its level then sized from the
                            # gain seen (near a closed loop's peaking it went to 2 × Vy max;
                            # review FL16-4)
WHATIF_START = "Set new values on the left and click Predict."
REVERSED = ("Positive feedback: with the leads as they are the loop latches or oscillates. Swap "
            "the feedback leads (secondary or OPT primary) and sweep again; ")
BOUND_FALL = 6.0            # dB: Margin bounds: the response has fallen this far at both ends
FOOT_TOL = 0.02             # divider foot: Rk/Rfb taken as known to ±2 % for the polarity and
                            # the feedback amount at the reference (review FL11-2)
SIM_KTR = 1.0               # Simulate, series injection: injected voltage / generator
REPORT_FONT_SCALE = 1.15        # the result, what-if and Suggest Cfb texts
WIRING_TEXTS = (
    "<b>Wiring</b> (power off to rewire): lift the secondary end of Rfb (with Cfb) = X; "
    "R_keep 47 Ω from X to ground; generator → X and CH1; CH2 → the secondary tap Rfb came "
    "from; dummy load on; amplifier input shorted. Both 1:1, DC.",
    "<b>Wiring</b> (power off to rewire): the loop stays closed. Lift the secondary end of "
    "Rfb (with Cfb) and put an injection transformer's secondary between it (X) and the "
    "secondary tap it came from (Y); generator → the transformer's primary; CH1 → X, "
    "CH2 → Y; dummy load on; amplifier input shorted. Both 1:1, DC.",
    "<b>Wiring</b> (power off to rewire): the loop stays closed, no transformer. Lift the "
    "end of Rk away from V1's cathode (the foot, F) from ground; R_keep 47 Ω from F to "
    "ground; generator → F and CH1; CH2 → the secondary tap (Rfb stays); dummy load on; "
    "amplifier input shorted. Rk below is the resistance from the cathode to F. Both 1:1, DC.",
)
_CHECK_HEAD = ("Needed before a run on the HS3 (not in Simulate):\n"
               "• an amplifier with an output transformer (not an OTL or a DC-coupled loop)\n"
               "• the wiring was changed with the power off and the capacitors discharged\n")
_CHECK_TAIL = ("• the dummy load is connected (or 'open' set: small signal only)\n"
               "• the amplifier input is shorted (or has its normal source impedance)\n")
WIRING_CHECKS = (
    _CHECK_HEAD + "• R_keep (47 Ω) from X to ground is fitted\n" + _CHECK_TAIL +
    "After the test reconnect Rfb (swapped if the polarity was positive) and check\n"
    "with the Square wave and the Oscillation check.",
    _CHECK_HEAD + "• the injection transformer (1:1 audio or line transformer, flat over the\n"
    "  sweep; its primary on the generator, its secondary in series with Rfb) is fitted\n"
    "• the amplifier is stable with the loop closed (it stays closed for the test)\n"
    + _CHECK_TAIL + "After the test reconnect Rfb to the secondary tap directly.",
    _CHECK_HEAD + "• R_keep (47 Ω) from the foot of Rk to ground is fitted (it carries the\n"
    "  cathode current)\n"
    "• Rk, Rfb and Cfb (Feedback network) are the values fitted, measured if possible\n"
    "• the amplifier is stable with the loop closed (it stays closed for the test)\n"
    + _CHECK_TAIL + "After the test reconnect the foot of Rk to ground.",
)
VIEWS = ["Nyquist (compressed)", "Nichols", "Closed-loop change", "Square wave"]
LOAD_KINDS = ["As measured", "Resistor", "R ∥ C", "C alone", "Open (no load)",
              "R + Zobel", "Speaker (typical 2-way model)", "Speaker file…"]
LK_SAME, LK_R, LK_RC, LK_C, LK_OPEN, LK_ZOBEL, LK_MODEL, LK_FILE = range(8)
ZS_SOURCES = ["None", "This sweep + Ref 1", "This sweep + Ref 2", "Ref 1 + Ref 2",
              "Output transformer model"]
ZS_MODEL = 4               # Zs from the Bias & balance tab's transformer model and ra-a
BODE_SOURCES = ["Ref 1", "Ref 2", "Ref 3", "Ref 4", "Current sweep"]

T_COLOR = "#1f77b4"
PH_COLOR = "#d62728"
S_COLOR = "#888888"
PRED_COLOR = "#9467bd"
TRIM_COLOR = "#b8860b"
MARK_COLOR = "#cc0000"
VERDICT_COLORS = dict(good="#2ca02c", marginal="#b35900", poor="#cc0000",
                      unknown="#666666", none="#666666")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def resolution_for(f):
    """Resolution of a point at f: 16 bit up to 60 kHz, 14 bit up to 1 MHz, 12 bit above."""
    return 16 if f <= RES16_F_MAX else 14 if f <= RES14_F_MAX else 12


def sweep_grid(fstart, fstop, ppd, f_ref=F_REF):
    """(first, up, down): the first frequency (f_ref when inside the sweep, else the sweep end
    nearest it: fstop below f_ref, fstart above), the points above it in rising order and the
    points below it in falling order. ppd points per decade at 10^(k/ppd), fstart and fstop
    included."""
    k0 = math.ceil(math.log10(fstart) * ppd - 1e-9)
    k1 = math.floor(math.log10(fstop) * ppd + 1e-9)
    grid = {float(f"{10 ** (k / ppd):.6g}") for k in range(k0, k1 + 1)}
    grid = {f for f in grid if fstart * (1 + 1e-9) < f < fstop * (1 - 1e-9)}
    grid |= {fstart, fstop}
    # a sweep wholly below (above) f_ref starts at its end nearest f_ref, where the loop gain
    # is nearest mid-band, not at the start frequency where |T| may be small (review FL11-5)
    first = min(max(f_ref, fstart), fstop)
    grid = sorted(f for f in grid if abs(f / first - 1) > 1e-9)
    return first, [f for f in grid if f > first], [f for f in grid if f < first][::-1]


def first_vy(target_pk):
    """The output the first point aims at (V pk): FIRST_VY, at most half the Vy target, so a
    low target or a large loop gain does not put it above twice the target (review FL11-6)."""
    return min(FIRST_VY, target_pk / 2)


def foot_reference(m, tol=FOOT_TOL):
    """Divider foot: the polarity and the feedback amount at the reference against an error
    e (±tol) in Rk/Rfb as entered. T is computed from X = −H·Zk/Zfb; a true X·(1 + e) gives
    T·(1 + e)/(1 − e·T), so where |T| is large a percent or two can turn the phase past ±90°
    or move the amount by several dB (review FL11-2). The margins dict m (of a margins() run
    with polarity_check=False) gets feedback_range_db (lo, hi; hi inf when unbounded) and,
    when the polarity could flip or already reads positive, polarity 'uncertain' with a
    warning: never 'swap the leads' from a closed-loop wiring that ran stable."""
    t = m.get("t_ref")
    if t is None or not len(m["f"]) or not cmath.isfinite(complex(t)):
        return m
    t = complex(t)
    fbs, pos = [], m["polarity"] == "positive"
    es = list(np.linspace(-tol, tol, 41))
    e_near = t.real / abs(t) ** 2               # 1 − e·T is smallest here: |T′| largest
    if -tol < e_near < tol:
        es.append(e_near)
    for e in es:
        d = 1 - e * t
        if abs(d) < 1e-9:                       # the amount is unbounded within ±tol
            fbs.append(math.inf)
            pos = True
            continue
        tt = t * (1 + e) / d
        fbs.append(20 * math.log10(max(abs(1 + tt), 1e-12)))
        if abs(tt) >= 1 and abs(math.degrees(cmath.phase(tt))) > 90:
            pos = True
    m["feedback_range_db"] = (min(fbs), max(fbs))
    if pos and m["polarity"] != "unknown":
        pct = f"{tol * 100:g} %"
        if m["polarity"] == "positive":
            why = (f"T at {fmt_freq(m['f_ref'])} reads {m['t_ref_deg']:.0f}°. With the divider "
                   "foot the loop is closed and the amplifier ran stable, so this points to Rk, "
                   "Rfb or Cfb not as entered, not to swapped feedback leads.")
        else:
            why = (f"With the divider foot an error of {pct} in Rk or Rfb could turn the phase "
                   f"of T at {fmt_freq(m['f_ref'])} past ±90° (|T| "
                   f"{20 * math.log10(abs(t)):.1f} dB).")
        m["polarity"] = "uncertain"
        m["warnings"].insert(0, why + " The polarity and the feedback amount cannot be told "
                             "reliably: check Rk and Rfb, or measure with the loop opened at "
                             "the Rfb end.")
    return m


def feedback_range_text(m, tol=FOOT_TOL):
    """' (lo … hi dB for ±2 % in Rk/Rfb)' for a divider-foot result (review FL11-2), else
    ''; ' (lo dB or more …)' when the top is unbounded or more than 20 dB above."""
    r = m.get("feedback_range_db")
    if not r:
        return ""
    lo, hi = r
    span = (f"{lo:.1f} dB or more" if not math.isfinite(hi) or hi - lo > 20 else
            f"{lo:.1f} … {hi:.1f} dB")
    return f" ({span} for ±{tol * 100:g} % in Rk/Rfb)"


def drive_gain(wiring, T, zr=1.0):
    """|Vy / injected level| for a loop gain T: |T| with the loop opened, |T/(1 + T)| for
    series injection (Vinj = Vx − Vy), |Zfb/Zk|·|T/(1 + T)| at the divider foot (zr =
    |Zfb/Zk|)."""
    T = complex(T)
    if wiring == OPEN_W:
        return abs(T)
    g = abs(T / (1 + T)) if T != -1 else math.inf
    return g * zr if wiring == FOOT_W else g


def drive_of(wiring, vx, H):
    """The injected level of a point from CH1 (vx, V pk) and H = CH2/CH1: X for the opened
    loop, the foot for the divider foot, |Vx − Vy| = vx·|1 − H| for series injection."""
    if wiring == SERIES_W and H is not None and cmath.isfinite(H):
        return vx * abs(1 - H)
    return vx


def t_of(wiring, H, f, rk, rfb, cfb):
    """T from H = CH2/CH1 of a point: −H (opened loop, series injection), from Zk and Zfb at
    the divider foot (loop_gain.t_from_foot)."""
    if wiring == FOOT_W:
        return complex(lg.t_from_foot(H, rk, lg.z_fb(f, rfb, cfb)))
    return -H


def _h_of(r):
    """H = CH2/CH1 of a measure_point result, None without a valid gain and phase."""
    if not _finite(r.get("gain_db"), r.get("phase_deg")):
        return None
    return 10 ** (r["gain_db"] / 20) * cmath.exp(1j * math.radians(r["phase_deg"]))


def _t_point(p):
    """T (complex) of a tab point with a valid |T| and ∠T."""
    return 10 ** (p["gain_db"] / 20) * cmath.exp(1j * math.radians(p["phase_deg"]))


def _finite(*v):
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def points_t(points):
    """(f, T) arrays from tab points or reference points: |T| in gain_db, ∠T in phase_deg;
    NaN where a point has no valid value."""
    f = np.array([float(p["freq_hz"]) for p in points], float)
    T = np.array([10 ** (p["gain_db"] / 20) * cmath.exp(1j * math.radians(p["phase_deg"]))
                  if _finite(p.get("gain_db"), p.get("phase_deg")) else complex(np.nan, np.nan)
                  for p in points], complex)
    return f, T


def t_near(f, T, fn):
    """T at fn from the valid points (f, T): interpolated between them, beyond them the T of
    the nearest (as the grid's next level after a point on a mains harmonic is no higher than
    the last valid point off them gives; review FL17-1). NaN without a valid point."""
    f = np.asarray(f, float)
    T = np.asarray(T, complex)
    ok = np.isfinite(f) & (f > 0) & np.isfinite(T)
    if not ok.any() or not fn > 0:
        return complex(np.nan, np.nan)
    f, T = f[ok], T[ok]
    t = lg.interp_t(f, T, [fn])[0] if len(f) >= 2 else complex(np.nan, np.nan)
    if not cmath.isfinite(t):
        t = T[int(np.argmin(np.abs(np.log(f / fn))))]
    return complex(t)


def dip_t(points):
    """The T that sets the next level going up after a dip of |T| (an output transformer's
    notch): the largest |T| of the points within DIP_SPAN of the last one, when |T| fell faster
    than DIP_SLOPE between two of them, else None. The level of the dip itself drove the
    resonance beside it to 10 × the target (review FL22-8). points: the valid ones, in order."""
    last = points[-1]["freq_hz"]
    near = [p for p in points if p["freq_hz"] * DIP_SPAN >= last]
    for a, b in zip(near, near[1:]):
        step = math.log10(b["freq_hz"] / a["freq_hz"])
        if step > 0 and a["gain_db"] - b["gain_db"] > DIP_SLOPE * step:
            return max((_t_point(p) for p in near), key=abs)
    return None


def run_load(points):
    """(R Ω or 0 = open, C F) of the run the points come from; None when not recorded (a
    reference loaded from a CSV file)."""
    for p in points:
        if _finite(p.get("load_r")):
            return float(p["load_r"]), float(p.get("load_c") or 0.0)
    return None


def sim_tag(points):
    """Whether the points were measured in Simulate (True) or on the HS3 (False); None when
    not recorded (T from the Bode tab, a file) (reviews FL11-7, XC12-1)."""
    for p in points or ():
        if p.get("simulate") is not None:
            return bool(p["simulate"])
    return None


def load_z(f, load):
    """Impedance of a run's load (R, C) at f; OPEN for no load."""
    r, c = load
    return lg.load_z(f, r if r > 0 else None, c if c > 0 else None)


def load_text(load):
    r, c = load
    if r <= 0 and c <= 0:
        return "open"
    parts = [f"{r:g} Ω"] if r > 0 else []
    if c > 0:
        parts.append(f"{c * 1e6:.3g} µF" + ("" if parts else " alone"))
    return " ∥ ".join(parts)


def fmt_c(c):
    if c is None:
        return "–"
    if c == 0:
        return "none"
    return lg._fmt_c(c)


def _fmt(v, spec, unit="", none="–"):
    return f"{v:{spec}}{unit}" if _finite(v) else none


def dense_t(f, T, ppd=WHATIF_PPD):
    """(f, T) on a denser grid for the what-if: the valid measured points plus ppd points
    per decade between them, T interpolated (|T| dB and phase linear in log f); NaN inside a
    wide hole of the sweep (loop_gain.wide_gaps), so that margins() sees it (FL23-1)."""
    f0, T0 = np.asarray(f, float), np.asarray(T, complex)
    ok = np.isfinite(T0) & np.isfinite(f0) & (f0 > 0)
    f, T = f0[ok], T0[ok]
    if len(f) < 2:
        return f, T
    lo, hi = f.min(), f.max()
    n = max(2, int(math.ceil(math.log10(hi / lo) * ppd)) + 1)
    fd = np.unique(np.concatenate([f, np.geomspace(lo, hi, n)]))
    return fd, lg.interp_t(f0, T0, fd, gaps=True)


def vy_cap_pk(cfg):
    """Highest allowed output (V pk): Vy max, and Max. output power into the run's load (or
    the Amplifier tab's load when the run's is open)."""
    cap = cfg.vy_max_rms
    p = getattr(cfg, "max_power", None)
    if p and p > 0 and cfg.r_power > 0:
        cap = min(cap, math.sqrt(p * cfg.r_power))
    return cap * math.sqrt(2.0)


def trim_grid(lo, hi, f180, f, T=None):
    """Frequencies of a live-trim pass: TRIM_POINTS spread from lo to hi, one of them just
    above f180, where a larger Cfb moves it; each on the nearest frequency of the sweep, so
    that what the trimmer changed is told from the sweep's own reading there, not from a line
    between two of its points (review FL24-1). T: the sweep's; its wide gaps get points close
    enough to fill them, should the signal be back (review FL25-2)."""
    x = np.geomspace(lo, hi, TRIM_POINTS)
    if f180:
        x[np.argmin(np.abs(np.log(x[1:-1] / (1.15 * f180)))) + 1] = 1.15 * f180
    at = np.asarray(f, float)[np.argmin(np.abs(np.log(np.divide.outer(x, f))), axis=1)]
    x = np.where(np.abs(np.log(at / x)) < math.log(x[1] / x[0]) / 2, at, x)
    for a, b in lg.wide_gaps(f, T) if T is not None else ():
        a, b = max(a, lo), min(b, hi)
        if b > a:
            n = int(math.log(b / a) / math.log(lg.GAP_RATIO) * 1.01) + 1
            x = np.concatenate([x, np.geomspace(a, b, n + 1)[1:-1]])
    return [float(v) for v in np.unique(x)]


def trim_extra(extra, freqs, hf):
    """The points a pass takes besides freqs: at the f180 and the fc of the pass before (hf: its
    margins, None: none), and those of earlier passes still near them (review FL25-1). Where |T|
    crosses 1 more than once, at each: with a point only at the one the margin came from, that
    moved to the other one in every second pass (review FL27-4)."""
    out, at = [], []
    for key, (n, near) in zip(("f180_hz", "fc_hz"), TRIM_AT):
        if hf and hf[key]:
            at.append((hf[key], n, near))
    fc = at[-1][0] if hf and hf["fc_hz"] else None
    others = sorted((x["f_hz"] for x in (hf or {}).get("crossovers", ()) if fc
                     and abs(math.log(x["f_hz"] / fc)) > math.log(TRIM_AT[1][1])),
                    key=lambda x: abs(math.log(x / fc)))
    at += [(x, *TRIM_AT[1]) for x in others[:TRIM_CROSS - 1]]
    for x, n, near in at:
        keep = [e for e in extra if abs(math.log(e / x)) < math.log(near)]
        if all(abs(math.log(e / x)) > math.log(TRIM_NEW) for e in (*keep, *freqs)):
            keep = [float(x), *keep]
        # the newest first: those at a crossing that has moved on go
        out += [e for e in keep[:n] if e not in out]
    return out


def trim_warning(t, full, lost=()):
    """What limits the margins t of a live-trim pass, full being the full sweep's; "" for
    nothing. lost: where the pass lost two or more points in a row (loop_gain.lost_runs). On the
    screen and in the results file (reviews FL26-2, FL26-5, FL27-2)."""
    def parts(gaps):
        return "no valid T " + ", ".join(
            dict.fromkeys(f"{fmt_freq(x)} to {fmt_freq(y)}" for x, y in gaps))
    gaps = [(a, b) for a, b in full.get("holes", ()) if b > (full.get("f_ref") or 0.0)]
    steep = any(w.startswith("The phase changes by") for w in t.get("warnings", ()))
    t, full = t["hf"], full["hf"]
    if t["unseen"] or lost:
        return "points lost: " + parts(sorted([*t["unseen"], *lost]))
    if steep:                           # margins() says where (review FL27-4)
        return ("the phase changes too much between two points where |T| is near 1: PM is "
                "uncertain, finish with a full sweep")
    x, y = t["f180_hz"], full["f180_hz"]
    if y and (not x or abs(math.log(x / y)) > math.log(TRIM_MOVED)):
        if gaps:                        # its f180 was told beside them
            return f"the full sweep has {parts(gaps)}: f180 is not compared, sweep again"
        return "f180 has moved: finish with a full sweep"
    if x and not y:
        return "the full sweep has no f180 to compare with"
    return ""


def write_sweep_csv(points, path, comments=()):
    """The sweep as CSV (sorted by frequency): f, |T| dB, ∠T, Vx, Vy, the generator level and
    the flags of every point; NaN cells empty."""
    cols = ["freq_hz", "t_db", "t_deg", "vx_pk", "vy_pk", "gen_pk", "bits", "range_ch1",
            "range_ch2", "captures", "clip_ch1", "clip_ch2", "dead_ch1", "dead_ch2",
            "distortion", "relevels", "kind", "load_r", "load_c", "wiring", "drive_pk",
            "h_db", "h_deg"]

    def cell(v):
        if isinstance(v, float) and not math.isfinite(v):
            return ""
        return v
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(comments)
        w.writerow(cols)
        for p in sorted(points, key=lambda p: p["freq_hz"]):
            q = dict(p, t_db=p.get("gain_db"), t_deg=p.get("phase_deg"))
            w.writerow([cell(q.get(k, "")) for k in cols])


def results_rows(m, pred=None, search=None, trim=None):
    """[quantity, value, unit] rows of a margins() result (and a what-if, a Cfb search and the
    last live-trim pass) for the results CSV."""
    rows = [["verdict", m["verdict"], ""], ["polarity", m["polarity"], ""],
            ["feedback", m["feedback_db"], "dB"]]
    if m.get("feedback_range_db"):                  # the divider foot (review FL11-2)
        lo, hi = m["feedback_range_db"]
        tol = f"(Rk/Rfb ±{FOOT_TOL * 100:g} %)"
        rows += [[f"feedback min {tol}", lo, "dB"],
                 [f"feedback max {tol}", hi if math.isfinite(hi) else "unbounded", "dB"]]
    rows += [["T at f_ref", m["t_ref_db"], "dB"], ["f_ref", m["f_ref"], "Hz"]]
    for side in ("hf", "lf"):
        s = m[side]
        tag = side.upper()
        rows += [[f"fc_{tag}", s["fc_hz"], "Hz"], [f"PM_{tag}", s["pm_deg"], "deg"],
                 [f"f180_{tag}", s["f180_hz"], "Hz"], [f"GM_{tag}", s["gm_db"], "dB"],
                 [f"Ms_{tag}", s["ms_db"], "dB"], [f"verdict_{tag}", s["verdict"], ""]]
    rows += [["Ms", m["ms_db"], "dB"], ["f_Ms", m["f_ms_hz"], "Hz"], ["Mt", m["mt_db"], "dB"],
             ["f_Mt", m["f_mt_hz"], "Hz"], ["encirclements", m["encirclements"], ""],
             ["stable", m["stable"], ""], ["conditional", m["conditional"], ""]]
    rows += [["reason", r, ""] for r in m["reasons"]]
    rows += [["warning", w, ""] for w in m["warnings"]]
    if pred is not None:
        a = pred["compare"]["after"]
        rows.append(["what-if", pred["label"], ""])
        for side in ("hf", "lf"):
            s = a[side]
            tag = side.upper()
            rows += [[f"what-if fc_{tag}", s["fc_hz"], "Hz"],
                     [f"what-if PM_{tag}", s["pm_deg"], "deg"],
                     [f"what-if GM_{tag}", s["gm_db"], "dB"]]
        rows += [["what-if Ms", a["ms_db"], "dB"], ["what-if verdict", a["verdict"], ""]]
        rows += [["what-if warning", w, ""] for w in pred["compare"]["warnings"]]
        if pred.get("note"):
            rows.append(["what-if note", pred["note"], ""])
    if search is not None:
        rows.append(["Suggest Cfb loads", " | ".join(search["loads"]), ""])
        for r in search["rows"]:
            w = r["worst"]
            rows.append([f"Cfb {fmt_c(r['cfb'])}",
                         f"PM_HF {_fmt(w['pm_hf_deg'], '.1f')} / GM_HF "
                         f"{_fmt(w['gm_hf_db'], '.1f')} / Ms {_fmt(w['ms_db'], '.1f')}"
                         + (" / unstable" if not w["stable"] else
                            "" if r.get("known", True) else " / not known"), "worst case"])
        rows.append(["Cfb proposed", search["proposed"], "F"])
        rows.append(["Cfb reason", search["reason"], ""])
    if trim is not None:
        rows.append(["live trim pass", trim["n"], ""])
        if trim["margins"] is None:                 # (review FL21-4)
            rows.append(["live trim margins", "too few valid points", ""])
        else:
            t = trim["margins"]["hf"]
            rows += [["live trim PM_HF", t["pm_deg"], "deg"],
                     ["live trim GM_HF", t["gm_db"], "dB"],
                     ["live trim Ms_HF", t["ms_db"], "dB"],
                     ["live trim f180_HF", t["f180_hz"], "Hz"]]
            w = trim_warning(trim["margins"], m, trim.get("lost", ())) if m is not None else ""
            if w:
                rows.append(["live trim warning", w, ""])
    return [[q, "" if isinstance(v, float) and not math.isfinite(v) else
             "" if v is None else v, u] for q, v, u in rows]


def write_results_csv(rows, path, comments=()):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(comments)
        w.writerow(["quantity", "value", "unit"])
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
class LoopHS3(bode_hs3.HS3):
    """bode_hs3.HS3 with the resolution set per point and the last capture kept (the
    distortion check of the output)."""
    last = None
    caps = None         # a list while the worker measures a point: (fs, CH2) of every capture

    def set_resolution(self, bits):
        self.scp.resolution = bits
        return float(self.sample_rate_max)

    def acquire(self, fs, n):
        out = super().acquire(fs, n)
        self.last = out
        if self.caps is not None:
            self.caps.append((out[0], out[2]))
        return out


class SimLoop(bode_hs3.Simulated):
    """A wiring (WIRINGS) on a loop_gain.LoopModel amplifier, CH2 hard-clipped at the model's
    vy_clip. Opened loop: CH1 = X (the generator through its 50 Ω into R_keep ∥ (Rfb + Rk)),
    CH2 = the open secondary. Series injection: the generator through an ideal 1:1
    transformer (SIM_KTR) in series with Rfb, CH1 = X, CH2 = the secondary. Divider foot: the
    generator through its 50 Ω into R_keep at the foot, CH1 = the foot, CH2 = the secondary.
    Faults for the tests: no signal at CH1 or CH2, an idle oscillation (osc_v V rms at
    1.3 MHz on CH2)."""

    def __init__(self, model, resolution=16, dead_ch1=False, dead_ch2=False, osc_v=0.0,
                 noise=3e-4, hum=0.0, mains=50.0, wiring=OPEN_W):
        super().__init__(noise=noise, hum=hum, mains=mains, resolution=resolution)
        self.model = model
        self.wiring = wiring
        self.dead_ch1, self.dead_ch2, self.osc_v = dead_ch1, dead_ch2, osc_v
        self.amp = 0.0
        self.running = False
        self.last = None
        self.caps = None        # as LoopHS3.caps
        self._h = {}

    def set_model(self, model):
        self.model = model
        self._h = {}

    def kdiv(self):
        """Injected level / generator amplitude."""
        if self.wiring == SERIES_W:
            return SIM_KTR
        if self.wiring == FOOT_W:
            return R_KEEP / (GEN_R + R_KEEP)
        rx = 1 / (1 / R_KEEP + 1 / (self.model.rfb + self.model.rk))
        return rx / (GEN_R + rx)

    def set_resolution(self, bits):
        self.resolution = int(bits)
        self.sample_rate_max = HS3_FS_MAX[self.resolution]
        return self.sample_rate_max

    def start_generator(self, f, amplitude):
        self.running = True
        return super().start_generator(f, amplitude)

    def response(self, f):
        """(CH1, CH2) per volt injected, complex."""
        r = self._h.get(f)
        if r is None:
            m = self.model
            if self.wiring == SERIES_W:
                vx, vy = m.series_xy([f])
                r = (complex(vx[0]), complex(vy[0]))
            elif self.wiring == FOOT_W:
                r = (1.0 + 0j, complex(m.foot_h([f])[0]))
            else:
                r = (1.0 + 0j, -complex(m.measured_t([f])[0]))
            self._h[f] = r
        return r

    def transfer_h(self, f):
        c1, c2 = self.response(f)
        return c2 / c1

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        fs = min(fs, self.sample_rate_max)
        t = np.arange(n) / fs + self.rng.uniform(0, 1)
        w = 2 * np.pi * self.f * t
        vd = self.amp * self.kdiv() if self.running else 0.0
        c1, c2 = self.response(self.f) if vd > 0 else (0j, 0j)
        x1 = (np.zeros(n) if self.dead_ch1 or vd <= 0 else
              vd * abs(c1) * np.cos(w + cmath.phase(c1)))
        if vd > 0 and not self.dead_ch2:
            x2 = np.clip(vd * abs(c2) * np.cos(w + cmath.phase(c2)), -self.model.vy_clip,
                         self.model.vy_clip)
        else:
            x2 = np.zeros(n)
        if self.osc_v:
            x2 = x2 + self.osc_v * math.sqrt(2) * np.sin(2 * np.pi * 1.3e6 * t)
        out = []
        tm = np.arange(n) / fs
        th = self.rng.uniform(0, 2 * np.pi)
        for ch, x in enumerate((x1, x2)):
            r = self.rng_v[ch]
            x = x + self.rng.normal(0, self.noise, n)
            if self.hum and ch == 1:
                x = x + self.hum * np.cos(2 * np.pi * self.mains * tm + th)
            q = 2 * r / 2 ** self.resolution
            out.append(np.clip(np.round(x / q) * q, -r, r))
        self.last = (fs, out[0], out[1])
        if self.caps is not None:
            self.caps.append((fs, out[1]))
        return self.last

    def close(self):
        self.amp, self.running = 0.0, False      # the generator ramps down, output off


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class LoopStop(RuntimeError):
    """A reason the run stops, shown as it is (without the exception's type; review
    XC11-9)."""


def ch2_dead(vx, vy):
    """No signal at CH2: Vy below CH2_MIN × Vx (CH1) or CH2_FLOOR_V."""
    return not (vy >= max(CH2_FLOOR_V, CH2_MIN * vx))


def dist_hum(f, fs, n, mains, harm=False):
    """The mains harmonics the distortion residual fits next to f: every one up to
    DIST_HUM_HARMONICS, however far away, and as near as DIST_HUM_SEP bins. bode_hs3.hum_terms
    leaves out those 40 bins or more away (they barely leak into the amplitude), and those
    within 1.5 bins (not separable for the amplitude: averaged instead), but in the residual
    5 mV pk of 50 Hz hum read as 11 % distortion at the first point's 50 mV pk, and 20 mV pk
    stopped a sweep at 53.6 Hz as 'still distorted' (review XC14-2). For the residual a near
    one is fitted as well: the fit's noise grows there, not its bias. Nearer than DIST_HUM_SEP
    the hum is in f's own term, not in the residual. A mains harmonic above DIST_HUM_KEEP within
    DIST_HARM_SEP bins of f's 2nd … DIST_HARM_K-th harmonic is left out: fitted, it took the
    distortion away (a sine clipped to 1/2 of its peak at 100 Hz read 5.5 %, not 23 %; review
    FL15-2). Hum there cannot be told from it in one capture; the mains
    fundamental and 2nd harmonic, the strongest hum, are always fitted (at 50 Hz the 3rd
    harmonic, 150 Hz, still shows clipping: 10 % for a sine clipped to 1/1.3 of its peak).
    harm=True: those are fitted too (what is left out above is then the difference; the
    worker tells hum from distortion there by lowering the level once; review FL16-2)."""
    if not mains:
        return []
    T = n / fs
    out = []
    for k in range(1, DIST_HUM_HARMONICS + 1):
        fh = k * mains
        if fh >= fs / 2 or abs(fh - f) * T < DIST_HUM_SEP:
            continue
        if not harm and k > DIST_HUM_KEEP and any(abs(fh - j * f) * T < DIST_HARM_SEP
                                                  for j in range(2, DIST_HARM_K + 1)):
            continue
        out.append(fh)
    return out


def hum_fit(fs, x2, f, mains, harm=False):
    """(CH2's residual with the hum of dist_hum fitted, its fundamental), V rms."""
    p, v = bode_hs3._fit_sine(x2, fs, f, dist_hum(f, fs, len(x2), mains, harm))
    return v, abs(p) / math.sqrt(2)


def real_mains(fs, x2, f, mains):
    """The mains frequency in a CH2 capture: hum fitted some hundredths of a hertz off leaves a
    residual that grows with the record (0.05 Hz off in 1.8 s: 13 %; review XC18-3). First from
    a short part of a long record: over 10 s the hum's phase drifts by turns against the
    nominal frequency, which the fit cannot follow (from 0.06 Hz off; review FL18-1)."""
    n, m = len(x2), mains
    for s in MAINS_PARTS:
        if n > s * fs:
            m = _mains_drift(fs, x2[:int(s * fs)], f, mains, m)
    return _mains_drift(fs, x2, f, mains, m)


def _mains_drift(fs, x2, f, mains, start):
    """The mains frequency from the drift of the phase, against start, of the harmonics
    dist_hum fits, those clear of f and its 2nd and 3rd harmonic; start when that gives more
    than MAINS_TOL off the nominal mains (more on the way: the first step can overshoot)."""
    n, m = len(x2), start
    t = (np.arange(n) - (n - 1) / 2) / fs
    for _ in range(3):
        fit = dist_hum(f, fs, n, m)
        drift = [fh for fh in fit
                 if all(abs(fh - j * f) * n / fs >= DRIFT_SEP
                        for j in range(1, DIST_HARM_K + 1))]
        if not drift:
            return start
        cols = [np.ones(n)]
        for fh in drift + [f] + [fh for fh in fit if fh not in drift]:
            cols += [np.cos(2 * np.pi * fh * t), np.sin(2 * np.pi * fh * t)]
        for fh in drift:
            cols += [t * np.cos(2 * np.pi * fh * t), t * np.sin(2 * np.pi * fh * t)]
        c = np.column_stack(cols)
        c = np.linalg.lstsq(c.T @ c, c.T @ x2, rcond=None)[0]
        k = np.array(drift) / m
        a = c[1:1 + 2 * len(k)].reshape(-1, 2)           # cos and sin, and × t
        d = c[-2 * len(k):].reshape(-1, 2)
        w = float(np.sum(k * k * np.sum(a * a, axis=1)))
        if w <= 0:
            return start
        m += float(np.sum(k * (d[:, 0] * a[:, 1] - d[:, 1] * a[:, 0]))) / w / (2 * np.pi)
        if not abs(m - mains) <= 2 * MAINS_TOL * mains:
            return start
    return m if abs(m - mains) <= MAINS_TOL * mains else start


def _volts(*v):
    return " → ".join(f"{x:.3g} V" if x >= 0.9995 else f"{x * 1e3:.3g} mV" for x in v)


def kept(l0, v0, l1, v1):
    """Whether something of v0 volts at level l0 that reads v1 at the lower level l1 kept its
    volts (hum, noise, an oscillation) rather than fell with the level (KEEP_EXP)."""
    return v0 > 0 and 0 < l1 < l0 and v1 >= v0 * (l1 / l0) ** KEEP_EXP


def _lone_line(r, w, fs, p, mains):
    """The frequency of the strongest line in p (the part of the spectrum of r, a residual
    already tapered with w, called hum) when it is one sine clear of every mains harmonic: an
    oscillation (LONE_OFF; review FL20-2); 0.0 for hum, buzz or noise. Not below the harmonics
    dist_hum fits: there the fit has changed the residual."""
    n, T = len(r), len(r) / fs
    lo = int(math.ceil(DIST_HUM_HARMONICS * mains * T + MASK_BINS))
    b = lo + int(np.argmax(p[lo:-1])) if lo < len(p) - 1 else 0
    if b < 2 or p[b] <= 0:
        return 0.0
    s = np.abs(np.fft.rfft(r)[b - 1:b + 2])
    side = 1 if s[2] > s[0] else -1
    a = s[1 + side] / s[1]
    fl = (b + side * (2 * a - 1) / (a + 1)) / T              # (Hann: between the two bins)
    k = max(1, round(fl / mains))
    if abs(fl - k * mains) < LONE_OFF / T + LONE_TOL * fl:
        return 0.0
    ph = 2 * np.pi * fl * np.arange(n) / fs
    c = np.column_stack([np.cos(ph) * w, np.sin(ph) * w])
    rest = r - c @ np.linalg.lstsq(c.T @ c, c.T @ r, rcond=None)[0]
    m = int(MASK_BINS)
    i = slice(b - m, b + m + 1)
    e0, e1 = (float(np.sum(np.abs(np.fft.rfft(v)[i]) ** 2)) for v in (r, rest))
    return fl if e1 <= LONE_REST * e0 else 0.0


def residual_parts(fs, x2, f, mains):
    """What is in a CH2 capture besides f and the hum dist_hum fits, from the spectrum of the
    residual (V rms, a namespace): mains, at the mains harmonics up to MAINS_K (f's own
    harmonics that coincide with one of the first MAINS_LOW as well: only the level tells
    there; without those: foreign); own, at f's other harmonics, or f ± 1 … SIDE_K × the
    mains (ripple on the gain): the output's own; off, at neither: an oscillation or noise;
    slow, at neither and below SLOW_F or next to 0 Hz, not in off (slow_seen: the record is
    long enough to tell it from what aliases there); rest, all but slow; line, the strongest
    cluster of off (LINE_SPAN; 0 for spread noise, LINE_MIN). mains: the real frequency.
    Harmonics above half the sample rate are looked for where they alias to."""
    n = len(x2)
    T, t = n / fs, np.arange(n) / fs
    cols = [np.ones(n)]
    for fh in [f] + dist_hum(f, fs, n, mains):
        cols += [np.cos(2 * np.pi * fh * t), np.sin(2 * np.pi * fh * t)]
    a, w = np.column_stack(cols), np.hanning(n)
    r = (x2 - a @ np.linalg.lstsq(a.T @ a, a.T @ x2, rcond=None)[0]) * w
    p = np.abs(np.fft.rfft(r)) ** 2 * 2 / (n * np.sum(w * w))         # V² per bin
    b = np.arange(len(p))

    def near(fh, tol=0.0):
        pos = abs((fh + fs / 2) % fs - fs / 2) * T
        return np.abs(b - pos) <= MASK_BINS + tol * fh * T
    own, hum = np.zeros(len(p), bool), np.zeros(len(p), bool)
    for k in range(2, OWN_K + 1):
        own |= near(k * f)
    for k in range(1, MAINS_K + 1) if mains else ():
        # a high one (weak, and aliased at a low f) does not claim a harmonic of f
        m = near(k * mains, MAINS_WOB)
        hum |= m if k <= MAINS_LOW else m & ~own
    at_f = near(0.0) | near(f)
    hum &= ~at_f
    if mains and T * mains < LONE_PERIODS:
        fl = _lone_line(r, w, fs, np.where(hum & ~own, p, 0.0), mains)
        if fl and all(abs(abs(fl - f) - k * mains) * T > MASK_BINS
                      for k in range(1, SIDE_K + 1)):
            hum &= ~near(fl)
    foreign = hum & ~own
    own &= ~(at_f | hum)
    slow = (near(0.0) | (b < SLOW_F * T)) & ~(own | hum | near(f))
    for k in range(1, SIDE_K + 1) if mains else ():
        own |= (near(f + k * mains) | near(f - k * mains)) & ~(hum | at_f | slow)
    off = np.where(own | hum | at_f | slow, 0.0, p)
    m = max(5, int(LINE_SPAN * len(p)))
    cs = np.concatenate([[0.0], np.cumsum(off)])
    line = float(np.max(cs[m:] - cs[:-m])) if len(off) > m else float(cs[-1])
    if line < LINE_MIN * float(cs[-1]):
        line = 0.0
    return SimpleNamespace(mains=math.sqrt(float(np.sum(p[hum]))),
                           foreign=math.sqrt(float(np.sum(p[foreign]))),
                           own=math.sqrt(float(np.sum(p[own]))),
                           off=math.sqrt(float(np.sum(off))), line=math.sqrt(max(line, 0.0)),
                           slow=math.sqrt(float(np.sum(p[slow]))),
                           slow_seen=SLOW_F * T > MASK_BINS,
                           rest=math.sqrt(float(np.sum(p[~slow]))))


def hum_on_f(f, fs, n, mains, sep=MIX_HUM_SEP):
    """A mains harmonic (up to DIST_HUM_HARMONICS) within sep bins of f: there each capture's
    amplitude at f carries that hum, at a phase that changes from capture to capture."""
    if not mains:
        return False
    T = n / fs
    return any(abs(k * mains - f) * T < sep for k in range(1, DIST_HUM_HARMONICS + 1))


class LoopWorker(QThread):
    point = Signal(object)          # one measured point (dict)
    trim_pass = Signal(object)      # live trim: dict(n, points)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._lock = threading.Lock()
        self._pending = {}
        self._restart = False
        self._amp = None
        self._bits = None
        self._dead_row = 0
        self._dead2_row = 0
        self._idle_v = 0.0              # V rms: CH2's strongest line, generator off
        # V rms: the largest slow wander not counted (SLOW_F), in records long enough to tell
        # it (True: residual_parts' slow_seen) and in shorter ones
        self._slow_v = {True: 0.0, False: 0.0}
        # V rms: the largest noise let pass; most of it at the mains harmonics (FL19-2/3)
        self._noise_v = (0.0, False)
        self.wiring = getattr(cfg, "wiring", OPEN_W)
        self.kdiv = KDIV_GUESSES[self.wiring]
        self._kdiv_set = False          # kdiv measured (not the guess): its steps are limited
        self.at = DRIVE_NAMES[self.wiring]
        self.dev = None
        self.notes = []

    # ---- control from the GUI ----
    def stop(self):
        self._stop = True

    def set_gen_limit(self, lim):
        """The Amplifier tab's generator limit changed: adopted at once, the generator
        lowered (and the point measured again) when it is above it."""
        with self._lock:
            self._pending["gen_limit"] = float(lim)

    def set_max_power(self, p):
        """Max. output power changed: the output cap follows at once."""
        with self._lock:
            self._pending["max_power"] = float(p)

    def set_sim_model(self, model):
        """Simulate, live trim: the amplifier changed (Cfb turned)."""
        with self._lock:
            self._pending["model"] = model

    def _adopt(self, dev):
        """Take over pending changes; True when the generator had to be lowered."""
        with self._lock:
            pend, self._pending = self._pending, {}
        if not pend:
            return False
        c = self.cfg
        if "model" in pend and hasattr(dev, "set_model"):
            dev.set_model(pend["model"])
        for k in ("gen_limit", "max_power"):
            if k in pend:
                setattr(c, k, pend[k])
        c.vy_cap_pk = vy_cap_pk(c)
        if "max_power" in pend and c.vy_cap_pk < VY_HIGH * c.vy_target_pk - 1e-12:
            # the new limit leaves no room for the levelling: stop now with the real reason,
            # not at the next capture with a wiring hint (review XC11-9)
            cap = c.vy_cap_pk / math.sqrt(2)
            raise LoopStop(
                f"Stopped: Max. output power was lowered to {c.max_power:g} W (Amplifier "
                f"tab). Into {c.r_power:g} Ω that allows {cap:.3g} V rms, less than twice the "
                f"Vy target ({c.vy_target_pk / math.sqrt(2):.3g} V rms), which a point may "
                f"reach before it is re-levelled. Lower the Vy target to {cap / VY_HIGH:.3g} "
                "V rms or less and start again.")
        lim = min(GEN_MAX_VPK, c.gen_limit)
        if self._amp is not None and self._amp > lim + 1e-12:
            self._set_amp(dev, lim)
            self.status.emit(f"⚠ Generator limit lowered to {lim:g} V pk (Amplifier tab): "
                             "the point is measured again.")
            return True
        return False

    def _abort_check(self, dev):
        if self._stop:
            return True
        if self._adopt(dev):
            self._restart = True
            return True
        return False

    def _set_amp(self, dev, a):
        self._amp = a
        dev.set_amplitude(a)

    def _gen_for(self, vx):
        c = self.cfg
        return min(max(vx / self.kdiv, GEN_MIN_VPK), GEN_MAX_VPK, c.gen_limit)

    def _zr(self, f):
        """|Zfb/Zk| at f (the divider foot's step-up from the foot to the secondary)."""
        c = self.cfg
        return float(abs(lg.z_fb(f, c.rfb, c.cfb)) / c.rk)

    def _drive_for(self, T, f):
        """Injected level for a point where the loop gain is about T (complex)."""
        c = self.cfg
        T = complex(T)
        if not cmath.isfinite(T) or T == 0:
            return c.vx_max
        g = drive_gain(self.wiring, T, self._zr(f) if self.wiring == FOOT_W else 1.0)
        if not g > 0:
            return c.vx_max
        return min(max(c.vy_target_pk / g, VX_MIN), c.vx_max)

    def _hint(self):
        """Where the channels belong, for the messages."""
        return ("CH1 on X, CH2 on the secondary tap", "CH1 on X (Rfb's end), CH2 on the "
                "secondary tap (the transformer between them)",
                "CH1 on the foot of Rk, CH2 on the secondary tap")[self.wiring]

    # ---- one point ----
    def _residual(self, dev, f):
        """(CH2's sine-fit residual in the last capture with the hum of dist_hum fitted; the
        same with the mains harmonics on f's 2nd and 3rd fitted as well, which are hum or the
        distortion's own (review FL16-2); its fundamental), all V rms."""
        last = getattr(dev, "last", None)
        if last is None:
            return 0.0, 0.0, 0.0
        fs, x2 = last[0], np.asarray(last[2], float)
        v, a, mains = self._hum_fit(fs, x2, f)
        return v, hum_fit(fs, x2, f, mains, harm=True)[0], a

    def _hum_fit(self, fs, x2, f, lim=DIST_MAX):
        """(CH2's residual with the hum of dist_hum fitted, its fundamental, V rms; the mains
        frequency used: the real one if the residual is above lim of the fundamental and falls
        with it)."""
        mains = self.cfg.mains
        v, a = hum_fit(fs, x2, f, mains)
        if mains and v > lim * a:
            real = real_mains(fs, x2, f, mains)
            vr, ar = hum_fit(fs, x2, f, real)
            if vr < v:
                return vr, ar, real
        return v, a, mains

    def _residual_kind(self, q, vy=None):
        """What a reading's residual is, taken that it keeps its volts when the level falls:
        'osc' a line of OSC_LINE_V or more; from DIST_MAX of the Vy target up also 'hum'
        (most of it at the mains harmonics) and 'noise' (a slow wander; spread noise only when
        it is as large as the target: it hardly moves T; review FL19-3); '' for CH2's ordinary
        noise, no reason to stop. Without a signal at f (its lead off?) only an oscillation, or
        noise as large as the target (reviews FL18-1, FL18-3, XC18-3). vy: the output at the
        point's own level, where q was lowered from it."""
        p, t = q.parts(), self.cfg.vy_target_pk / math.sqrt(2)
        osc = self._osc_from(OSC_LINE_V)
        # an oscillation on a harmonic of f reads as the output's own distortion; without a
        # signal at f it is not that (review FL19-2)
        if p.line >= osc or q.dead2 and p.own >= max(osc, math.sqrt(0.5) * q.v):
            return "osc"
        if q.dead2:
            lim, v = t, math.hypot(p.off, p.slow)
        else:
            lim = DIST_MAX * t
            if (q.vy if vy is None else vy) < DIST_MIN_V:
                lim = max(lim, DIST_MIN_V / math.sqrt(2))
            v = q.v_all
        if v < lim:
            return ""
        half = 0.5 * q.v ** 2
        if p.mains ** 2 > half and not q.dead2:
            return "hum"
        slow = p.slow ** 2 if p.slow_seen else 0.0
        if p.off ** 2 - p.line ** 2 + slow <= half:
            return "osc"
        return "noise" if slow > half or v >= t else ""

    @staticmethod
    def _not_f(q):
        """Most of a reading's residual is a slow wander, or at mains harmonics that are none
        of f's: nothing the test signal makes, also when it happens to be smaller in the next
        reading. Not distortion (review FL19-2)."""
        p = q.parts()
        return q.v ** 2 - p.rest ** 2 + p.foreign ** 2 > 0.5 * q.v ** 2

    def _osc_from(self, v):
        """V rms at CH2 from which a line is an oscillation: v at the input, and above what the
        idle check found with the generator off and let pass (RF pickup; review FL18-1)."""
        probes = getattr(self.cfg, "probes", None)
        return max(v * max(1.0, float(probes[1]) if probes else 1.0),
                   self._idle_v * 0.5 ** -KEEP_EXP)

    def _hum_residual(self, dev, f, res):
        """Whether a residual that stayed when the level was lowered is hum. res: (level, V
        rms, share of the fundamental) at each lowering: at levels HUM_LEVEL_SPAN or more
        apart, no larger than HUM_DIST_MAX of the output at first, it kept its volts, and most
        of it sits at the mains harmonics (reviews FL17-2, XC17-1, XC18-3)."""
        last = getattr(dev, "last", None)
        if len(res) < 2 or last is None or not self.cfg.mains:
            return False
        (l0, v0, d0), (l1, v1, _) = res[0], res[-1]
        if (d0 > HUM_DIST_MAX or not kept(l0, v0, l1, v1)
                or not (l1 > 0 and l0 >= HUM_LEVEL_SPAN * l1 * (1 - 1e-9))):
            return False
        x2 = np.asarray(last[2], float)
        v, _, mains = self._hum_fit(last[0], x2, f)
        return residual_parts(last[0], x2, f, mains).mains ** 2 > 0.5 * v ** 2

    def _ch2_last(self, dev, f):
        """(CH2's amplitude in the last capture (V pk, inf when not known), its noise level: a
        reading below that is no signal, however low the floor (review FL11-1)). A point near a
        mains harmonic averages several captures: a lead that came off during them leaves the
        average above the floor but the last capture dead (review FL13-1)."""
        last = getattr(dev, "last", None)
        if last is None:
            return math.inf, 0.0
        return self._ch2_fit(last[0], last[2], f)

    def _ch2_fit(self, fs, x2, f):
        """(CH2's amplitude in one capture, V pk; its noise level: DEAD_INPUT_SIGMAS standard
        errors of the sine fit, the mains hum fitted however far from f: as noise it hid
        outputs, and a lead that is off (review FL18-5))."""
        x2 = np.asarray(x2, float)
        hum = bode_hs3.hum_terms(f, fs, len(x2), self.cfg.mains)[0]
        p = bode_hs3._fit_sine(x2, fs, f, hum)[0]
        sigma = self._hum_fit(fs, x2, f)[0]
        return (float(abs(p)),
                bode_hs3.DEAD_INPUT_SIGMAS * sigma * math.sqrt(2.0 / max(len(x2), 1)))

    def _ch2_caps(self, caps, n, f):
        """[(amplitude, noise level)] of CH2 in each of the n captures a point averaged (the
        last n of caps, the device's capture log); [] when not known. The amplitude with the
        mains hum fitted as for the distortion (dist_hum): a point is averaged because hum is
        near f, and in one capture that hum would make the amplitudes differ (review FL14-2);
        the noise level as _ch2_last."""
        if not caps or n < 2 or len(caps) < n:
            return []
        out = []
        for fs, x2 in caps[-n:]:
            x2 = np.asarray(x2, float)
            p = bode_hs3._fit_sine(x2, fs, f, dist_hum(f, fs, len(x2), self.cfg.mains))[0]
            out.append((float(abs(p)), self._ch2_fit(fs, x2, f)[1]))
        return out

    def _expected_vy(self, t_exp, f, amp):
        """The output (V pk) a point should give with the generator at amp when the loop gain
        is t_exp (the last valid T, or T interpolated): the injected level from the last valid
        generator scale. inf when t_exp is not known (a dead CH2 then always counts)."""
        if t_exp is None:
            return math.inf
        t_exp = complex(t_exp)
        if not cmath.isfinite(t_exp):
            return math.inf
        zr = self._zr(f) if self.wiring == FOOT_W else 1.0
        return drive_gain(self.wiring, t_exp, zr) * amp * self.kdiv

    def _first_mid_band(self):
        """The sweep's first point is within MID_BAND of f_ref (an LF-only sweep's top end
        just under 1 kHz, an HF sweep starting at 2 kHz): |T| there should be about as large
        as at 1 kHz, so the 'no loop gain' test applies (review FL13-3)."""
        first = getattr(self.cfg, "first", F_REF)
        return abs(math.log10(first / F_REF)) <= math.log10(MID_BAND) + 1e-9

    def _first_retry_drive(self, f):
        """A first point far above mid-band with no signal at CH2, with the loop opened, is
        measured once more at the level that would give VY_HIGH × the larger of the target and
        RETRY_VY_MIN (0.3 V rms), never more than Vy max, with the largest plausible gain from
        the injection to the output, GAIN_MAX (the output is not seen: CH2's lead may be off);
        with a signal it is then re-levelled up as usual (review FL13-4). Sized for |T| =
        T_GUESS it drove the closed loop's peaking near the HF crossover (a C across the load)
        to 35 × the target, and an opened loop with 30 dB of feedback past Vy max (reviews
        FL14-1, XC14-1). Sized for the target alone it was no higher than the first point's
        own level for targets up to 0.106 V rms, so it was never made (review FL15-3).
        Series injection and the divider foot are never measured again blind (_measure): their
        first point already shows |T/(1 + T)| down to about −50 dB, and an amplifier with
        almost no phase margin peaks far above GAIN_MAX there (review FL15-4)."""
        c = self.cfg
        zr = self._zr(f) if self.wiring == FOOT_W else 1.0
        g_max = GAIN_MAX * (zr if self.wiring == FOOT_W else 1.0)
        vy = VY_HIGH * max(c.vy_target_pk, RETRY_VY_MIN)
        cap = getattr(c, "vy_cap_pk", None)
        if cap is not None and cap > 0:
            vy = min(vy, cap)
        return min(vy / g_max, c.vx_max)

    def _set_kdiv(self, k, ref):
        """The generator scale from an accepted reading, at most KDIV_STEP from ref (the scale
        the point started with, None before any reading set it; review FL13-1)."""
        if ref is not None:
            k = min(max(k, ref / KDIV_STEP), ref * KDIV_STEP)
        self.kdiv = k
        self._kdiv_set = True

    def _band_end_t(self, p1, p2, f):
        """The loop gain expected at f past the last valid point p2 (p1 the valid one before
        it, None if none): where |T| falls from p1 to p2 it is taken to go on falling at that
        slope (log-log), else T of p2. A steep band end may drop more than 20 dB in one grid
        step at a few points per decade (review FL13-2)."""
        t2 = 10 ** (p2["gain_db"] / 20) * cmath.exp(1j * math.radians(p2["phase_deg"]))
        if p1 is None or not _finite(p1["gain_db"]):
            return t2
        f1, f2 = float(p1["freq_hz"]), float(p2["freq_hz"])
        if f1 <= 0 or f2 <= 0 or f <= 0 or f1 == f2:
            return t2
        slope = (p2["gain_db"] - p1["gain_db"]) / math.log10(f2 / f1)     # dB per decade
        drop = slope * math.log10(f / f2)                                 # dB from p2 to f
        return t2 * 10 ** (drop / 20) if drop < 0 else t2

    def _read(self, dev, f, vx_want, rng):
        """One reading of a point with the injected level vx_want (X, the injection or the
        foot), measured again when a limit changed meanwhile: a namespace with what _measure
        decides on (dead1 set and nothing else without a signal at CH1)."""
        c = self.cfg
        while True:
            if self._stop:
                raise Aborted
            self._adopt(dev)
            bits = resolution_for(f)
            if bits != self._bits:
                dev.set_resolution(bits)
                self._bits = bits
            amp = self._gen_for(vx_want)
            self._set_amp(dev, amp)
            f_act = dev.set_frequency(f)
            self._restart = False
            slow = f < LF_SLOW
            try:
                wait(SIM_SETTLE if c.simulate else 0.05 + (10.0 if slow else 5.0) / f_act,
                     lambda: self._abort_check(dev))
                args = SimpleNamespace(mode="transfer", mains=c.mains, record_length=RECORD_N,
                                       periods=10 if slow else 20, amplitude=amp)
                dev.caps = []                    # CH2 of each capture (review FL14-2)
                try:
                    r = bode_hs3.measure_point(dev, f_act, args, rng)
                    caps = dev.caps
                finally:
                    dev.caps = None
            except Aborted:
                if self._stop or not self._restart:
                    raise
                continue                         # the limit changed: measure again
            if not self._adopt(dev):
                break
        q = SimpleNamespace(r=r, f=f_act, amp=amp, dead1=bool(r.get("dead_ch1")))
        if q.dead1:
            return q
        H = _h_of(r)
        q.vin, q.vy = float(r["vin_pk"]), float(r["vout_pk"])
        q.vx = drive_of(self.wiring, q.vin, H)
        q.level = amp * self.kdiv                # the injected level as set (V pk)
        q.z = (H or 0j) * q.vin                  # CH2 at f in phase with CH1 (V pk)
        q.clip = bool(r["clip_ch1"] or r["clip_ch2"])
        # no signal at CH2 (a lead off the secondary): the output is not watched there,
        # so it is never measured again higher, and the generator scale is kept (series
        # injection would read Vx − Vy as Vx alone) (review FL11-1)
        a_last, q.noise2 = self._ch2_last(dev, f_act)
        floor = max(CH2_FLOOR_V, CH2_MIN * q.vin)

        def none(a, nz):
            return a < floor or a <= nz
        q.dead2 = ch2_dead(q.vin, q.vy) or q.vy <= q.noise2
        # a lead that came off during the captures of an averaged point: the average is
        # still above the floor, but the last capture has nothing. Its H is a mix, so it
        # gives neither T nor the generator scale (review FL13-1). The same for one that
        # came back during them: any capture without signal, or amplitudes more than
        # MIX_RATIO apart. Its average (1/8 of the output with the lead back for the last
        # capture only) drove the up re-level to 8 × the target (review FL14-2)
        q.n = int(r.get("captures", 1) or 1)
        each = self._ch2_caps(caps, q.n, f_act)
        amps = [a for a, _ in each] or [q.vy]
        # with a mains harmonic within MIX_HUM_SEP bins of f (50 Hz, 100 Hz) that hum is in
        # f's own term of each capture, at a phase that changes between captures: their
        # amplitudes differ by it, 2:1 and more with hum at a third of the output. There
        # only a capture without signal makes a mix, and the largest capture bounds the
        # up re-level and counts for Vy max (review FL15-1)
        hum_f = bool(each) and hum_on_f(f_act, caps[-1][0], len(caps[-1][1]), c.mains)
        q.mixed = (not q.dead2 and q.n > 1
                   and (none(a_last, q.noise2) or any(none(a, nz) for a, nz in each)
                        or (bool(each) and not hum_f and max(amps) > MIX_RATIO * min(amps))))
        q.dead2 = q.dead2 or q.mixed
        # with CH2 seen in the last capture (the lead back) the point is measured once
        # more at the same level, not counted lost
        q.back = q.mixed and not none(a_last, q.noise2)
        # a mains harmonic within MIX_HUM_SEP bins of f: a lead off the secondary picks up
        # that hum, and nothing takes it out of f's own term (review FL16-1)
        q.on_hum = hum_on_f(f_act, float(r.get("fs") or 0.0) or 1.0, RECORD_N, c.mains)
        # the largest capture of a mix (or of captures that differ by hum on f) shows the
        # output better than its average
        q.vy_seen = max([q.vy] + amps) if q.mixed or hum_f else q.vy
        q.p2, q.a_min = float(np.mean(np.square(amps))), min(amps)
        q.v, q.v_all, a = self._residual(dev, f_act)
        last, memo = getattr(dev, "last", None), []

        def parts():
            if not memo:
                x2 = np.asarray(last[2], float)
                memo.append(residual_parts(last[0], x2, f_act,
                                           self._hum_fit(last[0], x2, f_act, 0.0)[2]))
            return memo[0]
        q.parts = parts
        if q.v > DIST_MAX * a and last is not None:
            p = parts()
            if (p.slow < c.vy_target_pk / math.sqrt(2)       # a slow wander: SLOW_F
                    and q.v ** 2 - p.rest ** 2 <= SLOW_TAPER * p.slow ** 2):
                q.v, q.v_all = min(q.v, p.rest), min(q.v_all, p.rest)
                self._slow_v[p.slow_seen] = max(self._slow_v[p.slow_seen], p.slow)
        q.dist, q.dist_all = (q.v / a, q.v_all / a) if a > 0 else (0.0, 0.0)
        return q

    def _slow_note(self):
        """What the status line says about a wander left out of the residual ('' for none);
        the slow part of CH2 is not the test signal, whatever it is (review FL18-1)."""
        seen, short = self._slow_v[True], self._slow_v[False]
        if seen >= sa.OSC_WARN:
            return (f"the output wandered by up to {_volts(max(seen, short))} rms below "
                    f"{SLOW_F:g} Hz "
                    "(mains voltage, or motorboating: see the Motorboating check, Square & "
                    "stability tab)")
        if short >= sa.OSC_WARN:
            return (f"up to {_volts(short)} rms at CH2 besides the test signal, slower than "
                    "these short records show (motorboating, or an oscillation that looks "
                    "slow: see the Motorboating and Oscillation checks, Square & stability "
                    "tab)")
        return ""

    def _noise_note(self):
        """What the status line says about noise or buzz above DIST_MAX of the target that did
        not stop the run ('' for none; reviews FL19-2, FL19-3)."""
        v, buzz = self._noise_v
        if not v:
            return ""
        what = ("noise or mains buzz at CH2 (if the amplifier hums little, it may be an "
                "oscillation" if buzz else "noise at CH2 (or an unsteady oscillation")
        return (f"up to {_volts(v)} rms of {what}: see the Oscillation check, Square & "
                "stability tab)")

    def _half(self, level):
        """Half the injected level, for the check of CH2; not below what CH1 reads behind its
        probe (half the lowest re-level): the level itself there (hum has another phase in the
        next reading)."""
        probes = getattr(self.cfg, "probes", None)
        low = 0.5 * VX_MIN_RELEVEL * max(1.0, float(probes[0]) if probes else 1.0)
        return min(level, max(0.5 * level, low))

    def _check_cap(self, q):
        """Vy max (and Max. output power): the output at f, or all of CH2 but the mains hum:
        an oscillation counts too (review FL18-3)."""
        cap = self.cfg.vy_cap_pk
        lim = (f"the limit of {cap / math.sqrt(2):.3g} V rms (Vy max, and Max. output power "
               "into the load on the Amplifier tab)")
        if q.vy_seen > cap:
            raise LoopStop(
                f"Stopped: the amplifier output reached {q.vy_seen / math.sqrt(2):.3g} V rms "
                f"at {fmt_freq(q.f)} ({q.vx * 1e3:.3g} mV pk {self.at}), above {lim}. Check "
                f"the wiring: {self._hint()}."
                + (" If it is right, |T| rises steeply there (a resonance): take more points "
                   "per decade or a lower Vy target." if q.f > MID_BAND * F_REF else ""))
        if math.hypot(q.vy, math.sqrt(2) * q.v) > cap:
            p = q.parts()
            rest = math.sqrt(max(q.v ** 2 - p.mains ** 2, 0.0))
            v = math.hypot(q.vy / math.sqrt(2), rest)
            if v * math.sqrt(2) > cap:
                raise LoopStop(
                    f"Stopped: CH2 reached {v:.3g} V rms at {fmt_freq(q.f)}, above {lim}; "
                    f"{rest:.3g} V rms of it is not the test signal. Is the "
                    "amplifier clipping or oscillating? Lower the Vy target, and look at CH2 "
                    "with the Oscillation check (Square & stability tab).")

    def _lost(self, q, exp_vy, read=0.0):
        """A dead CH2 counts towards the DEAD_IN_ROW stop only where CH2 should clearly have
        seen a signal: at a band end driven at Vx max an output below the floor is the
        expected small signal, left out (review FL12-1). exp_vy: the output expected; judged
        with what it was before the points without CH2 in a row halved the level (FL18-5).
        read: what CH2 gave there without following the level (hum that leaks into f)."""
        full = min(exp_vy / LOST_STEP ** self._dead2_row, max(exp_vy, self.cfg.vy_target_pk))
        return (full >= CH2_SEEN * max(CH2_FLOOR_V, CH2_MIN * q.vin, q.noise2)
                and full >= CH2_OVER * read)

    @staticmethod
    def _follows(qs, share=FOLLOW_SHARE):
        """(whether CH2's amplitude at f follows the generator over the readings qs, mostly two
        levels; the output found at the first one's level). Off the mains harmonics nothing
        else is in f's term: CH2/CH1 is the same at every level (share: of the readings'
        power). At an averaged point hum may be in it: the levels tell the output's share, mean
        square S²·level² + H² (a fixed 'falls by a quarter' lost outputs as small as the hum;
        review FL18-6)."""
        lv = np.array([q.amp for q in qs]) / qs[0].amp
        z = np.array([q.z for q in qs])
        sc = abs(complex(np.sum(lv * z) / np.sum(lv * lv)))
        if len(qs) > 2:
            # the last one must hold at least half of what the ones before it showed
            c = complex(np.sum(lv[:-1] * z[:-1]) / np.sum(lv[:-1] ** 2))
            if (z[-1] * c.conjugate()).real < 0.5 * lv[-1] * abs(c) ** 2:
                return False, sc
        if all(q.n == 1 for q in qs) or np.ptp(lv) < 0.1:    # (one level: at CH1's floor)
            ok = sc ** 2 * np.sum(lv * lv) >= share * np.sum(np.abs(z) ** 2)
            return bool(ok), sc
        x, p = lv * lv, np.array([q.p2 for q in qs])
        dx = x - x.mean()
        s2 = float(np.sum(dx * p) / max(np.sum(dx * dx), 1e-12))
        h2 = max(float(p.mean() - s2 * x.mean()), 0.0)
        # two readings only tell whether the third is worth making
        k = (s2 + h2) * (1.0 if len(qs) > 2 else 1 / 3)
        ok = s2 > max(0.0, FOLLOW_HUM_S2 * k) and sc ** 2 >= FOLLOW_HUM_COH * k
        s, h = math.sqrt(max(s2, 0.0)), math.sqrt(h2)
        # the lead must have been on in each capture of the reading kept
        ok = ok and (len(qs) < 3 or qs[-1].a_min >= 0.5 * (lv[-1] * s - h))
        return ok, s

    def _measure(self, dev, f, vx_want, kind, rng, first=False, t_exp=None):
        """One point with the injected level vx_want (X, the injection or the foot); t_exp the
        loop gain the level was chosen for (None: not known). Two questions decide whether a
        reading is kept, each answered by measuring again at half the level (review FL18):
        (1) is there more in CH2 than the generator's signal? A residual that falls with the
        level is distortion: the first clean reading below it is kept. One that keeps its volts
        is hum, noise or an oscillation: a reason to stop from the sizes in _residual_kind up,
        else the point is measured at its own level;
        (2) is CH2 connected to something the generator drives? A reading in doubt must follow
        the level, and so must the reading that is returned (_follows). With no output expected
        (the first point) every reading is in doubt: until one is vouched for, none sets the
        next level (review FL19-1)."""
        c = self.cfg
        target = c.vy_target_pk
        down, relevels = 0, 0
        # the first point of a sweep that starts far from 1 kHz is re-levelled up once like
        # the others: its loop gain may be far below the |T| = 10 it was driven for (FL12-3).
        # Near mid-band it is not, as at 1 kHz: there a small output means CH2 on the wrong
        # node, and the −26 dB test stops the run (review FL13-3)
        may_up = not first or not self._first_mid_band()
        # … and one far above mid-band (past the HF crossover: an OPT's roll-off can put |T|
        # below −45 dB there) with no signal at CH2 is measured once more, higher (review
        # FL13-4). Not below: |T| falls slowly towards 1 Hz, so a dead CH2 there is a lead off.
        # Only with the loop opened: closed, the loop's peaking near the HF crossover is not
        # bounded by GAIN_MAX (review FL15-4)
        may_retry = (first and not self._first_mid_band() and f > F_REF
                     and self.wiring == OPEN_W)
        kref = self.kdiv if self._kdiv_set else None     # (review FL13-1)
        again = True        # a lead that came back during an averaged point: measured again
        up = False          # raised once, or lowered for distortion: not raised again (FL17-2)
        raised = False      # the level was raised by the program (up re-level, blind retry)
        lad = []            # (1) the readings lowered for clipping or their residual
        steady = 0.0        # … a residual (V rms) that kept its volts and is no reason to stop
        low = False         # … the output distorts at the target
        chk = []            # (2) the readings of the check of CH2, the one in doubt first
        on, retry = False, True          # … passed; it may start again once
        lost = self._dead2_row > 0       # the last point was without CH2: in doubt
        osc, seen = None, False          # a reading with a line in CH2 (_line); looked at
        while True:
            q = self._read(dev, f, vx_want, rng)
            if q.dead1:
                return self._point(q.r, q.f, q.amp, kind, relevels, dead1=True)
            exp_vy = self._expected_vy(t_exp, q.f, q.amp)
            self._check_cap(q)
            if not q.dead2 and math.isfinite(exp_vy) and abs(q.z) < CH2_XTALK * exp_vy:
                q.dead2 = True      # follows the generator, but is not the output
            if chk:
                q0 = chk[0]
                follows, s = self._follows(chk + [q], FOLLOW_SHARE_1 if q0.buried
                                           else FOLLOW_SHARE)
                follows = follows and (len(chk) % 2 == 1 or not q.dead2)
                spoilt = not follows and self._spoilt(q, q0, steady)
                if not follows and not spoilt:
                    if retry and len(chk) == 1 and q.p2 > q0.p2 * 1.5 and not q.dead2:
                        # it rose: the lead came on during the first reading. Once more from
                        # that level
                        retry, chk, vx_want = False, [], q0.level
                        self.status.emit(f"{fmt_freq(q.f)}: CH2 changed during the point, "
                                         "measured again…")
                        continue
                    if not q.dead2 and self._saturated(q0) and self._saturated(q):
                        raise LoopStop(self._first_bad_text(
                            q.f, f"distorted ({q0.dist * 100:.0f} % residual)", q0.vx))
                    # hum on a floating tip, CH2's lead is off (review FL17-1): counted as a
                    # point without CH2 where a signal was expected
                    self.status.emit(f"{fmt_freq(q.f)}: the output did not follow the level: "
                                     "hum only, no signal at CH2.")
                    p = self._point(q.r, q.f, q.amp, kind, relevels, dead2=True,
                                    lost2=self._lost(q0, q0.exp, 0.0 if q0.on_hum
                                                     else max(q0.vy, q.vy)),
                                    hum_f=q.on_hum)
                    return dict(p, unfollowed=True)
                chk.append(q)
                if len(chk) == 2:
                    # it followed at half the level: measured at the point's own level, raised
                    # at most CH2_UP × (or to where the last valid T expects the target), and
                    # that reading must follow as well (review FL18-2)
                    k = 1.0
                    # (not on a reading that is excused: nothing vouches for CH2 yet)
                    if may_up and not up and not spoilt and 0 < s < target / VY_LOW:
                        k = min(target / s,
                                max(CH2_UP, target / q0.exp if q0.exp > 0 else 0.0),
                                c.vx_max / q0.level)
                    if k > 1.0:
                        relevels += 1
                        raised = True
                    up = up or q0.on_hum
                    vx_want = q0.level * max(k, 1.0)
                    self.status.emit(f"{fmt_freq(q.f)}: the output followed the level (CH2 is "
                                     "on); measured again at its own level…")
                    continue
                if len(chk) < 5 and q0.noisy and not math.isfinite(q0.exp):
                    # buried in hum or noise: a second pair where nothing else tells. With
                    # both, 1 in 1200 simulated floating tips near nominal mains passed; with
                    # a share of 0.93, 1 in 260 (review FL19-1)
                    vx_want = self._half(q.level) if len(chk) == 3 else chk[2].level
                    self.status.emit(f"{fmt_freq(q.f)}: noise or hum at CH2, checked once "
                                     "more that it follows the generator…")
                    continue
                on, lost = True, False
                if q.n > 1:
                    # hum on f has another phase in each reading: T from all of them
                    vin = np.array([p.vin for p in chk])
                    H = complex(np.sum(vin * [p.z for p in chk]) / np.sum(vin * vin))
                    q.r = dict(q.r, gain_db=bode_hs3.gain_db(H),
                               phase_deg=math.degrees(cmath.phase(H)))
                # the loop gain these readings vouch for: what one at another level is held to
                H = _h_of(q.r)
                t_exp = None if H is None else self._t_of(H, q.f)
                if (first and q0.noisy and t_exp is not None
                        and abs(t_exp) >= 10 ** (MIN_T_FIRST_DB / 20)):
                    # hum or noise is still in that T, and T(1 kHz) is what the feedback
                    # amount is read from: measured at the target as the other points are. Not
                    # with hardly any loop gain: CH2 may be on the wrong node (FL19-2, FL13-3)
                    may_up = True
            bad = self._too_much(q, steady, lad)
            # a large residual first: clipping also gives less than expected
            doubt = not (q.dead2 or on or bad or q.clip) and (lost
                                                              or self._ch2_doubt(q, exp_vy))
            if osc is not None:
                q0, osc, seen = osc, None, True
                v0, v = self._line(q0), q.parts().line
                if kept(q0.amp, v0, q.amp, v):
                    raise LoopStop(self._osc_text(q0, v0, v))
                q, bad, doubt = q0, False, False         # it fell: the amplifier's own
            elif not (seen or lad or bad or doubt or q.clip) and self._line(q):
                osc, vx_want = q, max(VX_MIN_RELEVEL, 0.5 * q.level)
                self.status.emit(f"{fmt_freq(q.f)}: a signal besides the generator's at CH2, "
                                 "measured again at half the level…")
                continue
            # the generator scale only from an accepted reading (CH2 seen, not clipped, not
            # distorted), and at most KDIV_STEP from the point's start: a reading spoilt by a
            # lead coming off no longer drives the next points up to |1 + T| × the target
            # (series injection; review FL13-1). Not from series injection's Vx − Vy at a point
            # with hum on f: there Vy may be that hum alone (review FL16-1)
            if (q.amp > 0 and q.vx > 0 and math.isfinite(q.vx) and not q.dead2 and not q.clip
                    and not bad and not doubt
                    and not (q.on_hum and self.wiring == SERIES_W)):
                self._set_kdiv(q.vx / q.amp, kref)
            if (lad and not (q.clip or lad[-1].clip)
                    and kept(lad[-1].amp, lad[-1].v, q.amp, q.v)
                    # … a clipped output keeps its fundamental as well
                    and (q.dead2 or not 0.8 < q.p2 / lad[-1].p2 < 1.25)
                    and not self._residual_kind(q, lad[0].vy)):
                # it kept its volts and is no larger than CH2's ordinary noise and hum: not
                # distortion. Measured at the level before, and kept (review FL18-4)
                if len(lad) > 1 and not kept(lad[0].amp, lad[0].v, lad[-1].amp, lad[-1].v):
                    # … but some of it fell before that
                    if first and not raised and not self._not_f(lad[0]):
                        raise LoopStop(self._first_bad_text(
                            q.f, f"distorted ({lad[0].dist * 100:.0f} % residual)", lad[0].vx))
                    up, low = True, lad[0].vy <= VY_HIGH * target
                steady = max(q.v, lad[-1].v)
                if steady >= max(self._osc_from(sa.OSC_WARN),
                                 DIST_MAX * target / math.sqrt(2)):
                    n = q if q.v >= steady else lad[-1]
                    self._noise_v = max(self._noise_v,
                                        (steady, n.parts().mains ** 2 > 0.5 * n.v ** 2))
                vx_want = lad[-1].level
                down -= 1
                lad = []
                self.status.emit(f"{fmt_freq(q.f)}: the residual is noise or hum, not "
                                 "distortion; measured again at the level before…")
                continue
            if q.clip or bad or q.vy > VY_HIGH * target:
                why = ("clipped" if q.clip else
                       f"distorted ({q.dist * 100:.0f} % residual)" if bad and not q.dead2 else
                       f"buried in a residual of {q.v:.3g} V rms" if bad else
                       f"{q.vy / target:.1f} × the target")
                if first and not raised and (
                        not lad if q.clip else bad and lad and not q.dead2
                        and not kept(lad[-1].amp, lad[-1].v, q.amp, q.v)
                        and not self._not_f(lad[0])):
                    # only clipping or distortion blames the amplifier: a residual may be hum
                    # or noise until it falls with the level (reviews FL16-2, FL19-2), and an
                    # output merely above twice the target (a low target, a large loop gain) is
                    # small signal: both are measured again lower (review FL11-6). After the
                    # program's own up re-level or retry clipping is too, as at a grid point
                    # (review FL16-3)
                    p = lad[0] if lad else q
                    raise LoopStop(self._first_bad_text(
                        q.f, "clipped" if q.clip else f"distorted ({p.dist * 100:.0f} % "
                        "residual)", p.vx))
                if q.clip or bad:
                    lad.append(q)
                down += 1
                relevels += 1
                if down > RELEVEL_TRIES:
                    if bad and not q.clip and q.n > 1 and not q.dead2 and self._stuck(lad):
                        # nor did the amplitude at f fall: a floating tip
                        return self._point(q.r, q.f, q.amp, kind, relevels, dead2=True,
                                           hum_f=q.on_hum)
                    raise LoopStop(self._lowered_text(dev, q, lad, why, first and not raised))
                factor = min(0.3 if q.clip else 0.5 if bad else 1.0,
                             0.9 * target / q.vy if q.vy > VY_HIGH * target else 1.0)
                # … from the level asked for where CH1 does not show it: series injection's
                # Vx − Vy with hum on f is that hum (as for the generator scale above)
                own = not (q.dead2 or (q.on_hum and self.wiring == SERIES_W))
                vx_want = max(VX_MIN_RELEVEL, (q.vx if own else q.level) * factor)
                self.status.emit(f"{fmt_freq(q.f)}: output {why}, measured again lower…")
                continue
            if lad:
                # a clean reading lower down: what was too much fell with the level, the
                # output distorts above. Not raised past that level (review FL17-2)
                if first and not raised and not self._not_f(lad[0]):
                    raise LoopStop(self._first_bad_text(
                        q.f, f"distorted ({lad[0].dist * 100:.0f} % residual)", lad[0].vx))
                # … but one above the target is not the target's (review FL18-4)
                up, low = True, low or any(
                    p.vy <= VY_HIGH * target and (p.clip or not self._not_f(p)) for p in lad)
                lad = []
            if q.back and again:
                again = False
                self.status.emit(f"{fmt_freq(q.f)}: CH2 came back during the point, "
                                 "measured again…")
                continue
            if may_retry and q.dead2:
                may_retry = False
                vx_try = self._first_retry_drive(q.f)
                if vx_try > 1.5 * vx_want:
                    relevels += 1
                    raised = True
                    vx_want = vx_try
                    self.status.emit(f"{fmt_freq(q.f)}: no signal at CH2, measured once more "
                                     f"at {vx_try * 1e3:.3g} mV pk {self.at}…")
                    continue
            if doubt:
                q.exp, q.noisy = exp_vy, q.dist_all > DIST_MAX
                q.buried = q.dist_all > FOLLOW_BURIED and not math.isfinite(exp_vy)
                chk = [q]
                vx_want = self._half(q.level)
                if not math.isfinite(exp_vy):
                    self.status.emit(f"{fmt_freq(q.f)}: measured again lower to check that "
                                     "CH2 follows the generator…")
                    continue
                relevels += 1
                self.status.emit(f"{fmt_freq(q.f)}: less than expected or after a point "
                                 "without CH2, measured again at half the level to check CH2…")
                continue
            if (may_up and not up and not q.dead2 and 0 < q.vy < target / VY_LOW
                    and q.vx < 0.7 * c.vx_max):
                up = raised = True
                relevels += 1
                k = target / q.vy_seen
                if q.on_hum and not math.isfinite(exp_vy):
                    k = min(k, VY_HIGH)      # the reading may be hum alone (review FL16-1)
                vx_want = min(c.vx_max, q.vx * k)
                on, chk = False, []          # that reading is held to the T found here
                continue
            dist = q.dist_all if steady and q.dist_all <= DIST_MAX else q.dist
            if q.dead2 or q.vy < DIST_MIN_V:
                dist = 0.0                       # CH2's noise, not checked
            return self._point(q.r, q.f, q.amp, kind, relevels, dist=dist, dead2=q.dead2,
                               lost2=q.dead2 and self._lost(q, exp_vy), hum_f=q.on_hum,
                               hum_ok=on, low=low and q.vy < target / VY_LOW)

    @staticmethod
    def _saturated(q):
        """A distorted output, however small: its residual is mostly at f's own harmonics."""
        return q.dist > DIST_MAX and q.parts().own ** 2 > 0.5 * q.v ** 2

    def _line(self, q):
        """The oscillation (V rms) in a reading whose residual is a small share of its output:
        a line as large as the idle check stops for; 0.0 for none (review FL18-1)."""
        lim = self._osc_from(sa.OSC_WARN)
        if q.dead2 or q.v < lim:
            return 0.0
        v = q.parts().line
        return v if v >= lim else 0.0

    @staticmethod
    def _stuck(lad):
        """Neither the residual nor the amplitude at f fell from the first to the last of the
        readings lad: an output far above its clip level, or not the output."""
        a, b = lad[0], lad[-1]
        return (kept(a.amp, a.v, b.amp, b.v)
                and kept(a.amp, math.sqrt(a.p2), b.amp, math.sqrt(b.p2)))

    def _too_much(self, q, steady, lad=()):
        """The residual is above DIST_MAX of the output (checked from DIST_MIN_V up), or one to
        name at any output, also with the amplitude at f buried in it (reviews FL18-1, FL18-3);
        not one no larger than what was found to stay (steady). lad: the readings q was
        lowered from, whose output counts for DIST_MIN_V."""
        if q.mixed or q.v <= steady * 0.5 ** -KEEP_EXP:
            return False
        vy = lad[0].vy if lad else q.vy
        if q.dead2:
            return bool(self._residual_kind(q))
        return q.dist > DIST_MAX and (q.vy >= DIST_MIN_V or bool(self._residual_kind(q, vy)))

    def _spoilt(self, q, q0, steady):
        """A reading of the check of CH2 that does not follow because the output is distorted
        or oscillates, which is told as such (_too_much): above q0's level a residual that did
        not keep its volts, at it or below one that is not mostly hum. Hum there is that of a
        lead that is off (review FL20-3)."""
        if not self._too_much(q, steady):
            return False
        if q.amp > 1.1 * q0.amp:
            return not kept(q.amp, q.v, q0.amp, q0.v)
        return q.parts().mains ** 2 <= 0.5 * q.v ** 2

    @staticmethod
    def _ch2_doubt(q, exp_vy):
        """A reading that may be hum on a floating tip: below CH2_DOUBT of the expected output
        (reviews FL17-1, XC18-1), or with none known: at the first point nothing else vouches
        for CH2 (review FL19-1). On a mains harmonic the check cannot tell a real output with
        strong hum from hum alone: the first reading off them is checked then (_run_sweep)."""
        if not math.isfinite(exp_vy):
            return not q.on_hum
        # in phase with CH1 (abs(q.z)): hum in some of the captures averages out there
        return abs(q.z) < CH2_DOUBT * exp_vy

    def _osc_text(self, q, v0, v1):
        return (f"Stopped: {_volts(v0)} rms of CH2 at {fmt_freq(q.f)} is not the test signal "
                f"and did not fall with the level ({_volts(v0, v1)} rms at half the level). "
                "Is the amplifier clipping or oscillating? See the Oscillation check "
                "(Square & stability tab).")

    def _lowered_text(self, dev, q, lad, why, first=False):
        """Why a point still not clean after RELEVEL_TRIES lowerings stops the run: a residual
        that kept its volts is hum, noise or an oscillation, one that fell is clipping."""
        low = f"lowering the injected level {RELEVEL_TRIES} times"
        at = f"{q.vx * 1e3:.3g} mV pk {self.at}"
        res = [(p.amp, p.v, p.dist) for p in lad if not p.clip]
        stays = len(res) > 1 and kept(*res[0][:2], *res[-1][:2])
        volts = _volts(res[0][1] if res else q.v, q.v) + " rms"
        kind = self._residual_kind(q, lad[0].vy) if stays else ""
        if kind in ("hum", "noise") and self._stuck(lad):
            kind = ""
        slow = bool(kind) and q.v ** 2 - q.parts().rest ** 2 > 0.5 * q.v ** 2
        # (hum and noise are not called 'distorted' first; review FL19-3)
        other = (f"Stopped: at {fmt_freq(q.f)} CH2 holds more than the test signal, and it "
                 f"did not fall with the level ({volts} after {low}, to {at}). It ")
        if kind == "hum" and self._hum_residual(dev, q.f, res):
            # lowering the target would make it worse (review FL16-2)
            return (other + "sits at the mains harmonics: it is hum at CH2, not distortion. "
                    "Reduce it (CH2's ground lead, the amplifier's hum) or raise the Vy "
                    "target so the output stands above it. If the amplifier hums little, an "
                    "oscillation may look the same: see the Oscillation check (Square & "
                    "stability tab).")
        if kind == "noise":
            what = ("is a slow wander of the output, not distortion (mains voltage, or "
                    "motorboating: see the Motorboating check" if slow else
                    "is spread over the band: it is noise at CH2, not distortion (or an "
                    "unsteady oscillation: see the Oscillation check")
            return (other + f"{what}, Square & stability tab). Reduce it or raise the Vy "
                    "target so the output stands above it.")
        if first and lad and not kind:
            # its level does not come from the target: the wiring first
            if stays and self._stuck(lad) and q.parts().mains ** 2 > 0.5 * q.v ** 2:
                # neither the hum nor the amplitude at f fell with the level: a floating tip,
                # not an overloaded amplifier (review FL20-3), or an amplifier whose buzz
                # reaches f (1 kHz is the 20th harmonic of 50 Hz)
                return (f"No signal of the generator found at CH2 at {fmt_freq(q.f)}: what CH2 "
                        f"shows ({volts}) sits at the mains harmonics and did not fall after "
                        f"{low}. Either its lead is not connected: check it and its ground on "
                        f"the secondary tap ({self._hint()}), and that the amplifier is on. Or "
                        "the amplifier itself hums that much: reduce the hum, or raise the Vy "
                        "target so the output stands above it.")
            return self._first_bad_text(q.f, f"distorted ({lad[0].dist * 100:.0f} % residual)",
                                        lad[0].vx)
        head = (f"Stopped: the output at {fmt_freq(q.f)} was still {why} after "
                f"{low} ({at}). ")
        if kind:
            return (head + "Is the amplifier clipping or oscillating? Lower the Vy target; a "
                    f"residual that stays at any level ({volts}) is an oscillation"
                    + (", or hum larger than the output" if kind == "hum" else "")
                    + ": see the Oscillation check"
                    + (" with the Motorboating check on" if slow else "")
                    + " (Square & stability tab)"
                    + (", or CH2's lead is off." if q.dead2 else "."))
        return head + "Is the amplifier clipping or oscillating? Lower the Vy target."

    def _first_bad_text(self, f, why, vx):
        return (f"The output at {fmt_freq(f)} is {why} already at {vx * 1e3:.3g} mV pk "
                f"{self.at}. The amplifier may be overloaded or oscillating, or a channel is on "
                f"the wrong node ({self._hint()}). Check the wiring, and run the Oscillation "
                "check with the Motorboating check on (Square & stability tab).")

    def _t_of(self, H, f):
        """T from H = CH2 / CH1 at f, with the wiring and the network of this run."""
        c = self.cfg
        return t_of(self.wiring, H, f, getattr(c, "rk", 1.0), getattr(c, "rfb", 1.0),
                    getattr(c, "cfb", 0.0))

    def _point(self, r, f, amp, kind, relevels, dead1=False, dist=0.0, dead2=None,
               lost2=None, hum_f=False, hum_ok=False, low=False):
        """The point's dict; lost2: a dead CH2 that counts towards the in-a-row stop (None:
        every dead CH2 counts); hum_f: a mains harmonic on f, so a valid reading does not show
        that CH2's lead is on (it does not end a row of points without CH2; review FL16-1),
        unless hum_ok: its output fell with the level (review FL17-1); low: measured lower than
        the target because the output clipped or distorted at a higher level (FL17-2)."""
        c = self.cfg
        vx, vy = float(r["vin_pk"]), float(r["vout_pk"])
        H = _h_of(r)
        if dead2 is None:
            dead2 = ch2_dead(vx, vy)
        dead2 = (not dead1) and bool(dead2)
        lost2 = dead2 if lost2 is None else dead2 and bool(lost2)
        ok = not (dead1 or dead2 or r["clip_ch1"] or r["clip_ch2"])
        t_db = t_deg = float("nan")
        if ok and H is not None:
            T = self._t_of(H, f)
            if cmath.isfinite(T):
                t_db = 20 * math.log10(max(abs(T), 1e-12))
                t_deg = math.degrees(cmath.phase(T))
        self._dead_row = self._dead_row + 1 if dead1 else 0
        if self._dead_row >= DEAD_IN_ROW:
            raise LoopStop(
                f"No signal at CH1 at {DEAD_IN_ROW} points in a row (last {fmt_freq(f)}): "
                f"check the generator connection and the CH1 probe and ground "
                f"({self._hint()}).")
        # CH2 lost mid-run: the output is no longer watched, so the run stops as for CH1
        # (review FL11-1). A dead CH2 where only a signal below the floor was expected (a band
        # end at Vx max) neither counts nor ends a row (review FL12-1), and nor does a valid
        # point with hum on f, which a lead off picking up that hum passes (review FL16-1)
        if not dead2:
            if not hum_f or hum_ok:
                self._dead2_row = 0
        elif lost2:
            self._dead2_row += 1
        if self._dead2_row >= DEAD_IN_ROW:
            raise LoopStop(
                f"No signal at CH2 at {DEAD_IN_ROW} points in a row (last {fmt_freq(f)}): "
                f"check the CH2 probe and its ground on the secondary tap ({self._hint()}). "
                "The output was not watched there, so the run stopped.")
        return dict(freq_hz=float(f), gain_db=t_db, phase_deg=t_deg, vx_pk=vx, vy_pk=vy,
                    gen_pk=float(amp), bits=self._bits, range_ch1=r["range_ch1"],
                    range_ch2=r["range_ch2"], captures=r["captures"],
                    clip_ch1=bool(r["clip_ch1"]), clip_ch2=bool(r["clip_ch2"]),
                    dead_ch1=bool(dead1), dead_ch2=bool(dead2), distortion=float(dist),
                    relevels=relevels, kind=kind, aliased=bool(r.get("aliased")),
                    load_r=self.cfg.load_r, load_c=self.cfg.load_c, wiring=self.wiring,
                    drive_pk=float(drive_of(self.wiring, vx, H)),
                    h_db=float(r["gain_db"]) if H is not None else float("nan"),
                    h_deg=float(r["phase_deg"]) if H is not None else float("nan"),
                    # what T was computed with and how it was measured (reviews FL11-3,
                    # FL11-7, XC11-8)
                    rk=float(getattr(c, "rk", 1.0)), rfb=float(getattr(c, "rfb", 1.0)),
                    cfb=float(getattr(c, "cfb", 0.0)),
                    simulate=bool(getattr(c, "simulate", False)),
                    hum_on_f=bool(hum_f) and not dead1,
                    hum_ok=bool(hum_f and hum_ok) and not dead1 and not dead2,
                    low_dist=bool(low))

    # ---- the run ----
    def _idle_check(self, dev, rng):
        """Generator off (X or the foot held at ground by R_keep, the transformer's primary
        at the generator's 50 Ω): an amplifier that oscillates on its own (with the loop
        opened: an unstable local loop; closed: the whole amplifier) stops the run."""
        self.status.emit("Idle check: generator off, looking for an oscillation at CH2…")
        fs_max = dev.set_resolution(12)
        self._bits = 12
        rng[1] = dev.set_range(1, IDLE_RANGE)
        fs, _, x2 = dev.acquire(min(IDLE_FS, fs_max), IDLE_N)
        x2 = np.asarray(x2, float)
        clipped = bool(np.max(np.abs(x2)) >= bode_hs3.CLIP_FRACTION * rng[1])
        osc = sa.oscillation(x2, fs, None)
        if clipped or osc["verdict"] == "oscillation":
            what = ("CH2 clipped on its range" if clipped else
                    f"{osc['level'] * 1e3:.3g} mV rms near {fmt_freq(osc['line_f'])}")
            if self.wiring == OPEN_W:
                raise LoopStop(
                    f"The amplifier oscillates on its own with the loop open and no signal "
                    f"({what}): a local loop is unstable. Fix that first (Square & stability → "
                    "Oscillation check); the loop gain cannot be measured while it "
                    "oscillates.")
            raise LoopStop(
                f"The amplifier oscillates on its own with no signal ({what}): with the loop "
                "closed the loop gain cannot be measured while it oscillates. Measure it "
                "with the loop opened at the Rfb end (it shows why), or fix it first "
                "(Square & stability → Oscillation check).")
        self._idle_v = float(osc["level"])
        if osc["verdict"] == "note":
            self.notes.append(f"idle: {osc['level'] * 1e3:.2g} mV rms near "
                              f"{fmt_freq(osc['line_f'])} at CH2 (RF pickup?)")

    def _first_drive(self, f):
        """The first point's injected level: the output near first_vy (FIRST_VY, at most half
        the target) with |T| = 10."""
        zr = self._zr(f) if self.wiring == FOOT_W else 1.0
        return min(max(first_vy(self.cfg.vy_target_pk) / drive_gain(self.wiring, T_GUESS, zr),
                       VX_MIN / 10), self.cfg.vx_max)

    def _first_probe(self, dev, f, d0, rng):
        """Series injection or the divider foot, a first point away from mid-band (the
        generator already at d0 / FIRST_PROBE): one look at that level, and the first point's
        level sized from the gain seen there, never above d0. Near the peaking of a closed loop
        with almost no phase margin |Vy / injected| is ~90 where d0 counts on 0.9, and the first
        point went to 2 × Vy max before anything was seen (review FL16-4). Without a signal at
        CH2, series injection still shows it at CH1: X = Vy + the injection, so |T/(1 + T)| ≤
        |X| / injected + 1. The divider foot then shows nothing and d0 stays (as with a hum on
        f: there CH2's reading may be that hum)."""
        c = self.cfg
        bits = resolution_for(f)
        if bits != self._bits:
            dev.set_resolution(bits)
            self._bits = bits
        amp = float(self._amp)
        slow = f < LF_SLOW
        self.status.emit(f"First point: {fmt_freq(f)}, a first look at 1/{FIRST_PROBE:g} of "
                         "its level…")
        self._restart = False
        try:
            f_act = dev.set_frequency(f)
            wait(SIM_SETTLE if c.simulate else 0.05 + (10.0 if slow else 5.0) / f_act,
                 lambda: self._abort_check(dev))
            args = SimpleNamespace(mode="transfer", mains=c.mains, record_length=RECORD_N,
                                   periods=10 if slow else 20, amplitude=amp)
            r = bode_hs3.measure_point(dev, f_act, args, rng)
        except Aborted:
            if self._stop or not self._restart:
                raise
            return d0                            # the limit changed: measured as before
        if r.get("dead_ch1") or not amp > 0:
            return d0
        vin, vy = float(r["vin_pk"]), float(r["vout_pk"])
        if vy > c.vy_cap_pk:
            raise LoopStop(
                f"Stopped: the amplifier output reached {vy / math.sqrt(2):.3g} V rms at "
                f"{fmt_freq(f_act)} already at 1/{FIRST_PROBE:g} of the first point's level, "
                f"above the limit of {c.vy_cap_pk / math.sqrt(2):.3g} V rms (Vy max, and Max. "
                f"output power into the load on the Amplifier tab). Check the wiring: "
                f"{self._hint()}.")
        noise2 = self._ch2_last(dev, f_act)[1]
        hum = hum_on_f(f_act, float(r.get("fs") or 0.0) or 1.0, RECORD_N, c.mains)
        g, inj = 0.0, amp * self.kdiv
        dead = ch2_dead(vin, vy) or vy <= noise2 or hum
        # |Vy| ≥ |X| − the injection: a CH2 that reads less is not the output but hum on a
        # floating tip (it passed as a small output; review FL19-1)
        if self.wiring == SERIES_W and vin > 2.0 * inj > 0 and (dead or vy < 0.5 * vin):
            g = vin / inj + 1.0
        elif not dead:
            inj = drive_of(self.wiring, vin, _h_of(r))
            g = vy / inj if inj > 0 else 0.0
        if g > 0:
            d = first_vy(c.vy_target_pk) / g
            if d < d0:
                return d
        return d0

    def _check_first(self, p):
        if p["dead_ch1"]:
            where = ("X (the lifted end of Rfb, with R_keep to ground) and that CH1 is on X",
                     "the injection transformer's primary and that CH1 is on X (the end of "
                     "Rfb at the transformer)",
                     "the foot of Rk (lifted from ground, R_keep to ground) and that CH1 is on "
                     "the foot")[self.wiring]
            raise LoopStop(
                f"No signal at CH1 at {fmt_freq(p['freq_hz'])}: check that the generator "
                f"drives {where}, with its ground on the amplifier ground.")
        # the −26 dB 'no loop gain' test at mid-band (1 kHz, or a first point within MID_BAND
        # of it): a sweep that starts far from it (wholly above or below 1 kHz) may start where
        # |T| is already small, so there only CH2's signal is checked (reviews FL12-3, FL13-3)
        mid = self._first_mid_band()
        if (p["dead_ch2"] or not _finite(p["gain_db"])
                or (mid and p["gain_db"] < MIN_T_FIRST_DB)):
            g = _fmt(p["gain_db"], ".1f", " dB", "no signal")
            # far above mid-band |T| may be below what CH2 sees; below it |T| falls slowly
            # towards 1 Hz, so there no signal is a lead off or the wiring (review XC14-3).
            # Whether |T| is small is not known: the lead may as well be off (review XC14-1)
            above = not mid and p["freq_hz"] > F_REF
            raise LoopStop(
                (f"Hardly any loop gain at CH2: |T| at {fmt_freq(p['freq_hz'])} is {g} "
                 if mid else f"No signal at CH2 at {fmt_freq(p['freq_hz'])}, the first "
                 "point" + (", even measured once more higher " if p["relevels"] else " "))
                + f"(Vy {p['vy_pk'] * 1e3:.3g} mV pk for CH1 {p['vx_pk'] * 1e3:.3g} mV pk"
                + (", but it does not follow the level: hum, noise or a clipped output"
                   if p.get("unfollowed") else "") + "). "
                + ("Either CH2's lead is off, or |T| may be too small there to be seen: then "
                   "start the sweep nearer 1 kHz. " if above else "")
                + ("Check that CH2 is on the secondary tap Rfb came from, that the amplifier "
                   "is on and warmed up, and that X feeds the cathode through Rfb."
                   if self.wiring == OPEN_W else
                   "Check that CH2 is on the secondary tap, that the amplifier is on and "
                   "warmed up, and that Rfb still connects the secondary to the cathode."
                   + (" Rk and Rfb (Feedback network) must be the values fitted."
                      if self.wiring == FOOT_W else "")))

    def _emit(self, p, done, total):
        self.point.emit(p)
        self.progress.emit(done, total)

    def _run_sweep(self, dev, rng):
        c = self.cfg
        self._idle_check(dev, rng)
        total = 1 + len(c.up) + len(c.down)
        self.progress.emit(0, total)
        if self._stop:
            raise Aborted
        self._adopt(dev)
        d0 = self._first_drive(c.first)
        probe = self.wiring != OPEN_W and not self._first_mid_band()
        amp0 = self._gen_for(d0 / FIRST_PROBE if probe else d0)
        dev.start_generator(c.first, amp0)
        self._amp = amp0
        if probe:
            d0 = self._first_probe(dev, c.first, d0, rng)
        self.status.emit(f"First point: {fmt_freq(c.first)} at {d0 * 1e3:.3g} mV pk "
                         f"{self.at}…")
        p = self._measure(dev, c.first, d0, "first", rng, first=True)
        self._check_first(p)
        pts = [p]
        done = 1
        self._emit(p, done, total)
        for seq, what in ((c.up, "up to"), (c.down, "down to")):
            prev = p
            # the last valid points off the mains harmonics: one with hum on f does not set the
            # next level higher than ref would (T_GUESS before any; review FL16-1)
            ref, ref2 = None if p.get("hum_on_f") else p, None
            clean = [] if ref is None else [ref]
            if seq:
                self.status.emit(f"Sweeping {what} {fmt_freq(seq[-1])}…")
            for f in seq:
                valid = _finite(prev["gain_db"], prev["phase_deg"])
                tp = _t_point(prev) if valid else T_GUESS
                d = self._drive_for(tp, f)
                if valid and prev.get("hum_on_f"):
                    tr = _t_point(ref) if ref is not None else T_GUESS
                    dr = self._drive_for(tr, f)
                    if dr < d:
                        d, tp = dr, tr
                td = dip_t(clean) if clean and seq is c.up else None
                if td is not None:
                    d = min(d, self._drive_for(td, f))
                if ref is None:
                    # only readings on a mains harmonic so far, which do not show that CH2 is
                    # on: the first one off them is checked, at the first point's level
                    # (review FL19-1)
                    d = min(d, self._first_drive(f))
                # after a point where CH2 was lost, the output is not watched while |T| may
                # rise towards a resonance: each lost point in a row halves the next drive
                d = max(d * LOST_STEP ** self._dead2_row, min(d, VX_MIN))
                # the output expected where |T| goes on falling as it did, to tell a steep
                # roll-off from a lead that is off (reviews FL13-2, FL18-2)
                te = self._band_end_t(ref2, ref, f) if ref is not None else None
                q = self._measure(dev, f, d, "sweep", rng, t_exp=te)
                pts.append(q)
                done += 1
                self._emit(q, done, total)
                if _finite(q["gain_db"]):
                    prev = q
                    if not q.get("hum_on_f"):    # nor when its output followed (FL18-2)
                        ref, ref2 = q, ref
                        if _finite(q["phase_deg"]):
                            clean.append(q)
        for k in range(REFINE_PASSES):
            f, T = points_t(pts)
            # the grid's rules hold here too (review FL17-1): a point's level is no higher than
            # the valid points off the mains harmonics would give (review FL18-2), and each
            # point without CH2 in a row halves it
            fo, To = points_t([p for p in pts if not p.get("hum_on_f")])
            new = lg.refine_points(f, T, 3, gaps=k == 0)
            if not len(new):
                break
            if len(new) > REFINE_MAX:            # the brackets nearest the crossings first
                new = new[np.linspace(0, len(new) - 1, REFINE_MAX).round().astype(int)]
            total += len(new)
            self.status.emit(f"Refining the crossings (pass {k + 1}, {len(new)} points)…")
            for fn in new:
                tn = lg.interp_t(f, T, [fn])[0]
                d = self._drive_for(tn, fn)
                tr = t_near(fo, To, fn)
                if cmath.isfinite(tr) and tr != 0:
                    dr = self._drive_for(tr, fn)
                    if dr < d:
                        d, tn = dr, tr
                d = max(d * LOST_STEP ** self._dead2_row, min(d, VX_MIN))
                q = self._measure(dev, float(fn), d, "refine", rng, t_exp=tn)
                pts.append(q)
                done += 1
                self._emit(q, done, total)

    def _run_trim(self, dev, rng):
        c = self.cfg
        self._idle_check(dev, rng)
        lf_, lT = np.asarray(c.level_f, float), np.asarray(c.level_T, complex)
        freqs, extra, new = list(c.trim_freqs), [], ()
        end = np.asarray(c.sweep_f, float)[np.isfinite(np.asarray(c.sweep_T, complex))]
        end = float(end.max()) if len(end) else math.inf
        if self._stop:
            raise Aborted
        self._adopt(dev)
        # beyond the ends of the full sweep the level is that of its last point: with T not
        # known it was Vx max, up to 9 × the target (review FL22-3)
        t0 = t_near(lf_, lT, freqs[0])
        amp0 = self._gen_for(self._drive_for(t0, freqs[0]))
        dev.start_generator(freqs[0], amp0)
        self._amp = amp0
        k = 0
        while not self._stop:
            k += 1
            pts = []
            self._slow_v, self._noise_v = {True: 0.0, False: 0.0}, (0.0, False)
            # (a T from a file may go beyond what the generator gives: review FL26-7)
            at = sorted({min(max(f, GEN_FMIN), GEN_FMAX) for f in (*freqs, *extra)})
            for i, f in enumerate(at):
                tn = lg.interp_t(lf_, lT, [f])[0]
                d = self._drive_for(t_near(lf_, lT, f), f)
                # each point without CH2 in a row halves the next level (review FL17-1)
                d = max(d * LOST_STEP ** self._dead2_row, min(d, VX_MIN))
                if f in new and f > end:        # no T known there, only the line between two
                    d = max(d * TRIM_BEYOND, min(d, VX_MIN))
                pts.append(self._measure(dev, f, d, "trim", rng, t_exp=tn))
                self.progress.emit(i + 1, len(at))
            self.trim_pass.emit(dict(n=k, points=pts))
            # the next pass is levelled with this one (T follows the trimmer)
            pf, pT = points_t(pts)
            ok = np.isfinite(pT)
            if not ok.any():
                # nothing valid in a whole pass: it would repeat at the same levels until
                # Stop, the output not watched (review FL11-1)
                raise LoopStop(
                    f"Live trim stopped: no point of pass {k} gave a valid T (no signal at CH1 "
                    f"or CH2, or clipped). Check the probes ({self._hint()}).")
            low = sum(bool(p.get("low_dist")) and _finite(p["gain_db"]) for p in pts)
            warn = [f"{low} point(s) measured below the target, as the output clipped or "
                    "distorted at it"] if low else []                             # (XC18-2)
            if not ok.all():
                warn.append(f"{int((~ok).sum())} of {len(pts)} points gave no valid T")  # FL24-5
            warn += [w for w in (self._slow_note(), self._noise_note()) if w]
            self.status.emit(f"Live trim: pass {k} done (Stop ends it)…"
                             + (f"  ⚠ {'; '.join(warn)}." if warn else ""))
            if ok.sum() >= 2:
                # … and the sweep's own points between its: a straight line across a resonance
                # drove the new point at f180 up to 10 x above the target (review FL26-1)
                fu, Tu = lg.update_t(c.sweep_f, c.sweep_T, pf, pT)
                fin = np.isfinite(Tu)
                lf_, lT = fu[fin], Tu[fin]
                # where points were lost the sweep's own T tells of a resonance, the line
                # across them does not: the larger of the two (review FL27-1)
                own = lg.interp_t(c.sweep_f, c.sweep_T, fu[~fin])
                line = np.array([t_near(lf_, lT, x) for x in fu[~fin]], complex)
                own = np.where(np.isfinite(own) & (np.abs(own) > np.abs(line)), own, line)
                order = np.argsort(np.concatenate([lf_, fu[~fin]]), kind="stable")
                lf_ = np.concatenate([lf_, fu[~fin]])[order]
                lT = np.concatenate([lT, own])[order]
                before = extra
                extra = trim_extra(extra, freqs, lg.margins(fu, Tu)["hf"])
                new = [x for x in extra if x not in before]

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            if c.simulate:
                sim = dict(getattr(c, "sim_faults", {}) or {})
                dev = SimLoop(c.model, wiring=self.wiring, **sim)
            else:
                dev = LoopHS3(12, probes=c.probes)
            self.dev = dev
            dev.should_stop = lambda: self._abort_check(dev)
            if self._stop:
                self.status.emit("Stopped")
                return
            rng = [dev.set_range(0, 8), dev.set_range(1, 8)]
            dev.set_generator_trigger(False)
            if c.trim:
                self._run_trim(dev, rng)
            else:
                self._run_sweep(dev, rng)
            self.notes += [w for w in (self._slow_note(), self._noise_note()) if w]
            note = ("  ⚠ " + "; ".join(self.notes)) if self.notes else ""
            self.status.emit(("Stopped" if self._stop else "Done") + note)
        except Aborted:
            self.status.emit("Stopped")
        except LoopStop as e:
            self.failed.emit(str(e))            # the reason as it is (review XC11-9)
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()                     # ramps the generator down, output off


# --------------------------------------------------------------------------- #
# Wiring sketch
# --------------------------------------------------------------------------- #
class WiringSketch(QWidget):
    """The wiring drawn as a small schematic (QPainter, the theme's colours): amplifier parts
    in the text colour, the HS3's connections (generator, CH1, CH2, ground) in the accent
    colour; one drawing per wiring (WIRINGS, set_kind). Replaces a box-drawing <pre> sketch
    that did not line up: '∥' is in no monospace font (Qt drew it from a fallback font)."""
    W, H = 248, 186                    # drawing size in logical pixels (the panel is 300 wide)
    TEXTS = (
        "V1 cathode ─ Rfb ∥ Cfb ─ X; Rk from the cathode to ground; R_keep 47 Ω from X to "
        "ground; HS3 generator → X; X → CH1 (Vx). Secondary tap (Rfb lifted) → CH2 (Vy), the "
        "dummy load (∥ C under test, or open) from it to the secondary common = HS3 ground.",
        "V1 cathode ─ Rfb ∥ Cfb ─ X; Rk from the cathode to ground; X → CH1 (Vx); the "
        "injection transformer's secondary from X to Y, the secondary tap; Y → CH2 (Vy); the "
        "HS3 generator on the transformer's primary; the dummy load from Y to the secondary "
        "common = HS3 ground.",
        "V1 cathode ─ Rfb ∥ Cfb ─ the secondary tap; tap → CH2 (Vy) and the dummy load to "
        "ground; Rk from the cathode to the foot F (lifted from ground); R_keep 47 Ω from F to "
        "ground; HS3 generator → F; F → CH1 (Vf).",
    )
    TEXT = TEXTS[0]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = 0
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setAccessibleName("Wiring sketch")
        self.setAccessibleDescription(self.TEXT)

    def set_kind(self, kind):
        """Draw wiring `kind` (an index into WIRINGS)."""
        self.kind = int(kind)
        self.setAccessibleDescription(self.TEXTS[self.kind])
        self.update()

    def sizeHint(self):
        return QSize(self.W, self.H)

    def minimumSizeHint(self):
        return QSize(self.W, self.H)

    # ---- drawing helpers (valid inside paintEvent) ----
    def _pen(self, col):
        self._p.setPen(QPen(col, 1.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        self._p.setBrush(Qt.NoBrush)

    def _line(self, *pts):
        for a, b in zip(pts, pts[1:]):
            self._p.drawLine(QPointF(*a), QPointF(*b))

    def _dot(self, x, y):
        p = self._p
        p.setBrush(p.pen().color())
        p.drawEllipse(QPointF(x, y), 2.6, 2.6)
        p.setBrush(Qt.NoBrush)

    def _resistor(self, x, y0, y1):       # vertical, IEC box between y0 and y1
        self._p.drawRect(QRectF(x - 5, y0, 10, y1 - y0))

    def _ground(self, x, y):
        for i, half in enumerate((7, 4.5, 2)):
            self._line((x - half, y + 3 * i), (x + half, y + 3 * i))

    def _arrow(self, x0, y, x1):          # a wire from x0 to x1 with the head at x1
        p = self._p
        d = 1 if x1 > x0 else -1
        self._line((x0, y), (x1 - d * 6, y))
        p.setBrush(p.pen().color())
        p.drawPolygon(QPolygonF([QPointF(x1, y), QPointF(x1 - d * 7, y - 3.5),
                                 QPointF(x1 - d * 7, y + 3.5)]))
        p.setBrush(Qt.NoBrush)

    def _coil(self, x, y0, n, left):
        """A winding of n turns from y0 down (10 px each), bulging left or right."""
        for i in range(n):
            self._p.drawArc(QRectF(x - 5, y0 + 10 * i, 10, 10), 90 * 16,
                            (180 if left else -180) * 16)

    def _text(self, x, y, s, align=Qt.AlignLeft, bold=False, col=None):
        """s with its left edge / centre / right edge (align) at x, vertical centre at y."""
        p = self._p
        f = QFont(self.font())
        f.setBold(bold)
        p.setFont(f)
        if col is not None:
            p.setPen(col)
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(s) + 2
        left = {Qt.AlignLeft: x, Qt.AlignHCenter: x - w / 2, Qt.AlignRight: x - w}[align]
        p.drawText(QRectF(left, y - fm.height() / 2, w, fm.height()),
                   int(align | Qt.AlignVCenter), s)
        p.setFont(self.font())

    def _feedback(self, y1, cx, s1, s2, xm, x_end):
        """V1 cathode ─ Rfb ∥ Cfb ─ x_end on row y1 (ink)."""
        self._line((6, y1), (s1, y1))
        self._line((s2, y1), (x_end, y1))
        for y in (y1 - 9, y1 + 9):            # the two branches of Rfb ∥ Cfb
            self._line((s1, y1), (s1, y), (xm - 14 if y < y1 else xm - 3, y))
            self._line((xm + 14 if y < y1 else xm + 3, y), (s2, y), (s2, y1))
        self._p.drawRect(QRectF(xm - 14, y1 - 13.5, 28, 9))
        self._line((xm - 3, y1 + 3), (xm - 3, y1 + 15))
        self._line((xm + 3, y1 + 3), (xm + 3, y1 + 15))
        for x in (cx, s1, s2):
            self._dot(x, y1)
        self._text(4, y1 - 15, "V1 cathode", col=self.ink)
        self._text(xm, y1 - 23, "Rfb", Qt.AlignHCenter)
        self._text(xm, y1 + 25, "Cfb", Qt.AlignHCenter)

    def _rk_to_ground(self, cx, y1):
        self._line((cx, y1), (cx, y1 + 16))
        self._resistor(cx, y1 + 16, y1 + 40)
        self._line((cx, y1 + 40), (cx, y1 + 50))
        self._ground(cx, y1 + 50)
        self._text(cx + 9, y1 + 28, "Rk")

    def _secondary_row(self, y2, cx, xx, label):
        """The secondary tap row with the dummy load to the common (HS3 ground)."""
        self._pen(self.ink)
        self._line((6, y2), (xx, y2))
        self._line((cx, y2), (cx, y2 + 10))
        self._resistor(cx, y2 + 10, y2 + 34)
        self._line((cx, y2 + 34), (cx, y2 + 42))
        self._dot(cx, y2)
        self._text(4, y2 - 14, label, col=self.ink)
        self._text(cx + 9, y2 + 16, "dummy load (C under test")
        self._text(cx + 9, y2 + 29, "across it), or open")
        self._pen(self.hs3)
        self._ground(cx, y2 + 42)
        self._text(cx + 12, y2 + 45, "secondary common = HS3 ground", col=self.hs3)

    def paintEvent(self, _ev):
        pal = self.palette()
        self.ink, self.hs3 = pal.color(QPalette.WindowText), pal.color(QPalette.Link)
        self._p = p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(max(0.0, (self.width() - self.W) / 2), 0.5)
        try:
            (self._draw_open, self._draw_series, self._draw_foot)[self.kind]()
        finally:
            p.end()
            self._p = None

    def _draw_open(self):
        ink, hs3 = self.ink, self.hs3
        cx, xx, xa, xl = 30, 152, 186, 191   # cathode / X / arrow tips / HS3 labels
        s1, s2, xm = 74, 126, 100             # Rfb ∥ Cfb: its two ends, its middle
        y1, y2 = 36, 130                      # the cathode row, the secondary row
        self._pen(ink)
        self._feedback(y1, cx, s1, s2, xm, xx)
        self._line((xx, y1), (xx, y1 + 28))
        self._rk_to_ground(cx, y1)
        self._resistor(xx, y1 + 28, y1 + 52)
        self._line((xx, y1 + 52), (xx, y1 + 60))
        self._ground(xx, y1 + 60)
        self._dot(xx, y1)
        self._text(xx - 4, y1 - 14, "X", Qt.AlignHCenter, bold=True)
        self._text(xx + 9, y1 + 34, "R_keep")
        self._text(xx + 9, y1 + 47, "47 Ω")
        self._pen(hs3)                        # the HS3 at X: generator in, CH1 out
        self._arrow(xa, y1, xx + 3)
        self._arrow(xx, y1 + 14, xa)
        self._dot(xx, y1 + 14)
        self._text(xl, y1, "GEN", bold=True, col=hs3)
        self._text(xl, y1 + 14, "CH1  Vx", bold=True, col=hs3)
        self._secondary_row(y2, cx, xx, "secondary tap (Rfb lifted)")
        self._pen(hs3)
        self._arrow(xx, y2, xa)
        self._text(xl, y2, "CH2  Vy", bold=True, col=hs3)

    def _draw_series(self):
        ink, hs3 = self.ink, self.hs3
        cx, xx, xa, xl = 30, 152, 186, 191
        s1, s2, xm = 74, 126, 100
        y1, y2 = 36, 130
        yc0, n = 76, 3                        # the windings: from yc0, n turns of 10 px
        xp = xx - 22                          # the primary winding
        self._pen(ink)
        self._feedback(y1, cx, s1, s2, xm, xx)
        self._rk_to_ground(cx, y1)
        self._line((xx, y1), (xx, yc0))       # X down to the secondary winding …
        self._coil(xx, yc0, n, left=True)
        self._line((xx, yc0 + 10 * n), (xx, y2))   # … and on to Y, the secondary tap
        for dx in (-9, -13):                  # the core
            self._line((xx + dx, yc0 - 2), (xx + dx, yc0 + 10 * n + 2))
        self._dot(xx, y1)
        self._text(xx - 4, y1 - 14, "X", Qt.AlignHCenter, bold=True)
        self._text(xx + 8, y2 - 12, "Y", bold=True)
        self._pen(hs3)                        # the primary on the generator
        self._coil(xp, yc0, n, left=False)
        self._arrow(xp - 30, yc0, xp)
        self._text(xp - 32, yc0, "GEN", Qt.AlignRight, bold=True, col=hs3)
        self._line((xp, yc0 + 10 * n), (xp, yc0 + 10 * n + 6))
        self._ground(xp, yc0 + 10 * n + 6)
        self._arrow(xx, y1, xa)
        self._text(xl, y1, "CH1  Vx", bold=True, col=hs3)
        self._secondary_row(y2, cx, xx, "secondary tap")
        self._pen(ink)
        self._dot(xx, y2)
        self._pen(hs3)
        self._arrow(xx, y2, xa)
        self._text(xl, y2, "CH2  Vy", bold=True, col=hs3)

    def _draw_foot(self):
        ink, hs3 = self.ink, self.hs3
        cx, xx, xa, xl = 30, 152, 186, 191
        s1, s2, xm = 74, 126, 100
        y1, yf = 36, 104                      # the feedback row, the foot
        self._pen(ink)
        self._feedback(y1, cx, s1, s2, xm, xx)
        self._dot(xx, y1)
        self._text(xx - 6, y1 - 14, "tap", Qt.AlignHCenter)
        self._line((xx, y1), (xx, y1 + 10))   # the dummy load at the tap
        self._resistor(xx, y1 + 10, y1 + 34)
        self._line((xx, y1 + 34), (xx, y1 + 40))
        self._text(xx - 8, y1 + 22, "load", Qt.AlignRight)
        self._line((cx, y1), (cx, y1 + 18))   # Rk from the cathode down to the foot
        self._resistor(cx, y1 + 18, y1 + 46)
        self._line((cx, y1 + 46), (cx, yf + 28))
        self._resistor(cx, yf + 28, yf + 52)  # R_keep
        self._line((cx, yf + 52), (cx, yf + 60))
        self._text(cx + 9, y1 + 32, "Rk")
        self._dot(cx, yf)
        self._text(cx - 8, yf, "F", Qt.AlignRight, bold=True)
        self._text(cx + 9, yf + 34, "R_keep")
        self._text(cx + 9, yf + 47, "47 Ω")
        self._text(cx + 9, yf - 12, "foot, lifted from ground", col=ink)
        self._pen(hs3)
        self._ground(xx, y1 + 40)
        self._ground(cx, yf + 60)
        self._arrow(xa, yf, cx + 3)           # the HS3 at the foot: generator in, CH1 out
        self._arrow(cx, yf + 14, xa)
        self._dot(cx, yf + 14)
        self._text(xl, yf, "GEN", bold=True, col=hs3)
        self._text(xl, yf + 14, "CH1  Vf", bold=True, col=hs3)
        self._arrow(xx, y1, xa)
        self._text(xl, y1, "CH2  Vy", bold=True, col=hs3)


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
def _spin(lo, hi, value, decimals, suffix, step=None, special=None, tip=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setValue(value)
    w.setSuffix(suffix)
    if step is not None:
        w.setSingleStep(step)
    if special:
        w.setSpecialValueText(special)
    if tip:
        w.setToolTip(tip)
    return w


class LoopTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None                 # the Amplifier tab, set by the main window
        self.bode_tab = None              # Bode plot and Square & stability tabs: their data
        self.step_tab = None              # for the closed-loop and square-wave predictions
        self.balance_tab = None           # Bias & balance: Zs from its transformer model
        self.worker = None
        self.cfg = None
        self._holding = False
        self._run = 0
        self.points = []                  # the shown full sweep
        self.margins = None               # loop_gain.margins of it (corrected if asked)
        self._base = None                 # (f, T) behind the margins
        self._base_note = ""
        self.trim = None                  # the last live-trim pass: dict(n, points, margins)
        self.pred = None                  # the what-if prediction
        self.search = None                # the last Suggest Cfb
        self._speaker = None              # what-if speaker: list of (f, Z)
        self._speaker_name = ""
        self._sim_kw = {}                 # Simulate: LoopModel changes and faults (tests)

        # ---- wiring ----
        self.wiring_sel = QComboBox()
        self.wiring_sel.addItems(WIRINGS)
        self.wiring_sel.setToolTip(
            "Loop opened at the Rfb end: Rfb's secondary end lifted and driven (no extra\n"
            "parts; T reads a little high, see Correct for the opened loop).\n"
            "Series injection: the loop stays closed; a 1:1 transformer's secondary in\n"
            "series between the secondary tap and Rfb (Middlebrook). Exact, needs a\n"
            "transformer flat over the sweep.\n"
            "Divider foot: the loop stays closed, no transformer; Rk's ground end driven.\n"
            "T is computed from Rk, Rfb and Cfb as entered: exact near the crossover, less\n"
            "so where |T| is large (|T| = 20 dB: 1 % in Rk/Rfb → 0.9 dB).")
        self.wiring = QLabel()
        self.wiring.setWordWrap(True)
        self.sketch = WiringSketch()
        self._wired = QCheckBox("Wiring checked (see tooltip)")
        w_lay = QVBoxLayout()
        w_lay.addWidget(self.wiring_sel)
        w_lay.addWidget(self.wiring)
        w_lay.addWidget(self.sketch)
        w_lay.addWidget(self._wired)
        w_box = QGroupBox("Wiring")
        w_box.setLayout(w_lay)

        # ---- sweep ----
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Full sweep: start … stop frequency with the crossings refined.\n"
            "Live trim: 12 points from fc_HF/3 to 3·f180_HF of the last full sweep, repeated\n"
            "until Stop, for turning a trimmer across Rfb or changing Cfb.")
        self.fstart = QLineEdit("1")
        self.fstop = QLineEdit("2M")
        for w in (self.fstart, self.fstop):
            w.setToolTip("Hz. Accepts 1, 10, 1k, 2M …  (HS3 generator: 1 Hz … 2 MHz). The low-\n"
                         "frequency crossover of a valve amplifier can lie near 1 Hz: start low.")
        self.ppd = QSpinBox()
        self.ppd.setRange(3, 48)
        self.ppd.setValue(12)
        self.ppd.setToolTip("Points per decade (log spaced); crossings are refined afterwards.")
        self.vy_target = _spin(0.01, 5.0, 0.3, 3, " V rms", 0.05, tip=(
            "Output level the injection is set for at every point (0.3 V rms = 11 mW into\n"
            "8 Ω): small signal. The injected Vx = Vy target / |T|, from 2 mV pk up to Vx max."))
        self.vy_max = _spin(0.05, 20.0, 2.0, 2, " V rms", 0.1, tip=(
            "The run stops when the output exceeds this (or Max. output power into the\n"
            "load, Amplifier tab). Must be at least twice the Vy target."))
        self.vx_max = _spin(0.01, GEN_MAX_VPK, 1.0, 3, " V pk", 0.1, tip=(
            "Highest injected level at X (where |T| is small). The generator itself stays\n"
            "within the Amplifier tab's generator limit."))
        self.load_r = _spin(0.0, 1000.0, 8.0, 2, " Ω", special="open", tip=(
            "The dummy load during the run (0 = open: small signal only). Recorded with the\n"
            "sweep: the load what-if and the Zs estimate use it."))
        self.load_c = _spin(0.0, 10.0, 0.0, 3, " µF", 0.1, special="none",
                            tip="Capacitor across the load during the run (0 = none).")
        self.simulate = QCheckBox("Simulate (no hardware)")
        self.simulate.setToolTip(
            "A valve amplifier model (loop_gain.LoopModel: about 20 dB of feedback, an OPT\n"
            "resonance, three LF poles) with the Rk, Rfb, Cfb, step network and load set here.")
        self.limits = QLabel()
        self.limits.setWordWrap(True)
        self.sweep_form = form = QFormLayout()
        form.addRow("Mode", self.mode)
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Points / decade", self.ppd)
        form.addRow("Vy target", self.vy_target)
        form.addRow("Vy max", self.vy_max)
        form.addRow("Vx max", self.vx_max)
        form.addRow("Load (run)", self.load_r)
        form.addRow("C across load", self.load_c)
        form.addRow(self.simulate)
        form.addRow(self.limits)
        s_box = QGroupBox("Sweep")
        s_box.setLayout(form)

        self.start_btn = QPushButton("Start")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("Save CSV…")
        self.save_btn.setToolTip("The sweep: f, |T|, ∠T, Vx, Vy, generator level and flags.")
        self.results_btn = QPushButton("Save results…")
        self.results_btn.setToolTip("Margins, verdict, reasons, the what-if and Suggest Cfb.")
        for b in (self.save_btn, self.results_btn):
            b.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn.clicked.connect(self.save_csv)
        self.results_btn.clicked.connect(self.save_results)
        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)

        # ---- feedback network ----
        self.rk = _spin(1.0, 100e3, 220.0, 1, " Ω", tip="Cathode resistor (unbypassed) of V1.")
        self.rfb = _spin(10.0, 1e6, 4700.0, 0, " Ω", 100, tip="Feedback resistor.")
        self.cfb = _spin(0.0, 100e3, 0.0, 0, " pF", 10, special="none",
                         tip="Lead capacitor across Rfb now (0 = none). In Simulate it can\n"
                             "be changed during Live trim, as a trimmer would be.")
        self.correct = QCheckBox("Correct for the opened loop")
        self.correct.setToolTip(
            "With Rfb lifted it no longer loads the secondary: T reads high by\n"
            "(1 + Zs∥ZL / (Zfb + Zk)), well under 0.1 dB in most amplifiers. Undone with Zs\n"
            "from two runs or the transformer model (What-if → Zs from), or the Zs typed below.")
        self.zs_ohm = _spin(0.0, 1000.0, 0.0, 2, " Ω", 0.5, special="from two runs", tip=(
            "Open-loop source impedance at the secondary (resistive), for the correction when\n"
            "no two runs are stored (0 = from two runs)."))
        nf = QFormLayout()
        nf.addRow("Rk", self.rk)
        nf.addRow("Rfb", self.rfb)
        nf.addRow("Cfb now", self.cfb)
        nf.addRow(self.correct)
        nf.addRow("Zs", self.zs_ohm)
        n_box = QGroupBox("Feedback network")
        n_box.setLayout(nf)

        # ---- what-if ----
        self.rfb_new = _spin(0.0, 1e6, 0.0, 0, " Ω", 100, special="unchanged")
        self.cfb_new = _spin(-1.0, 100e3, -1.0, 0, " pF", 10, special="unchanged",
                             tip="New Cfb (0 = none, 'unchanged' = as now).")
        self.node_r = _spin(0.0, 10e3, 38.5, 1, " kΩ", 1, special="unknown", tip=(
            "Step network: resistance of V1's plate node, R_L ∥ r_p ∥ R_g; with a cathode "
            "resistor that is not bypassed (the feedback goes there) r_p + (µ+1)·(Rk ∥ Rfb) "
            "instead of r_p."))
        self.node_c = _spin(0.0, 10e3, 330.0, 0, " pF", 10, tip=(
            "Step network: capacitance of the node (the next stage's Miller C)."))
        self.rs_now = _spin(0.0, 1e4, 33.0, 2, " kΩ", 1, tip="Step network Rs now.")
        self.cs_now = _spin(0.0, 1e5, 150.0, 0, " pF", 10, special="none",
                            tip="Step network Cs now (0 = no step network).")
        self.rs_new = _spin(0.0, 1e4, 33.0, 2, " kΩ", 1, tip="Step network Rs new.")
        self.cs_new = _spin(-1.0, 1e5, -1.0, 0, " pF", 10, special="unchanged",
                            tip="Step network Cs new (0 = removed, 'unchanged' = no change).")
        # before load_to: a settings load gives the file (and the 'File: …' item) first
        self.speaker_file = QLineEdit(self)
        self.speaker_file.hide()
        self.speaker_file.editingFinished.connect(self._on_speaker_file)
        self.load_to = QComboBox()
        self.load_to.addItems(LOAD_KINDS)
        self.load_to.setToolTip("The load to predict for (needs Zs: two stored runs at "
                                "different loads, or the transformer model; see Zs from).")
        self.r_new = _spin(0.0, 1000.0, 8.0, 2, " Ω")
        self.c_new = _spin(0.0, 10.0, 0.47, 3, " µF", 0.1)
        self.zobel_r = _spin(0.1, 1000.0, 10.0, 1, " Ω", tip="Zobel resistor")
        self.zobel_c = _spin(0.001, 10.0, 0.1, 3, " µF", 0.01, tip="Zobel capacitor")
        self.zs_src = QComboBox()
        self.zs_src.addItems(ZS_SOURCES)
        self.zs_src.setToolTip(
            "Zs, the secondary's open-loop source impedance, from two runs at different loads\n"
            "(the same tap and level; feedback taken from the loaded node): this sweep and a\n"
            "reference stored from this tab, or two references. T(ZL) = T_open·ZL/(ZL + Zs).\n"
            "Output transformer model: from the model fitted on Bias & balance and its Source\n"
            "(ra-a), the tubes' plate resistance: one run is enough. The model must be of the\n"
            "tap the feedback is taken from.")
        self.view = QComboBox()
        self.view.addItems(VIEWS)
        theme.full_entry(self.view, "The plot next to the Bode plot.")
        self.predict_btn = QPushButton("Predict")
        theme.set_role(self.predict_btn, "alt")
        self.predict_btn.setToolTip("Predict T′ for the new values (computed only: verify by "
                                    "measurement after soldering).")
        self.suggest_btn = QPushButton("Suggest Cfb")
        self.suggest_btn.setToolTip(
            "E12 values 0 … 1 nF: the margins at every load (with Zs: nominal, ∥ 0.1 … 2.2 µF,\n"
            "open, 0.47 µF alone; without: the measured load); proposes the lowest worst-case\n"
            "Ms with PM_HF ≥ 45° at the nominal load.")
        self.use_cfb_btn = QPushButton("Use")
        self.use_cfb_btn.setToolTip("Put the proposed Cfb into the what-if and predict.")
        self.use_cfb_btn.setEnabled(False)
        self.clear_pred_btn = QPushButton("Clear")
        self.clear_pred_btn.setToolTip("Remove the prediction from the plots.")
        self.predict_btn.clicked.connect(self.predict)
        self.suggest_btn.clicked.connect(self.suggest_cfb)
        self.use_cfb_btn.clicked.connect(self._use_cfb)
        self.clear_pred_btn.clicked.connect(self.clear_prediction)
        self.load_to.activated.connect(self._on_load_kind)
        self.load_to.currentIndexChanged.connect(self._load_rows)
        wf = QFormLayout()
        wf.addRow("Rfb new", self.rfb_new)
        wf.addRow("Cfb new", self.cfb_new)
        wf.addRow("Node R", self.node_r)
        wf.addRow("Node C", self.node_c)
        wf.addRow("Rs now", self.rs_now)
        wf.addRow("Cs now", self.cs_now)
        wf.addRow("Rs new", self.rs_new)
        wf.addRow("Cs new", self.cs_new)
        wf.addRow("Load to", self.load_to)
        wf.addRow("R", self.r_new)
        wf.addRow("C", self.c_new)
        wf.addRow("Zobel R", self.zobel_r)
        wf.addRow("Zobel C", self.zobel_c)
        wf.addRow("Zs from", self.zs_src)
        self.wform = wf
        wb = QHBoxLayout()
        wb.addWidget(self.predict_btn)
        wb.addWidget(self.clear_pred_btn)
        wb2 = QHBoxLayout()
        wb2.addWidget(self.suggest_btn, 1)
        wb2.addWidget(self.use_cfb_btn)
        w_v = QVBoxLayout()
        w_v.addLayout(wf)
        w_v.addLayout(wb)
        w_v.addLayout(wb2)
        wi_box = QGroupBox("What-if (computed)")
        wi_box.setLayout(w_v)

        # ---- from the Bode tab ----
        self.ol_src = QComboBox()
        self.ol_src.addItems(BODE_SOURCES)
        self.ol_src.setToolTip("Bode tab: the open-loop sweep (Rfb end grounded, amplitude\n"
                               "lowered by the feedback factor), transfer mode.")
        self.cl_src = QComboBox()
        self.cl_src.addItems(BODE_SOURCES)
        self.cl_src.setCurrentIndex(len(BODE_SOURCES) - 1)
        self.cl_src.setToolTip("Bode tab: the closed-loop sweep of the same path.")
        self.bounds_btn = QPushButton("Margin bounds")
        self.bounds_btn.setToolTip(
            "From the Bode tab's current (closed-loop) sweep: Mt = its peak over the 1 kHz\n"
            "value; PM ≥ 2·asin(1/(2Mt)), GM ≥ 20·log(1 + 1/Mt). Valid with CH1 at V1's grid\n"
            "and no filter outside the loop; with Cfb the response is divided by 1/β(f).")
        self.from_refs_btn = QPushButton("T from refs")
        self.from_refs_btn.setToolTip("T = H_open/H_closed − 1 from the two Bode sweeps, shown "
                                      "here as the sweep (good near the crossover only).")
        self.bounds_btn.clicked.connect(self.bode_bounds)
        self.from_refs_btn.clicked.connect(self.t_from_bode)
        bf = QFormLayout()
        bf.addRow("Open loop", self.ol_src)
        bf.addRow("Closed loop", self.cl_src)
        bb_ = QHBoxLayout()
        bb_.addWidget(self.bounds_btn)
        bb_.addWidget(self.from_refs_btn)
        b_v = QVBoxLayout()
        b_v.addLayout(bf)
        b_v.addLayout(bb_)
        b_box = QGroupBox("From the Bode tab")
        b_box.setLayout(b_v)

        left = QVBoxLayout()
        left.addWidget(w_box)
        left.addWidget(s_box)
        btns = QHBoxLayout()
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        left.addLayout(btns)
        sv = QHBoxLayout()
        sv.addWidget(self.save_btn)
        sv.addWidget(self.results_btn)
        left.addLayout(sv)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(n_box)
        left.addWidget(wi_box)
        left.addWidget(b_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        left_w = QScrollArea()
        left_w.setWidget(inner)
        left_w.setWidgetResizable(True)
        left_w.setFrameShape(QFrame.NoFrame)
        left_w.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_w.setFixedWidth(300)
        for c in (self.mode, self.load_to, self.zs_src, self.view, self.ol_src, self.cl_src):
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(10)

        # ---- plots ----
        self.mag_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.ph_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        for p, lab, unit in ((self.mag_plot, "|T|", "dB"), (self.ph_plot, "∠T", "°")):
            p.setLogMode(x=True, y=False)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setLabel("left", lab, units=unit)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.getAxis("left").setWidth(55)
        self.ph_plot.setXLink(self.mag_plot)
        self.ph_plot.setLabel("bottom", "Frequency")
        self.mag_plot.addLegend(offset=(5, -5))      # bottom left: |T| is low there
        self.t_mag = self.mag_plot.plot(pen=pg.mkPen(T_COLOR, width=2), symbol="o",
                                        symbolSize=4, symbolBrush=T_COLOR, name="|T|")
        self.s_mag = self.mag_plot.plot(pen=pg.mkPen(S_COLOR, width=1, style=Qt.DotLine),
                                        name="|S| = 1/|1+T|")
        self.t_ph = self.ph_plot.plot(pen=pg.mkPen(PH_COLOR, width=2), symbol="o",
                                      symbolSize=4, symbolBrush=PH_COLOR)
        self.pred_mag = self.mag_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2, style=Qt.DashLine),
                                           name="T′ predicted")
        self.pred_ph = self.ph_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2, style=Qt.DashLine))
        self.trim_mag = self.mag_plot.plot(pen=pg.mkPen(TRIM_COLOR, width=2), symbol="s",
                                           symbolSize=5, symbolBrush=TRIM_COLOR,
                                           name="live trim")
        self.trim_ph = self.ph_plot.plot(pen=pg.mkPen(TRIM_COLOR, width=2), symbol="s",
                                         symbolSize=5, symbolBrush=TRIM_COLOR)
        grey = pg.mkPen("#888888", width=1, style=Qt.DashLine)
        self.mag_plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=grey), ignoreBounds=True)
        for lvl in (-180, 180):
            self.ph_plot.addItem(pg.InfiniteLine(pos=lvl, angle=0, pen=grey), ignoreBounds=True)
        self.mag_marks = pg.ScatterPlotItem(size=12, pen=pg.mkPen(MARK_COLOR, width=2),
                                            brush=None)
        self.ph_marks = pg.ScatterPlotItem(size=12, pen=pg.mkPen(MARK_COLOR, width=2),
                                           brush=None)
        for p, m in ((self.mag_plot, self.mag_marks), (self.ph_plot, self.ph_marks)):
            m.setZValue(20)
            p.addItem(m)
        self._labels = []                 # PM / GM text items on the plots

        # second plot: Nyquist, Nichols, closed-loop change, square wave
        self.ny_plot = pg.PlotWidget()
        self.ny_plot.setAspectLocked(True)
        self.ny_plot.showGrid(x=True, y=True, alpha=0.2)
        self.ny_plot.setLabel("bottom", "Re (compressed: ρ = log₂(1 + |T|))")
        self.ny_t = self.ny_plot.plot(pen=pg.mkPen(T_COLOR, width=2))
        self.ny_pred = self.ny_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2, style=Qt.DashLine))
        self.ny_unit = self.ny_plot.plot(pen=pg.mkPen("#888888", width=1))
        self.ny_ms = self.ny_plot.plot(pen=pg.mkPen(MARK_COLOR, width=1, style=Qt.DashLine))
        self.ny_rings = [self.ny_plot.plot(pen=pg.mkPen("#bbbbbb", width=1, style=Qt.DotLine))
                         for _ in lg.NYQUIST_RINGS_DB]
        self.ny_m1 = pg.ScatterPlotItem([-1.0], [0.0], symbol="+", size=16,
                                        pen=pg.mkPen(MARK_COLOR, width=2))
        self.ny_plot.addItem(self.ny_m1)
        self.ni_plot = pg.PlotWidget()
        self.ni_plot.showGrid(x=True, y=True, alpha=0.2)
        self.ni_plot.setLabel("bottom", "∠T", units="°")
        self.ni_plot.setLabel("left", "|T|", units="dB")
        self.ni_t = self.ni_plot.plot(pen=pg.mkPen(T_COLOR, width=2))
        self.ni_pred = self.ni_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2, style=Qt.DashLine))
        for mdb, curves in lg.nichols_contours().items():
            for ph, db in curves:
                self.ni_plot.plot(ph, db, pen=pg.mkPen("#bbbbbb", width=1, style=Qt.DotLine))
        self.ni_marks = pg.ScatterPlotItem([-180.0, 180.0], [0.0, 0.0], symbol="+", size=16,
                                           pen=pg.mkPen(MARK_COLOR, width=2))
        self.ni_plot.addItem(self.ni_marks)
        self.cl_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.cl_plot.setLogMode(x=True, y=False)
        self.cl_plot.showGrid(x=True, y=True, alpha=0.3)
        self.cl_plot.setLabel("left", "closed loop", units="dB")
        self.cl_plot.getAxis("left").enableAutoSIPrefix(False)
        self.cl_plot.addLegend(offset=(-5, 5))
        self.cl_ratio = self.cl_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2),
                                          name="change A′/A")
        # (symbols: a single valid point between two gaps is no line; review FL27-3)
        self.cl_meas = self.cl_plot.plot(pen=pg.mkPen(T_COLOR, width=2), symbol="o",
                                         symbolSize=4, symbolBrush=T_COLOR, symbolPen=None,
                                         name="Bode tab (re 1 kHz)")
        self.cl_new = self.cl_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2, style=Qt.DashLine),
                                        symbol="o", symbolSize=4, symbolBrush=PRED_COLOR,
                                        symbolPen=None,
                                        name="predicted")
        self.sq_plot = pg.PlotWidget()
        self.sq_plot.showGrid(x=True, y=True, alpha=0.3)
        self.sq_plot.setLabel("bottom", "Time", units="s")
        self.sq_plot.addLegend(offset=(-5, 5))
        self.sq_meas = self.sq_plot.plot(pen=pg.mkPen(T_COLOR, width=2), name="now")
        self.sq_new = self.sq_plot.plot(pen=pg.mkPen(PRED_COLOR, width=2), name="predicted")
        self.stack = QStackedWidget()
        for p in (self.ny_plot, self.ni_plot, self.cl_plot, self.sq_plot):
            self.stack.addWidget(p)
        self.view.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.view.currentIndexChanged.connect(lambda *_: self._redraw())
        self._extra = []                  # reference curves in the second plots

        # reference slots: the Bode-tab slots, two of them, storing this tab's sweeps
        self.ref_slots = [RefSlot(i, self.mag_plot, self.ph_plot, self._ref_points)
                          for i in range(2)]
        for s in self.ref_slots:
            s.store_btn.setToolTip("Copy this sweep (with its load) into this slot: shown "
                                   "dashed, and usable for the Zs estimate.")
            s.store_btn.clicked.connect(lambda *_: self._refs_changed())
            s.show_box.toggled.connect(lambda *_: self._refs_changed())
            for a in (s.act_load, s.act_clear):
                a.triggered.connect(lambda *_: self._refs_changed())

        self.fit_btn = QPushButton("Fit axes")
        self.fit_btn.clicked.connect(self._fit_axes)
        self.hover = QLabel(" ")
        self.hover.setStyleSheet("font-family: Consolas, monospace; color: #555;")
        for p in (self.mag_plot, self.ph_plot):
            p.scene().sigMouseMoved.connect(lambda pos, p=p: self._on_mouse(p, pos))

        # results
        self.big = QLabel("")
        f = QFont()
        f.setPointSize(16)
        f.setBold(True)
        self.big.setFont(f)
        self.big.setTextFormat(Qt.RichText)
        self.big.hide()
        self.result = QLabel("Run a sweep (or Simulate) to see the loop gain and its margins.")
        self.whatif_text = QLabel("Set new values on the left and click Predict.")
        self.bode_text = QLabel("Uses the Bode tab's sweeps: its current sweep and its "
                                "reference slots.")
        for lb in (self.result, self.whatif_text, self.bode_text):
            lb.setWordWrap(True)
            lb.setTextFormat(Qt.RichText)
            lb.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.cfb_reason = QLabel("")
        self.cfb_reason.setWordWrap(True)
        self.cfb_table = QTableWidget(0, 5)
        self.cfb_table.setHorizontalHeaderLabels(["Cfb", "PM_HF", "GM_HF", "Ms_HF", "stable"])
        self.cfb_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cfb_table.verticalHeader().setVisible(False)
        self.cfb_table.setEditTriggers(QTableWidget.NoEditTriggers)
        rf = QFont(self.font())                 # the report: a little larger than the controls
        rf.setPointSizeF(rf.pointSizeF() * REPORT_FONT_SCALE)
        for w in (self.result, self.whatif_text, self.bode_text, self.cfb_reason,
                  self.cfb_table):
            w.setFont(rf)

        def scroll(w):
            sa_ = QScrollArea()
            sa_.setWidget(w)
            sa_.setWidgetResizable(True)
            sa_.setFrameShape(QFrame.NoFrame)
            return sa_
        res_w = QWidget()
        res_l = QVBoxLayout(res_w)
        res_l.setContentsMargins(4, 4, 4, 4)
        res_l.addWidget(self.big)
        res_l.addWidget(self.result)
        res_l.addStretch()
        cfb_w = QWidget()
        cfb_l = QVBoxLayout(cfb_w)
        cfb_l.setContentsMargins(4, 4, 4, 4)
        cfb_l.addWidget(self.cfb_reason)
        cfb_l.addWidget(self.cfb_table, 1)
        self.out_tabs = QTabWidget()
        self.out_tabs.addTab(scroll(res_w), "Result")
        self.out_tabs.addTab(scroll(self.whatif_text), "What-if")
        self.out_tabs.addTab(cfb_w, "Suggest Cfb")
        self.out_tabs.addTab(scroll(self.bode_text), "From Bode tab")
        self.out_tabs.setMinimumHeight(200)

        right = QVBoxLayout()
        right.setSpacing(2)
        top = QHBoxLayout()
        for s in self.ref_slots:
            top.addWidget(s, 1)
        top.addWidget(QLabel("Plot"))
        top.addWidget(self.view)
        top.addWidget(self.fit_btn)
        right.addLayout(top)
        bode = QVBoxLayout()
        bode.addWidget(self.mag_plot, 1)
        bode.addWidget(self.ph_plot, 1)
        mid = QHBoxLayout()
        mid.addLayout(bode, 3)
        mid.addWidget(self.stack, 2)
        right.addLayout(mid, 3)
        right.addWidget(self.hover)
        right.addWidget(self.out_tabs, 2)

        layout = QHBoxLayout(self)
        layout.addWidget(left_w)
        layout.addLayout(right, 1)

        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.wiring_sel.currentIndexChanged.connect(self._wiring_changed)
        self._wiring_changed()
        for w in (self.vy_max, self.load_r):
            w.valueChanged.connect(lambda *_: self.update_from_setup())
        for w in (self.correct, ):
            w.toggled.connect(lambda *_: self._analyse())
        for w in (self.zs_ohm, self.rk, self.rfb, self.cfb):
            w.valueChanged.connect(self._network_changed)
        self.zs_src.currentIndexChanged.connect(lambda *_: self._analyse())
        self._load_rows()
        self._mode_changed()
        self.update_from_setup()

    # ------------------------------------------------------------------ setup
    def _limits(self):
        s = self.setup
        if s is None:
            return 8.0, 15.0, GEN_MAX_VPK
        return s.load_ohm(), s.max_power_w(), s.gen_limit_vpk()

    def _vy_cap_rms(self):
        amp_load, pmax, _ = self._limits()
        r = self.load_r.value() if self.load_r.value() > 0 else amp_load
        cap = self.vy_max.value()
        if pmax and pmax > 0:
            cap = min(cap, math.sqrt(pmax * r))
        return cap

    def update_from_setup(self):
        """Amplifier tab changed: the limits shown, the Vx max box and a running worker."""
        amp_load, pmax, gen_lim = self._limits()
        self.vx_max.setMaximum(max(self.vx_max.minimum(), min(GEN_MAX_VPK, gen_lim)))
        cap = self._vy_cap_rms()
        self.limits.setText(
            f"<span style='color:#666666'>Amplifier tab: generator ≤ {gen_lim:g} V pk · max. "
            f"{pmax:g} W into {self.load_r.value() or amp_load:g} Ω → the run stops above "
            f"{cap:.3g} V rms at CH2</span>")
        w = self.worker
        if w is not None and w.isRunning():
            w.set_gen_limit(gen_lim)
            w.set_max_power(pmax)

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def live(self):
        """A live trim is running (it repeats until Stop)."""
        return self.is_running() and bool(getattr(self.cfg, "trim", False))

    def _freqs(self):
        f0, f1 = parse_freq(self.fstart.text()), parse_freq(self.fstop.text())
        if not GEN_FMIN <= f0 < f1 <= GEN_FMAX:
            raise ValueError(f"Need {fmt_freq(GEN_FMIN)} ≤ start < stop ≤ {fmt_freq(GEN_FMAX)}.")
        return f0, f1

    def _sim_model(self):
        cs = self.cs_now.value()
        kw = dict(rk=self.rk.value(), rfb=self.rfb.value(), cfb=self.cfb.value() * 1e-12,
                  r_load=self.load_r.value() if self.load_r.value() > 0 else None,
                  c_load=self.load_c.value() * 1e-6,
                  step=(self.rs_now.value() * 1e3, cs * 1e-12) if cs > 0 else None)
        kw.update({k: v for k, v in self._sim_kw.items()
                   if k not in ("dead_ch1", "dead_ch2", "osc_v", "noise", "hum")})
        return lg.LoopModel(**kw)

    def _refuse(self, title, msg):
        self.status.setText(msg)
        QMessageBox.warning(self, title, msg)

    def start(self):
        if self.is_running():
            return
        try:
            f0, f1 = self._freqs()
        except ValueError as e:
            self._refuse("Invalid settings", str(e))
            return
        trim = self.mode.currentIndex() == 1
        simulate = self.simulate.isChecked()
        amp_load, pmax, gen_lim = self._limits()
        target, vmax = self.vy_target.value(), self.vy_max.value()
        cap = self._vy_cap_rms()
        r_run, c_run = self.load_r.value(), self.load_c.value() * 1e-6
        wiring = self.wiring_sel.currentIndex()
        if not simulate and not self._wired.isChecked():
            self._refuse("Check the wiring first",
                         "Tick 'Wiring checked' after going through its list (the tooltip): "
                         "an amplifier with an output transformer, the wiring changed with the "
                         "power off, " + ("the injection transformer fitted"
                                          if wiring == SERIES_W else "R_keep fitted") +
                         ", the dummy load on (or 'open' set) and the input shorted.")
            return
        if trim and wiring == FOOT_W:
            self._refuse("Live trim needs another wiring",
                         "With the divider-foot wiring T is computed from Rfb and Cfb as "
                         "entered, so it cannot follow a trimmer being turned. Use the loop "
                         "opened at the Rfb end or series injection for Live trim.")
            return
        if target * VY_HIGH > cap + 1e-9:
            self._refuse("Level above the limits",
                         f"The Vy target {target:g} V rms leaves no room below the limit of "
                         f"{cap:.3g} V rms (Vy max {vmax:g} V rms, Max. output power {pmax:g} W "
                         f"into {r_run or amp_load:g} Ω): the output may reach twice the target "
                         f"before it is re-levelled. Lower the Vy target to "
                         f"{cap / VY_HIGH:.3g} V rms or less.")
            return
        if r_run <= 0 and target > OPEN_VY_MAX + 1e-9:
            self._refuse("Level above the limits",
                         f"With the load open only a small signal is allowed: lower the Vy "
                         f"target to {OPEN_VY_MAX:g} V rms or less, or connect the dummy load.")
            return
        zr = abs(complex(lg.z_fb(F_REF, self.rfb.value(), self.cfb.value() * 1e-12))) \
            / self.rk.value()
        gen0 = (min(first_vy(target * math.sqrt(2)) / drive_gain(wiring, T_GUESS, zr),
                    self.vx_max.value()) / KDIV_GUESSES[wiring])
        if min(GEN_MAX_VPK, gen_lim) < gen0:
            self._refuse("Level above the limits",
                         f"The generator limit ({gen_lim:g} V pk, Amplifier tab) is below the "
                         f"first point's level ({gen0 * 1e3:.3g} mV pk).")
            return
        first, up, down = sweep_grid(f0, f1, self.ppd.value())
        cfg = SimpleNamespace(
            trim=trim, first=first, up=up, down=down, simulate=simulate,
            vy_target_pk=target * math.sqrt(2), vy_max_rms=vmax,
            vx_max=self.vx_max.value(), gen_limit=gen_lim, max_power=pmax,
            r_power=r_run if r_run > 0 else amp_load, load_r=r_run, load_c=c_run,
            mains=self.setup.mains_hz() if self.setup is not None else 50.0,
            probes=None if simulate else probe_factors(), fstart=f0, fstop=f1,
            wiring=wiring, rk=self.rk.value(), rfb=self.rfb.value(),
            cfb=self.cfb.value() * 1e-12)
        cfg.vy_cap_pk = vy_cap_pk(cfg)
        if simulate:
            cfg.model = self._sim_model()
            cfg.sim_faults = {k: v for k, v in self._sim_kw.items()
                              if k in ("dead_ch1", "dead_ch2", "osc_v", "noise", "hum")}
        if trim:
            m = self.margins
            fc = m["hf"]["fc_hz"] if m is not None else None
            if fc is None or not self.points:
                self._refuse("Live trim needs a sweep",
                             "Run a full sweep first: live trim repeats a short sweep around "
                             "the high-frequency crossover fc_HF and f180_HF found by it.")
                return
            sim_pts = self._points_simulate()
            if sim_pts is not None and sim_pts != simulate:
                # its frequencies, levels and margins come from the shown sweep: never trim
                # the HS3 around a simulated amplifier, or the reverse (review XC11-8)
                self._refuse("Live trim needs a sweep of the same kind",
                             "The sweep shown was measured " + ("in Simulate" if sim_pts else
                                                                "on the HS3") +
                             ": live trim takes its frequencies, levels and margins from it. "
                             "Run a full sweep " + ("in Simulate" if simulate else
                                                    "on the HS3") + " first.")
                return
            f180 = m["hf"]["f180_hz"]
            lo = max(GEN_FMIN, fc / 3)
            hi = min(GEN_FMAX, 3 * f180 if f180 else 9 * fc)
            cfg.level_f, cfg.level_T = cfg.sweep_f, cfg.sweep_T = points_t(self.points)
            ok = np.isfinite(cfg.level_T)
            cfg.level_f, cfg.level_T = cfg.level_f[ok], cfg.level_T[ok]
            order = np.argsort(cfg.level_f)
            cfg.level_f, cfg.level_T = cfg.level_f[order], cfg.level_T[order]
            cfg.trim_freqs = trim_grid(lo, hi, f180, cfg.sweep_f, cfg.sweep_T)
        if not simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                self._refuse("Instrument busy",
                             f"The HS3 is in use by the {self.busy.owner}. Stop it there first.")
                return
            self._holding = True
        self._run += 1
        cfg.run = self._run
        self.cfg = cfg
        if trim:
            self.trim = None
            self.out_tabs.setCurrentIndex(0)        # the figures are there (review FL26-6)
            self.big.setText("Live trim: waiting for the first pass…")
            self.big.show()
        else:
            self.points = []
            self.trim = None
            self._drop_prediction(WHATIF_START, show=False, redraw=False)    # (FL21-5)
            self._clear_search()
            self.big.hide()
            self._analyse()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.worker = LoopWorker(cfg)
        run = cfg.run
        self.worker.point.connect(lambda p, run=run: self._on_point(p, run))
        self.worker.trim_pass.connect(lambda d, run=run: self._on_trim(d, run))
        self.worker.progress.connect(self._on_progress)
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

    def _controls(self):
        return (self.wiring_sel, self.mode, self.fstart, self.fstop, self.ppd, self.vy_target,
                self.vy_max,
                self.vx_max, self.load_r, self.load_c, self.simulate, self._wired, self.rk,
                self.rfb, self.cfb, self.correct, self.zs_ohm, self.rfb_new, self.cfb_new,
                self.node_r, self.node_c, self.rs_now, self.cs_now, self.rs_new, self.cs_new,
                self.load_to, self.r_new, self.c_new, self.zobel_r, self.zobel_c, self.zs_src,
                self.predict_btn, self.suggest_btn, self.use_cfb_btn, self.clear_pred_btn,
                self.ol_src, self.cl_src, self.bounds_btn, self.from_refs_btn, self.save_btn,
                self.results_btn, *[s.store_btn for s in self.ref_slots],
                *[s.menu_btn for s in self.ref_slots])

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in self._controls():
            w.setEnabled(not running)
        if running and self.cfg is not None and self.cfg.trim and self.cfg.simulate:
            self.cfb.setEnabled(True)            # Simulate: Cfb plays the trimmer
        if not running:
            self.use_cfb_btn.setEnabled(bool(self.search and self.search["proposed"]
                                              is not None))
            self.save_btn.setEnabled(bool(self.points))
            self.results_btn.setEnabled(self.margins is not None)

    def _on_progress(self, i, n):
        self.progress.setRange(0, max(1, n))
        self.progress.setValue(i)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Feedback loop stopped", msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        if self.cfg is not None and self.cfg.trim and self.trim is None:
            self.big.setText("")                # no pass came: not 'waiting' any more (FL11-1)
            self.big.hide()
        if self.cfg is not None and self.cfg.trim and self.cfg.simulate:
            # Simulate: the Cfb box played the trimmer during the run, unchecked there; a
            # what-if or Suggest Cfb made with the old Cfb is dropped now (review FL13-6)
            self._network_refresh()
        pts = self.points
        if pts and not (self.cfg is not None and self.cfg.trim):
            bad = [p for p in pts if not _finite(p["gain_db"])]
            notes = []
            if bad:
                notes.append(f"{len(bad)} point(s) without a valid T (no signal at CH1 or "
                             "CH2), left out")
            hi = [p for p in pts if p.get("relevels")]
            if hi:
                notes.append(f"{len(hi)} point(s) re-levelled")
            low = [p for p in pts if p.get("low_dist") and _finite(p["gain_db"])]
            if low:
                # measured below the target because the output clipped or distorted at it
                # (review FL17-2): the amplifier may clip there
                notes.append(f"{len(low)} of them measured below the target, as the output "
                             "clipped or distorted at it (is the amplifier clipping? A lower "
                             "Vy target avoids it)")
            if notes and not self.status.text().startswith("Error"):
                self.status.setText(self.status.text() + "  ⚠ " + "; ".join(notes) + ".")

    def _wiring_changed(self, *_):
        """The wiring text, sketch, checklist and level label follow the Wiring choice."""
        w = self.wiring_sel.currentIndex()
        self.wiring.setText(WIRING_TEXTS[w])
        self.sketch.set_kind(w)
        self._wired.setToolTip(WIRING_CHECKS[w])
        lb = self.sweep_form.labelForField(self.vx_max)
        if lb is not None:
            lb.setText(DRIVE_LABELS[w])
        self.vx_max.setToolTip((
            "Highest injected level at X (where |T| is small).",
            "Highest injected level, across the transformer's secondary (Vx − Vy).",
            "Highest level at the foot of Rk (where |T| is small).")[w] +
            "\nThe generator itself stays within the Amplifier tab's generator limit.")
        self.rk.setToolTip("Cathode resistor (unbypassed) of V1." if w != FOOT_W else
                           "The resistance from V1's cathode to the foot (the lifted end): T\n"
                           "is computed from it, Rfb and Cfb, so enter the measured values.")

    def _mode_changed(self, *_):
        self.start_btn.setText("Start live trim" if self.mode.currentIndex() == 1 else
                               "Start sweep")

    def _network_changed(self, *_):
        if self.live() and self.cfg.simulate and self.sender() is self.cfb:
            self.worker.set_sim_model(self.cfg.model.with_(cfb=self.cfb.value() * 1e-12))
            return                              # (checked when the trim ends: FL13-6)
        self._network_refresh()

    def _network_refresh(self):
        """Rk, Rfb or Cfb (or a typed Zs) changed: T re-analysed where it depends on them, the
        what-if and Suggest Cfb checked against what they were computed from."""
        if self.correct.isChecked() or (self.points and self._points_wiring() == FOOT_W):
            self._analyse()
        else:
            self._check_basis()                 # a typed Zs (review FL12-2)

    # ------------------------------------------------------------------ results
    def _on_point(self, p, run):
        if self.cfg is None or run != self.cfg.run:
            return
        self.points.append(p)
        self._analyse()
        self.save_btn.setEnabled(True)

    def _on_trim(self, d, run):
        if self.cfg is None or run != self.cfg.run or not self.points:
            return
        pts = d["points"]
        pf, pT = points_t(pts)
        mt, lost = None, lg.lost_runs(pf, pT)
        if np.isfinite(pT).sum() >= 2:
            # the change against the sweep as measured, and the sweep's loading correction on
            # top: with nothing touched the figures are the sweep's (review FL25-3)
            f, T = points_t(self.points)
            fu, Tu = lg.update_t(f, T, pf, pT)
            if self._base is not None and len(self._base[1]) == len(T):
                ok = np.isfinite(T) & np.isfinite(self._base[1]) & (T != 0)
                if ok.sum() >= 2:
                    o = np.argsort(f[ok])
                    k = (self._base[1][ok] / T[ok])[o]
                    x, lx = np.log(fu), np.log(f[ok][o])
                    Tu = Tu * (np.interp(x, lx, k.real) + 1j * np.interp(x, lx, k.imag))
            mt = lg.margins(fu, Tu)
            if self.margins is not None:
                lg.lose_margins(mt, self.margins, lost)
        self.trim = dict(n=d["n"], points=pts, margins=mt, lost=lost)
        self._show_trim()
        self._redraw()

    def _show_trim(self):
        t = self.trim
        if t is None:
            return
        if t["margins"] is None or self.margins is None:
            # a pass without margins: say so, not 'waiting for the first pass' (FL11-1)
            self.big.setText(f"<span style='color:#b35900'>Live trim: pass {t['n']} has too "
                             "few valid points</span>")
            self.big.show()
            return
        a, b = t["margins"], self.margins

        def part(name, va, vb, spec, unit):
            if not _finite(va):
                return f"{name} –"
            d = f" <span style='font-size:11pt; color:#666666'>({va - vb:+{spec}})</span>" \
                if _finite(vb) else ""
            return f"{name} {va:{spec}}{unit}{d}"
        col = VERDICT_COLORS.get(a["hf"]["verdict"], "#666666")
        warn = trim_warning(a, b, t.get("lost", ()))
        self.big.setText(
            f"<span style='color:{col}'>"
            + " &nbsp; ".join([part("PM", a["hf"]["pm_deg"], b["hf"]["pm_deg"], ".1f", "°"),
                               part("GM", a["hf"]["gm_db"], b["hf"]["gm_db"], ".1f", " dB"),
                               # the trimmer moves the HF side: the overall Ms stood still
                               # where the LF side has the larger one (review FL24-4)
                               part("Ms (HF)", a["hf"]["ms_db"], b["hf"]["ms_db"], ".1f",
                                    " dB")])
            + (f" &nbsp; <span style='font-size:9pt; color:#b35900'>{warn}</span>" if warn else "")
            + f"</span> <span style='font-size:9pt; color:#666666'>pass {t['n']}, Δ against the "
              "full sweep</span>")
        self.big.show()

    def _zk(self):
        return complex(self.rk.value())

    def _run_load(self):
        """(R, C) of the shown sweep."""
        ld = run_load(self.points)
        if ld is not None:
            return ld
        return self.load_r.value(), self.load_c.value() * 1e-6

    def _run_net(self):
        """(Rk Ω, Rfb Ω, Cfb F) the shown sweep was measured with; as entered now when it has
        none recorded (a file, T from the Bode tab)."""
        for p in self.points:
            net = p.get("rk"), p.get("rfb"), p.get("cfb")
            if _finite(*net):
                return tuple(float(v) for v in net)
        return self.rk.value(), self.rfb.value(), self.cfb.value() * 1e-12

    def _entered_t(self, f, T):
        """(T, note): the shown T with Rk, Rfb and Cfb as entered now, which a what-if starts
        from. A Cfb soldered in and entered since the sweep was taken for one that was there
        during it (review FL22-2)."""
        now = self.rk.value(), self.rfb.value(), self.cfb.value() * 1e-12
        was = self._run_net()
        if np.allclose(was, now, rtol=1e-6, atol=1e-15):
            return T, ""
        return T * lg.beta(f, *now) / lg.beta(f, *was), (
            f"The sweep was measured with Rk {was[0]:g} Ω, Rfb {was[1]:g} Ω, Cfb "
            f"{fmt_c(was[2])}: its T was converted to the values entered now. If those were "
            "already fitted during the sweep (only typed later), sweep again")

    def _net_t(self, pts, name):
        """(f, T, note) of a load run with Rk, Rfb and Cfb as entered now: runs with another
        network would give a Zs of the network change (review FL21-1). Divider foot: Rk and
        Rfb belong to the calculation of T from H, as for the sweep shown (_foot_refresh)."""
        rk, rfb, cfb = self.rk.value(), self.rfb.value(), self.cfb.value() * 1e-12
        f, T = points_t(pts)
        was = None
        for i, p in enumerate(pts):
            net = p.get("rk"), p.get("rfb"), p.get("cfb")
            if not _finite(*net) or np.allclose(net, (rk, rfb, cfb), rtol=1e-6, atol=1e-15):
                continue
            was = net
            if (p.get("wiring") == FOOT_W and _finite(p.get("h_db"), p.get("h_deg"))
                    and np.isfinite(T[i])):
                H = 10 ** (p["h_db"] / 20) * cmath.exp(1j * math.radians(p["h_deg"]))
                T[i] = t_of(FOOT_W, H, p["freq_hz"], rk, rfb, net[2])
                net = rk, rfb, net[2]
            T[i] *= lg.beta(f[i], rk, rfb, cfb) / lg.beta(f[i], *net)
        if was is None:
            return f, T, ""
        return f, T, (f"; {name} was measured with Rk {was[0]:g} Ω, Rfb {was[1]:g} Ω, Cfb "
                      f"{fmt_c(was[2])}: converted to the values entered now")

    def _zs(self, f, loads=()):
        """(Zs on f, note) from two runs (Zs from) or the typed Zs, NaN where it is not known
        (outside the band both runs cover; where their loads differ too little to tell T at
        the loads, impedances on f: review FL21-2); (None, why) without."""
        src = self.zs_src.currentIndex()
        if src == ZS_MODEL:
            bt = self.balance_tab
            if bt is None:
                return None, "no Bias & balance tab"
            # a model measured in Simulate is not given to a sweep on the HS3, nor the
            # reverse (balance_tab.opt_zs refuses it; review XC11-6)
            return bt.opt_zs(f, simulate=self._points_simulate())
        if src == 0:
            if self.zs_ohm.value() > 0:
                return (np.full(len(f), complex(self.zs_ohm.value())),
                        f"Zs = {self.zs_ohm.value():g} Ω (typed)")
            return None, ("no Zs: choose two runs at different loads in Zs from (or type Zs "
                          "for the loading correction)")
        if src in (1, 2):
            slot = self.ref_slots[src - 1]
            runs = [(self.points, "this sweep"), (slot.points, slot.name)]
        else:
            runs = [(self.ref_slots[0].points, self.ref_slots[0].name),
                    (self.ref_slots[1].points, self.ref_slots[1].name)]
        for pts, name in runs:
            if not pts:
                return None, f"{name} is empty: store a sweep there first"
            if run_load(pts) is None:
                return None, (f"{name} has no load recorded (loaded from a file, or T from "
                              "the Bode tab?): store a sweep of this tab there")
        # never mix a sweep measured in Simulate with one on the HS3, nor apply Zs from two
        # runs of one kind to a sweep of the other (as for the transformer model, XC11-6;
        # review XC12-1)
        tagged = list(runs) + ([(self.points, "the sweep shown")] if src == 3 else [])
        kinds = [(name, sim_tag(pts)) for pts, name in tagged]
        sims = [n for n, s in kinds if s is True]
        hs3 = [n for n, s in kinds if s is False]
        if sims and hs3:
            def names(ns):
                return " and ".join(ns)
            why = (f"{names(sims)} {'was' if len(sims) == 1 else 'were'} measured in Simulate, "
                   f"{names(hs3)} on the HS3: Zs needs runs of the same kind")
            return None, why[0].upper() + why[1:]
        (pa, na), (pb, nb) = runs
        la, lb = run_load(pa), run_load(pb)
        fa, Ta, ca = self._net_t(pa, na)
        fb, Tb, cb = self._net_t(pb, nb)
        Tb_a = lg.interp_t(fb, Tb, fa, gaps=True)
        za, zb = load_z(fa, la), load_z(fa, lb)
        with np.errstate(divide="ignore", invalid="ignore"):
            same = np.nanmax(np.abs(np.where(np.isinf(za), 0, 1 / np.where(np.isinf(za), 1, za))
                                    - np.where(np.isinf(zb), 0,
                                               1 / np.where(np.isinf(zb), 1, zb)))) < 1e-4
        if same:
            return None, (f"{na} and {nb} were measured at the same load "
                          f"({load_text(la)}): Zs needs two different loads")
        with np.errstate(divide="ignore", invalid="ignore"):
            zs, _ = lg.zs_from_loads(Ta, za, Tb_a, zb)
        zs = lg.interp_t(fa, zs, f, gaps=True)
        # NaN where one of the runs has no valid point: Zs is not known there, not 0 (review
        # FL20-1)
        note = f"Zs from {na} ({load_text(la)}) and {nb} ({load_text(lb)}){ca}{cb}"
        if len(loads):
            zs = np.where(lg.zs_known(zs, load_z(f, la), load_z(f, lb), loads), zs, np.nan)
        rng = lg.known_range(f, zs)
        if rng is None:
            return zs, note
        if not _finite(rng[0]):
            return None, (f"{na} and {nb} have no valid points at the same frequencies in the "
                          "sweep shown, or loads that differ too little: measure both with the "
                          "same Start and Stop, one open and one at 8 Ω")
        gap = lg.known_gap(f, zs)
        return zs, (note + f", known from {fmt_freq(rng[0])} to {fmt_freq(rng[1])} only"
                    + (f", not between {fmt_freq(gap[0])} and {fmt_freq(gap[1])}" if gap else ""))

    def _analyse(self):
        """Margins of the shown sweep (corrected for the opened loop when asked), then the
        plots and the result box."""
        if not self.points:
            self.margins, self._base, self._base_note = None, None, ""
            self._redraw()
            self._show_result()
            return
        note = ""
        wiring = self._points_wiring()
        if wiring == FOOT_W:
            self._foot_refresh()
            note = ("Divider foot: T computed from Rk, Rfb and Cfb as entered (an error of 1 % "
                    "in Rk/Rfb shifts |T| by about |1 + T| %: 0.1 dB near the crossover, "
                    "0.9 dB at 20 dB). ")
        f, T = points_t(self.points)
        if self.correct.isChecked() and wiring != OPEN_W:
            note += ("No loading correction: measured with the loop closed, Rfb loading the "
                     "secondary as in use.")
        elif self.correct.isChecked():
            ok = np.isfinite(T)
            fv = f[ok]
            zs, why = self._zs(fv)
            if zs is None:
                note = f"Loading correction not applied: {why}."
            else:
                Tc = lg.correct_loading(T[ok], zs, load_z(fv, self._run_load()), self._zk(),
                                        *self._run_net()[1:], fv)
                # as measured where Zs is not known: the correction is small, and a shorter
                # reference must not cut the sweep's own margins (review FL20-1)
                part = not np.isfinite(Tc).all()
                T = T.copy()
                T[ok] = np.where(np.isfinite(Tc), Tc, T[ok])
                note = (f"Corrected for the opened loop ({why}"
                        + ("; not corrected outside that" if part else "") + ").")
        self._base = (f, T)
        self._base_note = note
        # divider foot: the polarity from T at 1 kHz is checked against the Rk/Rfb tolerance
        # in foot_reference, never 'swap the leads' (review FL11-2)
        self.margins = lg.margins(f, T, polarity_check=wiring != FOOT_W)
        if wiring == FOOT_W:
            foot_reference(self.margins)
        self._check_basis(redraw=False)          # (review FL12-2)
        self._redraw()
        self._show_result()
        self.results_btn.setEnabled(not self.is_running())

    def refresh_zs_model(self):
        """The tab shown again: with Zs from the transformer model and the loading correction
        on, the model may have changed on Bias & balance since (Predict reads it anew)."""
        if (self.zs_src.currentIndex() == ZS_MODEL and self.correct.isChecked()
                and self.points and not self.is_running()):
            self._analyse()
        elif self.zs_src.currentIndex() == ZS_MODEL and not self.is_running():
            self._check_basis()                 # (review FL12-2)

    def _foot_refresh(self):
        """Divider foot: T of each point again from its H (CH2/CH1) with Rk, Rfb and Cfb as now
        entered, written into the points with the values used, so a corrected value applies
        to the sweep shown and to Save CSV, Store and Zs from alike (review FL11-3); points
        without a valid T or H keep theirs."""
        rk, rfb, cfb = self.rk.value(), self.rfb.value(), self.cfb.value() * 1e-12
        for p in self.points:
            if (p.get("rk"), p.get("rfb"), p.get("cfb")) == (rk, rfb, cfb):
                continue
            if _finite(p.get("gain_db"), p.get("phase_deg"), p.get("h_db"), p.get("h_deg")):
                H = 10 ** (p["h_db"] / 20) * cmath.exp(1j * math.radians(p["h_deg"]))
                T = t_of(FOOT_W, H, p["freq_hz"], rk, rfb, cfb)
                if cmath.isfinite(T):
                    p["gain_db"] = 20 * math.log10(max(abs(T), 1e-12))
                    p["phase_deg"] = math.degrees(cmath.phase(T))
            p.update(rk=rk, rfb=rfb, cfb=cfb)

    def _points_wiring(self, default=OPEN_W):
        """The wiring the shown sweep was measured with (default for a sweep from the Bode tab
        or a file without it)."""
        for p in self.points:
            w = p.get("wiring")
            if w in (OPEN_W, SERIES_W, FOOT_W):
                return int(w)
        return default

    def _points_simulate(self):
        """Whether the shown sweep was measured in Simulate; None when not known (T from the
        Bode tab) (reviews FL11-7, XC11-8, XC11-6)."""
        return sim_tag(self.points)

    def _side_html(self, name, s):
        def v(x, spec, unit):
            return _fmt(x, spec, unit)
        col = VERDICT_COLORS.get(s["verdict"], "#666666")
        def fq(x):
            return fmt_freq(x) if _finite(x) else "–"
        return (f"<tr><td><b>{name}</b></td><td>{fq(s['fc_hz'])}"
                f"</td><td>{v(s['pm_deg'], '.1f', '°')}</td>"
                f"<td>{fq(s['f180_hz'])}</td>"
                f"<td>{v(s['gm_db'], '.1f', ' dB')}</td><td>{v(s['ms_db'], '.1f', ' dB')}</td>"
                f"<td style='color:{col}'>{s['verdict']}</td></tr>")

    def _margins_table(self, m):
        return ("<table cellspacing='6'><tr style='color:#666666'><td></td><td>fc</td><td>PM</td>"
                "<td>f180</td><td>GM</td><td>Ms</td><td></td></tr>"
                + self._side_html("HF", m["hf"]) + self._side_html("LF", m["lf"])
                + "</table>")

    def _show_result(self):
        m = self.margins
        if m is None:
            self.result.setText("Run a sweep (or Simulate) to see the loop gain and its "
                                "margins.")
            return
        if not len(m["f"]):
            self.result.setText("No valid points yet.")
            return
        col = VERDICT_COLORS.get(m["verdict"], "#666666")
        pol = {"negative": "negative feedback (correct)",
               "positive": "<b style='color:#cc0000'>POSITIVE feedback: swap the feedback "
                           "leads?</b>",
               "unknown": ("unknown (|T| < 1 at the reference)" if (m["t_ref_db"] or 0) < 0
                           else "unknown (the sweep starts too near the crossover)"),
               "uncertain": "<b style='color:#b35900'>cannot be told reliably with the divider "
                            "foot</b>"}[m["polarity"]]
        lines = [f"<b style='color:{col}; font-size:13pt'>Verdict: {m['verdict']}</b>",
                 f"Feedback {_fmt(m['feedback_db'], '.1f', ' dB')}"
                 f"{feedback_range_text(m)} at "
                 f"{fmt_freq(m['f_ref'])} (|T| {_fmt(m['t_ref_db'], '.1f', ' dB')}, "
                 f"{_fmt(m['t_ref_deg'], '.0f', '°')}) · polarity: {pol}",
                 self._margins_table(m),
                 f"Ms {_fmt(m['ms_db'], '.1f', ' dB')}"
                 + (f" at {fmt_freq(m['f_ms_hz'])}" if m["f_ms_hz"] else "")
                 + f" · Mt {_fmt(m['mt_db'], '.1f', ' dB')}"
                 + (f" at {fmt_freq(m['f_mt_hz'])}" if m["f_mt_hz"] else "")
                 + " · stable: " + {True: "yes", False: "<b style='color:#cc0000'>no</b>",
                                    None: "cannot be told"}[m["stable"]]
                 + (" (conditionally)" if m["conditional"] else "")]
        lines += [r.replace("<", "&lt;") for r in m["reasons"]]
        lines += [f"<span style='color:#b35900'>⚠ {w}</span>" for w in m["warnings"]]
        if self._base_note:
            lines.append(f"<span style='color:#666666'>{self._base_note}</span>")
        if self.points and self.points[0].get("kind") == "bode":
            lines.append("<span style='color:#666666'>T from the Bode tab's open- and closed-loop "
                         "sweeps: good near the crossover, poor where |T| ≪ 1.</span>")
        self.result.setText("<br>".join(lines))

    def _redraw(self):
        m = self.margins
        for plot, item in self._labels + self._extra:
            plot.removeItem(item)
        self._labels, self._extra = [], []
        empty = ([], [])
        if m is None or not len(m["f"]):
            for c in (self.t_mag, self.s_mag, self.t_ph, self.ny_t, self.ni_t, self.ny_unit,
                      self.ny_ms, *self.ny_rings):
                c.setData(*empty)
            self.mag_marks.setData([], [])
            self.ph_marks.setData([], [])
        else:
            T = m["T"]
            with np.errstate(divide="ignore", invalid="ignore"):
                s_db = -20 * np.log10(np.maximum(np.abs(1 + T), 1e-12))
            ny = lg.nyquist_compressed(T, m["ms"])
            # no line across a wide part without valid points (review FL23-7)
            f, mag, ph, s_db, nx, ny_y = lg.break_at(m["f"], m["holes"], m["mag_db"],
                                                     m["phase_deg"], s_db, ny["x"], ny["y"])
            self.t_mag.setData(f, mag)
            self.s_mag.setData(f, s_db)
            self.t_ph.setData(f, ph)
            self._marks(m)
            self.ny_t.setData(nx, ny_y)
            self.ny_unit.setData(*ny["unit"])
            self.ny_ms.setData(*(ny["ms_circle"] or empty))
            th = np.linspace(0, 2 * np.pi, 181)
            for c, (_, rad) in zip(self.ny_rings, ny["rings"]):
                c.setData(rad * np.cos(th), rad * np.sin(th))
            self.ni_t.setData(ph, mag)
        # the prediction
        p = self.pred
        if p is not None:
            ok = np.isfinite(p["T"])            # (not where Zs is not known: FL20-1)
            pph, pdb = lg.nichols(p["T"][ok], p["f"][ok])
            c = lg.compress(p["T"][ok])
            pf, pph, pdb, cx, cy = lg.break_at(p["f"][ok], lg.wide_gaps(p["f"], p["T"]),
                                               pph, pdb, c.real, c.imag)
            self.pred_mag.setData(pf, pdb)
            self.pred_ph.setData(pf, pph)
            self.ny_pred.setData(cx, cy)
            self.ni_pred.setData(pph, pdb)
        else:
            for c in (self.pred_mag, self.pred_ph, self.ny_pred, self.ni_pred):
                c.setData(*empty)
        # live trim
        t = self.trim
        if t is not None:
            tf, tT = points_t(t["points"])
            ok = np.isfinite(tT)
            ref_f = m["f"] if m is not None and len(m["f"]) else None
            tph = np.degrees(np.angle(tT[ok]))
            if ref_f is not None and ok.any():
                # on the sweep's unwrapped phase: the turn nearest the sweep there
                base = np.interp(np.log10(tf[ok]), np.log10(ref_f), m["phase_deg"])
                tph = tph + 360 * np.round((base - tph) / 360)
            x, db, tph = lg.break_at(                       # (review FL26-4)
                tf[ok], lg.wide_gaps(tf, tT), 20 * np.log10(np.maximum(np.abs(tT[ok]), 1e-12)), tph)
            self.trim_mag.setData(x, db)
            self.trim_ph.setData(x, tph)
        else:
            self.trim_mag.setData(*empty)
            self.trim_ph.setData(*empty)
        # references in the Nyquist and Nichols plots
        for s in self.ref_slots:
            if not s.points or not s.show_box.isChecked():
                continue
            rf, rT = points_t(s.points)
            pen = pg.mkPen(s.color, width=1.5, style=Qt.DashLine)
            c = lg.compress(rT)
            self._extra.append((self.ny_plot, self.ny_plot.plot(c.real, c.imag, pen=pen)))
            rph, rdb = lg.nichols(rT, rf)
            self._extra.append((self.ni_plot, self.ni_plot.plot(rph, rdb, pen=pen)))
        self._draw_closed_loop()
        self._draw_square()

    def _marks(self, m):
        xs_m, ys_m, xs_p, ys_p, sym_m, sym_p = [], [], [], [], [], []
        f, ph = m["f"], m["phase_deg"]
        lf_ = np.log10(f)
        for name in ("hf", "lf"):
            s = m[name]
            tag = name.upper()
            if s["fc_hz"]:
                x = math.log10(s["fc_hz"])
                p = float(np.interp(x, lf_, ph))
                xs_m.append(x), ys_m.append(0.0), sym_m.append("o")
                xs_p.append(x), ys_p.append(p), sym_p.append("o")
                if _finite(s["pm_deg"]):
                    self._label(self.ph_plot, x, p, f"PM_{tag} {s['pm_deg']:.0f}°")
            if s["f180_hz"] and _finite(s["gm_db"]):
                x = math.log10(s["f180_hz"])
                p = float(np.interp(x, lf_, ph))
                xs_m.append(x), ys_m.append(-s["gm_db"]), sym_m.append("t")
                xs_p.append(x), ys_p.append(p), sym_p.append("t")
                self._label(self.mag_plot, x, -s["gm_db"], f"GM_{tag} {s['gm_db']:.1f} dB")
        self.mag_marks.setData(xs_m, ys_m, symbol=sym_m)
        self.ph_marks.setData(xs_p, ys_p, symbol=sym_p)

    def _label(self, plot, x, y, text):
        lab = pg.TextItem(text, color=theme.map_color(MARK_COLOR), anchor=(0, 1))
        lab.setPos(x, y)
        plot.addItem(lab, ignoreBounds=True)
        self._labels.append((plot, lab))

    def _ref_points(self):
        """The sweep for a reference slot: sorted by frequency, the phase unwrapped as shown
        (the points come in measurement order: 1 kHz, up, down, refinements)."""
        pts = sorted((dict(p) for p in self.points), key=lambda p: p["freq_hz"])
        m = self.margins
        if m is not None and len(m["f"]):
            for p in pts:
                if _finite(p.get("phase_deg")):
                    i = int(np.argmin(np.abs(m["f"] - p["freq_hz"])))
                    p["phase_deg"] += 360 * round((m["phase_deg"][i] - p["phase_deg"]) / 360)
        return pts

    def _refs_changed(self):
        self._redraw()
        if self.correct.isChecked() and self.zs_src.currentIndex():
            self._analyse()
        elif not self.is_running():
            self._check_basis()                 # Zs from a Ref slot (review FL12-2)

    def _fit_axes(self):
        for p in (self.mag_plot, self.ph_plot, self.ny_plot, self.ni_plot, self.cl_plot,
                  self.sq_plot):
            p.getViewBox().enableAutoRange()

    def _on_mouse(self, plot, pos):
        m = self.margins
        if m is None or not len(m["f"]) or not plot.sceneBoundingRect().contains(pos):
            self.hover.setText(" ")
            return
        x = plot.getPlotItem().vb.mapSceneToView(pos).x()
        i = int(np.argmin(np.abs(np.log10(m["f"]) - x)))
        T = m["T"][i]
        self.hover.setText(f"Nearest point: {fmt_freq(m['f'][i])}   |T| {m['mag_db'][i]:+.2f} dB"
                           f"   ∠T {m['phase_deg'][i]:+.1f}°   |1+T| "
                           f"{20 * math.log10(max(abs(1 + T), 1e-12)):+.2f} dB")

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "_labels") and self.margins:
            self._redraw()                        # labels in theme colours
        super().changeEvent(e)

    # ------------------------------------------------------------------ what-if
    def _load_rows(self, *_):
        k = self.load_to.currentIndex()
        f = self.wform
        f.setRowVisible(self.r_new, k in (LK_R, LK_RC, LK_ZOBEL))
        f.setRowVisible(self.c_new, k in (LK_RC, LK_C))
        f.setRowVisible(self.zobel_r, k == LK_ZOBEL)
        f.setRowVisible(self.zobel_c, k == LK_ZOBEL)

    def _on_load_kind(self, idx):
        """A speaker file chosen in the list: read it (the user's choice only, not a settings
        load, which gives the path in speaker_file)."""
        if idx != LK_FILE:
            return
        import settings_store
        from impedance_tab import load_speaker
        path, _ = QFileDialog.getOpenFileName(
            self, "Speaker impedance", settings_store.default_folder(),
            "Impedance (*.zma *.txt *.csv *.frd *.dat);;All files (*)")
        if not path:
            self.load_to.setCurrentIndex(LK_SAME if self._speaker is None else LK_FILE)
            return
        try:
            curve, has_phase = load_speaker(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Speaker impedance", f"Could not read {path}:\n{e}")
            self.load_to.setCurrentIndex(LK_SAME)
            return
        self._set_speaker(curve, os.path.basename(path), path, has_phase)

    def _on_speaker_file(self):
        path = self.speaker_file.text().strip()
        if not path:
            return
        from impedance_tab import load_speaker
        try:
            curve, has_phase = load_speaker(path)
        except (OSError, ValueError) as e:
            self.speaker_file.setText("")
            self.status.setText(f"Speaker impedance {path} not read: {e}")
            return
        self._set_speaker(curve, os.path.basename(path), path, has_phase)

    def _set_speaker(self, curve, name, path, has_phase=True):
        self._speaker, self._speaker_name = curve, name
        self.load_to.setItemText(LK_FILE, f"File: {name}")
        self.load_to.setCurrentIndex(LK_FILE)
        self.speaker_file.setText(path)
        if getattr(curve, "note", ""):              # (review OD21-1)
            self.status.setText(f"⚠ {name}: {curve.note}.")
        if not has_phase:
            self.status.setText(f"{name}: no phase column, taken as 0°: the prediction is "
                                "only approximate.")

    def _load_to(self):
        """The what-if load (loop_gain.Load), or None for 'as measured'."""
        k = self.load_to.currentIndex()
        r, c = self.r_new.value(), self.c_new.value() * 1e-6
        if k == LK_SAME:
            return None
        if k == LK_R:
            return lg.Load(r=r or None)
        if k == LK_RC:
            return lg.Load(r=r or None, c=c or None)
        if k == LK_C:
            return lg.Load(c=c or None)
        if k == LK_OPEN:
            return lg.Load()
        if k == LK_ZOBEL:
            return lg.Load(r=r or None, zobel=(self.zobel_r.value(), self.zobel_c.value() * 1e-6))
        from impedance_tab import speaker_model
        if k == LK_MODEL:
            fs = np.geomspace(5, 200e3, 300)
            return lg.Load(speaker=lg.speaker_curve([(x, speaker_model(x)) for x in fs]),
                           name="speaker (typical 2-way model)")
        if self._speaker is None:
            raise ValueError("Choose a speaker impedance file first (Load to → Speaker file…).")
        return lg.Load(speaker=lg.speaker_curve(self._speaker),
                       name=f"speaker {self._speaker_name}")

    def _whatif_args(self, f):
        """(kwargs for loop_gain.whatif, label) from the what-if fields."""
        kw, parts = {}, []
        rk, rfb, cfb = self._zk(), self.rfb.value(), self.cfb.value() * 1e-12
        rfb_new = self.rfb_new.value() or None
        cfb_new = self.cfb_new.value() * 1e-12 if self.cfb_new.value() >= 0 else None
        if rfb_new is not None or cfb_new is not None:
            kw.update(zk=rk, rfb=rfb, cfb=cfb, rfb_new=rfb_new, cfb_new=cfb_new)
            if rfb_new is not None:
                parts.append(f"Rfb {rfb:g} → {rfb_new:g} Ω")
            if cfb_new is not None:
                parts.append(f"Cfb {fmt_c(cfb)} → {fmt_c(cfb_new)}")
        if self.cs_new.value() >= 0:
            if self.node_r.value() <= 0:
                raise ValueError("A step-network change needs the node resistance (Node R).")
            now = ((self.rs_now.value() * 1e3, self.cs_now.value() * 1e-12)
                   if self.cs_now.value() > 0 else None)
            new = ((self.rs_new.value() * 1e3, self.cs_new.value() * 1e-12)
                   if self.cs_new.value() > 0 else None)
            kw.update(step_r=self.node_r.value() * 1e3, step_c=self.node_c.value() * 1e-12,
                      step_from=now, step_to=new)

            def net(n):
                return "none" if n is None else f"{n[0] / 1e3:g} kΩ + {fmt_c(n[1])}"
            parts.append(f"step network {net(now)} → {net(new)}")
        ld = self._load_to()
        if ld is not None:
            z_from, z_to = load_z(f, self._run_load()), ld.z(f)
            zs, why = self._zs(f, (z_from, z_to))
            if zs is None:
                raise ValueError(f"A load change needs Zs: {why}.")
            self._zs_note = why                  # with its warnings (review FL22-5)
            kw.update(zs=zs, z_from=z_from, z_to=z_to)
            parts.append(f"load {load_text(self._run_load())} → {ld.label}")
        return kw, ", ".join(parts)

    def _drop_prediction(self, why, show=True, redraw=True):
        """A Predict that cannot be made: the earlier prediction is taken off the plots and
        out of Save results, and the reason shown (review FL11-4)."""
        if self.pred is not None:
            self.pred = None
            if redraw:
                self._redraw()
        self.whatif_text.setText(why)
        if show:
            self.out_tabs.setCurrentIndex(1)

    def _basis(self, search=False, use_zs=True):
        """What a prediction (search: Suggest Cfb) was computed from: the shown T (after the
        foot refresh and the loading correction) and the Zs it takes, on T's frequencies
        (review FL12-2); use_zs False: a what-if that takes no Zs (no load change), whose Zs
        is then not part of it (review FL13-5)."""
        if self._base is None:
            return None
        f, T = self._base
        zs = None
        if use_zs and not (search and self.zs_src.currentIndex() == 0):   # Suggest Cfb: no
            zs, _ = self._zs(f)                                           # typed Zs
        net = np.array([self.rk.value(), self.rfb.value(), self.cfb.value()], float)
        return (np.array(f, float), np.array(T, complex),
                None if zs is None else np.array(zs, complex), net)

    @staticmethod
    def _same_basis(a, b):
        if a is None or b is None:
            return a is b
        for x, y in zip(a, b):
            if x is None or y is None:
                if x is not y:
                    return False
                continue
            if x.shape != y.shape or not np.allclose(x, y, rtol=1e-9, atol=0.0,
                                                     equal_nan=True):
                return False
        return True

    @classmethod
    def _basis_change(cls, a, b):
        """What differs between two bases, for the note: None when they are the same
        (review FL13-5)."""
        if cls._same_basis(a, b):
            return None
        if a is None or b is None or not cls._same_basis(a[:2], b[:2]):
            return "the T shown changed (Rk, Rfb or Cfb, the loading correction or its Zs)"
        if not cls._same_basis(a[2:3], b[2:3]):
            return "the Zs it used changed (Zs from, the typed Zs, a reference or the model)"
        return "Rk, Rfb or Cfb changed"

    def _pred_uses_zs(self):
        return self.pred is not None and "zs" in self.pred.get("kw", {})

    def _check_basis(self, redraw=True):
        """The what-if and Suggest Cfb belong to the T, Zs and Rk/Rfb/Cfb they were computed
        from: when one changes (Rk, Rfb or Cfb entered anew, which also rewrites a divider-foot
        sweep's T; the loading correction or its Zs) they are dropped, never saved with
        margins of another T (review FL12-2). A what-if without a load change takes no Zs, so
        a change of Zs alone keeps it (review FL13-5)."""
        if self.pred is not None:
            why = self._basis_change(getattr(self, "_pred_basis", None),
                                     self._basis(use_zs=self._pred_uses_zs()))
            if why:
                self._drop_prediction(f"The what-if was cleared: {why} since it was made. "
                                      "Click Predict again.", show=False, redraw=redraw)
        if self.search is not None:
            why = self._basis_change(getattr(self, "_search_basis", None),
                                     self._basis(search=True))
            if why:
                self._clear_search()
                self.cfb_reason.setText(f"Suggest Cfb was cleared: {why} since it ran. Click "
                                        "Suggest Cfb again.")

    def predict(self):
        if self._base is None or self.margins is None or not len(self.margins["f"]):
            self._drop_prediction("Run a sweep first: the what-if starts from a measured T.")
            return
        if self.margins["polarity"] == "positive":       # (review FL21-7)
            self._drop_prediction(REVERSED + "a what-if of the reversed loop says nothing.")
            return
        f, T = dense_t(*self._base)
        T, net_note = self._entered_t(f, T)
        self._zs_note = ""
        try:
            kw, label = self._whatif_args(f)
        except ValueError as e:
            self._drop_prediction(str(e))
            return
        if not kw:
            self._drop_prediction("Nothing to predict: set a new Rfb or Cfb, a new step "
                                  "network (Cs new) or another load.")
            return
        res = lg.whatif(f, T, **kw)
        cut = lg.known_range(f, res["T"])        # Zs not known on all of the sweep
        if cut is not None and cut[0] <= f.min() and cut[1] >= f.max():
            cut = None                           # holes only: margins() judges them (FL23-4)
        if cut is not None and np.isfinite(res["T"]).sum() < 2:
            self._drop_prediction("Nothing can be predicted: Zs is not known in this sweep. "
                                  "Measure both load runs with the same Start and Stop, one open and one "
                                  "at 8 Ω.")
            return
        cmp_ = lg.compare(f, T, res["T"],               # (review FL11-2)
                          polarity_check=self._points_wiring() != FOOT_W)
        note = ""
        if cut is not None:
            note = (f"Predicted from {fmt_freq(cut[0])} to {fmt_freq(cut[1])} only, where Zs "
                    "is known (both load runs have valid points, and their loads differ enough "
                    "for the new load)")
            a = cmp_["after"]
            sides = [s for s, gone in (("hf", cut[1] < f.max()), ("lf", cut[0] > f.min()))
                     if gone and not a[s]["coverage_ok"]]
            for s in sides:
                if a[s]["verdict"] != "poor":
                    a[s]["verdict"] = "unknown"
            if sides:                            # (review FL22-7)
                a["stable"] = False if any(a[s]["unstable"] for s in ("hf", "lf")) else None
                a["verdict"] = ("poor" if "poor" in (a["hf"]["verdict"], a["lf"]["verdict"])
                                else "unknown")
                a["reasons"] = ([r for s in ("hf", "lf") for r in a[s]["reasons"]
                                 if a[s]["verdict"] not in ("unknown", "none")]
                                + ["The margins where Zs is not known cannot be told."])
            out = [f"{_fmt(a[s]['end_db'], '.1f', ' dB')} at {fmt_freq(a[s]['end_hz'])}"
                   for s in sides]
            if out:
                # a margin may lie in the part that is not known, and so may the largest Ms
                # (review FL20-1)
                for m in [a[s] for s in sides] + [a]:
                    m["ms_db"] = None
                a["mt_db"] = None
                cmp_["warnings"].append(
                    f"{note}. |T| is still {' and '.join(out)} there, so the margins beyond are "
                    "not known: measure both load runs with the same Start and Stop, one open and "
                    "one at 8 Ω (loads that differ by a capacitor only are the same at low "
                    "frequencies).")
                note = ""
        # one rule for the holes of the sweep and those of Zs: only where |T| may pass 1, each on
        # its own (reviews FL22-1, FL23-1, FL23-4)
        for x, y in dict.fromkeys(cmp_["after"]["lf"]["unseen"] + cmp_["after"]["hf"]["unseen"]):
            seen = np.isfinite(T[(f > x) & (f < y)]).all()
            cmp_["warnings"].append(
                f"Zs is not known between {fmt_freq(x)} and {fmt_freq(y)} (points missing in a "
                "run, or the two loads differ too little there): measure one run open and one at "
                "8 Ω." if seen else
                f"The sweep has no valid points between {fmt_freq(x)} and {fmt_freq(y)}, where "
                "|T| passes near 1: the margins there cannot be told. Measure again.")
        if self._zs_note:
            note = ". ".join(x for x in (note, self._zs_note) if x)
        if net_note:
            cmp_["warnings"].append(net_note + ".")
        top = self._beyond_model(cmp_["after"]) if "z_to" in kw else ""
        if top:
            cmp_["warnings"].append(top)
        if "z_to" in kw and self.load_to.currentIndex() == LK_FILE:
            far = self._beyond_speaker(cmp_["after"])        # (review FL21-6)
            if far:
                cmp_["warnings"].append(far)
        ratio = lg.closed_loop_ratio(T, res["T"], res["fwd"])
        self.pred = dict(f=f, T0=T, T=res["T"], fwd=res["fwd"], ratio=ratio, compare=cmp_,
                         label=label, kw=kw, cut=cut, note=note, converted=bool(net_note))
        self._pred_basis = self._basis(use_zs="zs" in kw)
        self._redraw()                      # also the square-wave note for the text
        self._whatif_html()
        self.out_tabs.setCurrentIndex(1)

    def _beyond_model(self, a):
        """HF margins above the sweep that the transformer model was fitted to: said, or ''.
        A real leakage has a capacitance and further resonances of its own (review FL22-6)."""
        bt = self.balance_tab
        top = getattr(bt, "opt_zs_top", lambda: None)() if (
            bt is not None and self.zs_src.currentIndex() == ZS_MODEL) else None
        if not top or not any(
                _finite(a["hf"][k]) and a["hf"][k] > 1.01 * top for k in ("fc_hz", "f180_hz")):
            return ""
        return (f"The transformer model was measured up to {fmt_freq(top)}: beyond that Zs, and "
                "with it the HF margins, is an estimate. Two sweeps at different loads are the "
                "surer way.")

    def _beyond_speaker(self, a):
        """Margins that lie beyond the ends of the speaker file: said, or ''."""
        fs = np.array([p[0] for p in self._speaker], float)
        out = []
        for s, end, gone in (("hf", fs.max(), lambda x: x > fs.max() * 1.01),
                             ("lf", fs.min(), lambda x: x < fs.min() / 1.01)):
            if any(_finite(a[s][k]) and gone(a[s][k]) for k in ("fc_hz", "f180_hz")):
                out.append(f"the speaker file ends at {fmt_freq(end)}: extrapolated beyond, the "
                           f"{s.upper()} margins are an estimate")
        text = "; ".join(out) + "."
        return text[0].upper() + text[1:] if out else ""

    def clear_prediction(self):
        self.pred = None
        self.whatif_text.setText(WHATIF_START)
        self._redraw()

    def _whatif_html(self):
        p = self.pred
        b, a = p["compare"]["before"], p["compare"]["after"]
        col = VERDICT_COLORS.get(a["verdict"], "#666666")
        lines = [f"<b>What-if:</b> {p['label']}",
                 ("<b>Now</b> (converted from the sweep)" if p.get("converted") else
                  "<b>Measured</b>"), self._margins_table(b),
                 f"<b>Predicted</b> <span style='color:{col}'>({a['verdict']})</span>",
                 self._margins_table(a),
                 f"Ms {_fmt(b['ms_db'], '.1f', ' dB')} → {_fmt(a['ms_db'], '.1f', ' dB')}"]
        lines += [f"<span style='color:#b35900'>⚠ {w}</span>" for w in p["compare"]["warnings"]]
        if p.get("note"):
            lines.append(f"<span style='color:#666666'>{p['note']}.</span>")
        sq = getattr(self, "_sq_note", "")
        if sq:
            lines.append(sq)
        lines.append("<span style='color:#666666'>Small signal and linear; computed only - "
                     "verify by measurement after soldering. Both load runs must use the same "
                     "tap and level; a Zobel on the primary or a change inside the forward path "
                     "must be measured.</span>")
        self.whatif_text.setText("<br>".join(lines))

    def _bode_closed(self, lost=False):
        """(f, complex H) of the Bode tab's current transfer sweep, or None. lost: also the
        points without a value, as NaN."""
        bt = self.bode_tab
        f, H = points_t(valid_points([r for r in (getattr(bt, "results", None) or [])
                                      if "gain2_db" not in r]))
        ok = np.isfinite(H)
        if ok.sum() < 2:
            return None
        return (f, H) if lost else (f[ok], H[ok])

    def _draw_closed_loop(self):
        p = self.pred
        empty = ([], [])
        if p is None:
            for c in (self.cl_ratio, self.cl_meas, self.cl_new):
                c.setData(*empty)
            return
        ok = np.isfinite(p["ratio"])
        self.cl_ratio.setData(*lg.break_at(
            p["f"][ok], lg.wide_gaps(p["f"], p["ratio"]),
            20 * np.log10(np.maximum(np.abs(p["ratio"][ok]), 1e-12))))
        bode = self._bode_closed()
        if bode is None:
            self.cl_meas.setData(*empty)
            self.cl_new.setData(*empty)
            return
        fb, H = bode
        # beyond the sweep taken as unchanged; where only Zs is missing the change is not known
        # and nothing is drawn (review FL20-1), nor in a hole (FL23-5)
        r = lg.interp_t(p["f"], p["ratio"], fb, outside=1.0, gaps=True)
        if p.get("cut") is not None:
            r[(fb < p["cut"][0]) | (fb > p["cut"][1])] = np.nan
        ref = lg.interp_t(fb, H, [F_REF])[0]
        norm = abs(ref) if np.isfinite(ref) and abs(ref) > 0 else 1.0
        gaps = lg.wide_gaps(*self._bode_closed(lost=True))
        self.cl_meas.setData(*lg.break_at(                  # (review FL26-4)
            fb, gaps,
            20 * np.log10(np.maximum(np.abs(H) / norm, 1e-12))))
        ok = np.isfinite(r)
        self.cl_new.setData(*lg.break_at(
            fb[ok], sorted({*gaps, *lg.wide_gaps(p["f"], p["ratio"])})      # (FL27-3)
            if ok.sum() > 1 else [],
            20 * np.log10(np.maximum(np.abs((H * r)[ok]) / norm, 1e-12))))

    def _square_record(self):
        """(y, period s, label) of the Square & stability tab's last square wave, or None."""
        r = getattr(self.step_tab, "result", None)
        if not r or r.get("mode") != 0:
            return None
        for ch, d in sorted(r.get("chans", {}).items()):
            if d.get("metrics") and not d.get("no_signal") and not d.get("clip"):
                return np.asarray(d["y"], float), float(r["period"]), \
                    f"CH{ch + 1}, {fmt_freq(r['f'])} square (Square & stability tab)"
        return None

    def _draw_square(self):
        p = self.pred
        self._sq_note = ""
        if p is None:
            self.sq_meas.setData([], [])
            self.sq_new.setData([], [])
            return
        if p["compare"]["after"]["stable"] is False:
            self.sq_meas.setData([], [])
            self.sq_new.setData([], [])
            self._sq_note = "Square wave: not predicted, the amplifier would oscillate."
            return
        rec = self._square_record()
        ratio, cut = p["ratio"], p.get("cut")
        if any(p["compare"]["after"][s]["unseen"] for s in ("hf", "lf")):    # (FL23-5)
            self.sq_meas.setData([], [])
            self.sq_new.setData([], [])
            self._sq_note = ("Square wave: not predicted, T is not known over the band it "
                             "needs.")
            return
        # nor beyond the sweep's own ends (review FL24-3)
        known = p["f"][np.isfinite(p["T0"])]
        need = 1 / rec[1] if rec is not None else F_REF
        ends = [p["compare"][k]["hf"] for k in ("before", "after")]
        if not len(known) or known.min() > need * 1.01 or not all(
                s["coverage_ok"] for s in ends):
            self.sq_meas.setData([], [])
            self.sq_new.setData([], [])
            self._sq_note = "Square wave: not predicted, " + (
                f"the sweep has to start at {fmt_freq(need)} or below."
                if len(known) and known.min() > need * 1.01 else
                f"|T| has not fallen to {lg.COVERAGE_DB:.0f} dB at the top of the sweep: sweep "
                "further up.")
            return
        if cut is not None:
            a = p["compare"]["after"]
            if (cut[0] > (1 / rec[1] if rec is not None else F_REF)
                    or cut[1] < p["f"].max() and not a["hf"]["coverage_ok"]):
                self.sq_meas.setData([], [])
                self.sq_new.setData([], [])
                self._sq_note = ("Square wave: not predicted, Zs is not known over the band it "
                                 "needs.")
                return
            # |T| is small beyond: the change goes on as it is at the end (review FL20-1)
            ratio = np.where(p["f"] > cut[1], ratio[p["f"] == cut[1]][0], ratio)
        if rec is not None:
            y, period, label = rec
            out = lg.predict_square(y, period, p["f"], ratio)
            t = (np.arange(len(y)) / len(y) - sa.EDGE_AT) * period
            self.sq_meas.setData(t, y)
            self.sq_new.setData(t, out["y"])
            m0, m1 = sa.square_metrics(y, period), out["metrics"]
            self._sq_note = "Square wave (" + label + "): " + self._sq_text(m0, m1)
            return
        # no measured square wave: the closed loop alone ("loop only"), 1 kHz
        f, T = p["f"], p["T0"]
        kw = p["kw"]
        rk, rfb, cfb = self._zk(), self.rfb.value(), self.cfb.value() * 1e-12
        b0 = lg.beta(f, rk, rfb, cfb) / (rk / (rk + rfb))
        rfb1 = kw.get("rfb_new") or rfb
        cfb1 = kw.get("cfb_new") if kw.get("cfb_new") is not None else cfb
        b1 = lg.beta(f, rk, rfb1, cfb1) / (rk / (rk + rfb1))
        ok = np.isfinite(T) & np.isfinite(p["T"])
        try:
            y0 = lg.loop_only_square(f[ok], T[ok], 1000.0, 2048, b0[ok])
            y1 = lg.loop_only_square(f[ok], p["T"][ok], 1000.0, 2048, b1[ok])
        except Exception:
            self.sq_meas.setData([], [])
            self.sq_new.setData([], [])
            return
        t = (np.arange(len(y0)) / len(y0) - sa.EDGE_AT) * 1e-3
        self.sq_meas.setData(t, y0)
        self.sq_new.setData(t, y1)
        self._sq_note = ("Square wave, loop only (no square-wave record on the Square & "
                         "stability tab; 1 kHz, the closed loop T/(1+T) alone): "
                         + self._sq_text(sa.square_metrics(y0, 1e-3),
                                         sa.square_metrics(y1, 1e-3)))

    @staticmethod
    def _sq_text(m0, m1):
        def one(m):
            if m is None:
                return "–"
            ov = m.get("overshoot")
            ring = m.get("ring_hz")
            return (f"overshoot {_fmt(ov, '.1f', ' %')}"
                    + (f", ringing {fmt_freq(ring)}" if ring else ""))
        return f"now {one(m0)}; predicted {one(m1)}"

    # ------------------------------------------------------------------ Suggest Cfb
    def suggest_cfb(self):
        if self._base is None or self.margins is None or not len(self.margins["f"]):
            self.cfb_reason.setText("Run a sweep first.")
            self.out_tabs.setCurrentIndex(2)
            return
        if self.margins["polarity"] == "positive":       # (review FL21-7)
            self._clear_search()
            self.cfb_reason.setText(REVERSED + "no Cfb is right for the reversed loop.")
            self.out_tabs.setCurrentIndex(2)
            return
        f, T = dense_t(*self._base)
        T, net_note = self._entered_t(f, T)
        z_run = load_z(f, self._run_load())
        r_nom = self._run_load()[0] or (self._limits()[0])
        loads = ([lg.Load(r=r_nom, name=f"{r_nom:g} Ω (nominal)")]
                 + [lg.Load(r=r_nom, c=c) for c in CFB_LOAD_CS]
                 + [lg.Load(name="open"), lg.Load(c=CFB_C_ALONE)])
        zs, why = (None, "") if self.zs_src.currentIndex() == 0 else \
            self._zs(f, [z_run] + [ld.z(f) for ld in loads])
        rk, rfb, cfb = self._zk(), self.rfb.value(), self.cfb.value() * 1e-12
        note = ""
        if zs is not None:
            T = lg.whatif(f, T, zs=zs, z_from=z_run, z_to=lg.OPEN)["T"]     # unloaded
            note = why
        elif self.zs_src.currentIndex():
            note = f"Only the measured load ({why})."
        if zs is None:
            loads = None
        res = lg.search_cfb(f, T, zs, rk, rfb, cfb, loads=loads)
        if net_note:
            res["warnings"].append(net_note + ".")
        f180 = res["current"]["per_load"][0]["f180_hf_hz"]
        top = self._beyond_model(dict(hf=dict(fc_hz=None, f180_hz=f180))) if zs is not None \
            else ""
        if top:
            res["warnings"].append(top)
        self.search = res
        self._search_basis = self._basis(search=True)
        self._fill_cfb_table(res, note)
        self.use_cfb_btn.setEnabled(res["proposed"] is not None and not self.is_running())
        self.out_tabs.setCurrentIndex(2)

    def _fill_cfb_table(self, res, note):
        rows = [("now " + fmt_c(res["current"]["cfb"]), res["current"])] + \
               [(fmt_c(r["cfb"]), r) for r in res["rows"]]
        tb = self.cfb_table
        tb.setRowCount(len(rows))
        bold = QFont()
        bold.setBold(True)
        for i, (name, r) in enumerate(rows):
            w = r["worst"]
            cells = [name, _fmt(w["pm_hf_deg"], ".1f", "°"), _fmt(w["gm_hf_db"], ".1f", " dB"),
                     _fmt(w["ms_db"], ".1f", " dB"),
                     "no" if not w["stable"] else "not known" if not r["known"] else
                     "yes" if all(s["stable"] for s in r["per_load"]) else "HF yes"]
            tip = "\n".join(
                f"{lab}: not known" if s["unseen_hf"] or not s["covered_hf"] else
                f"{lab}: PM_HF {_fmt(s['pm_hf_deg'], '.1f', '°')}, GM_HF "
                f"{_fmt(s['gm_hf_db'], '.1f', ' dB')}, Ms {_fmt(s['ms_db'], '.1f', ' dB')}"
                for lab, s in zip(res["loads"], r["per_load"]))
            tip += "".join("\n⚠ " + x for x in r["warnings"])
            for j, txt in enumerate(cells):
                it = QTableWidgetItem(txt)
                it.setToolTip(tip)
                if r is res["proposed_row"]:
                    it.setFont(bold)
                    it.setForeground(pg.mkColor(theme.map_color("#2ca02c")))
                tb.setItem(i, j, it)
        prop = res["proposed"]
        txt = (f"<b>Proposed: {fmt_c(prop)}</b> - {res['reason']}" if prop is not None
               else f"<b>No proposal</b>: {res['reason']}")
        txt += f"<br>Loads: {', '.join(res['loads'])} (worst case per row; the tooltip has " \
               "each load)."
        if note:
            txt += f"<br><span style='color:#666666'>{note}</span>"
        txt += "".join(f"<br><span style='color:#b35900'>⚠ {w}</span>" for w in res["warnings"])
        self.cfb_reason.setTextFormat(Qt.RichText)
        self.cfb_reason.setText(txt)

    def _clear_search(self):
        """Suggest Cfb belongs to the sweep it was run on: cleared (table, proposal, Use) when
        the shown sweep is replaced (review FL11-4)."""
        self.search = None
        self.cfb_table.setRowCount(0)
        self.cfb_reason.setText("")
        self.use_cfb_btn.setEnabled(False)

    def _use_cfb(self):
        if self.search is None or self.search["proposed"] is None:
            return
        self.cfb_new.setValue(round(self.search["proposed"] * 1e12))
        self.predict()

    # ------------------------------------------------------------------ Bode tab
    def _bode_source(self, idx):
        """(f, H, name) of a Bode-tab source (a reference slot or its current sweep)."""
        bt = self.bode_tab
        if bt is None:
            raise ValueError("The Bode tab is not available.")
        if idx == len(BODE_SOURCES) - 1:
            d = self._bode_closed(lost=True)
            if d is None:
                raise ValueError("The Bode tab has no transfer sweep.")
            return d[0], d[1], "the Bode tab's current sweep"
        slot = bt.refs.slots[idx]
        # the points without a value stay, as NaN: a hole is no line across it (review FL23-6)
        # and so do clipped ones (review R26-06)
        f, H = points_t([p for p in valid_points(slot.points)
                         if p.get("mode", "transfer") != "stereo"])
        if np.isfinite(H).sum() < 2:
            raise ValueError(f"Bode tab Ref {idx + 1} holds no transfer sweep with phase.")
        return f, H, f"Bode Ref {idx + 1}"

    def bode_bounds(self):
        """Quick check: lower bounds of the margins from the closed-loop peak of the
        Bode tab's current sweep."""
        self.out_tabs.setCurrentIndex(3)
        d = self._bode_closed()
        if d is None:
            self.bode_text.setText("The Bode tab has no transfer sweep: measure the closed "
                                   "loop there (CH1 at V1's grid, CH2 at the output).")
            return
        f, H = d
        g = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
        rk, rfb, cfb = self.rk.value(), self.rfb.value(), self.cfb.value() * 1e-12
        note = ""
        if cfb > 0:
            g = g + 20 * np.log10(np.abs(lg.beta(f, rk, rfb, cfb)) / (rk / (rk + rfb)))
            note = f" (divided by 1/β(f) for Cfb = {fmt_c(cfb)})"
        pk = lg.closed_loop_peak(f, g)
        if pk is None:
            self.bode_text.setText("The Bode tab's sweep does not include 1 kHz.")
            return
        b = lg.margin_bounds_from_peak(max(pk["peak_db"], 0.0))
        ends = [f"{fmt_freq(pk[k])} ({pk[d]:+.1f} dB)"
                for k, d in (("f_lo", "lo_db"), ("f_hi", "hi_db")) if pk[d] > -BOUND_FALL]
        if ends:                                 # the peak may lie beyond (review FL21-3)
            note += ("<br><span style='color:#b35900'>⚠ They hold only for peaks inside the "
                     f"sweep: the response has not fallen by {BOUND_FALL:g} dB at "
                     f"{' and '.join(ends)}, where a higher peak may follow. Sweep further "
                     "(200 kHz and more at the top).</span><br>")
        self.bode_text.setText(
            f"<b>Margin bounds from the closed loop</b>{note}: peak "
            f"{pk['peak_db']:+.2f} dB at {fmt_freq(pk['f_peak_hz'])} re 1 kHz (Mt = "
            f"{b['mt']:.3f}) → <b>PM ≥ {b['pm_min_deg']:.0f}°, GM ≥ {b['gm_min_db']:.1f} dB</b>"
            "<br><span style='color:#666666'>Lower bounds (often far below the true "
            "margins). Valid only with a sweep that reaches beyond the peaks on both sides, with "
            "points close enough to show them, CH1 at V1's grid, no filter outside the loop hiding the "
            "peak, and with Rk / Rfb / Cfb entered when there is a lead capacitor.</span>")

    def t_from_bode(self):
        """Quick check: T = H_open/H_closed − 1 from two Bode sweeps, shown as the sweep."""
        self.out_tabs.setCurrentIndex(3)
        if self.is_running():
            return
        try:
            fo, Ho, no = self._bode_source(self.ol_src.currentIndex())
            fc_, Hc, nc = self._bode_source(self.cl_src.currentIndex())
        except ValueError as e:
            self.bode_text.setText(str(e))
            return
        if no == nc:
            self.bode_text.setText("Choose two different sweeps: the open loop (Rfb end "
                                   "grounded) and the closed loop.")
            return
        Hc_o = lg.interp_t(fc_, Hc, fo, gaps=True)
        T = lg.loop_from_open_closed(Ho, Hc_o)
        # where it came from; the load, wiring and Simulate are not known here, so none is
        # recorded (the what-if takes Load (run) as the load) (review FL11-7)
        src = f"Bode tab: open loop {no}, closed loop {nc}"
        self.points = [dict(freq_hz=float(fi), gain_db=(20 * math.log10(max(abs(t), 1e-12))
                                                        if np.isfinite(t) else float("nan")),
                            phase_deg=(math.degrees(cmath.phase(t)) if np.isfinite(t)
                                       else float("nan")),
                            vx_pk=float("nan"), vy_pk=float("nan"), gen_pk=float("nan"),
                            kind="bode", source=src)
                       for fi, t in zip(fo, T)]
        self.trim = None
        self.big.hide()
        self._drop_prediction(WHATIF_START, show=False, redraw=False)        # (FL21-5)
        self._clear_search()                    # (review FL11-4)
        self._analyse()
        self.save_btn.setEnabled(True)
        self.bode_text.setText(
            f"<b>T from the Bode tab</b>: open loop {no}, closed loop {nc}; T = H_ol/H_cl − 1, "
            "shown as the sweep (Result tab). Good near the crossover, poor where |T| ≪ 1 "
            "(0.25 dB error at −27 dB in a model). The open-loop sweep needs the Rfb end "
            "grounded and the amplitude lowered by the feedback factor.")

    # ------------------------------------------------------------------ files
    def _comments(self):
        """The CSV header rows, from the shown sweep's own record: its source, load, wiring
        and Simulate, not the last run or the spin boxes (review FL11-7)."""
        rows = dut_rows(self.setup)
        pts = self.points
        src = next((p["source"] for p in pts if p.get("source")), None)
        if src:
            rows.append(["# Source", src])
        ld = run_load(pts)
        if ld is not None:
            rows.append(["# Load", load_text(ld)])
        # of the sweep, and as entered since when that is another (review FL22-2)
        was = self._run_net()
        now = self.rk.value(), self.rfb.value(), self.cfb.value() * 1e-12
        text = [f"Rk {rk:g} ohm, Rfb {rfb:g} ohm, Cfb {cfb * 1e12:g} pF"
                for rk, rfb, cfb in (was, now)]
        rows.append(["# Feedback network", text[0] if text[0] == text[1] else
                     f"{text[0]} during the sweep; entered since: {text[1]}"])
        w = self._points_wiring(None)
        if w is not None:
            rows.append(["# Wiring", WIRINGS[w]])
        if self._points_simulate():
            rows.append(["# Simulated", "loop_gain.LoopModel"])
        return rows

    def _save_path(self, title, name):
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, title, os.path.join(settings_store.default_folder(), name), "CSV (*.csv)")
        return path

    def save_csv(self, path=None):
        if not self.points:
            return False
        path = path or self._save_path("Save loop gain", "loop_gain.csv")
        if not path:
            return False
        try:
            write_sweep_csv(self.points, path, self._comments())
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}\n\n"
                                "Is the file open in another program?")
            return False
        theme.saved_status(self.status, path)
        return True

    def save_results(self, path=None):
        if self.margins is None:
            return False
        path = path or self._save_path("Save loop results", "loop_results.csv")
        if not path:
            return False
        try:
            write_results_csv(results_rows(self.margins, self.pred, self.search, self.trim),
                              path, self._comments())
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}\n\n"
                                "Is the file open in another program?")
            return False
        theme.saved_status(self.status, path)
        return True
