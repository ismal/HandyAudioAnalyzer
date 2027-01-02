"""
Bias & balance tab: measurements inside a push-pull tube amplifier, and of its input and output
transformer.

  Bias (cathode currents)  live DC readout of CH1 and CH2 across the cathode (sense) resistors:
                           current = V / R per tube, their match, the ripple at the mains
                           frequency and its double, and (with the plate voltage) the dissipation
  Push-pull balance        the two phase-splitter (or output-tube grid) signals against frequency:
                           amplitude ratio CH2 / CH1 and the phase error from 180°, through 1:10
                           probes rated for B+ (the plates sit there). DC coupled: behind a
                           coupling capacitor the probe may not divide the DC (SH25-1). Also the two
                           halves of an output transformer primary (amplifier off)
  Input impedance          generator → CH1 and → series resistor Rs → amplifier input and CH2:
                           Zin = Rs·H / (1 − H), H = CH2 / CH1, with the HS3's own input (1 MΩ ∥
                           its capacitance, or a measured "open" calibration) taken out
  Output transformer       amplifier off: generator on the secondary (CH1), CH2 on the primary:
                           turns ratio, reflected impedance n²·R and its high-frequency resonance
  Output stage under drive CH1 and CH2 across the two cathode sense resistors while a sine
                           drives the amplifier in power steps: mean currents and their shift,
                           AC balance, phase error, H2 of the difference current, conduction
                           angle and the class-A limit; Live trim repeats one step for the
                           AC-balance trim (drive_mode.py, drive_analysis.py)

The sweeps use the Bode transfer measurement (bode_hs3.measure_point: sine fit with mains-hum
terms); probe factors (1×, 10×, 100×) per channel scale the readings.
"""

import cmath
import csv
import math
import os
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

import bode_hs3
import drive_mode as dm
import opt_model
import theme
from dut_info import dut_rows
from hs3_common import Aborted, driver_error, no_test_signal, wait
from impedance_tab import fmt_ohm, h_from_point, node_impedance
from power_tab import LogAxis
from si_units import fmt_freq, parse_freq
from step_tab import SimStep, StepHS3, StepWorker
from thd_tab import CH_COLORS

OWNER = "Bias & balance"
MODES = ["Bias (cathode currents)", "Push-pull balance", "Input impedance",
         "Output transformer (unpowered)", "Output stage under drive",
         "Output transformer model"]
DRIVE = 4                 # the mode index of "Output stage under drive"
OPTM = 5                  # … and of "Output transformer model"
SWEEPS = (1, 2, 3, OPTM)  # the sweep modes
OPT_MODEL_MAX_VPK = 1.0   # Output transformer model: the generator through the series resistor
                          # on the secondary, the amplifier off. The primary carries at most
                          # n × this (25 V pk at 25 : 1, on the Lp-C peak), from a source of
                          # n² × (Rs + 50 Ω), ~100 kΩ: well under a milliamp
OPT_H_MAX = 1.5           # Output transformer model: through the series resistor a passive
                          # secondary reads |CH2 / CH1| ≤ 1. Above this, the CH2 probe setting
                          # does not match the wiring: ×10 kept from Output transformer
                          # (unpowered) on a 1:1 lead read 10 × and blamed "a load or a Zobel"
                          # (review OT11-4). CH1 is checked against the generator as in mode 3
OPT_DEAD_H = 0.01         # … and a secondary that reads below 1 % of CH1 (|Z| < 1 Ω at 100 Ω)
OPT_LIVE_MIN = 3          # at all but OPT_LIVE_MIN - 1 frequencies is no signal on CH2: noise
                          # gave a "Done" sweep, a model of 0.1–1.6 mΩ and a Zs for the
                          # Feedback loop (review XC11-6). A secondary reads ≥ 0.02 at its
                          # Lp-C peak even with a shorted turn of 2 Ω; one or two frequencies
                          # may be hum on a floating tip and do not vouch for CH2 (as BIC10-1)
OPT_DEAD_RS = 100.0       # OPT_DEAD_H holds up to this series resistor; above it the bar is
                          # |Z| ≥ 1 Ω, i.e. OPT_DEAD_H × OPT_DEAD_RS / Rs, but never below CH2's
                          # own floor: CH2_DEAD_FRACTION of CH1 at the HS3 inputs (noise,
                          # crosstalk, pickup, as ch2_dead) and OPT_CH2_MIN_VPK. A fixed 1 %
                          # refused every valid sweep through 47 kΩ ("No signal on CH2" at 52 of
                          # 53 points, CH2 up to 5 mV pk; review OD12-1)
OPT_CH2_MIN_VPK = 20e-6   # … the sine fit's standard error over 10,000 samples is ~3 µV on the
                          # smallest range (12 bit): 20 µV at the HS3 input is a signal
OPT_FOLLOW_TOL = 0.3      # a point vouches for CH2 only when it follows the generator: a
OPT_FOLLOW_LEVEL = 0.5    # re-read at the end of the sweep, at half the level, gives the same
OPT_FOLLOW_TRIES = 6      # CH2 / CH1 within 30 % and ~17°, or less of it, down to half: hum
                          # and pickup on a floating tip keep their volts at half the level
                          # (CH2 / CH1 doubles) and have a random phase against the generator,
                          # while a secondary's CH2 / CH1 stays, or falls with the level where
                          # its core's permeability does (at a low flux it rises with the
                          # field, at most in proportion: Lm, and CH2 / CH1 below the Lp-C
                          # peak, fall to half at most). The mirror image for a re-read at a
                          # higher level. A sound transformer was called hum, or a probe tip
                          # off the secondary, for that fall (review OD19-2).
                          # 1 V pk of hum read as 3 "live" points (14.6, 98.3, 143.9 Hz) and
                          # the sweep ended "Done" (review OD12-3). Leaving out the frequencies
                          # near mains (near_mains) is not enough: within 3 bins of a harmonic
                          # up to 2 kHz is every point from ~330 Hz to 2 kHz, the Lp-C peak
                          # through 100 kΩ. The largest OPT_FOLLOW_TRIES readings, those away
                          # from hum first, are re-read until OPT_LIVE_MIN agree
OPT_FOLLOW_VPK = 40e-6    # a re-read tells only where CH2 reads at least this at the HS3 input
                          # (2 × OPT_CH2_MIN_VPK; ~3 µV of noise): below it at half the level
                          # the point is re-read at twice the level. 20-45 µV points re-read at
                          # 10-22 µV, 'did not follow' and were blamed on mains hum on a
                          # floating probe tip (review OD14-2)
OPT_FOLLOW_UP_MIN = 1.5   # … never above the Amplifier tab's generator limit (or the mode's
                          # cap): where twice the level does not fit, the largest level that
                          # does, if at least this × the level (hum's CH2 / CH1 then falls by
                          # 1/3, more than OPT_FOLLOW_TOL); below it the re-read is at half
                          # the level. Twice the level went to 0.02 V pk with a 0.01 V pk
                          # limit (review OD15-1)
OPT_PROBE_RS_MAX = 1e3    # the OT11-4 check sees a CH2 setting 10 × the wiring only where the
                          # secondary reads above OPT_H_MAX / 10 = 0.15 of CH1, i.e. |Z| at its
                          # Lp-C peak above 0.18 × Rs: 176 Ω through 1 kΩ (the simulator's 480 Ω
                          # peak was caught up to 2.7 kΩ). Above it a CH2 probe setting above 1×
                          # cannot be checked: 4.7 kΩ with ×10 on a 1:1 lead gave a green fit
                          # with every value 10 × off, so Start refuses it (review OD12-2).
                          # Through less, a secondary below 0.18 × Rs (a shorted turn) is not
                          # checked either: a sweep with CH2 above 1× says so in the Result
                          # box (review OD13-2)
OPT_PICKUP_TOL = 0.02     # a CH2 tip off the secondary, coupled to the generator lead through
OPT_PICKUP_FC = (100.0, 20e3)  # Cc (about a pF), reads H = sCc / (G + s(Cin + Cc)):
OPT_PICKUP_SPAN = 2.0     # H / (1 - H) = a × s τ / (1 + s τ), a first-order high pass with its
                          # corner at the tip's own 1 / 2π R Cin (100 Hz … 20 kHz), real and
                          # flat above it (review OD13-1). A secondary has it only where its
                          # winding resistance (the low end), winding capacitance and leakage
                          # inductance (the top) do not show. The points fit it when their
                          # relative complex misfit is within OPT_PICKUP_TOL and CH2's noise
                          # (OPT_PICKUP_MEDIAN), one of them is at or below 2 × the corner
                          # (the rise is seen) and OPT_LIVE_MIN at 3 × it or above, spanning
                          # OPT_PICKUP_SPAN (the flat part is seen, also in a sweep to 20 kHz
                          # above the 2.2 kHz of a short lead's 70 pF)
OPT_PICKUP_VPK = 60e-6    # judged are the points that carry information: the live ones and
                          # every unclipped one that CH2 reads at this or more at the HS3
                          # input, whatever the percentage bar. Pickup with its flat part at
                          # 1-1.15 × the bar has its rise below it, and judged on the live
                          # points alone it ended Done with a shorted-turn diagnosis (OD18-2)
OPT_CH2_NOISE_VPK = 3e-6  # … each weighted by how well it is read: CH2's noise in a reading
                          # (the sine fit's standard error, see OPT_CH2_MIN_VPK), twice,
                          # together with OPT_PICKUP_TOL, at most OPT_PICKUP_NEAR_TOL
OPT_PICKUP_NEAR_TOL = 0.06  # … and fitted to the live points away from mains: one near mains
                          # or below the bar counts only where it misfits by less than this.
                          # Hum on the floating tip misfits those by 10-100 % (review OD14-1)
OPT_PICKUP_MEDIAN = math.sqrt(math.log(2))  # … judged by the median, which is this × the rms
                          # of such a misfit (0.83): hum of 50-400 mV on the tip leaks 3-100 %
                          # into a few points away from mains too (10-45 Hz, and above 40 kHz,
                          # where the record is 1 ms and hum is not fitted), and those decided
                          # an rms: Done with a shorted-turn diagnosis (review OD19-1)
OPT_PICKUP_CC_MAX = 10e-12  # pickup is through a picofarad or so: the fit's coupling
                          # capacitance, Cc = a / (2π R fc) with R the HS3 input (1 MΩ × the
                          # CH2 probe), at most this, and its corner inside OPT_PICKUP_FC (not
                          # at either end of it). A shorted-turn secondary swept from 100 Hz
                          # fitted a 12 % plateau above a corner at the grid's 100 Hz end
                          # (Cc 220 pF) and was refused as pickup (review OD14-3)
OPT_PICKUP_C_MAX = 500e-12  # … nor is there more capacitance at the tip, 1 / (2π R fc), than
                          # the HS3 input, metres of cable and loose wiring have. Through 5-10
                          # kΩ on a 1:1 lead shorted turns fit with 0.4-1.5 nF
OPT_PICKUP_SERIES_F = 3.0  # a secondary with a shorted turn (Rc ∥ Lm) can fit as well: it is
                          # pickup unless the points show a winding, i.e. a winding resistance,
                          # leakage and winding capacitance improve the fit over Rc ∥ Lm by at
                          # least this F statistic (opt_model.series_f; review OD15-2, OD16-2,
                          # OD17-2, OD17-3). Each point is weighted by its uncertainty: CH2's
                          # noise (weighted alike, a few points at 10-30 Hz with 10 % of noise
                          # gave pickup F 20-100; review OD18-1) and the instrument's own error
OPT_PICKUP_REL = (0.003, 0.01)  # … (each reading's own, and the channels' match, the probe's
OPT_PICKUP_REL_F = 1e3    # compensation, losses and delay at the tip together: REL[1] × f /
OPT_PICKUP_REL_PPD = 3    # hypot(f, REL_F), as these vanish at low frequency; an HS3 with both
                          # channels on one signal reads CH2 / CH1 within 0.04 % and 0.02° to
                          # 300 Hz, +1.0 % above ~12 kHz with 0.29° there). The second is
                          # smooth over frequency: points closer than REL_PPD per decade repeat
                          # it and do not average it, so it grows with the root of the points
                          # per decade and F does not (review OD18-1).
                          # Pickup on random sweeps (3-40 points per decade, 0.1-1 V pk, 1:1
                          # and ×10) is recognised in 98 % or more with that mismatch in either
                          # sign and with twice it, but with a loss tangent of 1 % at the tip
                          # in 90 % (1:1) and 71 % (×10). A winding shows at the low end (its
                          # resistance) and at the top (its leakage): 16 of 4528 random shorted
                          # turns pass for pickup at 0.1-1 V pk. Of the heaviest through ×10
                          # (Rc 12-30 Ω, where leakage and winding capacitance nearly cancel) 2
                          # % do at 0.5-1 V pk and 24 % at 0.1-0.2 V pk, where the low end
                          # drowns in CH2's noise. A ×10 probe's compensation adds to the
                          # mismatch: 3 % too little of it with CH2 1 % low against CH1 (the
                          # recordings show the other sign), and pickup is recognised in 83 %
                          # at 12 points per decade, 59 % at 40 (the second check of OD18-1)
OPT_PICKUP_NARROW = 2.1   # decades: over fewer a heavy shorted turn shows its winding at one
                          # end only, by 1-3 %, and up to 6 % of them (Rc 12-30 Ω) pass for
                          # pickup, more points or not: then the message says to sweep wider
OPT_PICKUP_OWN_C = (300e-12, 45e-12)  # for the message: the capacitance at the tip that the
                          # corner implies, 1 / (2π R fc), is the input's own up to this (a 1:1
                          # lead: the HS3 and its cable; a probe above 1×: 5-40 pF); more is a
                          # tip on floating wiring such as an unhooked load lead
# a value measured in (or out of) Simulate is not used for runs of the other kind (review
# OS11-2 / XC11-2 / OT11-5 / XC11-6, the pattern of the open calibration BIC10-6)
TURNS_SIM_WHY = {
    True: "the Output transformer sweep was measured in Simulate: its turns ratio is not "
          "used for HS3 runs",
    False: "the Output transformer sweep was measured on the HS3: its turns ratio is not "
           "used in Simulate"}
GAIN_SIM_WHY = {
    True: "the Amplifier tab's gain test ran in Simulate: its gain is not used for HS3 runs",
    False: "the Amplifier tab's gain test ran on the HS3: its gain is not used in Simulate"}
MODEL_SIM_WHY = {
    True: "the transformer model was measured in Simulate: not used for HS3 sweeps",
    False: "the transformer model was measured on the HS3: not used in Simulate"}
PROBES = (1, 10, 100)
SCOPE_R = 1e6             # HS3 input resistance
SCOPE_C = 40e-12          # … and capacitance (datasheet); the cable adds to it
BIAS_FS = 97656.25        # 16 bit: 0.67 s records
BIAS_N = 65536
REF_COLOR = "#7f7f7f"
NODE_MAX = 50.0           # |Z at CH2| above 50 × Rs: hardly any current, Zin reads open
MIN_I = 1e-3              # below 1 mA: no cathode current to speak of (not a voltage: the
                          # sense resistor may be 0.1 Ω, where 35 mA is only 3.5 mV)
TRANSFORMER_MAX_VPK = 80.0  # largest HS3 range; the primary of an output transformer carries
                            # n × the generator voltage (the input rating is 200 V pk)
HS3_INPUT_MAX_VPK = 200.0  # HS3 input rating, V pk (DC + AC peak) at the BNC
TRANSFORMER_HEADROOM = 0.9  # keep the primary 10 % below the range edge: an amplitude at
                            # exactly the edge can clip at the resonant frequency (BIC7-1)
TRANSFORMER_CEILING_VPK = min(TRANSFORMER_MAX_VPK, HS3_INPUT_MAX_VPK) * TRANSFORMER_HEADROOM
TRANSFORMER_PROBE_VPK = 0.05  # low-level (turns-ratio) scan of the transformer sweep, V pk
PRIMARY_MAX_VPK = 100.0   # absolute limit on the transformer primary, V pk, whatever the CH2
                          # probe: the HS3 ceiling alone allowed 720 V pk on the bare plate
                          # leads through a ×10 probe, 7.2 kV through ×100 (review BIC9-2).
                          # The turns ratio and the resonance are linear, so a few volts show
                          # them (25 : 1 at the default 0.5 V pk is 12.5 V pk); 100 V pk is
                          # well inside a ×10 probe's and the primary's ratings, and the
                          # generator seen through n² (50 Ω × 625 ≈ 31 kΩ at 25 : 1) then
                          # drives at most ~3 mA into a short. With a ×10 (or ×100) probe on
                          # CH2 this limit, not the HS3 ceiling, sets the level
CH1_GEN_MAX = 1.5         # CH1 × its probe factor above this × the generator amplitude: CH1
                          # is not what it is set to (×10 set, 1× tee on the generator), and
                          # the ratio would understate the primary 10 × (review BIC9-1). The
                          # secondary can only load the generator (CH1 below the set level),
                          # so 1.5 leaves room for the generator's and a probe's tolerance
CH2_MIN_N = 0.5           # Output transformer: a primary below half the generator voltage at
                          # every frequency of the low-level scan is no signal on CH2 (probe tip
                          # or ground clip off the primary). The ceiling and the 100 V pk limit
                          # take the primary voltage from CH2, and a dead CH2's noise made them
                          # 10³–10⁵ V pk (review BIC10-1). An output transformer's primary
                          # carries n ≥ 2 × its secondary; a dead CH2 reads ~0.02 at most
CH2_HUM_HARMONICS = 40    # … but a reading within CH2_HUM_BINS of a mains harmonic up to this
CH2_HUM_BINS = 3.0        # one (2 kHz at 50 Hz) does not vouch for CH2: a floating probe tip
                          # picks up hum, and one sweep point near 50 Hz or 300 Hz made a dead
                          # CH2 look live, and the full level ran (review BIC10-1). Beyond 3
                          # bins an unfitted harmonic leaks at most ~1/(3π) into the sine fit
CH2_FOLLOW_TOL = 0.3      # … and the reading that vouches must follow the generator: re-read
CH2_FOLLOW_DEG = 20.0     # at the scan level, at half of it and at the scan level again, its
CH2_FOLLOW_TRIES = 4      # primary per generator volt must agree within 30 % and the phase of
                          # CH2 / CH1 within 20° (with the scan's too). Pickup does not scale
                          # with the level: ~50 mV of an SMPS / LED-driver tone at a floating
                          # tip near a sweep point above the hum zone read n ≈ 1 and the full
                          # level put ~110 V pk on the primary (fix-verify of BIC10-1). Its
                          # amplitude may still match by chance (a burst-mode SMPS, a tone's
                          # leakage into the next sweep point), but its phase against the
                          # generator is random from capture to capture; a linear transformer's
                          # is the same at every level, at its resonances too (fix-verify of
                          # BIC10-1, 2nd pass). The largest few readings ≥ CH2_MIN_N are tried,
                          # as hum may sit on one
CH2_LOST_FRACTION = 0.25  # a full-level capture below this × the low-level scan's primary per
                          # generator volt at the same frequency: CH2 came off the primary
CH2_DEAD_FRACTION = 1e-3  # Push-pull balance / Input impedance: CH2 below 1e-3 × CH1 (−60 dB)
CH2_DEAD_VPK = 1e-3       # … and below 1 mV at the HS3 input is noise, crosstalk or pickup:
                          # no signal at CH2 (review BIC10-5). A weak but live phase-splitter
                          # half (−40 dB) is far above it
INPUT_IMP_MAX_VPK = 0.5   # Input impedance is a small-signal check with the amplifier on
                          # and driven at its input: Start refuses a higher level (BIC6-5)
BALANCE_MAX_VPK = 0.5     # Push-pull balance also drives a live amplifier's input (BIC7-5)
ZERO_DC_FRACTION = 0.1    # a bias reading whose |DC| is at least this share of its range is
                          # across a resistor (a shorted tip reads a few mV): the zero is
                          # captured on the range of the last such reading and its
                          # neighbours (review BIC8-4)
NO_CH1 = "No signal on CH1: check the generator → CH1 wiring"
DEFAULTS = {               # per sweep mode: start, stop, generator V pk, CH1 / CH2 probe
    1: ("20", "100k", 0.1, 10, 10),   # push-pull balance: 1:10 probes rated for B+
    2: ("20", "100k", 0.2, 1, 1),
    3: ("20", "200k", 0.5, 1, 10),    # output transformer: ×10 probe on the primary (CH2)
    OPTM: ("10", "200k", 0.5, 1, 1),  # output transformer model: both on the secondary side
}
DEFAULT_PPD = {OPTM: 12}   # points per decade on entering a mode (others 6): the model's
                           # peak and dip need the finer steps
# probe defaults applied exactly while the user has not chosen probes (BIC7-2)
DEFAULT_PROBES = {0: (1, 1), DRIVE: (1, 1)}
DEFAULT_PROBES.update({m: (v[3], v[4]) for m, v in DEFAULTS.items()})


def mode_max_vpk(mode):
    """Small-signal generator cap of a sweep mode (inf = none): modes 1 and 2 drive a
    live amplifier's input (review BIC6-5, BIC7-5)."""
    if mode == 1:
        return BALANCE_MAX_VPK
    if mode == 2:
        return INPUT_IMP_MAX_VPK
    if mode == OPTM:
        return OPT_MODEL_MAX_VPK
    return math.inf


# the unit is chosen from the value as it is printed, rounded to three digits: 0.9998 V read
# '1e+03 mV' (review OD19-3)
def fmt_a(i):
    if abs(i) >= 0.9995:
        return f"{i:.3g} A"
    return f"{i * 1e3:.3g} mA" if abs(i) >= 0.9995e-3 else f"{i * 1e6:.3g} µA"


def fmt_v(v):
    return f"{v:.4g} V" if abs(v) >= 0.9995 else f"{v * 1e3:.3g} mV"


def fmt_uv(v):
    """v in µV without the unit, also from 1 mV up: '2041', not '2.04e+03'."""
    return f"{v * 1e6:.0f}" if abs(v) >= 0.9995e-3 else f"{v * 1e6:.3g}"


# --------------------------------------------------------------------------- #
# Maths
# --------------------------------------------------------------------------- #
def balance(H):
    """(ratio dB, phase error from 180° in degrees, imbalance %) of H = CH2 / CH1."""
    H = complex(H)
    return (20 * math.log10(max(abs(H), 1e-12)), math.degrees(cmath.phase(-H)),
            (abs(H) - 1) * 100)


def scope_admittance(f, c_in, open_cal=None, probe=1.0, cal_probe=1.0):
    """Admittance of what loads the amplifier input besides itself: the HS3 input (1 MΩ ∥
    c_in), or the measured open calibration [(f, Y)] interpolated in log f. Outside the
    calibrated frequencies it is extended as the R ∥ C of the nearest end (its G, and its C
    = Im Y / 2πf): np.interp held Im Y constant there, but the HS3 and its cable are a
    capacitance - at 10 × the last calibrated frequency the correction was 10 × too small
    and |Zin| read 43 % low (review BAL-R1). See open_cal_covers().

    probe is the CH2 probe attenuation in use: a ×10 probe puts 10 MΩ and a tenth of the
    capacitance at its tip, so the HS3's own load is divided by it (review BAL4-5).
    cal_probe is the probe the open calibration was measured with; its tip admittance is
    scaled from that probe to the one in use."""
    if open_cal:
        pts = sorted(open_cal, key=lambda p: p[0])
        fs = np.log10([p[0] for p in pts])
        ys = [p[1] for p in pts]
        if not pts[0][0] <= f <= pts[-1][0]:
            f_end, y_end = pts[0] if f < pts[0][0] else pts[-1]
            y = complex(y_end.real, y_end.imag * f / f_end)
        else:
            lf = math.log10(f)
            y = complex(float(np.interp(lf, fs, [v.real for v in ys])),
                        float(np.interp(lf, fs, [v.imag for v in ys])))
        return y * (cal_probe / probe)
    return (1 / SCOPE_R + 2j * math.pi * f * c_in) / probe


def cal_probe_note(cal_probe, probe):
    """Why an open calibration made with another CH2 probe setting is only approximate: the
    resistance scales with the factor, but the tip of a x10 probe has 10 to 20 pF, not a
    tenth of a 1:1 lead's 100 to 150 pF: |Z| up to 25 % off near 100 kHz (review OD23-3)."""
    if math.isclose(cal_probe, probe):
        return ""
    return (f"the open calibration was made with a ×{cal_probe:g} probe setting, this is "
            f"×{probe:g}: the capacitance of CH2 is only approximate (|Z| can be up to about "
            "25 % off at high frequencies). Do Measure open again with this probe")


def open_cal_covers(f, open_cal):
    """f is within the frequencies of the open calibration (2 % margin, as interp_complex).
    Outside, scope_admittance() extends it with a model, and the point is marked."""
    if not open_cal:
        return True
    fr = [p[0] for p in open_cal]
    return min(fr) * 0.98 <= f <= max(fr) * 1.02


def input_impedance(H, rs, y_scope):
    """Amplifier input impedance from H = V2 / V1 and Rs, the scope's admittance removed.
    None ("open") when the rest is too small to tell (above ~100 MΩ) or hardly any current
    flows (the node more than 50 × Rs: no series resistor, or nothing connected)."""
    zn = node_impedance(H, rs)
    if zn is None or zn == 0:
        return zn
    if abs(zn) > NODE_MAX * rs:
        return None
    y = 1 / zn - y_scope
    if abs(y) < 1e-8:
        return None
    return 1 / y


def ch2_advice(probe2):
    """How to bring the primary down: a ×10 probe is only advised when CH2 does not
    already have one (review BIC8-7). A ×100 probe is not advised: through ×10 the HS3
    already reads up to 720 V on the primary, far above PRIMARY_MAX_VPK (review BIC9-2)."""
    if probe2 < 10:
        return "lower the generator amplitude, or use a ×10 probe on CH2."
    return "lower the generator amplitude."


def _round_down(x):
    """x rounded down to 3 significant digits: an advised level that is itself accepted."""
    if not (x > 0 and math.isfinite(x)):
        return 0.0
    e = 10.0 ** (math.floor(math.log10(x)) - 2)
    return math.floor(x / e * (1 + 1e-12)) * e


def primary_check(k, amplitude, probe2, head="The primary"):
    """Output transformer: why `amplitude` V pk from the generator is too much, or None.
    k is the primary voltage per generator volt. Checked against the ceiling at the HS3
    input (review BIC7-1) and the absolute limit on the primary (review BIC9-2)."""
    v_primary = k * amplitude
    v_hs3 = v_primary / probe2
    over_hs3 = v_hs3 > TRANSFORMER_CEILING_VPK + 1e-9
    over_primary = v_primary > PRIMARY_MAX_VPK + 1e-9
    if not (over_hs3 or over_primary):
        return None
    why = []
    if over_hs3:
        why.append(f"above the safe ceiling {TRANSFORMER_CEILING_VPK:g} V at the HS3 input "
                   f"(keeping headroom below the HS3's {TRANSFORMER_MAX_VPK:g} V range, "
                   f"{HS3_INPUT_MAX_VPK:g} V input rating)")
    if over_primary:
        why.append(f"above the {PRIMARY_MAX_VPK:g} V pk limit on the primary (a turns "
                   "ratio and its resonance need only a few volts)")
    safe = min(TRANSFORMER_CEILING_VPK * probe2, PRIMARY_MAX_VPK) / k
    # a bigger CH2 probe does not help once the primary itself is over its limit
    advice = (f"lower the generator amplitude to {_round_down(safe):.3g} V pk or less."
              if over_primary else ch2_advice(probe2))
    return (f"{head} would carry {k:.3g} × {amplitude:g} V pk = {v_primary:.3g} V pk at "
            f"CH2 ({probe2:g}× probe: {v_hs3:.3g} V at the HS3 input). That is "
            + ", and ".join(why) + ": " + advice)


def point_dead(r):
    """A measure_point result without a usable CH1 signal: dead_ch1 or a non-finite
    ratio (review BIC8-1, BIC8-3)."""
    if r.get("dead_ch1"):
        return True
    try:
        return not cmath.isfinite(h_from_point(r))
    except (OverflowError, ValueError, TypeError):
        return True


def ch2_dead(v1, v2):
    """CH2 at noise level in Push-pull balance and Input impedance: its fundamental below
    CH2_DEAD_FRACTION × CH1's and below CH2_DEAD_VPK, both at the HS3 inputs (V pk, probe
    factors not applied). A dead CH2 read as balance −89 dB / −100 % or Zin ≈ 1 Ω, 'Done'
    (review BIC10-5); a weak but live channel is above either limit."""
    return abs(v2) < min(CH2_DEAD_VPK, CH2_DEAD_FRACTION * abs(v1))


def opt_h_min(rs):
    """Output transformer model: the |CH2 / CH1| a live secondary reads at least at some
    frequencies through the series resistor rs: OPT_DEAD_H up to OPT_DEAD_RS, then |Z| ≥ 1 Ω
    (review OD12-1). CH2's own floor applies as well (opt_live)."""
    if not rs or not math.isfinite(rs) or rs <= OPT_DEAD_RS:
        return OPT_DEAD_H
    return OPT_DEAD_H * OPT_DEAD_RS / rs


def opt_live(h, k, v2, rs):
    """One Output transformer model point reads a signal on CH2: |H| (probe factors applied,
    k = CH2 / CH1 probe) at least opt_h_min(rs), and CH2 at the HS3 input (v2, V pk) above
    its own floor, CH2_DEAD_FRACTION of CH1 and OPT_CH2_MIN_VPK (review OD12-1). Whether it
    is the generator's signal and not hum, the sweep's re-reads tell (_optm_vouch, OD12-3)."""
    return opt_bar(h, k, rs) and v2 >= OPT_CH2_MIN_VPK


def opt_bar(h, k, rs):
    """opt_live without CH2's level floor: |H| at least opt_h_min(rs), and the raw CH2 / CH1
    at the HS3 inputs at least CH2_DEAD_FRACTION. A point that passes this but not opt_live
    is quiet only because CH2 reads below OPT_CH2_MIN_VPK at the HS3 input (review OD13-3)."""
    try:
        h = abs(h)
    except TypeError:
        return False
    if not math.isfinite(h) or not k:
        return False
    return h >= opt_h_min(rs) and h / k >= CH2_DEAD_FRACTION


def opt_dead(live):
    """Output transformer model: a sweep whose points (live flags, opt_live) carry a signal
    on CH2 at fewer than OPT_LIVE_MIN of them is no signal on CH2 (review XC11-6)."""
    live = [bool(x) for x in live if x is not None]
    return bool(live) and sum(live) < min(OPT_LIVE_MIN, len(live))


def opt_follows(h, h2, v_exp, v2, level=1.0):
    """Output transformer model: a re-read (H h2, CH2 v2 V pk at the HS3 input, at level × the
    sweep's level) follows the generator where |h2 / h| is within OPT_FOLLOW_TOL of 1 (a
    linear secondary) or changed with the level, but no more than in proportion (a core whose
    permeability depends on it; review OD19-2), its phase within asin(OPT_FOLLOW_TOL), ~17°,
    and CH2 reads what the level change predicts (v_exp) within the same: CH2's own amplitude
    scales with the level. Hum, whose volts stay, goes the other way, to 1 / level. Near mains
    H is the mean of each capture's ratio, where hum leaking into the sine fit averages down,
    but CH2's amplitude the mean of its sizes: at 143.9 Hz on a dead CH2 the re-read at half
    the level agreed within 25 % while CH2 stayed at 903 µV against 905 µV (review OD17-1)."""
    if not (cmath.isfinite(h2) and h and math.isfinite(v2)) or not v_exp > 0:
        return False
    low, high = min(1 - OPT_FOLLOW_TOL, level), max(1 + OPT_FOLLOW_TOL, level)
    return (low <= abs(h2 / h) <= high and low <= v2 / v_exp <= high
            and abs(cmath.phase(h2 / h)) <= math.asin(OPT_FOLLOW_TOL))


_PICKUP_FC = np.geomspace(OPT_PICKUP_FC[0], OPT_PICKUP_FC[1], 121)


def opt_pickup(f, h, near=None, probe=1.0, v2=None, live=None):
    """Output transformer model: whether the points (frequencies f, H = CH2 / CH1 with the
    probe factors) are capacitive pickup of the generator on a CH2 tip off the secondary
    rather than a secondary (review OD13-1): H / (1 - H) fits a first-order high pass
    a × jf/fc / (1 + jf/fc), a real, fc in OPT_PICKUP_FC, within OPT_PICKUP_TOL and CH2's
    noise (the median of the points: some may carry hum, OD19-1), with a point at or below 2 fc
    (where it reads 90 % of the flat part: the rise is seen, a resistor's flat |Z| is not
    taken) and OPT_LIVE_MIN points from 3 fc up spanning OPT_PICKUP_SPAN, through at most
    OPT_PICKUP_CC_MAX (Cc = a / (2π R fc), R = SCOPE_R × probe, the CH2 probe factor) with at
    most OPT_PICKUP_C_MAX (1 / (2π R fc)) at the tip, the best fc not at either end of
    OPT_PICKUP_FC (OD14-3).
    v2: CH2 at the HS3 input, V pk (None: noise-free). live: the points above the
    percentage bar (None: all). The live points away from mains always count (all points
    away from mains where fewer than OPT_LIVE_MIN are live); those near mains (near, a flag
    per point, False where not given) and below the bar only where they fit within
    OPT_PICKUP_NEAR_TOL: a few mV of hum on the floating tip misfit them by 10-100 %
    (review OD14-1, OD18-2). One left out costs as much as one that misfits by that when
    the corner is chosen.
    A shorted turn (Rc ∥ Lm) or a load of a few ohms has the same shape: it is pickup unless
    the points show a winding (opt_model.series_f at least OPT_PICKUP_SERIES_F, each point
    weighted by its uncertainty: CH2's noise and the instrument's error, which more points per
    decade do not average; review OD15-2, OD18-1).
    Returns dict(fc, h (the flat |H|), cc, f_lo, f_hi (the flat part), rms (its misfit),
    tip_c (the capacitance at the tip where above the input's own, OPT_PICKUP_OWN_C, else
    None), series_f) or None."""
    f = np.asarray(f, float)
    h = np.asarray(h, complex)
    far = np.ones(len(f), bool) if near is None else ~np.asarray(near, bool)
    live = np.ones(len(f), bool) if live is None else np.asarray(live, bool)
    noise = (np.zeros(len(f)) if v2 is None
             else OPT_CH2_NOISE_VPK / np.maximum(np.asarray(v2, float), 1e-12))
    ok = np.isfinite(f) & np.isfinite(h) & (np.abs(h) > 0) & (np.abs(1 - h) > 1e-9)
    f, h, far, live, noise = (x[ok] for x in (f, h, far, live, noise))
    sure = far & live if (far & live).sum() >= OPT_LIVE_MIN else far
    if len(f) < OPT_LIVE_MIN + 1 or sure.sum() < OPT_LIVE_MIN:
        return None
    q = h / (1 - h)
    qt = q / np.abs(q)                                  # relative misfit
    # what a point may misfit by: the tolerance and twice the noise (its real and its
    # imaginary part)
    may = np.minimum(np.hypot(OPT_PICKUP_TOL, 2 * math.sqrt(2) * noise), OPT_PICKUP_NEAR_TOL)
    s = 1j * f[None, :] / _PICKUP_FC[:, None]
    gt = s / (1 + s) / np.abs(q)
    num = (np.conj(gt) * qt).real / may ** 2
    den = np.abs(gt) ** 2 / may ** 2
    use = np.broadcast_to(sure, gt.shape)
    for _ in range(4):
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.sum(use * num, axis=1) / np.sum(use * den, axis=1)
        r = np.abs(qt - a[:, None] * gt)
        use = sure | (r <= OPT_PICKUP_NEAR_TOL)
    cost = np.sum(np.where(use, r, OPT_PICKUP_NEAR_TOL) ** 2 / may ** 2, axis=1)
    cost[~np.isfinite(cost) | ~(a > 0) | (use.sum(axis=1) < OPT_LIVE_MIN + 1)] = np.inf
    i = int(np.argmin(cost))
    use, r = use[i], r[i]
    if not (0 < i < len(_PICKUP_FC) - 1 and math.isfinite(cost[i])
            and np.median((r / may)[use]) <= OPT_PICKUP_MEDIAN):
        return None
    fc = float(_PICKUP_FC[i])
    c_tip = 1.0 / (2 * math.pi * SCOPE_R * (probe or 1.0) * fc)
    cc = float(a[i]) * c_tip                            # a = Cc / Cin
    top = use & (f >= 3 * fc)
    flat = f[top]
    if not (cc <= OPT_PICKUP_CC_MAX and c_tip <= OPT_PICKUP_C_MAX
            and np.any(f[use] <= 2 * fc) and len(flat) >= OPT_LIVE_MIN
            and flat.max() >= OPT_PICKUP_SPAN * flat.min()):
        return None
    told = use | far                                    # not the hum near mains
    ft = f[told]
    ppd = (len(ft) - 1) / math.log10(ft.max() / ft.min())
    own, smooth = OPT_PICKUP_REL
    rel = np.hypot(own, smooth * ft / np.hypot(ft, OPT_PICKUP_REL_F)
                   * math.sqrt(max(1.0, ppd / OPT_PICKUP_REL_PPD)))
    try:
        sf = opt_model.series_f(ft, q[told], np.hypot(rel, noise[told]))
    except (ValueError, np.linalg.LinAlgError):
        sf = 0.0                                        # too few points to show a winding
    if sf >= OPT_PICKUP_SERIES_F:
        return None
    return dict(fc=fc, h=float(a[i] / (1 + a[i])), cc=cc, f_lo=float(flat.min()),
                f_hi=float(flat.max()), rms=float(np.median(r[top]) / OPT_PICKUP_MEDIAN),
                tip_c=c_tip if c_tip > OPT_PICKUP_OWN_C[(probe or 1.0) > 1.0] else None,
                series_f=sf)


def near_mains(f, record_s, mains):
    """f lies within CH2_HUM_BINS (of a record of record_s seconds) of a mains harmonic up
    to CH2_HUM_HARMONICS: mains pickup can pass for a signal there (review BIC10-1)."""
    if not mains or not record_s or record_s <= 0:
        return False
    k = min(max(int(round(f / mains)), 1), CH2_HUM_HARMONICS)
    return abs(k * mains - f) * record_s < CH2_HUM_BINS


def ch2_live_n(n_low, near):
    """The primary per generator volt that vouches for a live CH2 in the low-level scan: the
    largest reading away from mains hum, or the median when every frequency is near hum.
    A single reading must not vouch: hum near one sweep point made a dead CH2 look live
    (review BIC10-1). A valid transformer reads ≥ 0.5 over its whole passband."""
    clean = [n for n, h in zip(n_low, near) if not h]
    if clean:
        return max(clean)
    return float(np.median(n_low)) if n_low else 0.0


def no_ch2_advice(mode, calibrating=False, resolution=16):
    """What to check when CH2 shows no signal in Push-pull balance or Input impedance."""
    if mode == 1:
        # one step of 12 bit on the range that holds the plate's DC is 20 mV: a weak half
        # does not show at all there (SH25-1)
        return ("check the CH2 probe and its ground clip, or that half of the phase splitter "
                "has no signal" + ("" if resolution >= 16 else
                                   f" (or one too small for {resolution} bit beside the DC "
                                   "voltage: choose 16 bit)"))
    if calibrating:
        return "check the CH2 probe and its ground, at the far end of the series resistor"
    return "check the CH2 probe and its ground (or the amplifier input is a short)"


def freq_span(freqs):
    """'N frequencies (a … b)' for a status line."""
    n = len(freqs)
    return (f"{n} frequenc{'y' if n == 1 else 'ies'} "
            f"({fmt_freq(min(freqs))} … {fmt_freq(max(freqs))})")


def finite(v):
    return v is not None and cmath.isfinite(complex(v))


def r_parallel_c(z, f):
    """Equivalent R ∥ C of an impedance at f: (R Ω, C F)."""
    y = 1 / z
    r = 1 / y.real if y.real > 0 else float("inf")
    return r, y.imag / (2 * math.pi * f)


def interp_complex(points, f, key):
    """Interpolated complex value at f from the measured (unclipped) points."""
    pts = sorted((p["freq"], p[key]) for p in points
                 if finite(p.get(key)) and not p.get("clip"))     # no NaN (BIC8-3)
    if len(pts) < 2 or not pts[0][0] * 0.98 <= f <= pts[-1][0] * 1.02:
        return None
    lf = np.log10([p[0] for p in pts])
    v = [complex(p[1]) for p in pts]
    x = math.log10(f)
    return complex(float(np.interp(x, lf, [a.real for a in v])),
                   float(np.interp(x, lf, [a.imag for a in v])))


def bias_reading(x, fs, mains, r_ohm):
    """DC, current and ripple of one cathode-resistor channel."""
    x = np.asarray(x, float)
    t = np.arange(len(x)) / fs
    cols = [np.ones(len(x))]
    for k in (1, 2, 3):                              # mains, its double (rectifier), triple
        w = 2 * np.pi * k * mains * t
        cols += [np.cos(w), np.sin(w)]
    c, *_ = np.linalg.lstsq(np.column_stack(cols), x, rcond=None)
    dc = float(c[0])
    r1, r2 = (math.hypot(c[2 * k - 1], c[2 * k]) / math.sqrt(2) for k in (1, 2))
    return dict(dc=dc, i=dc / r_ohm if r_ohm else None, ripple1=r1, ripple2=r2,
                ripple=float(np.std(x)))


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
class BalanceHS3(bode_hs3.HS3):
    """DC coupled in every mode (review SH25-1)."""


SIM_SPLIT_DC = (212.0, 88.0)          # V at the two phase-splitter outputs


class SimBalance(bode_hs3.Simulated):
    """Simulated: a phase splitter 4 % unbalanced with a little phase error rising at high
    frequencies; an input of 100 kΩ ∥ 120 pF; a 25 : 1 output transformer with its primary
    resonance at 45 kHz. The probe factors are applied as on the real instrument."""

    def __init__(self, cfg):
        super().__init__(noise=0.2e-3, resolution=cfg.resolution)
        self.cfg = cfg
        if cfg.mode == 1:               # the splitter's plate and cathode (1:1: a transformer)
            self.dc = tuple(v / k if k >= 9 else 0.0
                            for v, k in zip(SIM_SPLIT_DC, (cfg.probe1, cfg.probe2)))

    def acquire(self, *a, **k):
        # the HS3's noise goes with its range: about half a step of 16 bit
        self.noise = max(0.2e-3, 1.5e-5 * max(self.rng_v))
        return super().acquire(*a, **k)

    def transfer_h(self, f):
        c = self.cfg
        s = 1j * f
        if c.mode == 1:
            h = -1.04 * cmath.exp(-2j * math.pi * f * 0.25e-6) * (1 + 2 / s) / (1 + 2.4 / s)
        elif c.mode == 2:
            # as scope_admittance(): a tenth of it at the tip of a x10 probe (review OD23-4)
            y_scope = (1 / SCOPE_R + 2j * math.pi * f * 100e-12) / c.probe2
            y = y_scope if c.calibrating else y_scope + 1 / 100e3 + 2j * math.pi * f * 120e-12
            zn = 1 / y
            h = zn / (c.rs + zn)
        elif c.mode == OPTM:
            y_scope = (1 / SCOPE_R + 2j * math.pi * f * 100e-12) / c.probe2
            zn = 1 / (1 / complex(opt_model.z_secondary(f, opt_model.SIM)) + y_scope)
            h = zn / (c.rs + zn)
        else:
            u = f / 45e3
            h = 25.0 / (1 - u * u + 1j * u / 2.5) * (s / 4) / (1 + s / 4)
        return h * c.probe1 / c.probe2


class SimBias(SimStep):
    """Two output tubes on 10 Ω sense resistors: 35.2 and 38.1 mA, with 100 Hz ripple."""

    def _channel(self, ch, fs, n, t0):
        t = t0 + np.arange(n) / fs
        mains = self.cfg.mains
        dc = (0.352, 0.381)[ch] * (1 + 0.003 * math.sin(time.time() / 7))
        return (dc + (2.0e-3, 3.1e-3)[ch] * np.sin(2 * np.pi * 2 * mains * t)
                + 0.3e-3 * np.sin(2 * np.pi * mains * t)) / self.cfg.probes[ch]


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #
class BiasWorker(StepWorker):
    reading = Signal(dict)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.zero_pending = threading.Event()     # freeze the range for the zero capture

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            dev = SimBias(c) if c.simulate else StepHS3(probe=False)   # own probe setting
            no_test_signal(dev)                         # read with no signal (review R24-11)
            dev.should_stop = self._stopping
            dev.set_resolution(16)
            rng = [dev.set_range(ch, 8) for ch in (0, 1)]
            dc_rng = [None, None]       # range of the last reading with real DC (BIC8-4)
            have_reading = False
            self.status.emit("Reading… (Stop to end)")
            while not self._stop:
                # a zero requested before any normal reading is deferred until one has
                # established the range: storing it on the initial 8 V range would never
                # apply to the 0.8 / 2 V reading range (review BIC6-6)
                zero = self.zero_pending.is_set() and have_reading
                if zero:
                    self.zero_pending.clear()
                # a zero is taken on the range the readings use: autoranging a shorted
                # probe would drop to the smallest range, whose offset is not the one for
                # the 0.8 / 2 V range of the real reading (review BAL4-7). In the documented
                # workflow the tips are already shorted before Zero is clicked, so the
                # readings have autoranged down. The zero is captured on the range of the
                # last reading across the resistor and on its two neighbours: with the
                # autorange hysteresis the same DC settles on one of two adjacent ranges,
                # depending on the direction it came from (review BIC8-4)
                if zero:
                    zeros = {ch: {} for ch in c.channels}
                    out = None
                    for step in (0, -1, 1):
                        if self._stop:
                            break
                        for ch in (0, 1):
                            rs = dev.ranges(ch)
                            base = dc_rng[ch] if dc_rng[ch] is not None else rng[ch]
                            i = min(range(len(rs)), key=lambda j: abs(rs[j] - base))
                            want = rs[min(max(i + step, 0), len(rs) - 1)]
                            if want != rng[ch]:
                                rng[ch] = dev.set_range(ch, want)
                        if step and all(rng[ch] * c.probes[ch] in zeros[ch]
                                        for ch in c.channels):
                            continue                # clamped at the end of the ranges
                        fs, xs, clip = self._capture(dev, BIAS_FS, BIAS_N, rng,
                                                     autorange=False)
                        chans = self._bias_chans(xs, fs, clip, rng)
                        for ch, d in chans.items():
                            zeros[ch][d["range"]] = d["dc"]
                        if out is None:
                            out = chans
                    if out is None:
                        break
                    for ch, d in out.items():
                        d["zeros"] = zeros[ch]
                else:
                    fs, xs, clip = self._capture(dev, BIAS_FS, BIAS_N, rng)
                    for ch in (0, 1):
                        if abs(float(np.mean(xs[ch]))) >= ZERO_DC_FRACTION * rng[ch]:
                            dc_rng[ch] = rng[ch]
                    out = self._bias_chans(xs, fs, clip, rng)
                # how it was read: a zero applies only to readings taken the same way
                # (review BIC9-6)
                self.reading.emit(dict(run=c.run, t=time.time(), chans=out, zero=zero,
                                       simulate=bool(c.simulate), probes=list(c.probes)))
                if not zero:
                    have_reading = True
                if c.simulate:
                    wait(0.3, self._stopping)
            self.status.emit("Stopped")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()

    def _bias_chans(self, xs, fs, clip, rng):
        c = self.cfg
        out = {}
        for ch in c.channels:
            x = xs[ch] * c.probes[ch]
            r = bias_reading(x, fs, c.mains, c.r_ohm[ch])
            r.update(clip=clip[ch], range=rng[ch] * c.probes[ch])
            out[ch] = r
        return out


class SweepWorker(QThread):
    point = Signal(dict)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._new_amp = None
        self._restart_point = False
        self._mode3_ceiling = None      # largest full level from the low-level scan
        self._n_low = []                # its primary per generator volt, per frequency
        self._ph_low = []               # … and the phase of CH2 / CH1 there, rad (BIC10-1)
        self._near_low = []             # … and whether it lay close to mains hum (BIC10-1)
        self._n_typ = 0.0               # the scan's typical (median) reading away from hum
        self._low_restart = False
        # the Amplifier tab's generator limit in force (set_gen_limit; review OD15-1)
        lim = getattr(cfg, "gen_limit", None)
        self._gen_limit = math.inf if lim is None else float(lim)
        self._gen_set = None            # OPTM re-read: the level the generator is at

    def stop(self):
        self._stop = True

    def _gen_max(self):
        """Largest generator level allowed now: the mode's cap and the Amplifier tab's
        generator limit (review OD15-1)."""
        return min(mode_max_vpk(self.cfg.mode), self._gen_limit)

    def _cap(self, amplitude):
        """Largest level for the sweep's mode: modes 1 and 2 are small-signal checks
        (review BIC6-5, BIC7-5); mode 3 also stays under the ceiling set from the
        low-level transformer scan (review BIC7-1). Never above the generator limit
        (review OD15-1)."""
        amplitude = float(amplitude)
        amplitude = min(amplitude, self._gen_max())
        if self.cfg.mode == 3 and self._mode3_ceiling is not None:
            amplitude = min(amplitude, self._mode3_ceiling)
        return amplitude

    def set_amplitude(self, amplitude):
        """Generator limit changed while the sweep runs (Amplifier tab): adopted at once
        in waits and captures, and the point in hand is re-measured at the new level
        (review BOD4-2, BIC7-3)."""
        self._new_amp = self._cap(amplitude)

    def set_gen_limit(self, limit):
        """The Amplifier tab's generator limit, changed while the sweep runs: no level the
        sweep sets goes above it, the OPTM re-read at twice the level included (review
        OD15-1). A limit below the level lowers it, as set_amplitude."""
        self._gen_limit = float(limit)
        pending = self._new_amp
        level = self.cfg.amplitude if pending is None else pending
        if level > self._gen_limit:
            self._new_amp = self._cap(level)

    def _take_pending(self):
        """Move a pending amplitude into cfg (capped); True when cfg.amplitude changed."""
        a = self._new_amp
        if a is None:
            return False
        a = self._cap(a)
        if a != self.cfg.amplitude:
            self.cfg.amplitude = a
            return True
        return False

    def _adopt_amp(self, dev=None):
        """Apply a pending amplitude to cfg and the running generator now."""
        if not self._take_pending():
            return False
        if dev is not None:
            dev.set_amplitude(self.cfg.amplitude)
        return True

    def _abort_check(self, dev):
        """should_stop for wait() and measure_point: stop on request, or abort the point
        when the amplitude changed (the loop redoes it at the new level, as the Bode
        tab's _abort_check)."""
        if self._stop:
            return True
        if self._adopt_amp(dev):
            self._restart_point = True
            return True
        if self._gen_set is not None and self._gen_set > self._gen_max():
            # an OPTM re-read above the level, and the limit fell below it (OD15-1)
            self._restart_point = True
            return True
        return False

    def _low_level_sweep(self, dev, c, rng, start_amp, probe_amp):
        """Sweep every frequency once at the low probe level and return the largest primary
        voltage per generator volt. The primary at the full level carries that × amplitude
        at every frequency, so a resonance anywhere in the sweep is included in the cap
        (review BIC7-1). A clipped capture at the low level is fatal, and so is a CH1
        reading above the generator's level (wrong CH1 probe setting, review BIC9-1)."""
        low_amp = start_amp
        self._low_restart = False
        prng = list(rng)
        n_max = 0.0
        self._n_low = []
        self._ph_low = []
        near = self._near_low = []      # per frequency: close to mains hum (BIC10-1)

        def check():
            nonlocal low_amp
            if self._stop:
                return True
            if self._take_pending():
                desired = min(c.amplitude, probe_amp)
                if desired != low_amp:
                    low_amp = desired
                    dev.set_amplitude(low_amp)
                    self._low_restart = True
                    return True
            return False

        dev.should_stop = check
        try:
            for f in c.freqs:
                while True:
                    if self._stop:
                        raise Aborted
                    self._low_restart = False
                    self._take_pending()
                    desired = min(c.amplitude, probe_amp)
                    if desired != low_amp:
                        low_amp = desired
                        dev.set_amplitude(low_amp)
                    f_act = dev.set_frequency(f)
                    try:
                        wait(0.03 if c.simulate else 0.05 + 5.0 / f_act, check)
                        r = bode_hs3.measure_point(dev, f_act, c, prng)
                    except Aborted:
                        if self._stop or not self._low_restart:
                            raise
                        continue
                    if self._take_pending():
                        desired = min(c.amplitude, probe_amp)
                        if desired != low_amp:
                            low_amp = desired
                            dev.set_amplitude(low_amp)
                            continue
                    if r["clip_ch1"] or r["clip_ch2"]:
                        raise RuntimeError(
                            f"The primary clipped while measuring the turns ratio at the "
                            f"low level ({low_amp:g} V pk, {f_act:.4g} Hz): "
                            + ch2_advice(c.probe2))
                    # a dead CH1 gives a NaN ratio: max(n_max, nan) kept 0 and the
                    # ceiling became infinite (review BIC8-1). Fatal, before full drive.
                    if point_dead(r):
                        raise RuntimeError(
                            f"{NO_CH1} (at {f_act:.4g} Hz, while measuring the turns "
                            "ratio at the low level). Nothing was driven at the full level.")
                    # CH1 sits on the generator: read through its probe factor it cannot be
                    # above the generator's level. A ×10 setting on a 1× tee (kept from
                    # Push-pull balance) made the ratio, and with it the protection, 10 ×
                    # too lax: 206 V pk at the HS3 input (review BIC9-1)
                    v1_tip = r["vin_pk"] * c.probe1
                    if v1_tip > CH1_GEN_MAX * low_amp:
                        raise RuntimeError(
                            f"CH1 reads {v1_tip:.3g} V pk with its {c.probe1:g}× probe "
                            f"setting, but the generator gives only {low_amp:g} V pk (at "
                            f"{f_act:.4g} Hz): the CH1 probe setting does not match. CH1 "
                            "sits on the generator (the secondary): for a direct "
                            "connection set the CH1 probe to 1×. Nothing was driven at the "
                            "full level.")
                    # the primary per generator volt from the raw CH2 reading does not
                    # depend on the CH1 probe setting (review BIC9-1); the ratio CH2 / CH1
                    # is kept as well: it is the larger one when the secondary loads the
                    # generator (CH1 below the set level)
                    n_f = max(abs(h_from_point(r)) * c.probe2 / c.probe1,
                              r["vout_pk"] * c.probe2 / low_amp)
                    self._n_low.append(n_f)
                    self._ph_low.append(cmath.phase(h_from_point(r)))
                    fs_r = r.get("fs")
                    near.append(near_mains(f_act, c.record_length / fs_r if fs_r
                                           else c.periods / f_act, c.mains))
                    n_max = max(n_max, n_f)
                    break
            # both limits take the primary voltage from CH2: with no signal there (probe tip
            # or ground clip off) its noise gave n ~1e-5 and a ceiling of 10³–10⁵ V pk, and
            # the full level ran unchecked, e.g. 25 × 8 = 200 V pk on the plate leads (review
            # BIC10-1). Fatal before full drive: the primary voltage is not known. Readings
            # close to mains hum do not vouch for CH2: one point near 50 Hz made a floating
            # probe look live
            n_live = ch2_live_n(self._n_low, near)
            clean = [n for n, h in zip(self._n_low, near) if not h] or self._n_low
            self._n_typ = float(np.median(clean)) if clean else 0.0
            if n_live < CH2_MIN_N:
                reads = (f"at most {n_live:.2g} × the generator voltage away from mains hum"
                         if not all(near) else
                         f"{n_live:.2g} × the generator voltage at half of its frequencies "
                         "or more (all of them close to mains hum)")
                raise RuntimeError(
                    f"No signal on CH2 (the primary): in the low-level scan ({low_amp:g} V "
                    f"pk) CH2 reads {reads}, where the "
                    "primary of an output transformer carries several times the secondary's. "
                    "Readings close to mains hum or its harmonics do not count: a floating "
                    "probe tip picks up hum. Check the CH2 probe tip and its ground clip on "
                    "the primary (and the CH2 probe setting); the limits on the primary are "
                    "taken from CH2. Nothing was driven at the full level.")
            # … and a reading that vouches must be a response to the generator, in size and
            # phase: pickup near a sweep point (an SMPS tone) passed for the primary, also
            # when its size matched the level by chance (fix-verify of BIC10-1)
            self._ch2_follows(dev, c, prng, near, lambda: low_amp, check)
        finally:
            for ch in (0, 1):
                dev.set_range(ch, rng[ch])
        return n_max

    def _ch2_follows(self, dev, c, prng, near, level, check):
        """Re-read the largest readings of the low-level scan (≥ CH2_MIN_N, away from hum
        unless every point is near it) at the scan level, at half of it and at the scan
        level again, never above: the primary per generator volt must agree within
        CH2_FOLLOW_TOL and the phase of CH2 / CH1 within CH2_FOLLOW_DEG, at every re-read
        and with the scan. Pickup on a floating tip keeps its volts at half the level, so
        its per-volt reading doubles; and its phase against the generator is random from
        capture to capture, so a reading whose size matched by chance (a burst-mode SMPS,
        the leakage of an off-grid tone into the next sweep point) does not hold its phase
        (fix-verify of BIC10-1). A linear transformer's H has the same size and phase at
        every level, near its resonances too. None agrees: no signal on CH2, refused before
        full drive. level() is the scan's current level."""
        n_low, ph_low = self._n_low, self._ph_low
        idx = [i for i, n in enumerate(n_low) if n >= CH2_MIN_N
               and (not near[i] or all(near))]
        idx.sort(key=lambda i: -n_low[i])
        tried = []
        for i in idx[:CH2_FOLLOW_TRIES]:
            while True:
                if self._stop:
                    raise Aborted
                self._low_restart = False
                amp = level()
                f_act = dev.set_frequency(c.freqs[i])
                levels = (amp, amp / 2.0, amp)
                got, ph = [], []
                try:
                    for a in levels:
                        dev.set_amplitude(a)
                        wait(0.03 if c.simulate else 0.05 + 5.0 / f_act, check)
                        r = bode_hs3.measure_point(dev, f_act, c, prng)
                        if r["clip_ch1"] or r["clip_ch2"] or point_dead(r):
                            got.append(math.nan)
                            ph.append(math.nan)
                        else:
                            h = h_from_point(r)
                            got.append(max(abs(h) * c.probe2 / c.probe1,
                                           r["vout_pk"] * c.probe2 / a))
                            ph.append(cmath.phase(h))
                except Aborted:
                    if self._stop or not self._low_restart:
                        raise
                    continue            # the level changed (Amplifier tab): read again
                if level() != amp:
                    continue
                break
            why = self._follow_fault(got, ph, n_low[i],
                                     ph_low[i] if i < len(ph_low) else math.nan)
            if why is None:
                return
            tried.append((f_act, levels, got, n_low[i], why))
        f_t, levels, got, n_s, why = tried[0]

        def num(v):
            return f"{v:.2g}" if math.isfinite(v) else "nothing"

        reads = (f"CH2 read {num(got[0])}, {num(got[1])} and {num(got[2])} × the generator "
                 f"voltage at {levels[0]:g}, {levels[1]:g} and {levels[2]:g} V pk "
                 f"({n_s:.2g} × in the low-level scan): {why}")
        tail = ("" if not all(math.isfinite(v) for v in got) else
                ": the reading does not follow the generator, so it is pickup (mains, a "
                "switch-mode supply, a lamp driver) on a floating probe tip, not the primary")
        raise RuntimeError(
            f"No signal on CH2 (the primary): at {f_t:.4g} Hz {reads}{tail}"
            + (f" (the same at {len(tried) - 1} more frequenc"
               f"{'y' if len(tried) == 2 else 'ies'})" if len(tried) > 1 else "")
            + ". Check the CH2 probe tip and its ground clip on the primary (and the CH2 "
            "probe setting); the limits on the primary are taken from CH2. Nothing was "
            "driven at the full level.")

    @staticmethod
    def _follow_fault(got, ph, n_scan, ph_scan):
        """Why the re-reads got (primary per generator volt) with phases ph (rad) do not
        vouch for the scan reading n_scan at phase ph_scan, or None when they agree."""
        if not all(math.isfinite(v) for v in got + ph):
            return ("a re-read clipped or showed no CH1 signal, so it is not shown to "
                    "follow the generator")
        vals = got + [n_scan]
        if min(vals) < CH2_MIN_N:
            return (f"below {CH2_MIN_N:g} × at a re-read, where the primary of an output "
                    "transformer carries several times the secondary's")
        if max(got) > (1.0 + CH2_FOLLOW_TOL) * min(got):
            return f"the re-reads differ by more than {CH2_FOLLOW_TOL:.0%}"
        if max(vals) > (1.0 + CH2_FOLLOW_TOL) * min(vals):
            return (f"the re-reads agree, but differ from the scan by more than "
                    f"{CH2_FOLLOW_TOL:.0%}")
        phs = ph + ([ph_scan] if math.isfinite(ph_scan) else [])
        spread = max(abs(math.degrees(cmath.phase(cmath.exp(1j * (a - b)))))
                     for a in phs for b in phs)
        if spread > CH2_FOLLOW_DEG:
            return (f"its size agrees, but its phase against the generator moved by "
                    f"{spread:.0f}° between the readings (a connected primary keeps its "
                    f"phase within {CH2_FOLLOW_DEG:g}°)")
        return None

    def _optm_check(self, r, c, k, f_act, amp=None):
        """Output transformer model: CH1 sits on the generator and the secondary is passive,
        so CH1 × its probe factor is at most the generator level and |CH2 / CH1| at most 1.
        A probe setting that does not match the 1:1 wiring gave a 10 × error, or a model
        blamed on 'a load or a Zobel' (review OT11-4). Fatal; the points measured so far are
        no model (c.invalid). amp: the generator level of the reading (c.amplitude)."""
        amp = c.amplitude if amp is None else amp
        v1_tip = r["vin_pk"] * c.probe1
        if v1_tip > CH1_GEN_MAX * amp:
            c.invalid = ("the CH1 probe setting does not match the wiring: set it to 1× for "
                         "a direct lead and run the sweep again")
            raise RuntimeError(
                f"CH1 reads {v1_tip:.3g} V pk with its {c.probe1:g}× probe setting, but the "
                f"generator gives only {amp:g} V pk (at {f_act:.4g} Hz): the CH1 "
                "probe setting does not match. CH1 sits on the generator: for a direct "
                "connection set the CH1 probe to 1×.")
        h = abs(h_from_point(r)) * k
        if h > OPT_H_MAX:
            c.invalid = ("the probe settings do not match the wiring: for direct leads set "
                         "both to 1× and run the sweep again")
            raise RuntimeError(
                f"CH2 reads {h:.3g} × CH1 at {f_act:.4g} Hz, with probe settings CH1 "
                f"{c.probe1:g}×, CH2 {c.probe2:g}×. Through the series resistor the secondary "
                "reads less than the generator: the probe settings do not match the wiring. "
                "For direct leads set both probes to 1× (a 10× kept from Output transformer "
                "(unpowered)?).")

    def _optm_follow_level(self, c, q):
        """(level, CH2 expected at the HS3 input in V pk) for the re-read of sweep point q,
        level × the current level: half of it, or where CH2 would read below
        OPT_FOLLOW_VPK there twice it (OD14-2), but never above the generator limit or the
        mode's cap (_gen_max): the largest level allowed where that is at least
        OPT_FOLLOW_UP_MIN × the level, otherwise half (review OD15-1). q's CH2 reading is
        scaled from the level it was swept at to the current one."""
        amp = c.amplitude
        v2 = q["v2"] * (amp / q["amp"] if q.get("amp") else 1.0)
        level = OPT_FOLLOW_LEVEL
        if v2 * level < OPT_FOLLOW_VPK and amp > 0:
            up = min(1 / OPT_FOLLOW_LEVEL, self._gen_max() / amp)
            if up >= OPT_FOLLOW_UP_MIN:
                level = up
        return level, v2 * level

    def _optm_reread(self, dev, c, rng, k, f, level=OPT_FOLLOW_LEVEL, q=None):
        """One more reading at sweep frequency f, at level × the current level: (H with the
        probe factors applied, CH2 at the HS3 input in V pk, the level read at, None). Where
        it tells nothing, H is NaN and the last item says why: "clip", or "ch1" (no signal
        on CH1; review OD18-5). Never above the generator limit in force: with the sweep
        point q a level or limit change from the Amplifier tab reads again at the level
        _optm_follow_level picks anew, without it the level is clamped (review OD15-1).
        Stop raises Aborted."""
        try:
            while True:
                if self._stop:
                    raise Aborted
                self._restart_point = False
                self._adopt_amp(dev)
                if q is not None:
                    level = self._optm_follow_level(c, q)[0]
                amp = min(c.amplitude * level, self._gen_max())
                level = amp / c.amplitude if c.amplitude > 0 else level
                self._gen_set = amp
                dev.set_amplitude(amp)
                f_act = dev.set_frequency(f)
                try:
                    wait(0.03 if c.simulate else 0.05 + 5.0 / f_act,
                         lambda: self._abort_check(dev))
                    r = bode_hs3.measure_point(dev, f_act, c, rng)
                except Aborted:
                    if self._stop or not self._restart_point:
                        raise
                    continue
                if self._adopt_amp(dev) or amp > self._gen_max():
                    continue
                clip = r["clip_ch1"] or r["clip_ch2"]
                if clip or point_dead(r):
                    return (complex(math.nan, math.nan), math.nan, level,
                            "clip" if clip else "ch1")
                self._optm_check(r, c, k, f_act, amp)
                return h_from_point(r) * k, abs(r["vout_pk"]), level, None
        finally:
            self._gen_set = None

    def _optm_vouch(self, dev, c, rng, k, pts):
        """Output transformer model, at the end of a complete sweep: CH2 must carry the
        generator's signal at OPT_LIVE_MIN frequencies (all of them on a shorter sweep). A
        point counts when it is live (opt_live: its level against CH2's floor and the series
        resistor) and a re-read at OPT_FOLLOW_LEVEL × the level follows the generator
        (opt_follows): hum or pickup on a floating tip keeps its volts and has a random phase
        against it (review XC11-6, OD12-1, OD12-3). Where CH2 / CH1 changed with the level, as
        on a core whose permeability does, a second re-read must repeat it (OD19-2). The
        points away from mains hum are tried first; a point that would read CH2 below
        OPT_FOLLOW_VPK at half the level is re-read at twice it, and one whose re-read is
        still that close to CH2's noise counts as too little signal, not as hum (OD14-2);
        never above the generator limit (_optm_follow_level, OD15-1). A re-read that turns
        out that weak uses up no try (at most OPT_FOLLOW_TRIES of them away from mains), so
        the points near mains are reached (OD16-3). Fewer live points than needed are
        re-read too, for the message: hum shows as not following (OD15-4), where no point
        followed the generator; where one did, those that did not read hum or noise larger
        than the signal, and the verdict is too little signal (OD16-1).
        Capacitive pickup of the generator follows it as well: its shape tells it, on every
        unclipped point that CH2 reads well (opt_pickup, OD13-1, OD18-2). A re-read without a
        CH1 signal, or clipped, tells nothing about CH2: where the verdict hangs on those,
        they are the reason (OD18-5). Otherwise RuntimeError, with c.invalid."""
        need = min(OPT_LIVE_MIN, len(pts))
        cand = sorted((q for q in pts if q["live"]), key=lambda q: (q["near"], -abs(q["H"])))
        read = [q for q in pts
                if not q["clip"] and (q["live"] or q["v2"] >= OPT_PICKUP_VPK)] if cand else []
        pick = opt_pickup([q["f_act"] for q in read], [q["H"] for q in read],
                          [q["near"] for q in read], c.probe2, [q["v2"] for q in read],
                          [q["live"] for q in read])
        if pick:
            # what tells a shorted turn that reads the same from pickup: a 1:1 lead instead
            # of a divider probe (10 × the coupling capacitance; review OD16-2, OD17-3), or
            # through more than OPT_PROBE_RS_MAX a smaller series resistor (pickup reads the
            # same through any)
            divider = (c.probe2 or 1.0) > 1.0
            how, by = (("with a 1:1 lead", f"the {c.probe2:g}× probe") if divider else
                       ("through a smaller series resistor", opt_model.fmt_r(c.rs))
                       if c.rs > OPT_PROBE_RS_MAX else (None, None))
            louder = divider and c.amplitude < self._gen_max() * (1 - 1e-9)
            within = max(OPT_PICKUP_TOL, pick["rms"])
            swept = [q["f_act"] for q in pts]
            narrow = max(swept) < min(swept) * 10 ** OPT_PICKUP_NARROW
            c.invalid = ("no signal from the secondary on CH2: it reads capacitive pickup of "
                         "the generator (probe tip off the secondary); check its probe tip and "
                         "ground clip on the secondary and run the sweep again"
                         + (f" (on the secondary, {how}: through {by} a shorted turn or a load "
                            "left on can read the same)" if how else "")
                         + (" (on the secondary, over 10 Hz-200 kHz: over a narrower sweep a "
                            "shorted turn can read the same)" if narrow else ""))
            raise RuntimeError(
                f"No signal on CH2 from the secondary: CH2 / CH1 rises up to about "
                f"{opt_model.fmt_f(pick['fc'])} and stays at {pick['h'] * 100:.2g} %, in "
                f"phase with the generator, from {opt_model.fmt_f(pick['f_lo'])} to "
                f"{opt_model.fmt_f(pick['f_hi'])} (within {within * 100:.2g} %): a probe "
                "tip off the secondary picking up the generator through a picofarad or so"
                + (f", with about {pick['tip_c'] * 1e12:.0f} pF to ground at the tip (more "
                   f"than {by if divider else 'a 1:1 lead'}'s own: the tip on floating wiring "
                   "such as an unhooked load lead)" if pick["tip_c"] else "")
                + ". A secondary's impedance falls above its primary-inductance peak and "
                "rises with its leakage inductance; a winding resistance, leakage inductance "
                "and winding capacitance explain no more of it than CH2's noise does and the "
                "instrument's own error can: pickup has none of them. Check the CH2 probe tip "
                "and its ground clip on the secondary."
                + (f" Through {by} a secondary with a shorted turn can read the same, or one "
                   "with a load left on: if the tip is on the secondary, disconnect any load "
                   f"and sweep again {how}"
                   + (f" or at a higher generator level (now {c.amplitude:g} V pk), where its "
                      "winding resistance and leakage stand out of the noise"
                      if louder else "") + "." if how else "")
                + (" Over so narrow a sweep a secondary with a shorted turn can read the same: "
                   "if the tip is on the secondary, sweep 10 Hz-200 kHz."
                   if narrow else ""))
        # (frequency, level re-read at, CH2 re-read, CH2 expected there, whether H agreed)
        # (review OD15-3, OD18-5)
        moved = []
        unread = []                     # (frequency, "ch1" or "clip"): told nothing
        # a re-read near CH2's noise tells nothing: a point that would read below
        # OPT_FOLLOW_VPK at half the level is re-read at twice it (within the mode's cap and
        # the generator limit, OD15-1), and one where even that level gives too little is
        # counted with the quiet ones below, not as hum. 20-45 µV points re-read at 10-22 µV
        # and 'did not follow the generator … mains hum on a floating probe tip' (review
        # OD14-2). What the level gives decides, not what the re-read read: one swept at
        # 56.8 µV and re-read at twice the level at 29.7 µV, not 114 µV, does not follow; it
        # was called too little for a 40 µV re-read (review OD17-5)
        weak = []
        # fewer live points than needed are re-read as well, for the message only: hum on a
        # floating tip at a low level was told to raise the level, with nothing to say that
        # its readings do not follow the generator (review OD15-4)
        short = len(cand) < need
        followed = []                   # the sweep points whose re-reads agreed

        def reread(q, first=None):
            """('follow' | 'weak' | 'moved' | 'unread', what it read (H, CH2, its level over
            the sweep's) or the moved or unread entry) for one re-read of q. first: what an
            earlier re-read of q gave, which this one must give again: a core that changes
            CH2 / CH1 with the level does, at the same level (review OD19-2)."""
            level = self._optm_follow_level(c, q)[0]
            h2, v2, level, why = self._optm_reread(dev, c, rng, k, q["f"], level, q)
            if why:
                return "unread", (q["f_act"], why)
            # CH2 at the level read at, where it follows the generator (_optm_follow_level)
            rel = level * (c.amplitude / q["amp"] if q.get("amp") else 1.0)
            v_exp = q["v2"] * rel
            # (H, CH2 expected, level) that the re-read must match
            refs = [(q["H"], v_exp, rel)]
            if first:
                h1, v1, rel1 = first
                refs.append((h1, v1 * rel / rel1, rel / rel1))
            off = [r for r in refs if not opt_follows(r[0], h2, r[1], v2, r[2])]
            if v2 >= OPT_CH2_MIN_VPK and not off:
                return "follow", (h2, v2, rel)
            if v_exp < OPT_FOLLOW_VPK:
                return "weak", None
            h, gives, _ = (off or refs)[0]
            agreed = abs(h2 - h) <= OPT_FOLLOW_TOL * abs(h)
            return "moved", (q["f_act"], level, v2, gives, agreed)

        def linear(q, h2, v2, rel):
            v_exp = q["v2"] * rel
            return (abs(h2 - q["H"]) <= OPT_FOLLOW_TOL * abs(q["H"])
                    and abs(v2 - v_exp) <= OPT_FOLLOW_TOL * v_exp)

        if cand:
            self.status.emit("Checking that CH2 follows the generator…")
            # a re-read that comes back near CH2's noise tells little and does not use
            # up a try: CH2's noise at a dozen points away from mains took all
            # OPT_FOLLOW_TRIES, the hum at 98.3 and 143.9 Hz was never re-read and a dead
            # CH2 was told to raise the level (review OD16-3). At most OPT_FOLLOW_TRIES
            # such re-reads away from mains; the points near mains, where hum shows, are
            # tried after them in any case
            tries = far_weak = 0
            for q in cand:
                if tries >= OPT_FOLLOW_TRIES:
                    break
                if far_weak >= OPT_FOLLOW_TRIES and not q["near"]:
                    continue
                if self._optm_follow_level(c, q)[1] < OPT_CH2_MIN_VPK:
                    weak.append(q)
                    continue
                what, m = reread(q)
                if what == "follow" and not linear(q, *m):
                    # H changed with the level: a core does it again, hum with its random
                    # phase hardly ever (review OD19-2)
                    what, m = reread(q, m)
                told = True
                if what == "follow":
                    followed.append((q, m))
                    if len(followed) >= need:
                        dev.set_amplitude(c.amplitude)
                        return
                elif what == "weak":
                    weak.append(q)
                    told = False
                elif what == "unread":
                    unread.append(m)
                else:
                    moved.append(m)
                    told = m[2] >= OPT_FOLLOW_VPK
                if told or q["near"]:
                    tries += 1
                else:
                    far_weak += 1
            # fewer than need agreed, and those that did decide between too little signal
            # and none: one agreement can be chance. Hum leaking into the sine fit at
            # 12.1 or 14.64 Hz, below the mains fundamental, agreed within 30 % at twice
            # the level on a dead CH2, which was told to raise the level (review OD17-1).
            # Each away from mains is read once more at the same level and must agree
            # again. Near mains CH2's own amplitude catches hum (opt_follows), and there,
            # from ~330 Hz to 2 kHz, is the Lp-C peak, a weak secondary's one reading: a
            # second re-read of it turned 4 of 132 connected runs into 'No signal'
            for q, got in [x for x in followed if not x[0]["near"]]:
                what, m = reread(q, got)
                if what == "follow":
                    continue
                followed.remove((q, got))
                if what == "weak":
                    weak.append(q)
                else:
                    (unread if what == "unread" else moved).append(m)
            dev.set_amplitude(c.amplitude)
        followed = [q["f_act"] for q, _ in followed]
        # a point that followed the generator: CH2 is on something it drives, and those
        # that did not follow read hum or noise larger than the signal there, not a probe
        # tip off the secondary. One hum-dominated point near mains gave the tip hint, or
        # 'not the secondary', while another followed (review OD16-1)
        mixed = moved if followed else []
        # a short re-read does not decide between too little signal and none (OD15-4); its
        # points that do not follow, where none did, point at the probe tip (OD16-1)
        hum_moved = moved if short and not followed else []
        if short or followed:
            moved = []
        if short:
            weak = []

        def hz(fs):
            return ", ".join(f"{f:.4g}" for f in fs) + " Hz"

        def at_levels(pairs):
            """(the frequencies, 're-read at …% of the level' or None where they were re-read
            at different levels and the frequencies name each): half, twice or what the
            generator limit allowed (review OD15-3)."""
            groups = {}
            for f, lv in sorted(pairs):
                groups.setdefault(round(lv, 3), []).append(f)
            if len(groups) == 1:
                (lv, fs), = groups.items()
                return hz(fs), f"re-read at {lv:.0%} of the level"
            parts = [f"{hz(fs)} (re-read at {lv:.0%} of the level)"
                     for lv, fs in groups.items()]
            return f"{', '.join(parts[:-1])} and {parts[-1]}", None

        def not_followed(entries):
            """'… Hz do not follow the generator (re-read at …: the reason)', the entries
            grouped by the reason that applies: CH2 / CH1 changed, CH2 / CH1 agreed but CH2
            itself did not change with the level (review OD17-1, OD18-5), or CH2 came back
            near its noise where the level gives more (OD17-5)."""
            faint = [e for e in entries if e[2] < OPT_FOLLOW_VPK]
            loud = [e for e in entries if e not in faint]
            out = []
            for group in ([e for e in loud if not e[4]], [e for e in loud if e[4]], faint):
                if not group:
                    continue
                group.sort()
                fs, lv = at_levels([e[:2] for e in group])
                if group is faint:
                    why = (f"CH2 read {fmt_uv(max(e[2] for e in group))} µV pk or less at "
                           "the HS3 input, where the generator's signal gives "
                           f"{fmt_uv(min(e[3] for e in group))} µV or more")
                elif group[0][4]:
                    read, gives = (", ".join(fmt_uv(e[n]) for e in group)
                                   for n in (2, 3))
                    why = (f"CH2 read {read} µV pk at the HS3 input, where the generator's "
                           f"signal gives {gives} µV")
                else:
                    why = (f"CH2 / CH1 changed by more than {OPT_FOLLOW_TOL:.0%} in size or "
                           "phase")
                sep = ", " if why.startswith("CH2 / CH1") else ": "
                out.append((f"nor do those at {fs} (" if out
                            else f"{fs} do not follow the generator (")
                           + (lv + sep if lv else "") + why + ")")
            return ", ".join(out)

        unread_f = {w: sorted({f for f, why in unread if why == w}) for w in ("ch1", "clip")}
        if len(followed) + len(unread) >= need and len(cand) >= need:
            # the re-reads that told nothing decide: with them CH2 may well follow. A CH1
            # clip that came off after the sweep blamed the CH2 probe tip (review OD18-5)
            ch1 = len(unread_f["ch1"]) >= len(unread_f["clip"])
            at = hz(unread_f["ch1" if ch1 else "clip"])
            again = "when read again at the end of the sweep to check that CH2 follows the " \
                    "generator"
            if ch1:
                c.invalid = (f"no signal on CH1 at {at} {again}: check the generator → CH1 "
                             "wiring and run the sweep again")
                raise RuntimeError(f"{NO_CH1}. The sweep had a signal there, but at {at} CH1 "
                                   f"had none {again}. Run the sweep again.")
            c.invalid = (f"the readings at {at} clipped {again}: run the sweep again")
            raise RuntimeError(f"The readings at {at} clipped {again}, so that is not known. "
                               "Run the sweep again.")
        untold = "".join(
            f" The readings at {hz(fs)} {what} when read again and tell nothing."
            for fs, what in ((unread_f["ch1"], "had no signal on CH1"),
                             (unread_f["clip"], "clipped")) if fs)
        h_min = max(opt_h_min(c.rs), CH2_DEAD_FRACTION * k)
        # quiet only for CH2's level floor at the HS3 input: the generator level or the
        # series resistor, not the probe tip (review OD13-3)
        low = [q for q in pts if q["bar"] and not q["live"]]
        # what does not follow though CH2 reads enough is nearly always hum, and on a
        # connected secondary more signal cures that: of 159 such sweeps 144 ended Done at
        # twice the level, 132 through a third of the resistor, none at a third of the level.
        # The lower level comes second, for a core that changes by more than opt_follows allows
        # (2 of 1500). Their sizes do not tell the two apart: the largest readings are re-read,
        # where hum mostly added to the signal, so 56 % of those with hum fall by more than the
        # level too (review OD19-2 and its check)
        capped = c.amplitude >= mode_max_vpk(OPTM) * (1 - 1e-9)
        lower = "" if low or weak else (
            f" If it is the same {'then' if capped else 'at a higher level'}, sweep at a lower "
            "generator level: a core whose permeability depends on the level follows there.")
        # the generator limit holds the level down: raised there (review OD15-1)
        held = (", the Amplifier tab's generator limit"
                if c.amplitude >= self._gen_limit * (1 - 1e-9) else "")
        # a re-read that followed the generator: too little signal, however many readings
        # pass. With fewer live points than needed and none of them low, one that followed
        # was dropped and the run ended 'No signal … Check the CH2 probe tip' (review OD17-4)
        if followed or (not moved and (low or weak) and need <= len(cand) + len(low)):
            # what helps: the level (up to the mode's cap) only where CH2's own size or the
            # hum on it falls short, not where too few points reach the bar, a ratio that a
            # higher level leaves as it is. There a smaller series resistor does, on a 1:1
            # lead (where the bar is |Z| ≥ 1 Ω up to 1 kΩ) one below OPT_DEAD_RS (review
            # OD18-3)
            ratio = len(cand) + len(low) < need
            smaller = "a smaller series resistor" + (
                f" (below {OPT_DEAD_RS:g} Ω)"
                if ratio and c.rs > OPT_DEAD_RS and h_min == opt_h_min(c.rs) else "")
            # CH2 / CH1 the same (within OPT_FOLLOW_TOL) and in phase from a third of the
            # lowest frequency that reaches the bar to the top: the flat part of pickup too
            # weak to be judged by its rise. A secondary near its peak is not flat
            up = [q for q in cand + low if not q["near"]] or cand + low
            h_up = sum(q["H"] for q in up) / len(up)
            f_up = min(q["f_act"] for q in up) / 3
            top = [abs(q["H"] - h_up) for q in pts
                   if not (q["clip"] or q["near"]) and q["f_act"] >= f_up]
            flat = len(top) >= OPT_LIVE_MIN and OPT_FOLLOW_TOL * abs(h_up) >= max(
                abs(h_up - abs(h_up)), math.sqrt(sum(d * d for d in top) / len(top)))
            c.invalid = (("CH2 / CH1 is too small at most frequencies" if ratio else
                          f"CH2 reads below {OPT_CH2_MIN_VPK * 1e6:g} µV at the HS3 input"
                          + (f" (or below the {OPT_FOLLOW_VPK * 1e6:g} µV its re-read needs)"
                             if weak else "")
                          if low or weak else
                          "CH2 reads hum or noise larger than the generator's signal at some "
                          "frequencies" if mixed else
                          "CH2 follows the generator at too few frequencies")
                         + (f": use {smaller}" if ratio or capped else
                            f": raise the generator level or use {smaller}")
                         + " and run the sweep again"
                         + (" (if it is the same then: at a lower generator level)"
                            if mixed and lower and not ratio else "")
                         + (" (readings that do not follow the generator: check the CH2 "
                            "probe tip on the secondary first)" if hum_moved else
                            " (a CH2 probe tip off the secondary can read the same: check it "
                            "first)" if flat else ""))
            but = []
            if low or weak:
                # CH2 at the level in force: one lowered by the generator limit during the
                # sweep scales the readings taken before it. The level they were swept at
                # was quoted, and called too little for a 40 µV re-read at 139 µV (review
                # XC16-2), as _optm_follow_level judges them
                def v_now(q):
                    a = q.get("amp")
                    return q["v2"] * min(1.0, c.amplitude / a) if a else q["v2"]
                v_max = max(v_now(q) for q in low + weak) * 1e6
                scaled = any(q.get("amp") and q["amp"] > c.amplitude * (1 + 1e-9)
                             for q in low + weak)
                why = [f"below the {OPT_CH2_MIN_VPK * 1e6:g} µV that tells a signal from "
                       "CH2's noise"] if low else []
                if weak:
                    # (review OD14-2)
                    why.append(f"too little for the re-read that checks that CH2 follows the "
                               f"generator (at half the level, or at up to twice it within the "
                               f"generator limit, it needs {OPT_FOLLOW_VPK * 1e6:g} µV)")
                but.append(f"at {len(low) + len(weak)} of them only {v_max:.3g} µV pk or "
                           f"less at the HS3 input"
                           + (" (scaled to the level now from the higher level they were "
                              "swept at)" if scaled else "")
                           + ", " + ", or ".join(why))
            if mixed:
                # some re-reads followed the generator, others not: hum or noise larger
                # than the signal there, not a probe tip off the secondary (review OD16-1)
                but.append(f"the readings at {not_followed(mixed)}, while those at "
                           f"{hz(sorted(followed))} follow it: hum or noise larger than the "
                           "signal there")
            elif followed:
                # (review OD17-4)
                but.append(f"only the readings at {hz(sorted(followed))} follow the "
                           f"generator, fewer than the {need} that vouch for CH2")
            # too few live points to vouch, and those re-read do not follow the generator,
            # none of them did: hum, as on a probe tip off the secondary (review OD15-4,
            # OD16-1)
            hum = (f" The readings at {not_followed(hum_moved)}: mains hum, which a CH2 probe "
                   "tip off the secondary picks up as well. Check the tip and its ground clip "
                   "on the secondary first." if hum_moved else "")
            raise RuntimeError(
                f"Too little signal on CH2: it reads {h_min * 100:.2g} % of CH1 or more at "
                f"{len(cand) + len(low)} of {len(pts)} frequencies, but "
                + "; and ".join(but)
                + (f". Use {smaller}, now {opt_model.fmt_r(c.rs)}"
                   + (": a higher generator level does not change CH2 / CH1." if ratio else
                      f" (the generator is at this mode's {mode_max_vpk(OPTM):g} V pk limit).")
                   if ratio or capped else
                   f". Raise the generator level (now {c.amplitude:g} V pk{held}) "
                   f"or use {smaller} (now {opt_model.fmt_r(c.rs)}).")
                + (" Check the CH2 lead and its ground clip." if mixed else "")
                + (lower if mixed and not ratio else "") + untold + hum
                + (f" CH2 / CH1 is the same from {opt_model.fmt_f(f_up)} up, as on a CH2 "
                   "probe tip off the secondary that picks up the generator: check the tip "
                   "and its ground clip on the secondary first." if flat else ""))
        c.invalid = ("no signal on CH2: check its probe tip and ground clip on the "
                     "secondary and run the sweep again"
                     + ((" (on the secondary: " + ("" if capped else "at a higher generator "
                         "level or ") + "through a smaller series resistor)") if moved else ""))
        quiet = sum(not q["bar"] for q in pts)
        if low:
            quiet = (f"{quiet} of {len(pts)} frequencies (and below "
                     f"{OPT_CH2_MIN_VPK * 1e6:g} µV at the HS3 input at {len(low)} more)")
        else:
            quiet = f"{quiet} of {len(pts)} frequencies"
        tail = (" A secondary reads far more at its primary-inductance peak. Check the CH2 "
                "probe tip and its ground clip on the secondary."
                + ((" If they are on it, "
                    + (f"use a smaller series resistor (now {opt_model.fmt_r(c.rs)}; the "
                       f"generator is at this mode's {mode_max_vpk(OPTM):g} V pk limit)"
                       if capped else
                       f"raise the generator level (now {c.amplitude:g} V pk{held}) or use a "
                       f"smaller series resistor (now {opt_model.fmt_r(c.rs)})")
                    + ": hum on the CH2 lead then counts for less." + lower) if moved else ""))
        moved = moved or hum_moved
        if not moved:
            raise RuntimeError(
                f"No signal on CH2: it reads below {h_min * 100:.2g} % of CH1 at {quiet}."
                + untold + tail)
        raise RuntimeError(
            f"No signal on CH2: it reads below {h_min * 100:.2g} % of CH1 at {quiet}, "
            f"and the readings above that at {not_followed(moved)}: pickup such as mains "
            "hum on a floating probe tip, or noise, not the secondary." + untold + tail)

    def run(self):
        c = self.cfg
        dev = None
        if c.mode == OPTM:
            # no model until _optm_vouch has shown that CH2 follows the generator, however
            # the run ends: Stop, an instrument error or any other (review OD18-4, XC18-4)
            c.invalid = ("the sweep stopped before the re-reads at its end, which show that "
                         "CH2 follows the generator and does not read only hum, noise or "
                         "pickup: run the sweep again to its end")
        try:
            self.status.emit("Opening instrument…")
            dev = SimBalance(c) if c.simulate else BalanceHS3(c.resolution, probe=False)
            if self._stop:                          # stopped while opening (BIC7-8)
                self.status.emit("Stopped")
                return
            dev.should_stop = lambda: self._abort_check(dev)
            # the splitter's outputs carry B+: from the largest range down (review SH25-1)
            r0 = max(dev.ranges(0)) if c.mode == 1 else 8
            rng = [dev.set_range(0, r0), dev.set_range(1, r0)]
            dev.set_generator_trigger(False)
            # a limit lowered while opening applies to the very first start (BIC7-3)
            self._adopt_amp(None)
            self._take_pending()
            c.amplitude = self._cap(c.amplitude)
            if self._stop:
                self.status.emit("Stopped")
                return
            probe_amp = None
            if c.mode == 3:
                # without a ×10 probe on CH2 the low level is scaled down further
                probe_amp = TRANSFORMER_PROBE_VPK * min(1.0, c.probe2 / 10.0)
                start_amp = min(c.amplitude, probe_amp)
            else:
                start_amp = c.amplitude
            dev.start_generator(c.freqs[0], start_amp)
            if c.mode == 3:
                # the low scan autoranges; keep the sweep's own range state and restore
                # the device ranges afterwards
                n_max = self._low_level_sweep(dev, c, rng, start_amp, probe_amp)
                dev.should_stop = lambda: self._abort_check(dev)
                # the HS3-input ceiling and the absolute limit on the primary (BIC9-2)
                safe = (min(TRANSFORMER_CEILING_VPK * c.probe2, PRIMARY_MAX_VPK) / n_max
                        if n_max > 0 else math.inf)
                # adopt a pending limit into cfg only: the generator is set after the
                # ceiling check, never before it (review BIC8-6)
                self._take_pending()
                c.amplitude = self._cap(c.amplitude)
                msg = primary_check(n_max, c.amplitude, c.probe2) if n_max > 0 else None
                if msg is not None:
                    raise RuntimeError(msg)
                if self._stop:
                    raise Aborted
                self._mode3_ceiling = safe
                dev.set_amplitude(c.amplitude)
            self.status.emit("Calibrating (open)…" if c.calibrating else "Sweeping…")
            k = c.probe2 / c.probe1
            stopped = False
            dead_freqs = []                 # points without a CH1 signal (BIC8-3)
            no_ch2 = []                     # … without a CH2 signal (BIC10-5)
            opt_pts = []                    # OPTM: per point f, H, live (review XC11-6, OD12-1/3)
            for i, f in enumerate(c.freqs):
                if self._stop:
                    stopped = True
                    break
                while True:
                    if self._stop:
                        stopped = True
                        break
                    self._restart_point = False
                    self._adopt_amp(dev)
                    f_act = dev.set_frequency(f)
                    try:
                        wait(0.03 if c.simulate else 0.05 + 5.0 / f_act,
                             lambda: self._abort_check(dev))
                        H, v1, v2, clip, dead = 0j, 0.0, 0.0, False, False
                        for _ in range(c.averages):
                            if self._adopt_amp(dev):
                                self._restart_point = True
                                raise Aborted
                            r = bode_hs3.measure_point(dev, f_act, c, rng)
                            if self._adopt_amp(dev):
                                self._restart_point = True
                                raise Aborted
                            clip = clip or r["clip_ch1"] or r["clip_ch2"]
                            if c.mode == 3 and clip:
                                raise RuntimeError(
                                    f"The primary clipped at {f_act:.4g} Hz "
                                    f"({c.amplitude:g} V pk from the generator, "
                                    f"{c.probe2:g}× probe): " + ch2_advice(c.probe2))
                            if point_dead(r):
                                # a NaN ratio passed "NaN > ceiling" unnoticed: in the
                                # transformer mode the primary is no longer checked, so
                                # it is fatal (review BIC8-1); elsewhere the point is no
                                # measurement and is left out (review BIC8-3)
                                if c.mode == 3:
                                    raise RuntimeError(
                                        f"{NO_CH1} (at {f_act:.4g} Hz). The sweep was "
                                        "stopped and the generator switched off: without "
                                        "CH1 the voltage on the primary cannot be checked.")
                                dead = True
                                break
                            if c.mode == 3:
                                # every capture: the primary per generator volt from the
                                # raw CH2 reading (independent of the CH1 probe setting,
                                # review BIC9-1) and from the ratio, against the HS3
                                # ceiling and the limit on the primary (review BIC9-2)
                                n_cap = max(abs(h_from_point(r)) * k,
                                            r["vout_pk"] * c.probe2 / c.amplitude
                                            if c.amplitude > 0 else 0.0)
                                msg = primary_check(n_cap, c.amplitude, c.probe2,
                                                    f"At {f_act:.4g} Hz the primary")
                                if msg is not None:
                                    raise RuntimeError(
                                        msg + " The sweep was stopped and the generator "
                                        "switched off.")
                                # CH2 came off the primary at the full level: from here
                                # on the checks above would read its noise (BIC10-1)
                                # Close to mains hum the scan's reading may be hum (13 × on
                                # a live 2:1 primary at 50 Hz): there at most the scan's
                                # typical reading away from hum is expected (fix-verify)
                                n_ref = self._n_low[i] if i < len(self._n_low) else 0.0
                                if i < len(self._near_low) and self._near_low[i]:
                                    n_ref = min(n_ref, self._n_typ)
                                if n_ref >= CH2_MIN_N and n_cap < CH2_LOST_FRACTION * n_ref:
                                    raise RuntimeError(
                                        f"No signal on CH2 (the primary) at {f_act:.4g} Hz: "
                                        f"it reads {n_cap:.2g} × the generator voltage, "
                                        f"{n_ref:.3g} × in the low-level scan. The sweep "
                                        "was stopped and the generator switched off: check "
                                        "the CH2 probe tip and its ground clip on the "
                                        "primary.")
                            if c.mode == OPTM:
                                self._optm_check(r, c, k, f_act)
                            H += h_from_point(r)
                            v1, v2 = v1 + r["vin_pk"], v2 + r["vout_pk"]
                    except Aborted:
                        if self._stop:
                            stopped = True
                            break
                        if not self._restart_point:
                            raise
                        continue
                    if self._adopt_amp(dev):
                        continue
                    H = H / c.averages * k
                    break
                if stopped:
                    break
                if dead:
                    dead_freqs.append(f_act)
                    self.progress.emit(i + 1, len(c.freqs))
                    continue
                # CH2 at noise level: not a balance of −89 dB / −100 % or a Zin of 1 Ω, and
                # no open calibration from it (review BIC10-5). Left out, as a dead CH1
                if c.mode in (1, 2) and ch2_dead(v1 / c.averages, v2 / c.averages):
                    no_ch2.append(f_act)
                    self.progress.emit(i + 1, len(c.freqs))
                    continue
                # tagged: a turns ratio or model measured in Simulate is not used for HS3
                # runs, nor the other way round (review OT11-5, XC11-6)
                p = dict(run=c.run, mode=c.mode, freq=f_act, H=H, clip=clip,
                         v1=v1 / c.averages * c.probe1, v2=v2 / c.averages * c.probe2,
                         calibrating=c.calibrating, simulate=bool(c.simulate))
                if c.mode == 3:
                    # a clipped capture on the primary is fatal: the level derived from
                    # the low-level scan is not valid here (review BIC7-1)
                    if clip:
                        raise RuntimeError(
                            f"The primary clipped at {f_act:.4g} Hz ({c.amplitude:g} V "
                            f"pk from the generator, {c.probe2:g}× probe): "
                            + ch2_advice(c.probe2))
                    # the primary is checked on every capture above (review BIC9-1/2)
                if c.mode == 2:
                    zn = node_impedance(H, c.rs)
                    p["y_open"] = (1 / zn) if zn else None
                    if not c.calibrating:
                        y_scope = scope_admittance(f_act, c.c_in, c.open_cal, c.probe2,
                                                   getattr(c, "open_cal_probe", 1))
                        p["z"] = input_impedance(H, c.rs, y_scope)
                        # the open calibration extended by a model here (review BAL-R1)
                        p["outside_cal"] = not open_cal_covers(f_act, c.open_cal)
                if c.mode == OPTM:
                    # the HS3 input as its model (1 MΩ × probe ∥ C): tens of kΩ at
                    # 200 kHz against a secondary of ohms
                    p["z"] = opt_model.z_from_h(H, c.rs, scope_admittance(
                        f_act, c.c_in, None, c.probe2))
                    # CH2 judged on its own level (OD12-1); the end of the sweep re-reads the
                    # live points, those away from mains hum first (_optm_vouch, OD12-3)
                    fs_r = r.get("fs")
                    near = near_mains(f_act, c.record_length / fs_r if fs_r
                                      else c.periods / f_act, c.mains)
                    p["live"] = not clip and opt_live(H, k, v2 / c.averages, c.rs)
                    # bar: live but for CH2's 20 µV floor at the HS3 input (OD13-3)
                    opt_pts.append(dict(f=f, f_act=f_act, H=H, live=p["live"], near=near,
                                        bar=not clip and opt_bar(H, k, c.rs),
                                        v2=v2 / c.averages, amp=c.amplitude,
                                        z=p["z"], clip=clip))
                self.point.emit(p)
                self.progress.emit(i + 1, len(c.freqs))
            if dead_freqs and not (self._stop or stopped) and \
                    len(dead_freqs) == len(c.freqs):
                raise RuntimeError(f"{NO_CH1} (no signal at any frequency).")
            if no_ch2 and not (self._stop or stopped) and \
                    len(dead_freqs) + len(no_ch2) == len(c.freqs):
                # nothing measured (review BIC10-5)
                raise RuntimeError(
                    "No signal on CH2 at any frequency: "
                    + no_ch2_advice(c.mode, c.calibrating, c.resolution)
                    + (f" (and no signal on CH1 at {freq_span(dead_freqs)})" if dead_freqs
                       else "") + ".")
            if c.mode == OPTM and not (self._stop or stopped) and opt_pts:
                # CH2 off the secondary: not "Done" with a model of its noise (XC11-6), nor
                # of mains hum on a floating tip (OD12-3)
                self._optm_vouch(dev, c, rng, k, opt_pts)
                c.invalid = None
            if self._stop or stopped:
                self.status.emit("Stopped")
            elif no_ch2:
                # not "Done" with CH2's noise as a result; an open calibration with holes is
                # refused (review BIC10-5)
                ch1 = (f" No signal at CH1 at {freq_span(dead_freqs)}: check the generator → "
                       "CH1 wiring." if dead_freqs else "")
                advice = no_ch2_advice(c.mode, c.calibrating, c.resolution)
                if c.calibrating:
                    self.status.emit(f"Calibration not stored: no signal at CH2 at "
                                     f"{freq_span(no_ch2)}. {advice[0].upper()}{advice[1:]}."
                                     + ch1)
                else:
                    self.status.emit(f"No signal at CH2 at {freq_span(no_ch2)}, left out: "
                                     f"{advice}." + ch1)
            elif dead_freqs:
                # not "Done" with NaN points; an open calibration with holes is refused
                # (review BIC8-3)
                where = freq_span(dead_freqs)
                if c.calibrating:
                    self.status.emit(f"Calibration not stored: no signal at CH1 at {where}. "
                                     "Check the generator → CH1 wiring.")
                else:
                    self.status.emit(f"No signal at CH1 at {where}, left out: check the "
                                     "generator → CH1 wiring.")
            else:
                self.status.emit("Open calibration stored" if c.calibrating else "Done")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class BalanceTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None
        self.worker = None
        self._holding = False
        self._run = 0
        self.points = {1: [], 2: [], 3: [], OPTM: []}
        self.reference = {1: None, 2: None, 3: None, OPTM: None}
        self._opt_cache = (None, None)    # (key of the points, fit or error)
        self.open_cal = None
        self.open_cal_probe = 1.0         # CH2 probe the open calibration was measured with
        self.open_cal_simulate = False    # … and whether in Simulate (review BIC10-6)
        # settings of the run whose points are shown, per sweep mode: the key and the Result
        # box describe those, not the settings changed since (review BIC10-8)
        self.run_cfg = {1: None, 2: None, 3: None, OPTM: None}
        self.history = deque(maxlen=400)
        self.last = None
        self.avg = {0: deque(maxlen=20), 1: deque(maxlen=20)}
        self.zero = {0: {}, 1: {}}        # channel -> {range (V tip): offset (V)}
        # channel -> (Simulate, probe factor) the zeros were taken with: a simulated zero
        # was taken off real readings, a 1× zero off a 10× reading on the same tip range
        # (review BIC9-6)
        self.zero_tag = {0: None, 1: None}
        self._zero_next = False
        self.open_timeout = 15.0
        self.cfg = None
        self._active = False              # a run is on until its `finished` is handled: the
                                          # model waits for it, not for the thread (OT11-1)
        self._probe_untouched = True      # the user has not chosen probes yet
        self._setting_probes = False
        # Output stage under drive: the steps, idle reading and run settings shown
        self.drive_points = []
        self.drive_idle = None
        self.drive_cfg = None
        self.bias_cfg = None                # of the readings shown
        self.drive_notes = []
        self.drive_h2_min = None          # Live trim: the lowest H2 of the difference current

        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mode.setMinimumContentsLength(10)
        theme.full_entry(self.mode)
        # bias
        self.r1 = QDoubleSpinBox()
        self.r2 = QDoubleSpinBox()
        for w, ch in ((self.r1, 1), (self.r2, 2)):
            w.setRange(0.1, 100e3)
            w.setDecimals(1)
            w.setValue(10.0)
            w.setSuffix(" Ω")
            w.setToolTip(f"Cathode (sense) resistor measured by CH{ch}: current = V / R.")
        self.ua = QDoubleSpinBox()
        self.ua.setRange(0, 2000)
        self.ua.setDecimals(0)
        self.ua.setSuffix(" V")
        self.ua.setSpecialValueText("off")
        self.ua.setToolTip("Plate-to-cathode voltage, to show the plate dissipation\n"
                           "(V × I; the screen current is counted too, so it reads a little\n"
                           "high for pentodes and beam tetrodes). 0 = off.")
        self.pmax = QDoubleSpinBox()
        self.pmax.setRange(1, 500)
        self.pmax.setDecimals(1)
        self.pmax.setValue(25.0)
        self.pmax.setSuffix(" W")
        self.pmax.setToolTip("Maximum plate dissipation of the tube (datasheet): the\n"
                             "dissipation is shown as a % of it (class AB: often 60–70 %).")
        self.smooth = QSpinBox()
        self.smooth.setRange(1, 20)
        self.smooth.setValue(4)
        self.smooth.setToolTip("Readings averaged for the display (one every ~0.7 s).")
        # sweeps
        self.fstart = QLineEdit("20")
        self.fstop = QLineEdit("100k")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 40)
        self.ppd.setValue(6)
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.001, 12)
        self.amplitude.setDecimals(3)
        self.amplitude.setSuffix(" V pk")
        self.rs = QDoubleSpinBox()
        self.rs.setRange(100, 10e6)
        self.rs.setDecimals(0)
        self.rs.setValue(100e3)
        self.rs.setSuffix(" Ω")
        self.rs.setToolTip("Series resistor between the generator and the amplifier input.\n"
                           "About the expected input impedance (47 k … 1 MΩ inputs: 100 kΩ).")
        self.c_in = QDoubleSpinBox()
        self.c_in.setRange(0, 2000)
        self.c_in.setDecimals(0)
        self.c_in.setValue(100)
        self.c_in.setSuffix(" pF")
        self.c_in.setToolTip("Capacitance of CH2's input and cable (HS3 40 pF + about 100 pF\n"
                             "per metre of coax). Not used after 'Measure open'.")
        self.probe1 = QComboBox()
        self.probe2 = QComboBox()
        for w in (self.probe1, self.probe2):
            for p in PROBES:
                w.addItem(f"{p}×", p)
            w.setToolTip("Probe attenuation on this channel: the readings are scaled by it.\n"
                         "Use probes rated for the voltage (B+) on anything inside the\n"
                         "amplifier: push-pull balance needs 1:10 probes on both channels,\n"
                         "and the output transformer a ×10 probe on CH2. The HS3 input\n"
                         "takes at most 200 V (DC + AC peak).")
        self.probe1.currentIndexChanged.connect(self._probe_changed)
        self.probe2.currentIndexChanged.connect(self._probe_changed)
        self.channel = QComboBox()
        self.channel.addItems(["CH1 + CH2", "CH1", "CH2"])
        self.averages = QSpinBox()
        self.averages.setRange(1, 16)
        self.averages.setValue(1)
        self.resolution = QComboBox()
        self.resolution.addItems(["12", "14", "16"])
        self.resolution.setCurrentText("16")
        self.resolution.setToolTip("Resolution of the sweep: 16 bit (up to 195 kSa/s) reaches\n"
                                   "about 20 kHz well; 12 bit (10 MSa/s) for higher frequencies.\n"
                                   "Push-pull balance: 16 bit. Beside the plates' DC one step of\n"
                                   "12 bit is 20 to 40 mV, and a small signal reads some % wrong.")
        # output stage under drive
        self.drive_freq = QComboBox()
        for fr in dm.FREQS:
            self.drive_freq.addItem(fmt_freq(fr), fr)
        self.drive_freq.setCurrentIndex(1)
        self.drive_freq.setToolTip("Test frequency. 1 kHz normally; at 40 Hz the output\n"
                                   "transformer's primary inductance makes the load reactive;\n"
                                   "10 kHz shows the drive at high frequencies.")
        self.drive_gain = QDoubleSpinBox()
        self.drive_gain.setRange(0, 1000)
        self.drive_gain.setDecimals(2)
        self.drive_gain.setSpecialValueText("Amplifier tab")
        self.drive_gain.setToolTip("Amplifier gain V out / V in (×). 'Amplifier tab' = the\n"
                                   "small-signal gain of its last gain test (the larger channel).\n"
                                   "Power from the gain is the linear prediction: too high once\n"
                                   "the stage compresses.")
        self.drive_turns = QDoubleSpinBox()
        self.drive_turns.setRange(0, 500)
        self.drive_turns.setDecimals(2)
        self.drive_turns.setSpecialValueText("Output transformer")
        self.drive_turns.setToolTip("Turns ratio of the output transformer, Np : Ns (whole\n"
                                    "primary to the secondary tap in use). 'Output transformer' =\n"
                                    "the 1 kHz value of the last Output transformer sweep.\n"
                                    "With it the power is computed from the difference current:\n"
                                    "P = ((n/2)·I_d,rms)²·R_L (reads high by the screen current).")
        self.drive_pstart = QDoubleSpinBox()
        self.drive_pstart.setRange(0.001, 100)
        self.drive_pstart.setDecimals(3)
        self.drive_pstart.setValue(0.1)
        self.drive_pstart.setSuffix(" W")
        self.drive_pstart.setToolTip("First power step; the steps go up to Max. output power\n"
                                     "(Amplifier tab).")
        self.drive_ppd = QSpinBox()
        self.drive_ppd.setRange(2, 10)
        self.drive_ppd.setValue(4)
        self.drive_ppd.setToolTip("Power steps per decade (4: 0.1, 0.18, 0.32, 0.56, 1 W …).")
        self.drive_live = QDoubleSpinBox()
        self.drive_live.setRange(0.01, 500)
        self.drive_live.setDecimals(2)
        self.drive_live.setValue(1.0)
        self.drive_live.setSuffix(" W")
        self.drive_live.setToolTip("Power of the Live trim (at most Max. output power).\n"
                                   "Trim the AC balance for minimum H2 of the difference current\n"
                                   "at a power that matters, e.g. a third of the rated power.")
        # output transformer model
        self.opt_rs = QDoubleSpinBox()
        self.opt_rs.setRange(1, 100e3)
        self.opt_rs.setDecimals(1)
        self.opt_rs.setValue(100.0)
        self.opt_rs.setSuffix(" Ω")
        self.opt_rs.setToolTip("Series resistor between the generator and the secondary.\n"
                               "100 Ω suits a 4–16 Ω secondary (a few ohms at the low end,\n"
                               "hundreds on the primary-inductance peak).")
        self.opt_turns = QDoubleSpinBox()
        self.opt_turns.setRange(0, 500)
        self.opt_turns.setDecimals(2)
        self.opt_turns.setSpecialValueText("Output transformer")
        self.opt_turns.setToolTip("Turns ratio Np : Ns (whole primary to the tap measured),\n"
                                  "to give the model at the primary. 'Output transformer' =\n"
                                  "the 1 kHz value of the last Output transformer (unpowered)\n"
                                  "sweep. Without either the values stay at the secondary.")
        self.opt_ra = QDoubleSpinBox()
        self.opt_ra.setRange(0, 1e6)
        self.opt_ra.setDecimals(0)
        self.opt_ra.setValue(4000)
        self.opt_ra.setSuffix(" Ω")
        self.opt_ra.setSpecialValueText("off")
        self.opt_ra.setToolTip("Source impedance of the output tubes, plate to plate, for\n"
                               "the predicted response (the load is the Amplifier tab's).\n"
                               "Push-pull triodes or triode-connected about 1.5–4 kΩ,\n"
                               "ultralinear 5–15 kΩ, pentodes and beam tetrodes 30–100 kΩ\n"
                               "(2 × ra). Feedback lowers it: n² × the output impedance\n"
                               "measured on the Output impedance tab is the closed-loop value.")
        for w in (self.opt_turns, self.opt_ra):
            w.valueChanged.connect(self._redraw)
        self.simulate = QCheckBox("Simulate (no hardware)")
        self.simulate.toggled.connect(self._update_cal_label)
        form = QFormLayout()
        rows = [("Mode", self.mode), ("CH1 resistor", self.r1), ("CH2 resistor", self.r2),
                ("Plate voltage", self.ua), ("Max. dissipation", self.pmax),
                ("Display average", self.smooth), ("Channels", self.channel),
                ("Start frequency", self.fstart), ("Stop frequency", self.fstop),
                ("Points / decade", self.ppd), ("Generator", self.amplitude),
                ("Series resistor", self.rs), ("Series resistor ", self.opt_rs),
                ("Turns ratio ", self.opt_turns), ("Source (ra-a)", self.opt_ra),
                ("CH2 capacitance", self.c_in),
                ("Test frequency", self.drive_freq), ("Amplifier gain", self.drive_gain),
                ("Turns ratio", self.drive_turns), ("Start power", self.drive_pstart),
                ("Steps / decade", self.drive_ppd), ("Live trim at", self.drive_live),
                ("CH1 probe", self.probe1), ("CH2 probe", self.probe2),
                ("Averages", self.averages), ("Resolution", self.resolution)]
        for label, w in rows:
            form.addRow(label, w)
        form.addRow(self.simulate)
        self.form = form
        box = QGroupBox("Measurement")
        box.setLayout(form)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        # the Amplifier tab lowers this spin box's maximum mid-sweep; forward it (BOD4-2)
        self.amplitude.valueChanged.connect(self._on_amplitude_changed)

        self.start_btn = QPushButton("Start")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.cal_btn = QPushButton("Measure open")
        theme.set_role(self.cal_btn, "start")
        self.zero_btn = QPushButton("Zero (probe tips shorted)")
        self.zero_btn.setToolTip("While reading: short each probe tip to its ground clip (or\n"
                                 "connect it to the amplifier ground), then click. The next\n"
                                 "readings (about 2 s) are stored as the offsets, on the range the\n"
                                 "last reading across the resistor used and the ranges either\n"
                                 "side of it (not the small range a shorted tip drops to), and\n"
                                 "taken off every later reading on those ranges (the HS3 reads\n"
                                 "a few mV at 0 V; each range has its own offset).\n"
                                 "Read once across the resistors before zeroing. It is kept\n"
                                 "until you zero again, and applies only with the probe factor\n"
                                 "and Simulate setting it was taken with.")
        self.zero_btn.setEnabled(False)
        self.zero_btn.clicked.connect(self._zero_clicked)
        self.cal_btn.setToolTip("Input impedance: sweep with the series resistor's far end and\n"
                                "CH2 connected to nothing but each other (amplifier input\n"
                                "unplugged). Stores what the HS3 input and cable load the node\n"
                                "with, and takes it out of every later measurement.")
        self.live_btn = QPushButton("Live trim")
        theme.set_role(self.live_btn, "start")
        self.live_btn.setToolTip("Drive the amplifier to the Live-trim power and repeat that\n"
                                 "step until Stop, with H2 of the difference current, the DC\n"
                                 "imbalance and the AC balance in large figures.")
        self.live_btn.clicked.connect(lambda: self.start(live=True))
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.ref_btn = QPushButton("Keep as reference")
        self.ref_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.cal_btn.clicked.connect(lambda: self.start(calibrate=True))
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
        self.cal_label = QLabel("")
        self.cal_label.setWordWrap(True)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        sum_box = QGroupBox("Result")
        QVBoxLayout(sum_box).addWidget(self.summary)
        self.wiring = QLabel()
        self.wiring.setWordWrap(True)
        self.wiring.setTextFormat(Qt.RichText)
        left = QVBoxLayout()
        left.addWidget(self.wiring)
        left.addWidget(box)
        left.addLayout(r1)
        left.addWidget(self.cal_btn)
        left.addWidget(self.live_btn)
        left.addWidget(self.zero_btn)
        left.addLayout(r2)
        for w in (self.progress, self.status, self.cal_label, sum_box):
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

        # ---- right: bias page (big readout + trend) / sweep page (two plots) ----
        self.pages = QStackedWidget()
        bias_page = QWidget()
        bv = QVBoxLayout(bias_page)
        bv.setContentsMargins(0, 0, 0, 0)
        self.big = QLabel("")
        self.big.setTextFormat(Qt.RichText)
        self.big.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
        f = QFont()
        f.setPointSize(13)
        self.big.setFont(f)
        # as tall as its fullest text (the 22 pt current, the voltage, the dissipation and
        # 'input clipped') and no taller: the trend plot below gets the rest, and stays
        # still when a line comes and goes
        ls = QFontMetrics(f).lineSpacing()
        self.big.setFixedHeight(int(ls * (22 / 13 + 3)) + 2 * 12 + 8)
        self.trend = pg.PlotWidget()
        self.trend.showGrid(x=True, y=True, alpha=0.3)
        self.trend.setLabel("bottom", "Time", units="s")
        self.trend.setLabel("left", "Cathode current", units="A")
        self.trend.getAxis("left").setWidth(70)
        bv.addWidget(self.big)
        bv.addWidget(self.trend, 1)
        self.pages.addWidget(bias_page)
        sweep_page = QWidget()
        sv = QVBoxLayout(sweep_page)
        sv.setContentsMargins(0, 0, 0, 0)
        self.top = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.bot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        for p in (self.top, self.bot):
            p.setLogMode(x=True, y=False)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(70)
            p.setLabel("bottom", "Frequency")
        sv.addWidget(self.top, 3)
        sv.addWidget(self.bot, 2)
        self.pages.addWidget(sweep_page)
        self.drive_page = dm.DrivePage()
        self.drive_page.choice.currentIndexChanged.connect(self._redraw)
        self.pages.addWidget(self.drive_page)
        self.items = []
        self.key = QLabel(" ")
        self.key.setTextFormat(Qt.RichText)
        self.key.setWordWrap(True)
        right = QVBoxLayout()
        right.addWidget(self.pages, 1)
        right.addWidget(self.key)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self._mode_changed()

    def _set_probes(self, p1, p2):
        """Set both probe boxes without counting it as a user choice."""
        self._setting_probes = True
        try:
            self.probe1.setCurrentIndex(PROBES.index(p1))
            self.probe2.setCurrentIndex(PROBES.index(p2))
        finally:
            self._setting_probes = False

    def _probe_changed(self, *_):
        if not self._setting_probes:
            self._probe_untouched = False

    # ------------------------------------------------------------------ setup
    def _mains(self):
        return self.setup.mains_hz() if self.setup is not None else 50.0

    def _load(self):
        return self.setup.load_ohm() if self.setup is not None else 8.0

    def update_from_setup(self):
        w = self.worker
        if isinstance(w, dm.DriveWorker) and w.isRunning() and self.setup is not None:
            # a limit changed on the Amplifier tab reaches the running steps at once
            w.set_gen_limit(self.setup.gen_limit_vpk())
            w.set_setup(load=self._load(), max_power=self.setup.max_power_w())
        elif isinstance(w, SweepWorker) and w.isRunning() and self.setup is not None:
            # … and a running sweep: no level it sets goes above it (review OD15-1)
            w.set_gen_limit(self.setup.gen_limit_vpk())
        if self.mode.currentIndex() != 0:
            self._redraw()

    def _amp_gain(self, simulate=None):
        """(gain, why not): the Amplifier tab's small-signal gain (V/V, larger channel), or
        (None, ''), or (None, why) when its gain test ran with the other Simulate setting
        than the run for which it is asked (review OS11-2 / XC11-2). simulate None: no
        check."""
        fn = getattr(self.setup, "small_signal_gain", None)
        g = fn() if callable(fn) else None
        if not g:
            return None, ""
        tag_fn = getattr(self.setup, "gain_test_simulate", None)
        tag = tag_fn() if callable(tag_fn) else None
        if simulate is not None and tag is not None and bool(tag) != bool(simulate):
            return None, GAIN_SIM_WHY[bool(tag)]
        return g, ""

    def _sweep_simulate(self, mode):
        """Whether the shown sweep of a mode was measured in Simulate: its points' tag, else
        its run's; None when unknown (review OT11-5, XC11-6)."""
        pts = [p for p in self.points.get(mode) or [] if not p.get("calibrating")]
        if not pts:
            return None
        tags = [bool(p["simulate"]) for p in pts if "simulate" in p]
        if tags:
            return any(tags)
        c = self.run_cfg.get(mode)
        return bool(c.simulate) if c is not None and hasattr(c, "simulate") else None

    def _opt_turns(self):
        """The turns ratio at 1 kHz of the last Output transformer sweep, or None (whether
        it was measured in Simulate or not: see _opt_turns_for)."""
        pts = [p for p in self.points[3] if not p.get("calibrating") and not p.get("clip")
               and finite(p.get("H"))]
        h = interp_complex(pts, 1e3, "H") if pts else None
        return abs(h) if h is not None and abs(h) > 0 else None

    def _opt_turns_for(self, simulate=None):
        """(turns ratio, why not) of the last Output transformer sweep for a run in
        (simulate True) or out of Simulate: (None, why) when the sweep was measured with the
        other setting. A simulated 25 : 1 made a real 40 : 1 read 0.39 × the power in
        Output stage under drive (review OT11-5, OS11-2 / XC11-2). simulate None: no check."""
        n = self._opt_turns()
        if n is None:
            return None, ""
        tag = self._sweep_simulate(3)
        if simulate is not None and tag is not None and tag != bool(simulate):
            return None, TURNS_SIM_WHY[tag]
        return n, ""

    def _mode_changed(self, *_):
        mode = self.mode.currentIndex()
        bias = mode == 0
        drive = mode == DRIVE
        sweep = mode in SWEEPS
        optm = mode == OPTM
        show = {self.opt_rs: optm, self.opt_turns: optm, self.opt_ra: optm,self.r1: bias or drive, self.r2: bias or drive, self.ua: bias,
                self.pmax: bias, self.smooth: bias,
                self.channel: bias, self.fstart: sweep, self.fstop: sweep,
                self.ppd: sweep, self.amplitude: sweep, self.rs: mode == 2,
                self.c_in: mode == 2, self.probe1: True, self.probe2: True,
                self.averages: sweep, self.resolution: sweep,
                self.drive_freq: drive, self.drive_gain: drive, self.drive_turns: drive,
                self.drive_pstart: drive, self.drive_ppd: drive, self.drive_live: drive}
        for w, on in show.items():
            w.setVisible(on)
            self.form.labelForField(w).setVisible(on)
        self.cal_btn.setVisible(mode == 2)
        self.live_btn.setVisible(drive)
        self.zero_btn.setVisible(bias)
        self.cal_label.setVisible(mode == 2)
        self.ref_btn.setVisible(sweep)
        self.start_btn.setText("Start" if bias else "Start steps" if drive else "Start sweep")
        if not self.is_running():
            if sweep:
                f0, f1, amp = DEFAULTS[mode][:3]
                self.fstart.setText(f0)
                self.fstop.setText(f1)
                self.amplitude.setValue(amp)
                self.resolution.setCurrentText("12" if mode in (3, OPTM) else "16")
                self.ppd.setValue(DEFAULT_PPD.get(mode, 6))
            # the mode's own probe defaults apply exactly while the user has not chosen
            # any probe; a user's choice is kept across modes (review BIC6-3, BIC7-2)
            if self._probe_untouched:
                p1, p2 = DEFAULT_PROBES[mode]
                self._set_probes(p1, p2)
        self.pages.setCurrentIndex(0 if bias else 2 if drive else 1)
        self.wiring.setText(self._wiring_text(mode))
        self._redraw()

    def _wiring_text(self, mode):
        if mode == OPTM:
            return (
                "<b>Wiring</b>: amplifier <b>off and unplugged</b>, the load and any Zobel "
                "off the secondary. Generator to CH1 and to a series resistor (100 Ω); its "
                "other end to the secondary (the tap for the nominal load) and CH2, 1:1; the "
                "secondary's common to ground. The primary stays open (the output tubes cold "
                "or out). The primary carries up to n × the generator voltage: keep fingers "
                "off the plate leads.")
        return [
            "<b>Wiring</b>: amplifier on, idle (input shorted, load connected). CH1 and CH2 "
            "across the cathode (sense) resistors of the two output tubes; HS3 ground to the "
            "amplifier ground. A cathode resistor carries the tube's whole current.",
            "<b>Wiring</b>: generator to the amplifier input (load connected); CH1 and CH2 on "
            "the two phase-splitter outputs (or the output-tube grids), <b>through 1:10 probes "
            "rated for B+</b>; probe grounds to the amplifier ground. Small "
            f"signal: generator at most {BALANCE_MAX_VPK:g} V pk (0.1 V pk default). <br>"
            "Output transformer halves: amplifier <b>off</b>, generator on the secondary, "
            "centre tap to ground, CH1 / CH2 on the two plate ends.",
            "<b>Wiring</b>: generator to CH1 and to a series resistor; its other end to the "
            "amplifier input and CH2. Amplifier on, load connected, volume up. Small "
            "signal: generator at most "
            f"{INPUT_IMP_MAX_VPK:g} V pk (0.2 V pk default). First "
            "<i>Measure open</i> with the amplifier input unplugged.",
            "<b>Wiring</b>: amplifier <b>off and unplugged</b>. Generator to the secondary "
            "(the tap for the nominal load) and CH1; CH2 across the <b>whole primary</b> "
            "(plate to plate: one plate end to the ground clip, the other to the probe tip - "
            "never half of the winding), through a <b>×10 probe</b>; CH1 at 1× (it sits on "
            "the generator). The primary carries n × the generator voltage (25 × 0.5 V = "
            f"12.5 V pk); a level that would put more than {PRIMARY_MAX_VPK:g} V pk on it is "
            "refused.",
            "<b>Wiring</b>: as Bias - CH1 and CH2 across an <b>unbypassed sense resistor "
            "(1–10 Ω)</b> in the cathode of each output tube (fixed bias), DC coupled, 1:1; "
            "HS3 ground to the amplifier ground. Generator to the amplifier input, the "
            "<b>dummy load</b> on the output. The steps go up to Max. output power (Amplifier "
            "tab). A cathode-bias resistor (tens of volts) or one shared by both tubes is "
            "refused."][mode]

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def _freqs(self):
        f0, f1 = parse_freq(self.fstart.text()), parse_freq(self.fstop.text())
        if not 1 <= f0 < f1 <= 2e6:
            raise ValueError("Need 1 Hz ≤ start < stop ≤ 2 MHz.")
        n = max(2, int(round(math.log10(f1 / f0) * self.ppd.value())) + 1)
        return list(np.geomspace(f0, f1, n))

    def start(self, calibrate=False, live=False):
        if self.is_running():
            return
        mode = self.mode.currentIndex()
        probes = [self.probe1.currentData(), self.probe2.currentData()]
        if mode == DRIVE:
            self._start_drive(probes, live)
            return
        if mode == 1 and (probes[0] < 10 or probes[1] < 10):
            QMessageBox.warning(
                self, "Probe needed",
                "Push-pull balance measures points inside the amplifier that sit at B+ "
                "(150–400 V DC): use 1:10 probes rated for B+ on both CH1 and CH2 (set "
                "both probe factors to 10×).")
            return
        if mode == 3 and probes[1] < 10:
            QMessageBox.warning(
                self, "Probe needed",
                "Output transformer: the primary carries n × the generator voltage; use a "
                "×10 probe on CH2 (10×) so it stays below the HS3's 80 V range (200 V "
                "input rating).")
            return
        if mode == 1 and self.amplitude.value() > BALANCE_MAX_VPK:
            QMessageBox.warning(
                self, "Level too high",
                f"Push-pull balance is a small-signal measurement with the amplifier on, the "
                f"load connected and the generator driving its input: the generator level is "
                f"limited to {BALANCE_MAX_VPK:g} V pk. Set a lower level, e.g. 0.1 V pk.")
            return
        if mode == OPTM and self.amplitude.value() > OPT_MODEL_MAX_VPK:
            QMessageBox.warning(
                self, "Level too high",
                f"Output transformer model: the primary carries up to n × the generator "
                f"voltage; the level is limited to {OPT_MODEL_MAX_VPK:g} V pk (0.5 V pk "
                f"default), plenty for the impedance of a secondary.")
            return
        if mode == OPTM and not calibrate and probes[1] > 1 and \
                self.opt_rs.value() > OPT_PROBE_RS_MAX:
            # the probe check cannot see a CH2 setting 10 × the wiring through a large
            # series resistor: a green fit with every value 10 × off (review OD12-2)
            QMessageBox.warning(
                self, "Probe setting",
                f"Output transformer model: CH2 is set to {probes[1]:g}×, and with a series "
                f"resistor of {opt_model.fmt_r(self.opt_rs.value())} the sweep cannot check "
                f"that setting: above {opt_model.fmt_r(OPT_PROBE_RS_MAX)} the secondary reads "
                f"too little for a {probes[1]:g}× setting on a 1:1 lead to show, and every "
                f"value of the model would then be {probes[1]:g} × off. Set CH2 to 1× for the "
                "direct lead (the wiring of this mode). Only with a real "
                f"{probes[1]:g}× probe on the secondary: a series resistor of at most "
                f"{opt_model.fmt_r(OPT_PROBE_RS_MAX)}; even there the sweep cannot check the "
                "setting on a secondary that reads little, such as one with a shorted turn.")
            return
        if mode == 2 and self.amplitude.value() > INPUT_IMP_MAX_VPK:
            QMessageBox.warning(
                self, "Level too high",
                f"Input impedance is a small-signal measurement with the amplifier on, the "
                f"volume up and the generator driving its input: the generator level is "
                f"limited to {INPUT_IMP_MAX_VPK:g} V pk. Set a lower level, e.g. 0.2 V pk.")
            return
        self._run += 1
        self._zero_next = False               # a pending zero does not cross a run boundary
        if mode == 0:
            chs = {0: [0, 1], 1: [0], 2: [1]}[self.channel.currentIndex()]
            cfg = SimpleNamespace(run=self._run, mode=0, channels=chs, probes=probes,
                                  r_ohm=[self.r1.value(), self.r2.value()],
                                  mains=self._mains(), simulate=self.simulate.isChecked())
            worker = BiasWorker(cfg)
            worker.reading.connect(self._on_reading)
        else:
            try:
                freqs = self._freqs()
            except ValueError as e:
                QMessageBox.warning(self, "Invalid settings", str(e))
                return
            sim = self.simulate.isChecked()
            # an open calibration measured in Simulate is not applied to HS3 sweeps, nor
            # the other way round (review BIC10-6)
            open_cal, cal_note = self._open_cal_for(sim)
            cfg = SimpleNamespace(
                run=self._run, mode=mode, freqs=freqs,
                amplitude=min(self.amplitude.value(), self.setup.gen_limit_vpk())
                if self.setup is not None else self.amplitude.value(),
                # the limit in force for every level the sweep sets (review OD15-1)
                gen_limit=self.setup.gen_limit_vpk() if self.setup is not None else None,
                rs=self.opt_rs.value() if mode == OPTM else self.rs.value(),
                c_in=self.c_in.value() * 1e-12,
                open_cal=open_cal, open_cal_probe=self.open_cal_probe,
                open_cal_note=cal_note,
                calibrating=calibrate, probe1=probes[0],
                probe2=probes[1], averages=self.averages.value(),
                resolution=int(self.resolution.currentText()), mains=self._mains(),
                simulate=sim, record_length=10000, periods=20)
            worker = SweepWorker(cfg)
            worker.point.connect(self._on_point)
            worker.progress.connect(lambda i, n: (self.progress.setRange(0, n),
                                                  self.progress.setValue(i)))
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        # only now that it runs: a refused start keeps the previous results
        if mode == 0:
            self.history.clear()
            for q in self.avg.values():
                q.clear()
            self.last = None
            self.bias_cfg = cfg
        elif calibrate:
            self._cal_points = []
        else:
            self.points[mode] = []
            self.run_cfg[mode] = cfg          # what the shown points are computed with
        self.cfg = cfg
        self.progress.setValue(0)
        self._redraw()
        self.worker = worker
        worker.status.connect(self.status.setText)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._set_running(True)
        worker.start()

    def _start_drive(self, probes, live):
        """Output stage under drive: the power steps, or Live trim at one power."""
        notes = []
        refused = []                    # values measured with the other Simulate setting
        sim = self.simulate.isChecked()
        gain = self.drive_gain.value() or None
        if gain is None:
            # only from a gain test of the same kind as this run (review OS11-2 / XC11-2)
            gain, why = self._amp_gain(sim)
            if gain:
                notes.append(f"gain ×{gain:.3g} from the Amplifier tab's gain test")
            elif why:
                refused.append(why)
        turns = self.drive_turns.value() or None
        if turns is None:
            turns, why = self._opt_turns_for(sim)          # (review OT11-5)
            if turns:
                notes.append(f"turns ratio {turns:.3g} : 1 from the Output transformer sweep")
            elif why:
                refused.append(why)
        if not gain and not turns:
            QMessageBox.warning(
                self, "Power unknown",
                "The power steps need the output power: enter the amplifier gain (V out / V "
                "in, or run the Amplifier tab's gain test) or the output transformer's turns "
                "ratio (or run the Output transformer sweep first)."
                + "".join(f" Not used: {w}." for w in refused))
            return
        notes += [f"not used: {w}" for w in refused]
        if self.setup is not None:
            load, max_p, gen_lim = (self._load(), self.setup.max_power_w(),
                                    self.setup.gen_limit_vpk())
        else:
            load, max_p, gen_lim = 8.0, 10.0, 1.0
        p_start = self.drive_pstart.value()
        if not live and p_start >= max_p * dm.LIMIT_NEAR:
            QMessageBox.warning(self, "Start power too high",
                                f"The start power ({p_start:g} W) must be below Max. output "
                                f"power ({max_p:g} W, Amplifier tab).")
            return
        live_w = min(self.drive_live.value(), max_p) if live else 0.0
        if live and live_w < self.drive_live.value():
            notes.append(f"Live trim limited to Max. output power {max_p:g} W")
        f = self.drive_freq.currentData()
        cfg = SimpleNamespace(
            run=self._run + 1, mode=DRIVE, f=f, f_shown=fmt_freq(f), probes=probes,
            r_ohm=[self.r1.value(), self.r2.value()], load=load, max_power=max_p,
            gen_limit=gen_lim, gain=gain or 0.0, turns=turns or 0.0, p_start=p_start,
            ppd=self.drive_ppd.value(), mains=self._mains(),
            simulate=self.simulate.isChecked(), live_w=live_w)
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self._run += 1
        self._zero_next = False
        self.drive_points = []
        self.drive_idle = None
        self.drive_cfg = cfg
        self.drive_notes = notes
        self.drive_h2_min = None
        self.cfg = cfg
        worker = dm.DriveWorker(cfg)
        worker.idle.connect(self._on_drive_idle)
        worker.point.connect(self._on_drive_point)
        self.progress.setRange(0, 0 if live else 1)
        self.progress.setValue(0)
        self._redraw()
        self.worker = worker
        worker.status.connect(self.status.setText)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._set_running(True)
        worker.start()

    def _on_drive_idle(self, d):
        if d.get("run") != self._run:
            return
        self.drive_idle = d
        self._redraw()

    def _on_drive_point(self, p):
        if p.get("run") != self._run:
            return
        if p.get("live"):
            # live trim: the newest reading replaces the previous live one
            self.drive_points = [q for q in self.drive_points if not q.get("live")]
            h2 = p.get("h2_pct")
            if h2 is not None and math.isfinite(h2):
                self.drive_h2_min = h2 if self.drive_h2_min is None else min(
                    self.drive_h2_min, h2)
        self.drive_points.append(p)
        self._redraw()

    def stop(self):
        self._zero_next = False               # a pending zero is dropped with the run
        if isinstance(self.worker, BiasWorker):
            self.worker.zero_pending.clear()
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
        self._active = running
        self.start_btn.setEnabled(not running)
        self.cal_btn.setEnabled(not running)
        self.live_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.zero_btn.setEnabled(running and self.cfg is not None and self.cfg.mode == 0)
        for w in (self.mode, self.r1, self.r2, self.channel, self.fstart, self.fstop, self.ppd,
                  self.amplitude, self.rs, self.opt_rs, self.c_in, self.probe1, self.probe2,
                  self.averages,
                  self.resolution, self.simulate, self.drive_freq, self.drive_gain,
                  self.drive_turns, self.drive_pstart, self.drive_ppd, self.drive_live):
            w.setEnabled(not running)

    def _open_cal_for(self, simulate):
        """(open calibration, note) for a sweep in or out of Simulate. One measured in
        Simulate (1 MΩ ∥ 103 pF) was applied to HS3 sweeps, ~10 % on |Zin| of a 100 kΩ
        input at 20 kHz; it is not, nor one from the HS3 in Simulate. The model is used
        instead and the note says so (review BIC10-6, as the Bode calibration, the Hum
        floor HIS8-2 and the bias zero BIC9-6)."""
        if not self.open_cal:
            return None, ""
        if bool(self.open_cal_simulate) != bool(simulate):
            return None, ("the open calibration was measured in Simulate: not applied to "
                          "HS3 sweeps" if self.open_cal_simulate else
                          "the open calibration was measured on the HS3: not applied in "
                          "Simulate")
        return self.open_cal, ""

    def _update_cal_label(self, *_):
        """The stored open calibration, and whether it applies with the Simulate setting
        (review BIC10-6)."""
        pts = self.open_cal
        if not pts or not hasattr(self, "cal_label"):
            return
        y = scope_admittance(1e3, 0, pts)
        text = (f"Open calibration ({self.open_cal_probe:g}× probe"
                + (", Simulate" if self.open_cal_simulate else "") + "): "
                f"{fmt_freq(pts[0][0])} … {fmt_freq(pts[-1][0])}, at 1 kHz "
                f"{fmt_ohm(1 / y.real) if y.real > 0 else 'open'} ∥ "
                f"{y.imag / (2 * math.pi * 1e3) * 1e12:.0f} pF")
        note = (self._open_cal_for(self.simulate.isChecked())[1]
                or cal_probe_note(self.open_cal_probe, self.probe2.currentData()))
        self.cal_label.setText(text + (f" ({note})" if note else ""))

    def _on_amplitude_changed(self, value):
        """The Amplifier tab lowered the generator limit mid-sweep: lower the drive too
        (review BOD4-2)."""
        if isinstance(self.worker, SweepWorker) and self.worker.isRunning():
            self.worker.set_amplitude(value)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Measurement failed", msg)

    def _on_finished(self):
        self._zero_next = False               # a pending zero does not outlive the run
        self._release()
        self._set_running(False)
        c = self.cfg
        if c is not None and c.mode == 2 and c.calibrating:
            # a NaN entry is truthy and would poison every later sweep through
            # np.interp: only finite points are stored (review BIC8-3)
            pts = [(p["freq"], p["y_open"]) for p in self._cal_points
                   if finite(p.get("y_open")) and p["y_open"] != 0]
            drop = [abs(1 - p["H"]) for p in self._cal_points if finite(p.get("H"))]
            if drop and float(np.median(drop)) < 1e-3 and self.status.text() == \
                    "Open calibration stored":
                pts = []
                self.status.setText("Calibration not stored: CH2 reads the same as CH1, so "
                                    "no current flows into the HS3 input. Is the series "
                                    "resistor between them?")
            if len(pts) < 2 and self.status.text() == "Open calibration stored":
                self.status.setText("Calibration not stored: fewer than two valid points. "
                                    "Check the generator → CH1 wiring.")
            if len(pts) >= 2 and self.status.text() == "Open calibration stored":
                self.open_cal = pts
                self.open_cal_probe = c.probe2
                # tagged: a simulated calibration is not applied to HS3 sweeps (BIC10-6)
                self.open_cal_simulate = bool(getattr(c, "simulate", False))
                self._update_cal_label()
        if c is not None and c.mode == DRIVE:
            self.progress.setRange(0, 1)
            self.progress.setValue(1 if self.drive_points else 0)
        mode = self.mode.currentIndex()
        self.ref_btn.setEnabled(mode not in (0, DRIVE) and (
            bool(self.points.get(mode)) or self.reference.get(mode) is not None))
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        # the last point's redraw ran while the worker still closed the device (the HS3
        # ramps the generator down for 0.3 s): the model was left out, the Result box
        # empty (review OT11-1). Now that the run is over, draw it
        self._redraw()

    # ------------------------------------------------------------------ bias
    def _zero_text(self):
        return [f"CH{ch + 1} {fmt_v(v)}" + (f" on ±{rng:g} V" if rng else "")
                for ch in sorted(self.zero) for rng, v in sorted(self.zero[ch].items()) if v]

    def _reading_tag(self, r, ch):
        """(Simulate, probe factor) channel ch of bias reading r was taken with: from the
        reading, else from the run's settings (review BIC9-6)."""
        c = self.cfg
        sim = r.get("simulate", getattr(c, "simulate", False))
        probes = r.get("probes", getattr(c, "probes", None))
        probe = probes[ch] if probes is not None and ch < len(probes) else 1
        return bool(sim), float(probe)

    def _zero_mismatch(self, ch, tag):
        """Why the stored zero of channel ch does not apply to a reading taken as tag
        ('' when it does, or there is none): it was taken in (or out of) Simulate, or with
        another probe factor (review BIC9-6, as the Hum tab's floor, HIS8-2)."""
        zt = self.zero_tag.get(ch)
        if zt is None or zt == tag or not any(self.zero.get(ch, {}).values()):
            return ""
        if zt[0] != tag[0]:
            return ("zero not applied: it was taken in Simulate" if zt[0] else
                    "zero not applied: it was taken on the HS3, not in Simulate")
        return (f"zero not applied: it was taken with the {zt[1]:g}× probe setting "
                f"(now {tag[1]:g}×)")

    def _zero_clicked(self):
        self._zero_next = True
        if isinstance(self.worker, BiasWorker):
            self.worker.zero_pending.set()    # the next capture keeps the range (BAL4-7)
        if self.last is None:
            # no reading has established the range yet: the worker defers the zero until
            # one normal reading has done so (review BIC6-6)
            self.status.setText("Zeroing after the first reading (to set the range)…")
        else:
            self.status.setText("Zeroing at the next readings, on the ranges of the "
                                "resistor readings…")

    def _on_reading(self, r):
        if r["run"] != self._run:
            return
        if r.get("zero", False):
            if not self._zero_next:
                return                        # an unmatched zero after Stop: drop it (BIC7-9)
            self._zero_next = False
            for ch, d in r["chans"].items():
                # per range: an offset taken on one HS3 range must not be applied on another;
                # the worker zeroes the resistor reading's range and its neighbours (BIC8-4)
                zs = d.get("zeros") or {d.get("range", 0.0): d["dc"]}
                # zeros taken in (or out of) Simulate or with another probe factor are
                # replaced, not merged with these (review BIC9-6)
                tag = self._reading_tag(r, ch)
                if self.zero_tag.get(ch) != tag:
                    self.zero[ch] = {}
                self.zero_tag[ch] = tag
                self.zero.setdefault(ch, {}).update(zs)
            self.status.setText("Zeroed: offset " + ", ".join(self._zero_text()) +
                                ". Reading…")
            for q in self.avg.values():
                q.clear()
            self.history.clear()
            self.last = None                  # no stale pre-zero values on screen (BAL4-10)
            self._redraw()
            return
        for ch, d in r["chans"].items():
            # not a zero taken in Simulate or with another probe factor (review BIC9-6)
            if not self._zero_mismatch(ch, self._reading_tag(r, ch)):
                d["dc"] -= self.zero.get(ch, {}).get(d.get("range"), 0.0)
            r_ohm = self.cfg.r_ohm[ch]
            d["i"] = d["dc"] / r_ohm if r_ohm else None
        self.history.append(r)
        for ch, d in r["chans"].items():
            self.avg[ch].append(d)
        n = self.smooth.value()
        mean = {}
        for ch, q in self.avg.items():
            last = list(q)[-n:]
            if last:
                mean[ch] = {k: float(np.mean([d[k] for d in last])) if last[0][k] is not None
                            else None for k in ("dc", "i", "ripple1", "ripple2", "ripple")}
                mean[ch]["clip"] = last[-1]["clip"]
        self.last = mean
        self._redraw()

    def _bias_text(self):
        m = self.last
        if not m:
            return "", ""
        mains = self._mains()
        cells, lines = [], []
        for ch in sorted(m):
            d = m[ch]
            col = CH_COLORS[ch]
            s = (f"<span style='color:{col}; font-size:22pt; font-weight:bold'>"
                 f"{fmt_a(d['i'])}</span><br><span style='color:{col}'>CH{ch + 1}: "
                 f"{fmt_v(d['dc'])}</span>")
            if self.ua.value() > 0:
                p = self.ua.value() * d["i"]
                s += (f"<br>{p:.3g} W = {p / self.pmax.value() * 100:.0f} % of "
                      f"{self.pmax.value():g} W")
            if d["clip"]:
                s += "<br><b style='color:#cc0000'>input clipped</b>"
            cells.append(s)
            lines.append(f"<b style='color:{col}'>CH{ch + 1}</b> {fmt_a(d['i'])} ({fmt_v(d['dc'])})")
            has_i = d["i"] is not None and abs(d["i"]) >= MIN_I
            pct = (f" ({d['ripple2'] / abs(d['dc']) * 100:.2g} %)" if has_i else "")
            lines.append(f"&nbsp;&nbsp;ripple {fmt_freq(2 * mains)} {fmt_v(d['ripple2'])} rms"
                         f"{pct}, {fmt_freq(mains)} {fmt_v(d['ripple1'])}")
            if not has_i:
                lines.append("&nbsp;&nbsp;<b>hardly any DC</b>: not across a cathode resistor, "
                             "or the amplifier is off")
            lines.append(f"&nbsp;&nbsp;all AC {fmt_v(d['ripple'])} rms")
        if (len(m) == 2 and m[0]["i"] is not None and m[1]["i"] is not None
                and min(abs(m[0]["i"]), abs(m[1]["i"])) >= MIN_I):
            i0, i1 = m[0]["i"], m[1]["i"]
            diff = (i1 - i0) / ((i0 + i1) / 2) * 100
            verdict = ("well matched" if abs(diff) <= 2 else "matched" if abs(diff) <= 5
                       else "mismatched")
            cells.append(f"<span style='font-size:18pt'>{diff:+.1f} %</span><br>CH2 − CH1 "
                         f"({verdict})<br>{fmt_a(i1 - i0)}")
            lines.append(f"Difference CH2 − CH1: {fmt_a(i1 - i0)} ({diff:+.1f} %, {verdict})")
        big = "<table width='100%'><tr>" + "".join(
            f"<td align='center' style='padding:12px'>{c}</td>" for c in cells) + "</tr></table>"
        return big, "<br>".join(lines)

    # ------------------------------------------------------------------ sweeps
    def _on_point(self, p):
        if self.cfg is None or p["run"] != self._run:
            return
        if p["calibrating"]:
            self._cal_points.append(p)
        else:
            self.points[p["mode"]].append(p)
        self._redraw()

    def _toggle_reference(self):
        mode = self.mode.currentIndex()
        if mode == 0:
            return
        if self.reference[mode] is not None:
            self.reference[mode] = None
            self.ref_btn.setText("Keep as reference")
        elif self.points[mode]:
            self.reference[mode] = list(self.points[mode])
            self.ref_btn.setText("Clear reference")
        self._redraw()

    def _series(self, mode, pts):
        """(x, top, bottom) arrays for a sweep, clipped points left out."""
        pts = [p for p in pts if not p["calibrating"] and not p.get("clip")]
        f = np.array([p["freq"] for p in pts])
        if mode == 1:
            b = [balance(p["H"]) for p in pts]
            return f, np.array([v[2] for v in b]), np.array([v[1] for v in b])
        if mode in (2, OPTM):
            z = [p.get("z") for p in pts]
            ok = np.array([v is not None for v in z])
            zz = np.array([v if v is not None else 1 for v in z], dtype=complex)
            mag = np.where(ok, np.abs(zz), np.nan)
            return f, mag, np.where(ok, np.degrees(np.angle(zz)), np.nan)
        h = np.array([p["H"] for p in pts], dtype=complex)
        return f, np.abs(h), np.degrees(np.angle(h))

    def _clear(self):
        for p, it in self.items:
            p.removeItem(it)
        self.items = []

    def _add(self, plot, item):
        plot.addItem(item)
        self.items.append((plot, item))

    def _update_export(self):
        """Export writes the shown mode: only with data of that mode."""
        mode = self.mode.currentIndex()
        self.export_btn.setEnabled(bool(self.history) if mode == 0 else
                                   bool(self.drive_points) if mode == DRIVE else
                                   bool(self.points.get(mode)))

    def _redraw(self, *_):
        self._clear()
        self._update_export()                  # every change of data or mode comes here
        mode = self.mode.currentIndex()
        if mode == 0:
            big, text = self._bias_text()
            self.big.setText(big or "<span style='color:#666666'>Start to read the cathode "
                                    "currents</span>")
            self.summary.setText(text)
            if self.history:
                t0 = self.history[0]["t"]
                for ch in (0, 1):
                    pts = [(r["t"] - t0, r["chans"][ch]["i"]) for r in self.history
                           if ch in r["chans"] and r["chans"][ch]["i"] is not None]
                    if pts:
                        col = CH_COLORS[ch]
                        self._add(self.trend, pg.PlotDataItem(
                            [a for a, _ in pts], [b for _, b in pts], pen=pg.mkPen(col, width=2)))
            z = self._zero_text()
            # a zero applies only on the range it was taken on: say so when the reading
            # in hand runs on another one (review BIC8-4)
            off, other = [], []
            if self.history:
                last = self.history[-1]
                for ch, d in sorted(last["chans"].items()):
                    zs = self.zero.get(ch, {})
                    why = self._zero_mismatch(ch, self._reading_tag(last, ch))
                    if why:                                       # (review BIC9-6)
                        other.append(f"CH{ch + 1} {why}")
                    elif any(zs.values()) and d.get("range") not in zs:
                        off.append(f"CH{ch + 1} now on ±{d.get('range', 0):g} V")
            self.key.setText("Live: one reading every ~0.7 s (16 bit, DC coupled); trend of the "
                             "last few minutes above" + (" · zero offset " + ", ".join(z)
                                                         + " (taken off readings on that range)"
                                                         if z else " · not zeroed")
                             + (" · " + ", ".join(off) + ": not zeroed there" if off else "")
                             + ("".join(f" · <b>{w}</b>" for w in other)))
            return
        if mode == DRIVE:
            live = next((p for p in reversed(self.drive_points) if p.get("live")), None)
            steps = [p for p in self.drive_points if not p.get("live")]
            self.drive_page.draw(steps, self.drive_idle, live, self.drive_h2_min)
            self.key.setText(
                f"<span style='color:{CH_COLORS[0]}'>■ tube A (CH1)</span> &nbsp; "
                f"<span style='color:{CH_COLORS[1]}'>■ tube B (CH2)</span> &nbsp; dashed: idle "
                "current · one period per step (the last eight, the newest strongest) · "
                "i_d = i_A − i_B is what the output transformer passes on")
            self.summary.setText(dm.summary_html(self.drive_points, self.drive_idle,
                                                 self.drive_cfg, self.drive_notes)
                                 if self.drive_idle else
                                 "<span style='color:#666666'>Start steps (or Live trim): the "
                                 "idle currents first, then the drive steps</span>")
            return
        if mode == OPTM:
            self._redraw_opt()
            return
        labels = {1: (("Imbalance |CH2| / |CH1| − 1 (%)", None), ("Phase error from 180° (°)", None)),
                  2: (("|Zin|", "Ω"), ("Phase of Zin (°)", None)),
                  3: (("Turns ratio (CH2 / CH1)", None), ("Phase (°)", None))}[mode]
        self.top.setLabel("left", labels[0][0], units=labels[0][1])
        self.bot.setLabel("left", labels[1][0], units=labels[1][1])
        for p in (self.top, self.bot):
            p.getAxis("left").enableAutoSIPrefix(labels[0][1] is not None and p is self.top)
        self.top.setLogMode(x=True, y=(mode == 2))
        col = CH_COLORS[1]
        ref = self.reference[mode]
        for pts, pen in ((ref, pg.mkPen(REF_COLOR, width=1.5, style=Qt.DashLine)),
                         (self.points[mode], pg.mkPen(col, width=2))):
            if not pts:
                continue
            f, a, b = self._series(mode, pts)
            if not np.any(np.isfinite(a)):
                continue
            kw = dict(pen=pen, connect="finite")
            if pts is self.points[mode]:
                kw.update(symbol="o", symbolSize=5, symbolBrush=col, symbolPen=col)
            self._add(self.top, pg.PlotDataItem(f, a, **kw))
            self._add(self.bot, pg.PlotDataItem(f, b, **kw))
        if mode == 1:
            for p, v in ((self.top, 0.0), (self.bot, 0.0)):
                self._add(p, pg.InfiniteLine(pos=v, angle=0, pen=pg.mkPen(
                    REF_COLOR, width=1, style=Qt.DashLine)))
        self.top.enableAutoRange()
        self.bot.enableAutoRange()
        key = [f"<span style='color:{col}'>■ measured</span>"]
        if ref:
            key.append(f"<span style='color:{REF_COLOR}'>– – reference</span>")
        if mode == 1:
            key.append("0 % and 0° = perfectly balanced (CH2 = −CH1)")
        elif mode == 2:
            hs3 = self._hs3_model(2)          # of the shown sweep (review BIC10-8)
            key.append("the HS3's own input (" + (
                "open calibration" if hs3.open_cal else
                f"1 MΩ × {hs3.probe2:g} ∥ CH2 capacitance") + ") taken out")
        else:
            key.append(f"reflected impedance = n² × {self._load():g} Ω (Amplifier tab load)")
        self.key.setText(" &nbsp;&nbsp; ".join(key))
        self.summary.setText(self._sweep_summary(mode))

    def _opt_n(self):
        """(turns ratio, where it comes from) for the model, or (None, why not). The
        transformer sweep's ratio only when it was measured with the same Simulate setting
        as the model's sweep (review OT11-5)."""
        if self.opt_turns.value() > 0:
            return self.opt_turns.value(), "entered"
        sim = self._sweep_simulate(OPTM)
        n, why = self._opt_turns_for(self.simulate.isChecked() if sim is None else sim)
        return (n, "from the transformer sweep") if n else (None, why)

    def opt_zs(self, f, simulate=None):
        """(Zs on f, note) for the Feedback loop tab: the amplifier's open-loop source
        impedance at the secondary from the transformer model and Source (ra-a); (None,
        why) without them. simulate: whether the loop sweep ran in Simulate; a model
        measured with the other setting is refused (review XC11-6). None: no check."""
        res = self._opt_fit()
        if not isinstance(res, dict):
            return None, ("no transformer model: run Bias & balance → Output transformer "
                          "model" if res is None else f"no transformer model ({res})")
        tag = self._sweep_simulate(OPTM)
        if simulate is not None and tag is not None and tag != bool(simulate):
            return None, MODEL_SIM_WHY[tag]
        n, why = self._opt_n()
        if not n:
            return None, ("the transformer model has no turns ratio: enter it on Bias & "
                          "balance, or run the Output transformer (unpowered) sweep"
                          + (f" ({why})" if why else ""))
        ra = self.opt_ra.value()
        if not ra:
            return None, ("no Source (ra-a): enter the tubes' plate resistance on Bias & "
                          "balance → Output transformer model")
        note = (f"Zs from the transformer model ({opt_model.fmt_r(ra)} plate to plate, "
                f"n = {n:.3g} : 1)")
        if opt_model.fit_colour(res) == opt_model.BAD:
            # shown in red on Bias & balance; said here too (review XC11-6)
            note += (f" ⚠ the model does not fit well ({res['rms_db']:.1f} dB, "
                     f"{res['rms_deg']:.0f}° rms): rough")
        if opt_model.shorted(res["p"]):
            note += " ⚠ the model reads as a shorted primary or turn: no use for Zs"
        p2 = self._opt_probe_unchecked()
        if p2:
            note += (f" ⚠ CH2 was set to {p2:g}× for the model's sweep: on a 1:1 lead the "
                     f"model and Zs are {p2:g} × off")
        return opt_model.source_z(f, res["p"], n, ra), note

    def opt_zs_top(self):
        """The top frequency of the sweep the transformer model was fitted to, or None."""
        res = self._opt_fit()
        return res["f_hi"] if isinstance(res, dict) else None

    def _opt_probe_unchecked(self):
        """The CH2 probe setting of the shown model's sweep when above 1×, else None. A
        passive secondary through the series resistor reads |H| ≤ 1, so the probe check
        (OPT_H_MAX) sees a setting p × the wiring only where the secondary reads above
        OPT_H_MAX / p on that lead; a sweep that ends Done cannot tell a real p× probe from a
        p× setting on a 1:1 lead on a secondary that reads less, such as one with a shorted
        turn: a green model 10 × off without its shorted-turn warning (review OD13-2)."""
        pts = self.points[OPTM]
        c = self.run_cfg.get(OPTM)
        if not pts or c is None or getattr(c, "probe2", 1) <= 1 or c.mode != OPTM:
            return None
        if not all(p.get("run") == c.run for p in pts):
            return None
        return c.probe2

    def _opt_probe_text(self):
        """The warning for _opt_probe_unchecked as plain text (review OD13-2), or ''. The
        Result box and the CSV carry it (OD14-4)."""
        p2 = self._opt_probe_unchecked()
        if not p2:
            return ""
        c = self.run_cfg[OPTM]
        lim = OPT_H_MAX / p2
        z = c.rs * lim / (1 - lim)
        return (f"CH2 was set to {p2:g}×. The sweep cannot tell a {p2:g}× probe from a "
                f"{p2:g}× setting on a 1:1 lead where the secondary reads below "
                f"{lim * 100:.2g} % of CH1 on that lead (|Z| below {opt_model.fmt_r(z)} "
                f"through {opt_model.fmt_r(c.rs)}; a shorted turn reads that low). On a 1:1 "
                f"lead every value here is {p2:g} × off (C ÷ {p2:g}) and a shorted turn does "
                "not show: set CH2 to 1× for the direct lead (the wiring of this mode) and run "
                "the sweep again.")

    def _opt_probe_note(self):
        """The Result box's warning for _opt_probe_unchecked (review OD13-2), or ''."""
        txt = self._opt_probe_text()
        return f"<br><span style='color:{opt_model.BAD}'>{txt}</span>" if txt else ""

    def _opt_csv_notes(self):
        """Comment rows for the Output transformer model's CSV: the CH1 / CH2 probe settings
        of the shown sweep, and the Result box's warnings (a CH2 setting the sweep cannot
        check, a red fit, a low Rc) or why there is no model. A model 10 × off was saved with
        nothing to say so (review OD14-4)."""
        c = self.run_cfg.get(OPTM) if self.points[OPTM] else None
        if c is not None:
            p1, p2 = getattr(c, "probe1", 1), getattr(c, "probe2", 1)
        else:
            p1, p2 = self.probe1.currentData(), self.probe2.currentData()
        rows = [["# CH1 / CH2 probe", f"{p1:g}×", f"{p2:g}×"]]
        res = self._opt_fit()
        if isinstance(res, dict):
            warn = opt_model.model_warnings(res, self._load())
            probe = self._opt_probe_text()
            rows += [["# warning", w] for w in ([probe] if probe else []) + warn]
        elif isinstance(res, str):
            rows.append(["# no model", res])
        return rows

    def _opt_fit(self):
        """The model fitted to the shown sweep (cached), an error text, or None while it
        runs or without points."""
        pts = [p for p in self.points[OPTM] if not p.get("clip") and p.get("z") is not None]
        # running until its `finished` is handled, not until the thread ends (OT11-1)
        if not pts or (self._active and self.cfg is not None and self.cfg.mode == OPTM):
            return None
        c = self.run_cfg.get(OPTM)
        bad = getattr(c, "invalid", None) if c is not None else None
        if bad and all(p.get("run") == c.run for p in pts):
            # a probe setting that does not match the wiring, or no signal on CH2: the
            # points are no measurement of the secondary (review OT11-4, XC11-6)
            return bad
        # each point's own verdict (opt_live: CH2's level against its floor and the series
        # resistor, away from mains hum; review OD12-1, OD12-3); points without one: 1 %
        if all("live" in p or "H" in p for p in pts) and opt_dead(
                [p["live"] if "live" in p else abs(p["H"]) >= OPT_DEAD_H for p in pts]):
            return ("no signal on CH2 (at its noise floor, or only close to mains hum, at "
                    "nearly every frequency): check the CH2 probe on the secondary")
        # the points themselves: a new sweep's list can take the id of the one before, and
        # with as many points it showed that sweep's model (review OD23-2)
        key = tuple((p["freq"], p["z"]) for p in pts)
        if self._opt_cache[0] == key:
            return self._opt_cache[1]
        try:
            res = opt_model.fit([p["freq"] for p in pts], [p["z"] for p in pts])
        except (ValueError, np.linalg.LinAlgError) as e:
            res = str(e)
        self._opt_cache = (key, res)
        return res

    def _redraw_opt(self):
        """Output transformer model: |Z| at the secondary with the fitted model (top), the
        predicted response of the output stage (bottom), the model in the Result box."""
        self.top.setLabel("left", "|Z| at the secondary", units="Ω")
        self.bot.setLabel("left", "Predicted response (dB)")
        self.top.getAxis("left").enableAutoSIPrefix(True)
        self.bot.getAxis("left").enableAutoSIPrefix(False)
        self.top.setLogMode(x=True, y=True)
        col = CH_COLORS[1]
        ref = self.reference[OPTM]
        for pts, pen in ((ref, pg.mkPen(REF_COLOR, width=1.5, style=Qt.DashLine)),
                         (self.points[OPTM], None)):
            if not pts:
                continue
            f, a, _ = self._series(OPTM, pts)
            if not np.any(np.isfinite(a)):
                continue
            if pen is None:
                self._add(self.top, pg.PlotDataItem(f, a, pen=None, symbol="o", symbolSize=6,
                                                    symbolBrush=col, symbolPen=col))
            else:
                self._add(self.top, pg.PlotDataItem(f, a, pen=pen, connect="finite"))
        res = self._opt_fit()
        n, n_note = self._opt_n()
        load = self._load()
        ra = self.opt_ra.value()
        key = [f"<span style='color:{col}'>● measured</span>"]
        if ref:
            key.append(f"<span style='color:{REF_COLOR}'>– – reference</span>")
        if isinstance(res, dict):
            fm = np.geomspace(res["f_lo"], res["f_hi"], 400)
            self._add(self.top, pg.PlotDataItem(fm, np.abs(opt_model.z_secondary(fm, res["p"])),
                                                pen=pg.mkPen("#333333", width=1.5)))
            key.append("— model")
            if n and ra:
                fr = fm                          # the same span as the plot above
                for rl, pen, label in (
                        (load, pg.mkPen("#2ca02c", width=2), "loaded"),
                        (None, pg.mkPen("#a85400", width=1.5, style=Qt.DashLine), "no load")):
                    db = 20 * np.log10(np.abs(opt_model.response(fr, res["p"], n, ra, rl)))
                    self._add(self.bot, pg.PlotDataItem(fr, np.clip(db, -40, 40), pen=pen))
                for v in (0.0, -3.0):
                    self._add(self.bot, pg.InfiniteLine(pos=v, angle=0, pen=pg.mkPen(
                        REF_COLOR, width=1, style=Qt.DotLine)))
                key.append(f"<span style='color:#2ca02c'>— predicted, {opt_model.fmt_r(ra)} "
                           f"→ {load:g} Ω</span>")
                key.append("<span style='color:#a85400'>– – no load</span>")
            self.summary.setText(opt_model.summary_html(res, n, n_note, ra, load)
                                 + self._opt_probe_note())
        elif isinstance(res, str):
            self.summary.setText(f"<b style='color:#cc0000'>No model: {res}</b>")
        else:
            self.summary.setText("<span style='color:#666666'>Start sweep: the model is fitted "
                                 "when the sweep is done</span>" if not self.points[OPTM]
                                 else "")
        self.top.enableAutoRange()
        self.bot.enableAutoRange()
        self.key.setText(" &nbsp;&nbsp; ".join(key))

    def _hs3_model(self, mode):
        """How the HS3's own input was taken out of the shown sweep: its run's CH2 probe,
        capacitance and open calibration, not the settings changed since (review BIC10-8).
        Without a run (points set otherwise), the settings a sweep would use now."""
        c = self.run_cfg.get(mode) if self.points.get(mode) else None
        if c is not None:
            return SimpleNamespace(probe2=c.probe2, c_in_pf=c.c_in * 1e12,
                                   open_cal=bool(c.open_cal),
                                   cal_probe=getattr(c, "open_cal_probe", c.probe2),
                                   note=getattr(c, "open_cal_note", ""))
        cal, note = self._open_cal_for(self.simulate.isChecked())
        return SimpleNamespace(probe2=self.probe2.currentData(), c_in_pf=self.c_in.value(),
                               open_cal=bool(cal), cal_probe=self.open_cal_probe, note=note)

    def _sweep_summary(self, mode):
        all_pts = [p for p in self.points[mode] if not p["calibrating"]]
        if not all_pts:
            return ""
        lines = []
        clip = any(p["clip"] for p in all_pts)
        # a clipped point is not a measurement: it stays off the numbers (BAL4-4), nor is
        # a point without a CH1 signal (NaN ratio: no "nan %", no argmax on NaN; BIC8-3)
        pts = [p for p in all_pts if not p.get("clip") and finite(p.get("H"))]
        f = [p["freq"] for p in pts]
        if pts and mode == 1:
            for fr in (20.0, 1e3, 20e3):
                h = interp_complex(pts, fr, "H")
                if h is not None:
                    db, ph, imb = balance(h)
                    lines.append(f"{fmt_freq(fr)}: {imb:+.1f} % ({db:+.2f} dB), {ph:+.1f}°")
            b = [balance(p["H"]) for p in pts]
            i = int(np.argmax([abs(v[1]) for v in b]))
            lines.append(f"largest phase error {b[i][1]:+.1f}° at {fmt_freq(f[i])}")
            if np.median([abs(v[1]) for v in b]) > 90:
                lines.append("<b>⚠ the two signals are in phase</b>: not the two sides of a "
                             "push-pull stage (or one probe is on the wrong point)")
            lines.append(f"levels at {fmt_freq(f[len(f) // 2])}: CH1 {fmt_v(pts[len(f) // 2]['v1'])} pk, "
                         f"CH2 {fmt_v(pts[len(f) // 2]['v2'])} pk")
            lines.append("<span style='color:#666666'>rule of thumb: within ±2 % and ±2° from "
                         "100 Hz to 10 kHz is well balanced</span>")
        elif pts and mode == 2:
            for fr in (20.0, 1e3, 20e3):
                z = interp_complex(pts, fr, "z")
                if z is not None:
                    r, cpar = r_parallel_c(z, fr)
                    lines.append(f"{fmt_freq(fr)}: |Z| {fmt_ohm(abs(z))}, "
                                 f"{math.degrees(cmath.phase(z)):+.1f}° → R {fmt_ohm(r)} ∥ "
                                 f"C {cpar * 1e12:.0f} pF")
            if all(p.get("z") is None for p in pts):
                lines.append("<b>Zin reads open at every frequency</b>: hardly any current "
                             "flows through the series resistor. Check that CH2 is on the "
                             "amplifier side of the resistor and the input is connected.")
            hs3 = self._hs3_model(2)          # of the shown sweep (review BIC10-8)
            if hs3.note:                      # (review BIC10-6)
                lines.append(f"<b>⚠ {hs3.note}</b>: the HS3 input is taken as 1 MΩ ∥ "
                             f"{hs3.c_in_pf:g} pF, scaled by the ×{hs3.probe2:g} CH2 probe")
            elif not hs3.open_cal:
                lines.append("<span style='color:#666666'>no open calibration: the HS3 input is "
                             f"taken as 1 MΩ ∥ {hs3.c_in_pf:g} pF, scaled by the "
                             f"×{hs3.probe2:g} CH2 probe</span>")
            elif cal_probe_note(hs3.cal_probe, hs3.probe2):           # (review OD23-3)
                lines.append(f"<b>⚠</b> {cal_probe_note(hs3.cal_probe, hs3.probe2)}")
            out = [p["freq"] for p in pts if p.get("outside_cal")]
            if out:                                   # (review BAL-R1)
                lines.append(f"<b>⚠ {len(out)} point(s) outside the open calibration</b> "
                             f"({fmt_freq(min(out))} … {fmt_freq(max(out))}): the HS3 input "
                             "is extended there as the R ∥ C of the nearest calibrated end - "
                             "less exact; calibrate over the whole sweep")
        elif pts:
            load = self._load()
            h1 = interp_complex(pts, 1e3, "H")
            if h1 is not None:
                n = abs(h1)
                lines.append(f"turns ratio at 1 kHz: {n:.3g} : 1")
                lines.append(f"primary impedance: {fmt_ohm(n * n * load)} plate to plate on "
                             f"{load:g} Ω")
            mags = [abs(p["H"]) for p in pts]
            i = int(np.argmax(mags))
            if h1 is not None and mags[i] > abs(h1) * 1.12:
                lines.append(f"resonance {fmt_freq(f[i])}, +{20 * math.log10(mags[i] / abs(h1)):.1f} dB")
            h20 = interp_complex(pts, 20.0, "H")
            if h20 is not None and h1 is not None:
                lines.append(f"at 20 Hz {20 * math.log10(abs(h20) / abs(h1)):+.2f} dB re 1 kHz")
        if clip:
            lines.append("<b style='color:#cc0000'>an input clipped at some points</b>")
        return "<br>".join(lines)

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "summary"):
            self._redraw()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def _export_simulate(self, mode):
        """Whether the result that is exported in this mode came from Simulate (DS25-4)."""
        c = self.drive_cfg if mode == DRIVE else self.bias_cfg if mode == 0 else None
        if c is not None:
            return bool(getattr(c, "simulate", False))
        return bool(self._sweep_simulate(mode)) if mode not in (0, DRIVE) else False

    def export_csv(self):
        import settings_store
        mode = self.mode.currentIndex()
        name = ["bias.csv", "push_pull_balance.csv", "input_impedance.csv",
                "output_transformer.csv", "output_stage_under_drive.csv",
                "output_transformer_model.csv"][mode]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export", os.path.join(settings_store.default_folder(), name), "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                sim = self._export_simulate(mode)
                w.writerows(dut_rows(getattr(self, "setup", None), sim))
                w.writerow(["# " + MODES[mode], time.strftime("%Y-%m-%d %H:%M:%S")])
                if mode == OPTM:
                    # the record of the sweep: its probe settings and the Result box's
                    # warnings, a model 10 × off among them (review OD14-4)
                    w.writerows(self._opt_csv_notes())
                elif mode == 2:
                    m = self._hs3_model(2)
                    why = m.open_cal and cal_probe_note(m.cal_probe, m.probe2)
                    w.writerows([["# warning", why]] if why else [])
                if mode == DRIVE:
                    w.writerows(dm.csv_rows(self.drive_points, self.drive_idle,
                                            self.drive_cfg))
                elif mode == 0:
                    w.writerow(["time_s", "channel", "dc_v", "current_a", "ripple_mains_v_rms",
                                "ripple_2x_mains_v_rms", "ac_v_rms"])
                    t0 = self.history[0]["t"] if self.history else 0
                    for r in self.history:
                        for ch, d in r["chans"].items():
                            w.writerow([f"{r['t'] - t0:.2f}", f"CH{ch + 1}", d["dc"], d["i"],
                                        d["ripple1"], d["ripple2"], d["ripple"]])
                else:
                    w.writerow(["freq_hz", "h_re", "h_im", "ch1_v_pk", "ch2_v_pk", "clipped"]
                               + (["zin_re", "zin_im", "outside_open_cal"] if mode == 2 else
                                  ["zsec_re", "zsec_im"] if mode == OPTM else []))
                    for p in self.points[mode]:
                        row = [p["freq"], p["H"].real, p["H"].imag, p["v1"], p["v2"],
                               "yes" if p["clip"] else "no"]
                        if mode == 2:
                            z = p.get("z")
                            row += [z.real, z.imag] if z is not None else ["open", ""]
                            row.append("yes" if p.get("outside_cal") else "no")
                        if mode == OPTM:
                            z = p.get("z")
                            row += [z.real, z.imag] if z is not None else ["open", ""]
                        w.writerow(row)
                    res = self._opt_fit() if mode == OPTM else None
                    if isinstance(res, dict):
                        w.writerows(opt_model.csv_rows(res, self._opt_n()[0]))
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
