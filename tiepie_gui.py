"""
HandyAudioAnalyzer: GUI for the TiePie Handyscope HS3.

Tabs: Amplifier (amp_tab.py), Oscilloscope (scope_tab.py), Bode plot (here + bode_hs3.py,
reference traces in bode_refs.py), Feedback loop (loop_tab.py + loop_gain.py),
Square & stability (step_tab.py), XY transfer (xy_tab.py), Bias & balance (balance_tab.py), Output impedance (impedance_tab.py), Crosstalk
(crosstalk_tab.py), FFT (thd_tab.py), THD vs power (power_tab.py), THD vs frequency
(freq_tab.py), IMD (imd_tab.py),
Distortion (diana/), Hum & noise (hum_tab.py).
Light/dark theme: theme.py, Settings → Theme (and Settings → Start-up tab).

    pip install -r requirements.txt
    python tiepie_gui.py
"""

import math
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from pyqtgraph.util.garbage_collector import GarbageCollector
from PySide6.QtCore import (QEvent, QSettings, Qt, QThread, QTimer, Signal, QtMsgType,
                            qInstallMessageHandler)
from PySide6.QtGui import QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QFrame, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

import app_info
import os
import settings_store
import theme
theme.install()                              # before any plot or widget is created

import bode_balance as bb
import bode_cal
import bode_hs3
from hs3_common import (GENERATOR_STUCK, HS3_FS_MAX, STUCK_AFTER, Aborted, driver_error, generator_stuck,
                        probe_factors, wait)
from bode_refs import RefPanel, point_invalid
from scope_tab import AxisOnlyViewBox, CH_COLORS, DeviceGuard, ScopeTab, _TimeOnlyAreaViewBox
from plot_cursors import (
    CursorSet, ElidedLabel, FreqXCursor, YCursor, fmt_db, fmt_deg, info_label,
)
from thd_tab import ThdTab
from diana.distortion_tab import DistortionTab
from hum_tab import HumTab
from amp_tab import AmpTab
from power_tab import PowerTab
from impedance_tab import ZoutTab
from crosstalk_tab import CrosstalkTab
from imd_tab import ImdTab
from freq_tab import FreqTab
from step_tab import StepTab
from xy_tab import XYTab
from balance_tab import BalanceTab
from loop_tab import LoopTab
from sequence_tab import SequenceTab
from dut_info import dut_rows
from si_units import fmt_freq, parse_freq   # shared with the scope tab

GEN_FMIN = 1.0      # Hz: as on the other tabs (one capture below 1 Hz takes minutes)
GEN_FMAX = 2e6      # HS3 AWG limit


SPACING_ROUND = "Round: 1, 2, 3 … 9 × 10ⁿ"
SPACING_LOG = "Even on log axis"


def freq_grid(fstart, fstop, per_decade, spacing):
    """Frequencies from fstart to fstop with `per_decade` points in every decade.

    Round spacing: mantissas 1, 1+9/N, 1+18/N … within each decade
                   (N=9 gives 10, 20, 30 … 90, 100, 200 …).
    Log spacing:   10**(k/N), evenly spaced on a log axis.
    The grid is anchored to whole decades; fstart and fstop are always included.
    """
    grid = []
    for d in range(math.floor(math.log10(fstart)), math.ceil(math.log10(fstop)) + 1):
        for k in range(per_decade):
            m = 1 + 9 * k / per_decade if spacing == SPACING_ROUND else 10 ** (k / per_decade)
            grid.append(float(f"{m * 10 ** d:.6g}"))
    inside = [f for f in grid if fstart * (1 + 1e-9) < f < fstop * (1 - 1e-9)]
    return [fstart] + inside + [fstop]


class FreqAxis(pg.AxisItem):
    """Log-frequency axis labelled 10 Hz, 1 kHz, 2 MHz … instead of 10^n."""

    def __init__(self):
        super().__init__(orientation="bottom")
        self.enableAutoSIPrefix(False)
        self.extra = []          # extra labelled frequencies, e.g. sweep start/stop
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
        if span > 0 and size / span > 220:            # room for 2× and 5× labels
            labelled += [v for v in minors
                         if round(10 ** (v - math.floor(v))) in (2, 5)]
        for f in self.extra:                           # e.g. "2 MHz" at the sweep end
            v = math.log10(f)
            if minVal <= v <= maxVal and all(abs(v - u) > 0.15 for u in labelled):
                labelled.append(v)
                if all(abs(v - u) > 1e-9 for u in minors + majors):
                    minors.append(v)
        self._labelled = labelled
        return [(1.0, majors), (0.1, sorted(minors))]

    def tickStrings(self, values, scale, spacing):
        if not self.logMode:
            return super().tickStrings(values, scale, spacing)
        return [fmt_freq(10 ** v) if any(abs(v - u) < 1e-9 for u in self._labelled) else ""
                for v in values]


# --------------------------------------------------------------------------- #
# Sweep worker (runs in its own thread so the GUI stays responsive)
# --------------------------------------------------------------------------- #
class _SimLoopback:
    """Mixed into the simulated device for Simulate's calibration sweep: the generator
    straight to CH1 and CH2, as the calibration asks for, not the simulated device - so a
    simulated calibration reads flat, as a real loop-back does, and is not refused as a
    device left in the loop (review BOD10-1). Noise, ranges, quantisation and clipping are
    the simulated device's."""

    def transfer_h(self, f):
        return 1.0

    def acquire(self, fs, n):
        if not self.stereo:
            return super().acquire(fs, n)       # transfer: CH2 = CH1 = the generator
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        fs = min(fs, self.sample_rate_max)
        x = self.amp * np.sin(2 * np.pi * self.f * np.arange(n) / fs)  # from the period start
        out = []
        for ch in (0, 1):
            r = self.rng_v[ch]
            q = 2 * r / 2 ** self.resolution
            y = x + self.rng.normal(0, self.noise, n)
            out.append(np.clip(np.round(y / q) * q, -r, r))
        return fs, out[0], out[1]


class SweepWorker(QThread):
    point = Signal(object)          # dict: Signal(object) keeps the key order (CSV, BOD4-6)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._new_amp = None
        self._restart_point = False
        self._amp_changed = False
        self._first_amp = None        # generator amplitude of the first measured point

    def stop(self):
        self._stop = True

    def set_amplitude(self, amplitude):
        """Generator limit lowered while the sweep runs (Amplifier tab): lower the
        generator at once, also during a settle wait or a capture (LIM6-11). Never raised in
        a running sweep: nothing checks the output power here (review SH22-1)."""
        self._new_amp = min(float(amplitude), self.cfg.amplitude)

    def _adopt_amp(self, dev):
        """Apply a pending amplitude from set_amplitude to the running generator right
        away. Returns True when the amplitude changed."""
        a = self._new_amp
        if a is not None and a != self.cfg.amplitude:
            self.cfg.amplitude = a
            dev.set_amplitude(a)
            return True
        return False

    def _abort_check(self, dev):
        """should_stop for wait() and measure_point: stop on request, or abort the
        current point when the amplitude changed mid-point (the loop redoes it)."""
        if self._stop:
            return True
        if self._adopt_amp(dev):
            self._restart_point = True
            return True
        return False

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            probes = getattr(c, "probes", None)          # sweep snapshot (BOD7-3)
            if c.simulate:
                sim = bode_hs3.Simulated
                if getattr(c, "loopback", False) and isinstance(sim, type):  # BOD10-1
                    sim = type("SimulatedLoopback", (_SimLoopback, sim), {})
                dev = sim(resolution=c.resolution)
            elif probes is not None:
                dev = bode_hs3.HS3(c.resolution, probes=probes)
            else:
                dev = bode_hs3.HS3(c.resolution)
            dev.should_stop = lambda: self._abort_check(dev)   # Stop / new amplitude
            if self._stop:                          # stopped while opening (BOD6-1)
                self.status.emit("Stopped")
                return
            freqs = c.freqs
            rng_state = [dev.set_range(0, 8), dev.set_range(1, 8)]
            dev.set_generator_trigger(c.mode == "stereo")
            if self._stop:                          # stopped during the setup above
                self.status.emit("Stopped")
                return
            # a limit lowered while opening: adopted right before the start, so nothing
            # runs between reading it and starting the generator at it (review BOD9-7)
            self._adopt_amp(dev)
            dev.start_generator(freqs[0], c.amplitude)
            self.status.emit("Sweeping…")
            stopped = False
            for i, f in enumerate(freqs):
                if self._stop:
                    stopped = True
                    break
                self._adopt_amp(dev)                # apply a pending limit before the point
                while True:
                    if self._stop:
                        stopped = True
                        break
                    self._restart_point = False
                    f_act = dev.set_frequency(f)
                    try:
                        if c.simulate:
                            wait(0.03, lambda: self._abort_check(dev))
                        else:
                            wait(c.settle + c.settle_periods / f_act,
                                 lambda: self._abort_check(dev))
                        r = bode_hs3.measure_point(dev, f_act, c, rng_state)
                    except Aborted:
                        if self._stop or not self._restart_point:
                            stopped = True
                            break
                        continue                # amplitude changed: redo at the new one
                    if self._adopt_amp(dev):
                        # changed while the point was measured (no poll got in between)
                        continue
                    break
                if stopped:
                    break
                # a calibration is only invalid when the amplitude differed between
                # measured points; a limit lowered while opening is fine (BOD7-6)
                if self._first_amp is None:
                    self._first_amp = c.amplitude
                elif abs(c.amplitude - self._first_amp) > 1e-9:
                    self._amp_changed = True
                self.point.emit(r)
                self.progress.emit(i + 1, len(freqs))
            self.status.emit("Stopped" if stopped else "Done")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:                      # report to GUI instead of dying silently
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()


def _clipped(r, side):
    """Is the point behind trace `side` invalid (clipped, dead CH1 or trigger failed)?
    Transfer mode: the one trace depends on both channels; stereo: trace 0 = CH1,
    trace 1 = CH2. Invalid points are marked and left out of the summary."""
    if r.get("trigger_failed") or (side == 0 and r.get("dead_ch1")):
        return True
    if "gain2_db" in r:
        return bool(r.get("clip_ch1" if side == 0 else "clip_ch2"))
    return side == 0 and bool(r.get("clip_ch1") or r.get("clip_ch2"))


def _finite(r, *keys):
    """All `keys` of result `r` are present and finite (NaN: a point left out of the plots)."""
    return all(math.isfinite(r.get(k, float("nan"))) for k in keys)


# CSV column order (review BOD6-4/SH7-9): shared with bode_hs3.save_csv so the header is
# globally ordered, not in per-point first-seen order.
RESULT_KEY_ORDER = bode_hs3.RESULT_KEY_ORDER


def _ordered_result(r):
    """Result dict with the keys in the documented CSV order (other keys kept, at the end)."""
    out = {k: r[k] for k in RESULT_KEY_ORDER if k in r}
    out.update((k, v) for k, v in r.items() if k not in out)
    return out


# --------------------------------------------------------------------------- #
# Bode tab
# --------------------------------------------------------------------------- #
MODE_TRANSFER = "Transfer: CH2 / CH1"
LIVE_DB, LIVE_POINTS = -40.0, 3     # a channel with so many points above this is not dead
WEAK_DB = -40.0                     # … but always this far below the other one it may be (OD27-2)
MODE_STEREO = "Stereo: CH1 and CH2 vs generator"
GAIN_COLOR, PHASE_COLOR = "#1f77b4", "#d62728"       # transfer mode traces
CLIP_COLOR = "#ff7f0e"                                # marks clipped (invalid) points
DIFF_COLOR = "#2ca02c"                                # CH1 − CH2 difference traces
VIEW_ABS, VIEW_NORM, VIEW_DIFF = range(3)
VIEW_NAMES = ["Gain and phase", "Normalised to the reference", "Difference CH1 − CH2"]


class BodeTab(QWidget):
    OWNER = "Bode sweep"

    def __init__(self, guard=None):
        super().__init__()
        self.guard = guard if guard is not None else DeviceGuard()   # shared HS3 lock
        self._holding_guard = False
        self.results = []
        self.worker = None
        self.raw_results = []                   # as measured; self.results = calibrated
        self.cal = {}                            # mode (+ "-sim") -> bode_cal.Calibration
        self._ignored_cal = {}                   # mode -> saved file not loaded (BOD10-1)
        self.cal_folder = settings_store.default_folder()
        self._calibrating = False
        self._cfg = None
        self._sweep_probes = None               # probe factors snapshot of the sweep
        self._running = False

        # ---- settings panel ----
        self.mode = QComboBox()
        self.mode.addItems([MODE_TRANSFER, MODE_STEREO])
        theme.full_entry(
            self.mode,
            "Transfer: generator → CH1 and the device input; device output → CH2.\n"
            "   H = CH2 / CH1, so the generator's own response cancels out.\n"
            "Stereo: generator → both inputs of a stereo device; its outputs → CH1 and CH2.\n"
            "   Each channel is compared with an ideal sine of the set amplitude\n"
            "   (phase from the generator's period start); CH1 on the left axes,\n"
            "   CH2 on the right axes.")
        self.fstart = QLineEdit("10")
        self.fstop = QLineEdit("1M")
        for w in (self.fstart, self.fstop):
            w.setToolTip("Hz. Accepts 10, 1k, 2.5M, 1e6 …  (HS3 generator: up to 2 MHz)")

        self.points = QSpinBox()
        self.points.setRange(1, 100)
        self.points.setValue(9)
        self.points.setToolTip("Points per decade. 9 with round spacing gives 10, 20 … 90, 100, 200 …")

        self.spacing = QComboBox()
        self.spacing.addItems([SPACING_ROUND, SPACING_LOG])
        self.spacing.setToolTip("Round: 1, 2, 3 … 9 × 10ⁿ (with 9 points/decade).\n"
                                "Even on log axis: 10^(k/N), equal gaps on the plot.")

        self.npoints = QLabel()
        for w in (self.fstart, self.fstop):
            w.textChanged.connect(self._update_count)
        self.points.valueChanged.connect(self._update_count)
        self.spacing.currentIndexChanged.connect(self._update_count)

        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.01, 12)
        self.amplitude.setDecimals(3)
        self.amplitude.setSingleStep(0.1)
        self.amplitude.setValue(1.0)
        self.amplitude.setSuffix(" V pk")

        self.resolution = QComboBox()
        self.resolution.addItems(["12", "14", "16"])
        self.resolution.setToolTip("12 bit: up to 10 MSa/s (needed for high frequencies).\n"
                                   "14/16 bit: lower noise, but max 3.125 MSa/s / 195.3 kSa/s.")

        self.setup = None       # the Amplifier tab (mains frequency), set by the main window

        self.simulate = QCheckBox("Simulate (no hardware)")
        self.simulate.setToolTip(
            "Transfer mode: a 10 kHz RC low-pass.\n"
            "Stereo mode: two amplifier channels: CH1 8 Hz – 10 kHz; CH2 0.9× the gain,\n"
            "10 Hz – 6 kHz with a +1.25 dB peak near the top (2nd-order roll-off).")

        form = QFormLayout()
        form.addRow("Mode", self.mode)
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Points / decade", self.points)
        form.addRow("Spacing", self.spacing)
        form.addRow("Total points", self.npoints)
        form.addRow("Amplitude", self.amplitude)
        form.addRow("Resolution (bit)", self.resolution)
        form.addRow(self.simulate)
        box = QGroupBox("Sweep settings")
        box.setLayout(form)

        self.start_btn = QPushButton("Start sweep")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.save_btn = QPushButton("Save CSV…")
        self.stop_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(lambda: self.start_sweep())
        self.stop_btn.clicked.connect(self.stop_sweep)
        self.save_btn.clicked.connect(self.save_csv)

        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        # the last point's values, in one row under the plots (below the nearest-point
        # line): one fixed line, so the plots keep their height while a sweep runs and no
        # empty line is left under them. Its warnings follow the frequency, so a window too
        # narrow for the row cuts off values, with an "…", never a warning (review UI18-1);
        # the tooltip has it whole
        self.readout = info_label(1, size=11, cls=ElidedLabel)
        self.readout.setTextFormat(Qt.PlainText)
        self.readout.setWordWrap(False)
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.readout.setText("")

        left = QVBoxLayout()
        left.addWidget(box)

        # ---- loop-back calibration ----
        self.cal_label = QLabel()
        self.cal_label.setWordWrap(True)
        self.cal_measure_btn = QPushButton("Measure calibration…")
        theme.set_role(self.cal_measure_btn, "alt")       # blue: a second way to start
        self.cal_measure_btn.setToolTip(
            "Connect the generator straight to CH1 and CH2 (no device) and sweep with the\n"
            "current settings. The result is stored for this mode and subtracted from\n"
            "later sweeps: in stereo mode it removes the generator's own response and\n"
            "trigger delay, in transfer mode the small CH1/CH2 mismatch.")
        self.cal_measure_btn.clicked.connect(self.measure_calibration)
        self.cal_clear_btn = QPushButton("Clear")
        self.cal_clear_btn.setToolTip("Delete the calibration of this mode")
        self.cal_clear_btn.clicked.connect(self.clear_calibration)
        self.apply_cal = QCheckBox("Apply to the results")
        self.apply_cal.setChecked(True)
        self.apply_cal.setToolTip("Subtract the stored calibration (gain and phase) from the "
                                  "results of this mode")
        cal_lay = QVBoxLayout()
        cal_lay.addWidget(self.cal_label)
        cal_btns = QHBoxLayout()
        cal_btns.addWidget(self.cal_measure_btn, 1)
        cal_btns.addWidget(self.cal_clear_btn)
        cal_lay.addLayout(cal_btns)
        cal_lay.addWidget(self.apply_cal)
        cal_box = QGroupBox("Loop-back calibration")
        cal_box.setLayout(cal_lay)
        left.addWidget(cal_box)
        btns = QHBoxLayout()
        btns.addWidget(self.start_btn)
        btns.addWidget(self.stop_btn)
        left.addLayout(btns)
        left.addWidget(self.save_btn)
        left.addWidget(self.progress)
        left.addWidget(self.status)

        # ---- response and balance ----
        self.view = QComboBox()
        self.view.addItems(VIEW_NAMES)
        self.view.setToolTip(
            "Gain and phase: as measured (stereo: CH1 left axes, CH2 right axes).\n"
            "Normalised: each channel's gain 0 dB at the reference frequency, both\n"
            "   channels on one axis, so their shapes can be compared directly.\n"
            "Difference CH1 − CH2 (stereo): gain and phase difference, with a ±0.5 dB band.\n"
            "Reference traces are shown in the Gain and phase view only.")
        self.ref_freq = QLineEdit("1k")
        self.ref_freq.setToolTip("Reference frequency for the normalised gain, the −1 / −3 dB\n"
                                 "points, peaking and polarity (default 1 kHz).")
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setToolTip(
            "−1 / −3 dB: where the gain has fallen that far below the reference\n"
            "(\u25bd on the plot); '<' or '>' = not reached inside the sweep.\n"
            "Peak: the gain rising above the reference by 0.25 dB or more (\u25b3).\n"
            "Polarity: inverted when the phase at the reference is beyond ±90°.\n"
            "CH1 − CH2: largest gain and phase difference in 20 Hz – 20 kHz.")
        an_form = QFormLayout()
        an_form.addRow("View", self.view)
        an_form.addRow("Reference", self.ref_freq)
        an_lay = QVBoxLayout()
        an_lay.addLayout(an_form)
        an_lay.addWidget(self.summary)
        an_box = QGroupBox("Response and balance")
        an_box.setLayout(an_lay)
        left.addWidget(an_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        left_w = QScrollArea()
        left_w.setWidget(inner)
        left_w.setWidgetResizable(True)
        left_w.setFrameShape(QFrame.NoFrame)
        left_w.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_w.setFixedWidth(300)
        for c in (self.mode, self.spacing, self.view):     # long items must not widen the panel
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(12)

        # ---- plots ----
        # Each plot has a left axis (transfer result, or CH1 in stereo mode) and a right
        # axis with its own view box for CH2 (stereo mode only). Scroll/drag on an axis
        # zooms/moves that trace only; inside the plot, the frequency axis.
        self.gain_axis, self.phase_axis = FreqAxis(), FreqAxis()
        self.gain_plot = pg.PlotWidget(viewBox=_TimeOnlyAreaViewBox(),
                                       axisItems={"bottom": self.gain_axis})
        self.phase_plot = pg.PlotWidget(viewBox=_TimeOnlyAreaViewBox(),
                                        axisItems={"bottom": self.phase_axis})
        self.vb2 = {}
        for p in (self.gain_plot, self.phase_plot):
            pi = p.getPlotItem()
            p.setLogMode(x=True, y=False)
            p.showGrid(x=True, y=True, alpha=0.3)
            for side in ("left", "right"):
                pi.getAxis(side).enableAutoSIPrefix(False)   # always dB / °, never mdB
                pi.getAxis(side).setWidth(70)                # same width -> plots line up
            p.getAxis("bottom").setStyle(hideOverlappingLabels=False)  # keep edge labels
            vb2 = AxisOnlyViewBox()
            vb2.setZValue(-1)
            pi.scene().addItem(vb2)
            pi.getAxis("right").linkToView(vb2)
            vb2.setXLink(pi.getViewBox())
            pi.getViewBox().sigResized.connect(
                lambda *_, vb=pi.getViewBox(), vb2=vb2: self._sync_vb2(vb, vb2))
            self.vb2[p] = vb2
        self.phase_plot.setLabel("bottom", "Frequency")
        self.phase_plot.setXLink(self.gain_plot)
        pen = dict(width=2)
        self.gain_curve = self.gain_plot.plot(pen=pg.mkPen(GAIN_COLOR, **pen), symbol="o",
                                              symbolSize=5, symbolBrush=GAIN_COLOR)
        self.phase_curve = self.phase_plot.plot(pen=pg.mkPen(PHASE_COLOR, **pen), symbol="o",
                                                symbolSize=5, symbolBrush=PHASE_COLOR)
        self.gain2_curve, self.phase2_curve = [
            pg.PlotDataItem(pen=pg.mkPen(CH_COLORS[1], **pen), symbol="o", symbolSize=5,
                            symbolBrush=CH_COLORS[1]) for _ in range(2)]
        for p, c in ((self.gain_plot, self.gain2_curve), (self.phase_plot, self.phase2_curve)):
            c.setLogMode(True, False)              # not log-scaled by a PlotItem
            self.vb2[p].addItem(c)
        # clipped points: an orange cross over the point (x given as log10 f)
        self.clip_marks = {}
        for p in (self.gain_plot, self.phase_plot):
            for side in (0, 1):
                m = pg.ScatterPlotItem(symbol="x", size=14, pen=pg.mkPen(CLIP_COLOR, width=2),
                                       brush=pg.mkBrush(CLIP_COLOR))
                m.setZValue(10)
                (p.getPlotItem() if side == 0 else self.vb2[p]).addItem(m)
                self.clip_marks[p, side] = m
        # points a calibration in use did not correct (outside its frequencies): drawn hollow,
        # an open circle over the point (x as log10 f)
        self.uncal_marks = {}
        for p in (self.gain_plot, self.phase_plot):
            for side in (0, 1):
                m = pg.ScatterPlotItem(symbol="o", size=8)
                m.setZValue(9)
                (p.getPlotItem() if side == 0 else self.vb2[p]).addItem(m)
                self.uncal_marks[p, side] = m
        # normalised view: CH2 is on the main axes, so its clip / uncalibrated marks
        # go there too, with its trace (review BOD6-3)
        self.clip_marks_norm = {}
        self.uncal_marks_norm = {}
        for p in (self.gain_plot, self.phase_plot):
            m = pg.ScatterPlotItem(symbol="x", size=14, pen=pg.mkPen(CLIP_COLOR, width=2),
                                   brush=pg.mkBrush(CLIP_COLOR))
            m.setZValue(10)
            p.getPlotItem().addItem(m)
            self.clip_marks_norm[p] = m
            m = pg.ScatterPlotItem(symbol="o", size=8)
            m.setZValue(9)
            p.getPlotItem().addItem(m)
            self.uncal_marks_norm[p] = m
        # normalised view: CH2 on the main axes; difference view: ±0.5 dB band
        self.norm2_gain, self.norm2_phase = [
            p.plot(pen=pg.mkPen(CH_COLORS[1], width=2), symbol="o", symbolSize=5,
                   symbolBrush=CH_COLORS[1]) for p in (self.gain_plot, self.phase_plot)]
        self.band = pg.LinearRegionItem(values=(-bb.BALANCE_TOL_DB, bb.BALANCE_TOL_DB),
                                        orientation="horizontal", movable=False,
                                        brush=pg.mkBrush(44, 160, 44, 40),
                                        pen=pg.mkPen(DIFF_COLOR, style=Qt.DashLine))
        self.band.setZValue(-20)
        self.gain_plot.addItem(self.band, ignoreBounds=True)
        # −3 dB points (▽) and peaks (△): CH1 / transfer on the main axes, CH2 on its
        # own axes (gain and phase view) or on the main axes (normalised view)
        self.marks = {}
        for key, target in ((0, self.gain_plot.getPlotItem()), (1, self.vb2[self.gain_plot]),
                            (2, self.gain_plot.getPlotItem())):
            m = pg.ScatterPlotItem(size=13, brush=None)
            m.setZValue(11)
            target.addItem(m)
            self.marks[key] = m
        self._summ, self._bal = [None, None], None
        self.fit_btn = QPushButton("Fit axes")
        self.fit_btn.setToolTip("Fit frequency and all level / phase axes to the data.\n"
                                "Scroll or drag on an axis to zoom or move that trace only;\n"
                                "in the plot, the frequency axis.")
        self.fit_btn.clicked.connect(self._fit_axes)

        # hover readout
        self.cursor_label = QLabel(" ")
        self.cursor_label.setStyleSheet("font-family: Consolas, monospace; color: #555;")
        for p in (self.gain_plot, self.phase_plot):
            p.scene().sigMouseMoved.connect(lambda pos, p=p: self._on_mouse(p, pos))

        # measuring cursors, as on the Oscilloscope tab: a CH1 and a CH2 Y-cursor in the
        # gain and in the phase plot (a click places the pair in the plot clicked), and the
        # X-cursor across both plots (they share the frequency axis)
        self._plots = (self.gain_plot, self.phase_plot)
        self._two_axes = False
        self._cursor_view = None
        self.ycursors = [[YCursor(ch, p.getPlotItem().vb, lambda: None, fmt=f, delta="Δ")
                          for p, f in zip(self._plots, (fmt_db, fmt_deg))] for ch in range(2)]
        self.xcursors = [FreqXCursor(p.getPlotItem().vb, lambda: None) for p in self._plots]
        # two lines, fixed: CH1 + CH2 Y-cursors and the X-cursor wrap onto a second line
        # at the default window width, and a fixed height keeps the plots still (UI5-1)
        self.cursor_info = info_label(2, size=11)
        self._cursor_html, self._hover_text, self._hovering = " ", "", False
        self.cset = CursorSet([(p, p.getPlotItem().vb) for p in self._plots],
                              self._set_cursor_text)
        y_tip = ("Measure a level and a difference on CH{n}'s axis, in the gain (dB) or the\n"
                 "phase (°) plot: click in a plot for the first line, move the mouse up or\n"
                 "down, click again to fix the second (or press, drag and release).\n"
                 "Afterwards both lines can be dragged; a new click starts again.\n"
                 "Click the button again to remove the lines.")
        self.ycur_btns = [self.cset.add(f"CH{ch + 1} Y-cursor", y_tip.format(n=ch + 1),
                                        self.ycursors[ch],
                                        vb_for=self._ch2_vb if ch else None)
                          for ch in range(2)]
        self.xcur_btn = self.cset.add(
            "X-cursor", "Measure a frequency ratio: click in either plot for the first\n"
                        "vertical line, move the mouse left or right, click again to fix\n"
                        "the second (or press, drag and release). The lines run through\n"
                        "both plots; shows f1, f2 and f2/f1 (also in octaves).\n"
                        "Click the button again to remove the lines.",
            self.xcursors, linked=True)
        self.cset.refresh()

        # reference traces: 4 slots above the plots
        self.refs = RefPanel((self.gain_plot, self.vb2[self.gain_plot]),
                             (self.phase_plot, self.vb2[self.phase_plot]),
                             lambda: list(self.results))

        right = QVBoxLayout()
        right.setSpacing(2)
        top = QHBoxLayout()
        top.addWidget(self.refs, 1)
        for b in self.cset.buttons:                 # next to the references, as on all tabs
            top.addWidget(b)
        right.addLayout(top)
        right.addWidget(self.gain_plot, 1)
        right.addWidget(self.phase_plot, 1)
        info_row = QHBoxLayout()                # readout and Fit axes, right under the plot
        info_row.addWidget(self.cursor_info, 1)
        info_row.addWidget(self.fit_btn, 0, Qt.AlignTop)
        right.addLayout(info_row)
        right.addWidget(self.readout)
        self.mode.currentIndexChanged.connect(self._apply_mode)
        self.view.currentIndexChanged.connect(self._view_changed)
        self.ref_freq.editingFinished.connect(self._view_changed)
        self._apply_mode()
        self._load_calibrations()
        self.mode.currentIndexChanged.connect(self._calibration_context_changed)
        self.simulate.toggled.connect(self._calibration_context_changed)
        self.resolution.currentIndexChanged.connect(self._calibration_context_changed)
        self.amplitude.valueChanged.connect(lambda *_: self._update_cal_label())
        self.amplitude.valueChanged.connect(self._on_amplitude_changed)   # BOD4-2
        self.apply_cal.toggled.connect(self._calibration_context_changed)
        self._update_cal_label()

        layout = QHBoxLayout(self)
        layout.addWidget(left_w)
        layout.addLayout(right, 1)
        self._update_count()

    # ---- actions ----
    def _freqs(self):
        fstart = parse_freq(self.fstart.text())
        fstop = parse_freq(self.fstop.text())
        if not GEN_FMIN <= fstart < fstop <= GEN_FMAX:
            raise ValueError(f"Need {fmt_freq(GEN_FMIN)} ≤ start < stop ≤ {fmt_freq(GEN_FMAX)}.")
        return fstart, fstop, freq_grid(fstart, fstop, self.points.value(),
                                         self.spacing.currentText())

    def _update_count(self):
        try:
            self.npoints.setText(str(len(self._freqs()[2])))
        except ValueError:
            self.npoints.setText("–")

    def _read_settings(self):
        fstart, fstop, freqs = self._freqs()
        simulate = self.simulate.isChecked()
        return SimpleNamespace(
            fstart=fstart, fstop=fstop, freqs=freqs,
            amplitude=self.amplitude.value(), resolution=int(self.resolution.currentText()),
            simulate=simulate,
            mode="stereo" if self.mode.currentText() == MODE_STEREO else "transfer",
            mains=self.setup.mains_hz() if self.setup else 50.0,
            record_length=10000, periods=20, settle=0.02, settle_periods=5,
            probes=(1.0, 1.0) if simulate else probe_factors(),
        )

    @staticmethod
    def _nyquist_note(cfg):
        """'' when the sweep stays below half the maximum sample rate of its resolution, else
        what happens above it (review BODE-R1): stereo cannot measure the phase there,
        transfer mode measures through aliasing (both channels alike, so the ratio holds)."""
        half = HS3_FS_MAX.get(cfg.resolution, HS3_FS_MAX[12]) / 2
        if cfg.fstop <= half:
            return ""
        if cfg.mode == "stereo":
            return (f"The stop frequency {fmt_freq(cfg.fstop)} is above half the sample rate "
                    f"at {cfg.resolution} bit ({fmt_freq(half)}): in stereo mode the phase "
                    f"cannot be measured there. Use 12 bit for high frequencies, or a stop "
                    f"frequency up to {fmt_freq(half)}.")
        return (f"above {fmt_freq(half)} (half the sample rate at {cfg.resolution} bit) the "
                f"points are measured through aliasing: use 12 bit for a better measurement")

    @staticmethod
    def _singular_frequency(cfg):
        """First sweep frequency that cannot be measured at the chosen resolution (review
        BOD6-2): every sample rate the HS3 sets there is a multiple of half the sample
        rate (on the HS3's rate grid), where the sine fit is singular. In stereo mode also one
        whose only clear rates are below twice the frequency, where the phase is lost
        (external review, point 9). None if all clear."""
        fs_max = HS3_FS_MAX.get(cfg.resolution, HS3_FS_MAX[12])
        stereo = getattr(cfg, "mode", "transfer") == "stereo"
        for f in cfg.freqs:
            fs = min(f * cfg.record_length / cfg.periods, fs_max)
            rate = bode_hs3.clear_rate(f, fs, cfg.record_length, fs_max)
            if rate is None or stereo and f > rate / 2:
                return f
        return None

    def start_sweep(self, calibrate=False):
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            cfg = self._read_settings()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        cfg.loopback = calibrate                # Simulate: a loop-back, not the device
        nyq = self._nyquist_note(cfg)
        if nyq and cfg.mode == "stereo":
            QMessageBox.warning(self, "Stop frequency too high", nyq)
            return
        bad_f = self._singular_frequency(cfg)
        if bad_f is not None:
            msg = (f"{bad_f / 1e3:.7g} kHz cannot be measured at {cfg.resolution} bit: "
                   "every sample rate the instrument sets at this resolution lies on a "
                   "multiple of half the sample rate, where the sine fit is singular"
                   + (", or is too low for the phase" if cfg.mode == "stereo" else "") + ". "
                   "Use 12 bit, or leave this frequency out of the sweep.")
            self.status.setText(msg)
            QMessageBox.warning(self, "Frequency cannot be measured", msg)
            return
        if not cfg.simulate:
            if not self.guard.acquire(self.OWNER):
                msg = (f"The HS3 is in use by the {self.guard.owner}. "
                       f"Stop it before starting a sweep.")
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding_guard = True
        self.results.clear()
        self.raw_results.clear()
        self._calibrating, self._cfg = calibrate, cfg
        self._sweep_probes = cfg.probes
        self._sweep_amp0 = cfg.amplitude
        self._prev_phase = {}
        for c in (self.gain_curve, self.phase_curve, self.gain2_curve, self.phase2_curve,
                  self.norm2_gain, self.norm2_phase, *self.marks.values()):
            c.setData([], [])
        self._summ, self._bal = [None, None], None
        self.summary.setText("")
        self._apply_mode()                  # the difference view needs stereo data
        for p in (self.gain_plot, self.phase_plot):
            p.getViewBox().enableAutoRange(y=True)
            self.vb2[p].enableAutoRange(y=True)
        for ax in (self.gain_axis, self.phase_axis):
            ax.extra = [cfg.fstart, cfg.fstop]
        self.gain_plot.setXRange(np.log10(cfg.fstart), np.log10(cfg.fstop), padding=0.02)
        self.progress.setRange(0, len(cfg.freqs))
        self.progress.setValue(0)
        self._show_last_point()        # empty, its tooltip too (review UI18-2)
        self._show_hover("")           # not the previous sweep's nearest point (BOD10-8)
        self.save_btn.setEnabled(False)
        for m in (*self.clip_marks.values(), *self.clip_marks_norm.values()):
            m.setData([], [])
        for m in (*self.uncal_marks.values(), *self.uncal_marks_norm.values()):
            m.setData([], [])                   # hollow circles of the previous sweep (BOD4-7)

        self.worker = SweepWorker(cfg)
        self.worker.point.connect(self._on_point)
        self.worker.progress.connect(lambda i, n: self.progress.setValue(i))
        self.worker.status.connect(self.status.setText)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def stop_sweep(self):
        if self.worker:
            self.worker.stop()
            self.status.setText("Stopping…")

    def save_csv(self):
        if not self.results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Bode data", os.path.join(settings_store.default_folder(), "bode.csv"),
            "CSV (*.csv)")
        if path:
            try:
                bode_hs3.save_csv(self.results, path, dut_rows(
                    getattr(self, "setup", None), getattr(self._cfg, "simulate", False)))
            except OSError as e:
                QMessageBox.warning(self, "Save failed",
                                    f"Could not write {path}:\n{e}\n\n"
                                    "Is the file open in another program?")
                return
            theme.saved_status(self.status, path)

    # ---- worker callbacks ----
    def _on_point(self, raw):
        # the mode the point was measured in, so a later Mode change cannot relabel it
        raw = _ordered_result(dict(raw, mode=self._cfg.mode if self._cfg is not None
                                   else bode_cal.result_mode(raw)))
        self.raw_results.append(raw)
        self._derive()
        self._draw_results()
        self.save_btn.setEnabled(True)
        r = self.results[-1]
        if r.get("dead_ch1"):
            self.status.setText(
                f"⚠ no signal at CH1 at {fmt_freq(r['freq_hz'])}: point not valid "
                "(dead or disconnected input). Check the wiring to CH1.")
        if r.get("trigger_failed"):
            self.status.setText(
                f"⚠ the generator-period trigger timed out at {fmt_freq(r['freq_hz'])}: "
                "too few valid captures, point not valid. Check that the generator is on "
                "and the sweep's amplitude is not 0.")
        elif r.get("trigger_timeouts"):
            self.status.setText(
                f"⚠ the generator-period trigger timed out at {fmt_freq(r['freq_hz'])} "
                f"({r['trigger_timeouts']} capture(s) skipped): the valid captures were "
                "averaged. Check that the generator is on and the amplitude is not 0.")
        clipped = [f"CH{i + 1}" for i in (0, 1) if r.get(f"clip_ch{i + 1}")]
        if clipped:
            self.status.setText(
                f"⚠ {' and '.join(clipped)} clipped at {fmt_freq(r['freq_hz'])} even on "
                f"its largest range: point not valid (orange ×). Lower the amplitude, "
                f"or use a 1:10 probe (max ±80 V without one).")
        self._show_last_point()

    def _show_last_point(self):
        """The Last point row and its tooltip: the last of self.results as the plots and the
        CSV have it (also after the calibration was stored, cleared or switched off: review
        UI18-3), empty without results."""
        if not self.results:
            self.readout.setText("")
            self.readout.setToolTip("")
            return
        r = self.results[-1]

        def pair(name, value):
            # label and value joined by no-break spaces: the row's gaps are between pairs
            return f"{name} {value}".replace(" ", "\u00a0")

        def num(key, spec, unit="", invalid="–"):
            # a dead-CH1 or trigger-failed point has NaN values: say so, no "nan" (BOD10-5)
            return f"{r[key]:{spec}}{unit}" if _finite(r, key) else invalid

        row = [pair("f", fmt_freq(r['freq_hz']))]
        if r.get("dead_ch1"):
            row.append("⚠ no signal at CH1")
        if r.get("trigger_failed"):
            row.append("⚠ trigger timed out: point not valid")
        elif r.get("trigger_timeouts"):
            row.append("⚠ trigger timeouts skipped")
        clipped = [f"CH{i + 1}" for i in (0, 1) if r.get(f"clip_ch{i + 1}")]
        if clipped:
            row.append("⚠ clipped: " + " ".join(clipped))
        if "gain2_db" in r:
            def side(g, p):
                return (f"{r[g]:+.3f} dB  {r[p]:+.2f}°" if _finite(r, g, p)
                        else "not valid")
            row += [pair("CH1", side('gain_db', 'phase_deg')),
                    pair("CH2", side('gain2_db', 'phase2_deg')),
                    pair("Vgen", f"{r['vin_pk']:.3f} V pk (ideal)"),
                    pair("Vout", f"{num('vout_pk', '.4f')} / {num('vout2_pk', '.4f')} V pk"),
                    pair("range", f"{r['range_ch1']:g} / {r['range_ch2']:g} V"),
                    pair("captures", f"{r['captures']}")]
        else:
            row += [pair("gain", num('gain_db', '+.3f', ' dB', 'not valid')),
                    pair("phase", num('phase_deg', '+.2f', '°', 'not valid')),
                    pair("Vin", f"{num('vin_pk', '.3f')} V pk"),
                    pair("Vout", f"{num('vout_pk', '.4f')} V pk"),
                    pair("range", f"{r['range_ch1']:g} / {r['range_ch2']:g} V")]
        row.append(pair("cal", "applied" if r.get("calibrated") else "not applied"))
        text = "Last point:   " + "    ".join(row)
        self.readout.setText(text)
        self.readout.setToolTip(text.replace("\u00a0", " "))

    def _draw_results(self):
        self._update_summary()
        view = self.view.currentIndex()
        empty = ([], [])
        for c in (self.gain2_curve, self.phase2_curve, self.norm2_gain, self.norm2_phase,
                  *self.marks.values(), *self.clip_marks.values(), *self.uncal_marks.values(),
                  *self.clip_marks_norm.values(), *self.uncal_marks_norm.values()):
            c.setData(*empty)
        if view == VIEW_DIFF:
            self._draw_difference()
            return
        for side, (g_curve, p_curve) in enumerate((
                (self.gain_curve, self.phase_curve),
                (self.gain2_curve, self.phase2_curve) if view == VIEW_ABS
                else (self.norm2_gain, self.norm2_phase))):
            f, g, p, bad = self._side_data(side)
            if not f and side == 0:
                g_curve.setData(*empty)
                p_curve.setData(*empty)
            if not f:
                continue
            s = self._summ[side]
            off = s.gain_db if (view == VIEW_NORM and s is not None) else 0.0
            g = [v - off for v in g]
            g_curve.setData(f, g)
            p_curve.setData(f, p)
            norm_side1 = view == VIEW_NORM and side == 1
            uncal = self._uncalibrated(side)
            if any(uncal) and not all(uncal):
                lf = [math.log10(x) for x, u in zip(f, uncal) if u]
                pen = pg.mkPen(self._side_color(side), width=1.5)
                brush = pg.mkBrush(theme.current()["plot"])         # the plot background
                for plot, ys in ((self.gain_plot, g), (self.phase_plot, p)):
                    target = (self.uncal_marks_norm[plot] if norm_side1
                              else self.uncal_marks[plot, side])
                    target.setData(lf, [v for v, u in zip(ys, uncal) if u],
                                   pen=pen, brush=brush)
            # clip marks: on the trace's own axes (normalised CH2: main axes, offset)
            lf = [math.log10(x) for x, b in zip(f, bad) if b]
            for plot, ys in ((self.gain_plot, g), (self.phase_plot, p)):
                target = (self.clip_marks_norm[plot] if norm_side1
                          else self.clip_marks[plot, side])
                target.setData(lf, [v for v, b in zip(ys, bad) if b])
            if s is not None:
                ref = 0.0 if view == VIEW_NORM else s.gain_db
                xs, ys, sym = [], [], []
                for edge in s.edges.get(3.0, ()):
                    if edge is not None:
                        xs.append(math.log10(edge)); ys.append(ref - 3.0); sym.append("t")
                for pk in (s.lf_peak, s.hf_peak):
                    if pk is not None:
                        xs.append(math.log10(pk[0])); ys.append(ref + pk[1]); sym.append("t1")
                color = self._side_color(side)
                key = side if side == 0 else (1 if view == VIEW_ABS else 2)
                self.marks[key].setData(xs, ys, symbol=sym, pen=pg.mkPen(color, width=2),
                                        brush=None)

    def _draw_difference(self):
        """Difference view: CH1 − CH2 gain (dB) and phase (°), clipped points marked."""
        both = [r for r in self.results if "gain2_db" in r
                and all(math.isfinite(r.get(k, float("nan")))
                        for k in ("gain_db", "phase_deg", "gain2_db", "phase2_deg"))]
        opposite = bool(self._bal and self._bal.opposite_polarity)
        f, dg, dp = bb.difference([r["freq_hz"] for r in both],
                                  [r["gain_db"] for r in both], [r["phase_deg"] for r in both],
                                  [r["gain2_db"] for r in both], [r["phase2_deg"] for r in both],
                                  opposite)
        self.gain_curve.setData(f, dg)
        self.phase_curve.setData(f, dp)
        bad = [r for r in both if _clipped(r, 0) or _clipped(r, 1)]
        if bad:
            bf, bg, bp = bb.difference([r["freq_hz"] for r in bad],
                                       [r["gain_db"] for r in bad],
                                       [r["phase_deg"] for r in bad],
                                       [r["gain2_db"] for r in bad],
                                       [r["phase2_deg"] for r in bad], opposite)
            self.clip_marks[self.gain_plot, 0].setData(np.log10(bf), bg)
            self.clip_marks[self.phase_plot, 0].setData(np.log10(bf), bp)

    def _side_data(self, side):
        """Trace `side` (0: transfer / CH1, 1: CH2): freqs, gain, phase, clipped flags.
        Points without a gain or phase (dead input, failed trigger: NaN, DSP7-3/DSP7-10)
        are left out of the curves, the marks and the summary."""
        gk, pk = (("gain_db", "phase_deg"), ("gain2_db", "phase2_deg"))[side]
        pts = [r for r in self.results if gk in r and pk in r
               and math.isfinite(r[gk]) and math.isfinite(r[pk])]
        return ([r["freq_hz"] for r in pts], [r[gk] for r in pts], [r[pk] for r in pts],
                [_clipped(r, side) for r in pts])

    def _ref_hz(self):
        try:
            f = parse_freq(self.ref_freq.text())
        except ValueError:
            return 1e3
        return f if f > 0 else 1e3

    def _stereo_data(self):
        return any("gain2_db" in r for r in self.results)

    def _silent_channels(self):
        """The channels (1, 2) that gave nothing but noise at more than half of the points: dead,
        or not connected (review OD25-7). Not one with a pass band: LIVE_POINTS or more above
        LIVE_DB, more than the crosstalk gives at 1 MHz, and not hum (a steep low-pass at 100 Hz
        was "dead"; review OD26-3). A dead CH1 in transfer mode has its own message."""
        pts = self.raw_results

        def noise(r, ch):
            return (r.get(f"noise_only_ch{ch}") or 0) >= (r.get("captures") or 1)

        def live(r, ch):
            g = r.get("gain2_db" if ch == 2 and "gain2_db" in r else "gain_db")
            f = r["freq_hz"]
            hum = f < 1e3 and any(abs(f - m * max(round(f / m), 1)) < 0.03 * m for m in (50, 60))
            return not noise(r, ch) and not hum and g is not None and g > LIVE_DB
        return [ch for ch in (1, 2) if 2 * sum(noise(r, ch) for r in pts) > len(pts)
                and sum(live(r, ch) for r in pts) < LIVE_POINTS]

    def _weak_channels(self):
        """{channel: dB below the other} (stereo) for a channel in the noise at more than half of
        the points, and WEAK_DB or more below the other one at all the rest: a dead channel reads
        like that when the other one's crosstalk comes through (review OD27-2)."""
        out, silent = {}, self._silent_channels()
        pts = [r for r in self.raw_results if "gain2_db" in r]
        for ch, own, other in ((1, "gain_db", "gain2_db"), (2, "gain2_db", "gain_db")):
            noise = [(r.get(f"noise_only_ch{ch}") or 0) >= (r.get("captures") or 1) for r in pts]
            d = [r[own] - r[other] for r, n in zip(pts, noise)
                 if not n and math.isfinite(r[own]) and math.isfinite(r[other])]
            if ch not in silent and 3 - ch not in silent and d and 2 * sum(noise) > len(pts) \
                    and max(d) < WEAK_DB:
                out[ch] = -max(d)
        return out

    def _uncalibrated(self, side):
        """Per point of trace `side`: a calibration for its kind of data exists and is
        applied, but the point is outside its frequencies (so it is shown uncorrected)."""
        gk = ("gain_db", "gain2_db")[side]
        sim = self._cfg.simulate if self._cfg is not None else None
        out = []
        for raw, r in zip(self.raw_results, self.results):
            if gk not in r or not all(math.isfinite(r.get(k, float("nan")))
                                      for k in (("gain_db", "phase_deg")
                                                if gk == "gain_db"
                                                else ("gain2_db", "phase2_deg"))):
                continue                       # left out of the curve (NaN point)
            cal = None if self._calibrating else self._active_calibration(
                bode_cal.result_mode(raw), sim)
            out.append(cal is not None and not r.get("calibrated"))
        return out

    def _side_color(self, side):
        if self._stereo_data():
            return CH_COLORS[side]
        return GAIN_COLOR

    def _update_summary(self):
        """Per-channel response (−1 / −3 dB, peaks, polarity) and CH1 − CH2 balance;
        clipped points are left out."""
        ref = self._ref_hz()
        nan = float("nan")
        for side in (0, 1):
            f, g, p, bad = self._side_data(side)
            g = [nan if b else v for v, b in zip(g, bad)]
            self._summ[side] = bb.channel_summary(f, g, p, ref) if f else None
        self._bal = None
        if self._stereo_data():
            both = [r for r in self.results if "gain2_db" in r]
            bad = [_clipped(r, 0) or _clipped(r, 1) for r in both]
            self._bal = bb.balance_summary(
                [r["freq_hz"] for r in both],
                [nan if b else r["gain_db"] for r, b in zip(both, bad)],
                [r["phase_deg"] for r in both],
                [nan if b else r["gain2_db"] for r, b in zip(both, bad)],
                [r["phase2_deg"] for r in both], ref)
        self.summary.setText(self._summary_html())

    def _summary_html(self):
        stereo = self._result_mode() == "stereo"
        lines = []
        res_mode, ui_mode = self._result_mode(), (
            "stereo" if self.mode.currentText() == MODE_STEREO else "transfer")
        if res_mode is not None and res_mode != ui_mode:
            lines.append(f"⚠ the shown result was measured in <b>{res_mode}</b> mode; "
                         f"Mode is {ui_mode} – run a sweep to measure in {ui_mode}.")
        silent, weak = self._silent_channels(), self._weak_channels()
        for side, s in enumerate(self._summ):
            if s is None:
                continue
            name = f"CH{side + 1}" if stereo else "CH2 / CH1"
            col = self._side_color(side)
            if (side + 1 if stereo else 2) in silent:
                lines.append(f"<b style='color:{col}'>{name}</b> ⚠ only noise at CH"
                             f"{side + 1 if stereo else 2}: dead, or its lead is off?")
                continue
            pol = ("<b>inverted</b>" if s.inverted else "normal") + f" ({s.phase_deg:+.0f}°)"
            lines.append(f"<b style='color:{col}'>{name}</b> {s.gain_db:+.2f} dB at "
                         f"{fmt_freq(s.ref_hz)}<br>&nbsp;&nbsp;polarity {pol}")
            if stereo and side + 1 in weak:
                lines.append(f"&nbsp;&nbsp;⚠ {weak[side + 1]:.0f} dB or more below CH{2 - side}, "
                             "mostly noise: dead, with crosstalk from it?")
            for level in (3.0, 1.0):
                lo, hi = s.edges[level]
                lo_t = fmt_freq(lo) if lo else f"&lt; {fmt_freq(s.f_min)}"
                hi_t = fmt_freq(hi) if hi else f"&gt; {fmt_freq(s.f_max)}"
                lines.append(f"&nbsp;&nbsp;−{level:g} dB: {lo_t} … {hi_t}")
            for what, pk in (("LF", s.lf_peak), ("HF", s.hf_peak)):
                if pk is not None:
                    lines.append(f"&nbsp;&nbsp;⚠ {what} peak +{pk[1]:.2f} dB at {fmt_freq(pk[0])}")
        b = self._bal
        if b is not None and not silent:
            lines.append(f"<b>CH1 − CH2</b> {b.diff_ref_db:+.2f} dB at {fmt_freq(b.ref_hz)}")
            lines.append(f"&nbsp;&nbsp;largest {b.max_db:+.2f} dB at {fmt_freq(b.f_max_db)}, "
                         f"{b.max_deg:+.1f}° at {fmt_freq(b.f_max_deg)} "
                         f"({fmt_freq(b.band[0])} – {fmt_freq(b.band[1])})")
            lines.append("&nbsp;&nbsp;" + (f"balanced within ±{bb.BALANCE_TOL_DB:g} dB"
                                          if b.balanced else
                                          f"⚠ more than ±{bb.BALANCE_TOL_DB:g} dB apart"))
            if b.opposite_polarity:
                lines.append("&nbsp;&nbsp;⚠ <b>opposite polarity</b> (180° left out of the "
                             "phase difference)")
        return "<br>".join(lines)

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "marks") and self.results:
            self._draw_results()                      # markers and summary in theme colours
        super().changeEvent(e)

    def _view_changed(self, *_):
        self._apply_mode()
        for p in (self.gain_plot, self.phase_plot):
            p.getViewBox().enableAutoRange(y=True)
            self.vb2[p].enableAutoRange(y=True)

    # ---- mode: axes, labels and colours ----
    def _result_mode(self):
        """The mode the shown results were measured in (None when there are none)."""
        if not self.results:
            return None
        stored = next((r.get("mode") for r in self.results if r.get("mode")), None)
        return stored or ("stereo" if self._stereo_data() else "transfer")

    def _on_amplitude_changed(self, value):
        """The Amplifier tab lowered the generator limit mid-sweep: lower the drive too
        (review BOD4-2; the Balance tab needs the same path)."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.set_amplitude(value)

    def _apply_mode(self, *_):
        ui_stereo = self.mode.currentText() == MODE_STEREO
        # labels follow the result, not the combo: a transfer result keeps transfer labels
        # when Mode is switched to Stereo (review BOD4-4)
        stereo = ui_stereo if not self.results else self._result_mode() == "stereo"
        diff_item = self.view.model().item(VIEW_DIFF)
        diff_item.setEnabled(stereo)
        if not diff_item.isEnabled() and self.view.currentIndex() == VIEW_DIFF:
            self.view.setCurrentIndex(VIEW_ABS)          # calls back here
            return
        view = self.view.currentIndex()
        two_axes = stereo and view == VIEW_ABS
        axis_color = theme.current()["axis"]
        ref = fmt_freq(self._ref_hz())
        for p, what, unit, color, curve in (
                (self.gain_plot, "gain", "dB", GAIN_COLOR, self.gain_curve),
                (self.phase_plot, "phase", "°", PHASE_COLOR, self.phase_curve)):
            pi = p.getPlotItem()
            left, right = pi.getAxis("left"), pi.getAxis("right")
            own = None
            if view == VIEW_DIFF:
                left.setLabel(f"CH1 − CH2 {what}", units=unit)
                color = DIFF_COLOR
            elif two_axes:
                left.setLabel(f"CH1 {what}", units=unit)
                right.setLabel(f"CH2 {what}", units=unit)
                own = CH_COLORS[0]
                right._theme_text_color = CH_COLORS[1]
                right.setTextPen(theme.map_color(CH_COLORS[1]))
                color = CH_COLORS[0]
            else:
                if view == VIEW_NORM and what == "gain":
                    left.setLabel(f"Gain re {ref}", units=unit)
                else:
                    left.setLabel(what.capitalize(), units=unit)
                if stereo:
                    color = CH_COLORS[0]
            left._theme_text_color = own
            left.setTextPen(theme.map_color(own) if own else axis_color)
            pi.showAxis("right", two_axes)
            self.vb2[p].setVisible(two_axes)
            curve.setPen(pg.mkPen(color, width=2))
            curve.setSymbolBrush(color)
        self.band.setVisible(view == VIEW_DIFF)
        self.refs.set_mode("stereo" if stereo else "transfer")   # BOD4-5
        self.refs.set_suppressed(view != VIEW_ABS)
        self._cursors_for_view(view, two_axes, (stereo or self._stereo_data())
                               and view != VIEW_DIFF)
        if self.results:
            self._draw_results()

    def _ch2_vb(self, pi):
        """CH2's Y-cursor: on CH2's own axis (right) when it has one, else on the main axes
        (normalised view)."""
        p = self._plots[pi]
        return self.vb2[p] if self._two_axes else p.getPlotItem().vb

    def _cursors_for_view(self, view, two_axes, ch2):
        """Another view puts other quantities on the level axes: the Y-cursor pairs go
        (their buttons stay on); the X-cursor stays. CH2's only where there is a CH2 trace."""
        self._two_axes = two_axes
        if (view, two_axes) != self._cursor_view:
            if self._cursor_view is not None:
                for i in (0, 1):
                    self.cset.clear(i)
            self._cursor_view = (view, two_axes)
        b = self.ycur_btns[1]
        if not ch2 and b.isChecked():
            b.setChecked(False)
        b.setEnabled(ch2)

    @staticmethod
    def _sync_vb2(vb, vb2):
        vb2.setGeometry(vb.sceneBoundingRect())
        vb2.linkedViewChanged(vb, vb2.XAxis)

    def _fit_axes(self):
        for p in (self.gain_plot, self.phase_plot):
            p.getViewBox().enableAutoRange()
            self.vb2[p].enableAutoRange()

    def _on_failed(self, msg):
        self.status.setText("Error")
        QMessageBox.critical(self, "Sweep failed", msg)

    def _on_finished_cleanup(self):
        if self._holding_guard and not self.is_running():   # device is closed by now
            self.guard.release(self.OWNER)
            self._holding_guard = False

    def _on_finished(self):
        self._on_finished_cleanup()
        self._set_running(False)
        n_clip = sum(1 for r in self.results if r.get("clip_ch1") or r.get("clip_ch2"))
        self.clipped_points = n_clip            # the test sequence stops on it
        if n_clip:
            self.status.setText(f"{self.status.text()}  ⚠ {n_clip} point(s) clipped "
                                "(orange ×): not valid. Lower the amplitude or use a probe.")
        dead = [r["freq_hz"] for r in self.raw_results if r.get("dead_ch1")]
        if dead:
            self.status.setText(
                f"{self.status.text()}  ⚠ no signal at CH1 at {len(dead)} point(s) "
                f"({', '.join(fmt_freq(f) for f in dead[:3])}{' …' if len(dead) > 3 else ''}): "
                "not valid.")
        silent = self._silent_channels()
        for ch in silent:
            self.status.setText(f"{self.status.text()}  ⚠ only noise at CH{ch}: a dead channel, or "
                                "its lead is off? Its curve is no measurement.")
        for ch, db in self._weak_channels().items():
            self.status.setText(f"{self.status.text()}  ⚠ CH{ch} hardly has a signal, {db:.0f} dB "
                                f"or more below CH{3 - ch}: only crosstalk from it, the channel "
                                "dead?")
        gone = [r["freq_hz"] for r in self.raw_results if any(
            0 < (r.get(f"noise_only_ch{ch}") or 0) < (r.get("captures") or 1)
            for ch in (1, 2) if ch not in silent)]
        if gone:
            self.status.setText(
                f"{self.status.text()}  ⚠ the signal came and went at {len(gone)} point(s) "
                f"({', '.join(fmt_freq(f) for f in gone[:3])}{' …' if len(gone) > 3 else ''}): a "
                "loose lead? They read too low.")
        failed = [r["freq_hz"] for r in self.raw_results if r.get("trigger_failed")]
        if failed:
            self.status.setText(
                f"{self.status.text()}  ⚠ the generator-period trigger timed out at "
                f"{len(failed)} point(s) ({', '.join(fmt_freq(f) for f in failed[:3])}"
                f"{' …' if len(failed) > 3 else ''}): too few valid captures, not valid.")
        timed_out = [r["freq_hz"] for r in self.raw_results
                     if r.get("trigger_timeouts") and not r.get("trigger_failed")]
        if timed_out:
            self.status.setText(
                f"{self.status.text()}  ⚠ the generator-period trigger timed out at "
                f"{len(timed_out)} point(s) ({', '.join(fmt_freq(f) for f in timed_out[:3])}"
                f"{' …' if len(timed_out) > 3 else ''}): timed-out captures were skipped.")
        n_alias = sum(1 for r in self.raw_results if r.get("aliased"))
        if n_alias and self._cfg is not None:
            note = self._nyquist_note(self._cfg)
            if note:                                # never "⚠ 1 point(s) ." (BOD6-2)
                self.status.setText(f"{self.status.text()}  ⚠ {n_alias} point(s) {note}.")
        if self._calibrating:
            self._calibrating = False
            self._store_calibration()
        self.save_btn.setEnabled(bool(self.results))

    # ---- loop-back calibration ----
    def _cal_key(self, mode=None, simulated=None):
        mode = mode or ("stereo" if self.mode.currentText() == MODE_STEREO else "transfer")
        simulated = self.simulate.isChecked() if simulated is None else simulated
        return mode + ("-sim" if simulated else "")

    def _cal_path(self, mode):
        return os.path.join(self.cal_folder, bode_cal.file_name(mode))

    def _load_calibrations(self):
        """Calibrations of earlier sessions (simulated ones are never saved)."""
        notes = []
        for mode in ("transfer", "stereo"):
            path = self._cal_path(mode)
            if os.path.exists(path):
                try:
                    cal = bode_cal.Calibration.load(path)
                except Exception as e:                  # a broken file must not stop the app
                    self._ignored_cal[mode] = path
                    notes.append(f"Ignored calibration file {path}: {e}")
                    continue
                # one stored before BOD10-1 that did not measure a loop-back (a device left
                # in the loop, an open lead) is not applied to every sweep
                problem = bode_cal.loopback_problem(cal.mode, cal.points)
                if problem:
                    self._ignored_cal[mode] = path
                    notes.append(f"Ignored calibration file {path}: {problem}")
                    continue
                self.cal[mode] = cal
        if notes:
            # the file stays on disk: say how to get rid of it, or the note comes back at
            # every start (review BOD10-1)
            self.status.setText(" ".join(notes) + " A new calibration of that mode replaces "
                                "the file; Clear deletes it.")

    def measure_calibration(self):
        stereo = self.mode.currentText() == MODE_STEREO
        msg = ("Connect the generator output straight to <b>both CH1 and CH2</b> "
               "(a BNC T-piece, no device in between).<br><br>"
               f"Then a sweep with the current settings measures the "
               f"{'generator and trigger' if stereo else 'CH1/CH2 front-end'} response "
               f"and stores it as the {'stereo' if stereo else 'transfer'}-mode calibration. "
               "Calibrate with the same frequencies, amplitude and resolution you will "
               "measure with.")
        if QMessageBox.question(self, "Loop-back calibration", msg,
                                QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
            return
        self.start_sweep(calibrate=True)
        if self.worker is not None and self.worker.isRunning():
            self.status.setText("Measuring the loop-back calibration…")

    def _store_calibration(self):
        cfg = self._cfg
        if cfg is None or len(self.raw_results) < len(cfg.freqs):
            self.status.setText("Calibration not stored: the sweep did not finish.")
            return
        first_amp = getattr(self.worker, "_first_amp", None)
        amp0 = first_amp if first_amp is not None else getattr(self, "_sweep_amp0",
                                                                cfg.amplitude)
        if (abs(cfg.amplitude - amp0) > 1e-9
                or getattr(self.worker, "_amp_changed", False)):
            self.status.setText(
                "Calibration not stored: the generator amplitude changed during the sweep "
                f"(from {amp0:g} to {cfg.amplitude:g} V pk), so its points were measured at "
                "different amplitudes. Calibrate again at the new amplitude.")
            return
        bad = [r["freq_hz"] for r in self.raw_results
               if r.get("trigger_timeouts") or r.get("trigger_failed")
               or r.get("dead_ch1") or r.get("clip_ch1") or r.get("clip_ch2")]
        if bad:
            self.status.setText(
                f"Calibration not stored: {len(bad)} point(s) clipped, the trigger timed out "
                f"or CH1 had no signal (first at {fmt_freq(bad[0])}). Check the loop-back "
                "connection and the amplitude, and calibrate again.")
            return
        # a loop-back reads about 0 dB: anything else would be stored, applied to every
        # later sweep and shown flat by its own correction (review BOD10-1)
        problem = bode_cal.loopback_problem(cfg.mode, self.raw_results)
        if problem:
            self.status.setText(f"Calibration not stored: {problem} Then calibrate again.")
            return
        probes = ((1.0, 1.0) if cfg.simulate else
                  self._sweep_probes if self._sweep_probes is not None else probe_factors())
        try:
            cal = bode_cal.Calibration(cfg.mode, self.raw_results, cfg.amplitude,
                                       cfg.resolution, simulated=cfg.simulate, probes=probes)
        except ValueError as e:
            self.status.setText(f"Calibration not stored: {e} Calibrate again.")
            return
        self.cal[self._cal_key(cfg.mode, cfg.simulate)] = cal
        note = ""
        if not cfg.simulate:
            self._ignored_cal.pop(cfg.mode, None)
            try:
                cal.save(self._cal_path(cfg.mode))
                note = f" and saved to {self._cal_path(cfg.mode)}"
            except OSError as e:
                note = f" (not saved: {e})"
        self.apply_cal.setChecked(True)
        self._calibration_context_changed()
        self.status.setText(f"Calibration stored ({len(cal.points)} points){note}. "
                            "This sweep is shown calibrated, so it should be flat now.")

    def clear_calibration(self):
        key = self._cal_key()
        ignored = self._ignored_cal.get(key)
        if key not in self.cal and ignored:
            # a saved file that was not loaded at start can be deleted too, or it would be
            # ignored again at every start (review BOD10-1)
            if QMessageBox.question(self, "Clear calibration",
                                    f"Delete the ignored calibration file {ignored}?",
                                    QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
                return
            try:
                os.remove(ignored)
            except OSError as e:
                self.status.setText(f"Could not delete {ignored}: {e}")
                return
            del self._ignored_cal[key]
            self.status.setText(f"Deleted the ignored calibration file {ignored}.")
            self._update_cal_label()
            return
        if key not in self.cal:
            return
        if QMessageBox.question(self, "Clear calibration",
                                "Delete the calibration of this mode?",
                                QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return
        del self.cal[key]
        if not key.endswith("-sim"):
            try:
                os.remove(self._cal_path(key))
            except OSError:
                pass
        self._calibration_context_changed()

    def _active_calibration(self, mode, simulated=None):
        if not self.apply_cal.isChecked():
            return None
        return self.cal.get(self._cal_key(mode, simulated))

    def _calibration_context_changed(self, *_):
        # derive first: the label counts the points shown uncorrected in self.results, and
        # before it those were still the ones from before the change - all of them right
        # after a calibration sweep or re-ticking "Apply" (review BODE-R2)
        if self.raw_results and not self._running:
            self._derive()
            self._draw_results()
            self._show_last_point()
        self._update_cal_label()

    def _update_cal_label(self):
        cal = self.cal.get(self._cal_key())
        ignored = self._ignored_cal.get(self._cal_key())
        self.cal_clear_btn.setEnabled((cal is not None or bool(ignored))
                                      and not self._busy_sweep())
        self.apply_cal.setEnabled(cal is not None and not self._busy_sweep())
        if cal is None:
            text = ("None for this mode. Measure one with the generator "
                    "connected straight to CH1 and CH2.")
            if ignored:                          # review BOD10-1
                text += (f"\n⚠ The saved file {os.path.basename(ignored)} was ignored at "
                         "start (see the status line); a new calibration replaces it, "
                         "Clear deletes it.")
            self.cal_label.setText(text)
            return
        text = cal.describe()
        if abs(cal.amplitude - self.amplitude.value()) > 1e-6:
            text += (f"\n⚠ made at {cal.amplitude:g} V pk; at another amplitude the "
                     "generator may use another output range.")
        if cal.resolution != int(self.resolution.currentText()):
            text += (f"\n⚠ made at {cal.resolution} bit; at "
                     f"{self.resolution.currentText()} bit the sample rates and so the "
                     "correction differ. Calibrate again at this resolution.")
        probes = (self._sweep_probes
                  if self._busy_sweep() and self._sweep_probes is not None
                  else probe_factors())
        if not self.simulate.isChecked() and cal.probes is not None \
                and cal.probes_differ(probes):
            if not self._busy_sweep() and self._shown_corrected_by(cal):
                # the shown sweep was corrected with its own probe snapshot, which matches
                # the calibration: only the next sweep cannot use it (review BOD9-2)
                sp = self._sweep_probes if self._sweep_probes is not None else cal.probes
                text += (f"\n⚠ made with probes ×{cal.probes[0]:g} / ×{cal.probes[1]:g}; "
                         f"the shown sweep (probes ×{sp[0]:g} / ×{sp[1]:g}) is corrected. "
                         f"The current probes are ×{probes[0]:g} / ×{probes[1]:g}: the "
                         "correction includes the probe factors, so the next sweep will "
                         "not be corrected. Calibrate again with these probes.")
            else:
                text += (f"\n⚠ made with probes ×{cal.probes[0]:g} / ×{cal.probes[1]:g}; "
                         f"the current probes are ×{probes[0]:g} / ×{probes[1]:g}. The "
                         "correction includes the probe factors, so it is not applied: "
                         "calibrate again with these probes.")
        if self.apply_cal.isChecked() and self.results and not self._calibrating:
            uncal = self._uncalibrated(0)
            mismatch = sum(1 for r in self.results if r.get("cal_probe_differs"))
            incomplete = sum(1 for r in self.results if r.get("cal_incomplete"))
            outside = max(0, sum(uncal) - mismatch - incomplete)
            ranges = sum(1 for r in self.results if r.get("cal_range_differs"))
            if outside:
                text += (f"\n⚠ {outside} point(s) outside the calibrated frequencies: shown "
                         "uncorrected" + (" (hollow)." if outside < len(self.results) else "."))
            if mismatch:
                text += (f"\n⚠ {mismatch} point(s) measured with other probes: shown "
                         "uncorrected.")
            if incomplete:
                text += (f"\n⚠ {incomplete} point(s) could not be corrected: the calibration "
                         "has no curve for that channel.")
            if ranges:
                text += (f"\n⚠ {ranges} point(s) on other input ranges than the calibration: "
                         "the correction may be off by up to ±0.1 dB there.")
        self.cal_label.setText(text)

    def _busy_sweep(self):
        return self._running

    def _shown_corrected_by(self, cal):
        """Some shown point was corrected by `cal` (with the sweep's probe snapshot)."""
        if self._calibrating:
            return False
        sim = self._cfg.simulate if self._cfg is not None else None
        return any(r.get("calibrated")
                   and self._active_calibration(bode_cal.result_mode(raw), sim) is cal
                   for raw, r in zip(self.raw_results, self.results))

    def _derive(self):
        """self.results = raw results, calibrated (if wanted) and phase-unwrapped."""
        out = []
        sim = self._cfg.simulate if self._cfg is not None else None
        probes = None if sim else (self._sweep_probes if self._sweep_probes is not None
                                   else probe_factors())
        for raw in self.raw_results:
            # the calibration of the data's own kind (simulated or not), whatever the
            # Simulate box says now
            cal = None if self._calibrating else self._active_calibration(
                bode_cal.result_mode(raw), sim)
            out.append(_ordered_result(cal.correct(raw, probes=probes)
                                       if cal else dict(raw, calibrated=False)))
        for key in ("phase_deg", "phase2_deg"):
            idx = [i for i, x in enumerate(out) if key in x]
            if idx:
                # clipped points are not drawn and must not turn the others (review R27-09)
                ph = bode_hs3.unwrap_deg([out[i][key] for i in idx],
                                         [out[i]["freq_hz"] for i in idx],
                                         skip=[point_invalid(out[i], key == "phase2_deg")
                                               for i in idx])
                for i, p in zip(idx, ph):
                    out[i][key] = float(p)
        self.results[:] = out

    def _set_running(self, running):
        self._running = running
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.mode, self.fstart, self.fstop, self.points, self.spacing,
                  self.amplitude, self.resolution, self.simulate, self.cal_measure_btn):
            w.setEnabled(not running)
        self._update_cal_label()

    def _has_cursor_text(self):
        return bool((self._cursor_html or "").replace("&nbsp;", "").strip())

    def _update_info(self):
        """The cursor values and the nearest-point hover share one line: the cursor values
        whenever a cursor has any (also while placing one, with the mouse over the plot -
        review BOD5-1), else the nearest point. Decided from both texts each time, so
        clearing the cursors never leaves their old values on the line (the mouse often
        leaves a plot without a move event outside it, so the hover state can be stale)."""
        if self._has_cursor_text():
            self.cursor_info.setText(self._cursor_html)
        else:
            self.cursor_info.setText(self._hover_text or " ")

    def _set_cursor_text(self, html):
        """Cursor readout from CursorSet."""
        self._cursor_html = html
        self._update_info()

    def _show_hover(self, text):
        """Nearest-point readout from the mouse over a plot ("" when it leaves)."""
        self._hover_text = text
        self._hovering = bool(text)
        self.cursor_label.setText(text or " ")      # kept for compatibility, not shown
        self._update_info()

    def _on_mouse(self, plot, pos):
        vb = plot.getPlotItem().vb
        if not plot.sceneBoundingRect().contains(pos) or not self.results:
            self._show_hover("")
            return
        x = 10 ** vb.mapSceneToView(pos).x()
        view = self.view.currentIndex()
        # only points the shown traces have: a dead-CH1 or trigger-failed point (NaN) is
        # left out of the plots, so it is not the "nearest point" either (review BOD9-3)
        diff = view == VIEW_DIFF and self._stereo_data()
        pts = [r for r in self.results
               if (_finite(r, "gain_db", "phase_deg", "gain2_db", "phase2_deg") if diff
                   else _finite(r, "gain_db", "phase_deg")
                   or _finite(r, "gain2_db", "phase2_deg"))]
        if not pts:
            self._show_hover("")
            return
        r = min(pts, key=lambda r: abs(np.log10(r["freq_hz"]) - np.log10(x)))
        if view == VIEW_DIFF and "gain2_db" in r:
            opp = 180.0 if (self._bal and self._bal.opposite_polarity) else 0.0
            bad = "   ⚠ clipped: not valid" if _clipped(r, 0) or _clipped(r, 1) else ""
            self._show_hover(
                f"Nearest point:  {fmt_freq(r['freq_hz'])}   CH1 − CH2 "
                f"{r['gain_db'] - r['gain2_db']:+.3f} dB "
                f"{bb.wrap_deg(r['phase_deg'] - r['phase2_deg'] - opp):+.2f}°{bad}")
            return
        if view == VIEW_NORM:
            o1 = self._summ[0].gain_db if self._summ[0] else 0.0
            o2 = self._summ[1].gain_db if self._summ[1] else 0.0
            r = dict(r, gain_db=r["gain_db"] - o1)
            if "gain2_db" in r:
                r["gain2_db"] -= o2
        if "gain2_db" in r:
            def side(g, p):                 # one channel without a value: say so, no "nan"
                if not _finite(r, g, p):
                    return "not valid"      # a clipped one has a wrong value (OD25-6)
                return f"{r[g]:+.3f} dB {r[p]:+.2f}°" + (
                    " ⚠ clipped: not valid" if _clipped(r, int(g == "gain2_db")) else "")
            self._show_hover(
                f"Nearest point:  {fmt_freq(r['freq_hz'])}   "
                f"CH1 {side('gain_db', 'phase_deg')}   "
                f"CH2 {side('gain2_db', 'phase2_deg')}")
        else:
            self._show_hover(
                f"Nearest point:  {fmt_freq(r['freq_hz'])}   "
                f"{r['gain_db']:+.3f} dB   {r['phase_deg']:+.2f}°"
                + ("   ⚠ clipped: not valid" if _clipped(r, 0) else ""))

    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def request_stop(self):
        """Ask a running sweep to stop (returns at once; see MainWindow.closeEvent)."""
        if self.is_running():
            self.worker.stop()

    def shutdown(self):
        """Window closing: the sweep has been asked to stop; wait for it briefly. The
        guard is only released once the worker (and so the device) is really done."""
        if self.is_running():
            self.worker.stop()
            if not self.worker.wait(5000):
                return
        self._on_finished_cleanup()


# --------------------------------------------------------------------------- #
class PlaceholderTab(QWidget):
    def __init__(self, text):
        super().__init__()
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #666666; font-size: 16px;")
        QVBoxLayout(self).addWidget(lbl)


def _continuous(tab):
    """A tab's running worker measures continuously (until stopped)."""
    cfg = getattr(getattr(tab, "worker", None), "cfg", None)
    return bool(getattr(cfg, "continuous", True))


STATE_MS = 250              # the status bar's Ready / Measuring indicator is updated this often
STATE_READY = "#1d7a1d"       # texts: a contrast of 4.5 and more in both themes (SH23-4)
STATE_BUSY = "#7a5a00"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{app_info.NAME} {app_info.VERSION}")
        self.resize(1520, 860)          # all tabs and Stop all fit in one row
        tabs = QTabWidget()
        self.guard = DeviceGuard()          # only one tab may hold the HS3 at a time
        self.scope = ScopeTab(self.guard)
        self.bode = BodeTab(self.guard)
        self.loop = LoopTab(self.guard)
        self.thd = ThdTab(self.guard)
        self.dist = DistortionTab(self.guard)
        self.hum = HumTab(self.guard)
        self.amp = AmpTab(self.guard)
        self.power = PowerTab(self.guard)
        self.zout = ZoutTab(self.guard)
        self.xtalk = CrosstalkTab(self.guard)
        self.imd = ImdTab(self.guard)
        self.freq = FreqTab(self.guard)
        self.step = StepTab(self.guard)
        self.xy = XYTab(self.guard)
        self.balance = BalanceTab(self.guard)
        self.seq = SequenceTab(self, self.guard)
        tabs.addTab(self.amp, "Amplifier")
        tabs.addTab(self.seq, "Sequence")
        tabs.addTab(self.scope, "Oscilloscope")
        tabs.addTab(self.bode, "Bode plot")
        tabs.addTab(self.loop, "Feedback loop")
        tabs.addTab(self.step, "Square && stability")
        tabs.addTab(self.xy, "XY transfer")
        tabs.addTab(self.balance, "Bias && balance")
        tabs.addTab(self.zout, "Output impedance")
        tabs.addTab(self.xtalk, "Crosstalk")
        tabs.addTab(self.thd, "FFT")
        tabs.addTab(self.power, "THD vs power")
        tabs.addTab(self.freq, "THD vs frequency")
        tabs.addTab(self.imd, "IMD")
        tabs.addTab(self.dist, "Distortion")
        tabs.addTab(self.hum, "Hum && noise")
        tabs.setCurrentWidget(self.bode)
        # leaving a tab that streams continuously stops it and releases the device
        tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs = tabs
        # one button, always visible: stop every measurement, generator off (ramped down)
        self.stop_all_btn = QPushButton("■ Stop all  (F12)")
        self.stop_all_btn.setToolTip(
            "Stops every running measurement on every tab and the test sequence, and switches\n"
            "the generator off: each one ramps the generator\n"
            "down, switches it off and releases the HS3. Shortcut F12, from every tab\n"
            "(not while a dialog box is open: close it first).")   # review SH8-4
        theme.set_role(self.stop_all_btn, "stop")   # white bold text in both themes
        self.stop_all_btn.clicked.connect(self.stop_all)
        corner = QWidget()                      # 8 px between the button and the window edge
        corner_lay = QHBoxLayout(corner)
        corner_lay.setContentsMargins(0, 0, 8, 0)
        corner_lay.addWidget(self.stop_all_btn)
        tabs.setCornerWidget(corner, Qt.TopRightCorner)
        QShortcut(QKeySequence("F12"), self, self.stop_all, context=Qt.ApplicationShortcut)
        # the Amplifier tab's setup is used by the others
        for t in (self.seq, self.bode, self.loop, self.step, self.xy, self.balance, self.zout, self.xtalk, self.imd, self.freq, self.thd,
                  self.power, self.dist, self.hum):
            t.setup = self.amp
        self.loop.bode_tab, self.loop.step_tab = self.bode, self.step   # for its predictions
        self.loop.balance_tab = self.balance        # Zs from the output transformer model
        self.amp.changed.connect(self._apply_setup)
        self._apply_setup()
        self.setCentralWidget(tabs)
        self._close_deadline = None         # set while closing: waiting for workers to stop
        # the status bar is always there: messages on the left, on the right whether a
        # measurement runs (and where) or the program is ready
        self.state_label = QLabel()
        self.state_label.setTextFormat(Qt.RichText)
        self.state_label.setContentsMargins(0, 0, 8, 0)
        self.stuck_label = QLabel("<b style='color:#cc0000'>⚠ The generator may still be on: turn "
                                  "the amplifier down or off, then unplug the HS3</b>")
        self.stuck_label.setTextFormat(Qt.RichText)
        self.stuck_label.setToolTip(f"{GENERATOR_STUCK} {STUCK_AFTER}")
        self.stuck_label.setContentsMargins(0, 0, 8, 0)
        self.stuck_label.setVisible(False)
        self.statusBar().addPermanentWidget(self.stuck_label)
        self.statusBar().addPermanentWidget(self.state_label)
        self._state = None
        self._update_state()
        self._state_timer = QTimer(self)
        self._state_timer.timeout.connect(self._update_state)
        self._state_timer.start(STATE_MS)

        # settings files: defaults are what the tabs start with
        self.qsettings = QSettings("HandyAudioAnalyzer", "HS3Analyzer")
        self.settings_file = None
        self._defaults = settings_store.snapshot(self)
        self._saved = self._defaults
        self._add_file_menu()
        self._update_title()

    # ------------------------------------------------------------------ settings files
    def _add_file_menu(self):
        m = self.menuBar().addMenu("&File")
        m.addAction("&Open settings…", QKeySequence.Open, self.open_settings)
        m.addAction("&Save settings", QKeySequence.Save, self.save_settings)
        m.addAction("Save settings &as…", QKeySequence.SaveAs, self.save_settings_as)
        m.addSeparator()
        m.addAction("&Reset all settings to defaults", self.reset_settings)
        m.addSeparator()
        m.addAction("E&xit", QKeySequence.Quit, self.close)

    def _update_title(self):
        name = os.path.basename(self.settings_file) if self.settings_file else "default settings"
        self.setWindowTitle(f"{app_info.NAME} {app_info.VERSION} — {name}")

    @staticmethod
    def _values(snap):
        return {k: v for k, v in snap.items() if k != "_window"}   # the open tab isn't a change

    def settings_changed(self):
        return self._values(settings_store.snapshot(self)) != self._values(self._saved)

    def _measuring_tabs(self):
        return (self.amp, self.seq, self.scope, self.bode, self.loop, self.step, self.xy, self.balance, self.zout, self.xtalk, self.thd,
                self.power, self.freq, self.imd, self.dist, self.hum)

    def _busy(self):
        return any(t.is_running() for t in self._measuring_tabs())

    def _running_names(self):
        out = []
        for t in self._measuring_tabs():
            try:
                if t.is_running():
                    out.append(self.tabs.tabText(self.tabs.indexOf(t)).replace("&&", "&"))
            except Exception:                   # a tab being torn down: not running
                pass
        return out

    def _update_state(self):
        """The status bar's right-hand side: Ready, or which tabs are measuring."""
        names = self._running_names()
        # the generator is still on after a failed switch-off: on every tab, whatever the tab
        # that drove it says (review SH22-2)
        stuck = generator_stuck()
        state = (tuple(names), stuck)
        self.stuck_label.setVisible(stuck)
        if state == self._state:
            return
        self._state = state
        if names:
            self.state_label.setText(f"<span style='color:{STATE_BUSY}'>● Measuring: "
                                     f"{', '.join(names)}</span> &nbsp;·&nbsp; F12 stops all")
        else:
            self.state_label.setText("" if stuck else
                                     f"<span style='color:{STATE_READY}'>● Ready</span>")

    def stop_all(self):
        """Stop every measurement; each worker ramps the generator down, switches it off and
        releases the HS3 (see hs3_common.generator_off)."""
        running = [t for t in self._measuring_tabs() if t.is_running()]
        # one failing stop must not keep the others (or the close) from running
        for fn in (lambda: self.scope.stop_acquisition(wait=False), self.bode.request_stop,
                   self.loop.stop,
                   self.thd.stop, self.dist.stop_measurement, self.hum.stop, self.amp.stop,
                   self.power.stop, self.zout.stop, self.xtalk.stop, self.imd.stop,
                   self.freq.stop, self.step.stop, self.xy.stop, self.balance.stop,
                   self.seq.stop):
            try:
                fn()
            except Exception:
                traceback.print_exc()
        self.statusBar().showMessage(
            "Stop all: stopping " + ", ".join(self.tabs.tabText(self.tabs.indexOf(t))
                                              .replace("&&", "&") for t in running) if running else
            "Stop all: nothing was running, but the generator may still be on."
            if generator_stuck() else
            "Stop all: nothing was running (the generator is off).", 5000)

    def _apply_setup(self):
        """Amplifier tab changed: generator limit for every tab, load/mains labels."""
        lim = self.amp.gen_limit_vpk()
        for spin in (self.bode.amplitude, self.thd.amplitude, self.dist.amp,
                     self.balance.amplitude):
            spin.setMaximum(lim)
            spin.setToolTip(f"Peak amplitude, at most {lim:g} V (generator limit, Amplifier tab).")
        # each tab on its own: one failing update must not keep the others from a lowered
        # generator limit (review SH8-3, as in stop_all)
        for fn in (lambda: self.scope.set_gen_amp_limit(lim),
                   lambda: self.scope.set_probe_factors(self.amp.probe_factors()),
                   lambda: self.dist.set_probe_factors(self.amp.probe_factors()),
                   self.bode._calibration_context_changed,       # probes/limit changed (BOD7-5)
                   getattr(self.dist, "update_from_setup", lambda: None),   # load/limits -> tiles
                   self.hum.update_from_setup, self.power.update_from_setup,
                   lambda: self.loop.update_from_setup(),        # looked up in the try
                   self.zout.update_from_setup, self.xtalk.update_from_setup,
                   self.imd.update_from_setup, self.freq.update_from_setup,
                   self.step.update_from_setup, self.xy.update_from_setup,
                   self.balance.update_from_setup, self.seq.update_from_setup):
            try:
                fn()
            except Exception:
                traceback.print_exc()

    def _refuse_if_busy(self):
        if self._busy():
            QMessageBox.information(self, "Measurement running",
                                    "Stop the running measurement first, then try again.")
            return True
        return False

    def _remember(self, path):
        self.settings_file = path
        # a file is now loaded or saved: the start-up warning that defaults are used is no
        # longer true (review SH10-1)
        warn, self._startup_warning = getattr(self, "_startup_warning", None), None
        if warn and self.statusBar().currentMessage() == warn:
            self.statusBar().clearMessage()
        self._saved = settings_store.snapshot(self)
        self.qsettings.setValue("settings_file", path)
        self._update_title()

    def load_settings_file(self, path, quiet=False):
        try:
            problems = settings_store.load(self, path)
        except Exception as e:
            if not quiet:
                QMessageBox.warning(self, "Can't open settings",
                                    f"{os.path.basename(path)}:\n{e}")
            else:
                # at start-up: no dialog, but not silently either - the generator limit
                # and Max. output power are back at their defaults (review SH10-1)
                self._startup_warning = (
                    f"⚠ {os.path.basename(path)} could not be read ({e}): defaults are "
                    "used, also for the generator limit and Max. output power.")
                self.statusBar().showMessage(self._startup_warning)
            return False
        self._remember(path)
        if problems and not quiet:
            QMessageBox.information(self, "Some settings not applied as saved",
                                    "These values were not applied as saved:\n"
                                    + "\n".join(problems))
        elif problems:                       # at start-up: no dialog, but don't hide it
            self.statusBar().showMessage(
                f"{os.path.basename(path)}: {len(problems)} value(s) not applied as saved "
                f"({problems[0]}{' …' if len(problems) > 1 else ''})", 30000)
        return True

    def restore_last_settings(self):
        """At start: reopen the settings file used last, if it still exists."""
        path = self.qsettings.value("settings_file", "", type=str)
        if path and os.path.isfile(path):
            self.load_settings_file(path, quiet=True)
        elif path:
            # renamed, deleted or moved (Documents to OneDrive): say so, as for a file that
            # cannot be read - the limits are back at their defaults (review SH11-1)
            self._startup_warning = (
                f"⚠ {os.path.basename(path)} not found ({os.path.dirname(path)}): defaults "
                "are used, also for the generator limit and Max. output power.")
            self.statusBar().showMessage(self._startup_warning)

    def open_settings(self):
        if self._refuse_if_busy() or not self._offer_save("Open other settings"):
            return
        start = os.path.dirname(self.settings_file) if self.settings_file else \
            settings_store.default_folder()
        path, _ = QFileDialog.getOpenFileName(self, "Open settings", start,
                                              "Settings (*.xml);;All files (*)")
        if path:
            self.load_settings_file(path)

    def save_settings(self):
        if self.settings_file is None:
            return self.save_settings_as()
        return self._write(self.settings_file)

    def save_settings_as(self):
        try:
            os.makedirs(settings_store.default_folder(), exist_ok=True)
        except OSError:                 # not there now (a network or cloud folder): another
            pass                        # one can be chosen in the dialog (review R25-12)
        path, _ = QFileDialog.getSaveFileName(self, "Save settings as",
                                              settings_store.suggested_name(),
                                              "Settings (*.xml)")
        if not path:
            return False
        if not path.lower().endswith(".xml"):
            path += ".xml"
        return self._write(path)

    def _write(self, path):
        try:
            settings_store.save(self, path)
        except OSError as e:
            QMessageBox.critical(self, "Can't save settings", str(e))
            return False
        self._remember(path)
        return True

    def reset_settings(self):
        if self._refuse_if_busy():
            return
        if QMessageBox.question(self, "Reset settings",
                                "Set every parameter on all tabs back to its default value?") \
                != QMessageBox.Yes:
            return
        settings_store.apply_snapshot(self, self._defaults)

    def _offer_save(self, action):
        """Ask to save changed settings. Returns False if the user cancels."""
        if not self.settings_changed():
            return True
        box = QMessageBox(self)
        box.setWindowTitle(action)
        box.setIcon(QMessageBox.Question)
        box.setText("The settings have changed. Save them?")
        where = os.path.basename(self.settings_file) if self.settings_file else None
        box.setInformativeText("“Save as new…” proposes a new file name"
                               + (f"; “Save” overwrites {where}." if where else "."))
        as_new = box.addButton("Save as new…", QMessageBox.AcceptRole)
        save = box.addButton("Save", QMessageBox.AcceptRole) if where else None
        discard = box.addButton("Don't save", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(as_new)
        box.exec()
        clicked = box.clickedButton()
        if clicked is as_new:
            return self.save_settings_as()
        if save is not None and clicked is save:
            return self._write(self.settings_file)
        return clicked is discard

    def _on_tab_changed(self, i):
        w = self.tabs.widget(i)
        if w is not self.scope:
            self.scope.stop_acquisition(wait=True)
        if w is self.loop:
            try:
                self.loop.refresh_zs_model()
            except Exception:
                traceback.print_exc()
        # the test sequence's own step runs on (F12 stops it). Only that one: a measurement
        # started by hand on another tab stops as always (external review, point 4)
        stay = (w, self.seq.step_tab())
        # FFT and Hum & noise: only a continuous measurement stops (a single one, however
        # many averages, finishes), and an armed tap test (it waits for taps until Stop);
        # a B+ node and a crackle / warm-up log (hours) go on. The Distortion tab always
        # runs until stopped
        if self.thd not in stay and self.thd.is_running() and _continuous(self.thd):
            self.thd.stop()
        if self.dist not in stay and self.dist.is_running():
            self.dist.stop_measurement()
        if self.hum not in stay:
            self.hum.stop_on_leave()
        if self.amp not in stay and self.amp.is_running():
            self.amp.stop()
        if self.power not in stay and self.power.is_running():
            self.power.stop()           # drives the amplifier hard: never unattended
        if self.imd not in stay and self.imd.is_running():
            self.imd.stop()             # "Repeat until Stop" would otherwise run on unseen
        if self.freq not in stay and self.freq.is_running():
            self.freq.stop()            # drives the amplifier hard: never unattended
        if self.loop not in stay and self.loop.live():
            self.loop.stop()            # live trim repeats until Stop: never unattended
        if self.step not in stay and self.step.is_running():
            self.step.stop()            # repeats, or overdrives the amplifier
        if self.xy not in stay and self.xy.is_running():
            self.xy.stop()              # "Repeat until Stop" would otherwise run on unseen
        if (self.balance not in stay and self.balance.is_running()
                and self.balance.cfg.mode in (0, 4)):
            self.balance.stop()         # the live bias readout, or the output stage driven
                                        # to power (never unattended); sweeps run on

    # ------------------------------------------------------------------ start-up tab
    DEFAULT_START_TAB = "Bode plot"

    def _tab_titles(self):
        return [self.tabs.tabText(i) for i in range(self.tabs.count())]

    def start_tab(self):
        """The tab opened at start-up (Settings → Start-up tab), remembered per user."""
        t = self.qsettings.value("start_tab", self.DEFAULT_START_TAB, type=str)
        return t if t in self._tab_titles() else self.DEFAULT_START_TAB

    def set_start_tab(self, title):
        self.qsettings.setValue("start_tab", title)
        for a in getattr(self, "_start_tab_actions", ()):
            a.setChecked(a.data() == title)

    def show_start_tab(self):
        titles = self._tab_titles()
        self.tabs.setCurrentIndex(titles.index(self.start_tab()))

    def add_start_tab_menu(self, menu):
        """Settings → Start-up tab: one choice per tab (the current one checked)."""
        sub = menu.addMenu("Start-up &tab")
        sub.setToolTipsVisible(True)
        group = QActionGroup(sub)
        current = self.start_tab()
        self._start_tab_actions = []
        for title in self._tab_titles():
            a = sub.addAction(title)            # "&&" shows as "&" in a menu, as on the tab
            a.setData(title)
            a.setCheckable(True)
            a.setChecked(title == current)
            a.triggered.connect(lambda _=False, t=title: self.set_start_tab(t))
            group.addAction(a)
            self._start_tab_actions.append(a)
        return sub

    def add_help_menu(self):
        m = self.menuBar().addMenu("&Help")
        m.addAction(f"&About {app_info.NAME}…", self.show_about)

    def show_about(self):
        box = QMessageBox(self)
        box.setWindowTitle(f"About {app_info.NAME}")
        box.setTextFormat(Qt.RichText)
        box.setText(f"<h3>{app_info.NAME}</h3><p>Version {app_info.VERSION}<br>"
                    f"{app_info.COPYRIGHT}</p>")
        box.setInformativeText(
            f"{app_info.DESCRIPTION}<br><br>"
            f'<a href="{app_info.URL}">{app_info.URL}</a><br><br>'
            "MIT License. Uses TiePie engineering's libtiepie-hw SDK. "
            "Not affiliated with TiePie engineering.")
        box.setIcon(QMessageBox.Information)
        box.exec()

    closing = False                     # the question on closing is open

    def closeEvent(self, e):
        """Ask every running measurement to stop at once, then keep the event loop
        running ("Stopping measurements…") until all workers have finished, so each
        one switches the generator off and gives the HS3 back before the program ends.
        One that has still not finished after the wait: asks before quitting (SH9-2)."""
        if self._close_deadline is None:
            # an error in the question left the event accepted: the window went and the
            # measurement ran on (review R25-12)
            e.ignore()
            # a sequence starts no further step while the question is open; the one running
            # goes on, as Cancel leaves everything as it was (review R26-02)
            self.closing = True
            try:
                if not self._offer_save("Close " + app_info.NAME):
                    return
            finally:
                self.closing = False
            e.accept()
            self._close_deadline = time.monotonic() + 30
            self.stop_all()
        tabs = self._measuring_tabs()
        if any(t.is_running() for t in tabs) and time.monotonic() < self._close_deadline:
            e.ignore()
            self.setWindowTitle(f"{app_info.NAME} – stopping measurements…")
            self.setEnabled(False)
            QTimer.singleShot(100, self.close)
            return
        for t in tabs:
            t.shutdown()                # all stopped by now: only releases what is left
        # a worker still running after all that (a hung driver call): ending the program
        # now aborts Qt with its thread running, so its `finally` never switches the
        # generator off. Ask first, default No: keep the window open (review SH9-2)
        still = [t for t in tabs if t.is_running()]
        if still and not self._quit_anyway(still):
            e.ignore()
            self._close_deadline = None         # a later close starts over
            return
        if generator_stuck():                   # said before the window goes (SH22-2)
            self.setEnabled(True)
            QMessageBox.warning(self, "Close " + app_info.NAME, GENERATOR_STUCK)
        super().closeEvent(e)

    def _quit_anyway(self, still):
        """Ask whether to quit while `still` (tabs) have a measurement that has not
        stopped. The window is usable again either way (it was disabled while waiting)."""
        names = ", ".join(self.tabs.tabText(self.tabs.indexOf(t)).replace("&&", "&")
                          for t in still)
        self.setEnabled(True)                   # the question must be answerable
        self._update_title()
        msg = (f"A measurement is still stopping ({names}): it has not finished since "
               "Stop was sent, so the HS3 generator may still be on.\n\n"
               "Quit anyway? The generator output may then stay on: switch the amplifier "
               "off, or unplug the HS3.\n\n"
               "No keeps the program open; close it again once the measurement has "
               "stopped.")
        ans = QMessageBox.question(self, "Close " + app_info.NAME, msg,
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ans != QMessageBox.Yes:
            self.statusBar().showMessage(f"Still stopping: {names}.", 10000)
        return ans == QMessageBox.Yes


# Each plot's right-click menu (pyqtgraph) holds drop-down lists that start a 20 ms timer
# while the window is built; Windows has only a few precise timers per process, so Qt
# falls back to a normal one and warns, once per list (~120 lines at start-up). Harmless:
# they are one-off layout timers, no measurement timing uses them.
_QUIET = ("Failed to create a precise timer",)


def _qt_messages(mode, context, message):
    """Qt message handler: drops the harmless warnings in _QUIET, prints the rest."""
    if mode == QtMsgType.QtWarningMsg and any(q in message for q in _QUIET):
        return
    try:
        sys.stderr.write(message + "\n")             # as Qt prints it by default
    except Exception:                       # pythonw: no stderr
        pass


def fit_to_screen(w):
    """Before the window is shown: not larger than the screen has room for (its start size is
    860 px high; a Full HD laptop at 125 % has 784), with its frame and title bar (review
    SH22-3)."""
    room = w.screen().availableGeometry()
    w.resize(min(w.width(), room.width() - 16), min(w.height(), room.height() - 48))


def main():
    qInstallMessageHandler(_qt_messages)
    pg.setConfigOptions(antialias=True)
    app = QApplication(sys.argv)
    # Python's cyclic garbage collector runs in whichever thread allocates: in a measurement
    # worker it could destroy a dropped plot or window outside the GUI thread and deadlock or
    # crash. pyqtgraph's GarbageCollector switches automatic collection off and collects on
    # a 1 s timer in the GUI thread instead (kept on the app, so its timer lives as long)
    app.gc_collector = GarbageCollector(interval=1.0)
    app.setApplicationName(app_info.NAME)
    app.setApplicationVersion(app_info.VERSION)
    themes = theme.ThemeManager(app)        # applies the saved theme (default: follow Windows)
    w = MainWindow()
    w.add_start_tab_menu(themes.add_menu(w.menuBar()))     # Settings: Theme, Start-up tab
    w.add_help_menu()
    w.restore_last_settings()
    w.show_start_tab()                      # the chosen start-up tab, not the file's last one
    fit_to_screen(w)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
