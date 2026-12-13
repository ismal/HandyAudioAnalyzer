"""
HandyAudioAnalyzer: GUI for the TiePie Handyscope HS3.

Tabs: Amplifier (amp_tab.py), Oscilloscope (scope_tab.py), Bode plot (here + bode_hs3.py,
reference traces in bode_refs.py), FFT (thd_tab.py), THD vs power (power_tab.py),
Distortion (diana/), Hum & noise (hum_tab.py). Light/dark theme: theme.py, View → Theme.

    pip install -r requirements.txt
    python tiepie_gui.py
"""

import math
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QProgressBar, QPushButton, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

import app_info
import os
import settings_store
import theme
theme.install()                              # before any plot or widget is created

import bode_cal
import bode_hs3
from hs3_common import Aborted, driver_error, wait
from bode_refs import RefPanel
from scope_tab import AxisOnlyViewBox, CH_COLORS, DeviceGuard, ScopeTab, _TimeOnlyAreaViewBox
from thd_tab import ThdTab
from diana.distortion_tab import DistortionTab
from hum_tab import HumTab
from amp_tab import AmpTab
from power_tab import PowerTab
from si_units import fmt_freq, parse_freq   # shared with the scope tab

GEN_FMIN = 0.1      # Hz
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
class SweepWorker(QThread):
    point = Signal(dict)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        c = self.cfg
        dev = None
        stop = lambda: self._stop                   # noqa: E731
        try:
            self.status.emit("Opening instrument…")
            dev = bode_hs3.Simulated() if c.simulate else bode_hs3.HS3(c.resolution)
            dev.should_stop = stop                  # Stop also interrupts a capture
            freqs = c.freqs
            rng_state = [dev.set_range(0, 8), dev.set_range(1, 8)]
            dev.set_generator_trigger(c.mode == "stereo")
            dev.start_generator(freqs[0], c.amplitude)
            self.status.emit("Sweeping…")
            for i, f in enumerate(freqs):
                if self._stop:
                    self.status.emit("Stopped")
                    break
                f_act = dev.set_frequency(f)
                if c.simulate:
                    wait(0.03, stop)               # just so the live update is visible
                else:
                    wait(c.settle + c.settle_periods / f_act, stop)
                r = bode_hs3.measure_point(dev, f_act, c, rng_state)
                self.point.emit(r)
                self.progress.emit(i + 1, len(freqs))
            else:
                self.status.emit("Done")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:                      # report to GUI instead of dying silently
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()


def _clipped(r, side):
    """Did the measured channel(s) behind trace `side` clip? Transfer mode: the one
    trace depends on both channels; stereo: trace 0 = CH1, trace 1 = CH2."""
    if "gain2_db" in r:
        return bool(r.get("clip_ch1" if side == 0 else "clip_ch2"))
    return side == 0 and bool(r.get("clip_ch1") or r.get("clip_ch2"))


# --------------------------------------------------------------------------- #
# Bode tab
# --------------------------------------------------------------------------- #
MODE_TRANSFER = "Transfer: CH2 / CH1"
MODE_STEREO = "Stereo: CH1 and CH2 vs generator"
GAIN_COLOR, PHASE_COLOR = "#1f77b4", "#d62728"       # transfer mode traces
CLIP_COLOR = "#ff7f0e"                                # marks clipped (invalid) points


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
        self.cal_folder = settings_store.default_folder()
        self._calibrating = False
        self._cfg = None
        self._running = False

        # ---- settings panel ----
        self.mode = QComboBox()
        self.mode.addItems([MODE_TRANSFER, MODE_STEREO])
        self.mode.setToolTip(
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
                                   "14/16 bit: lower noise, but max 6.25 MSa/s / 390.6 kSa/s.")

        self.setup = None       # the Amplifier tab (mains frequency), set by the main window

        self.simulate = QCheckBox("Simulate (10 kHz RC, no hardware)")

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
        self.stop_btn = QPushButton("Stop")
        self.save_btn = QPushButton("Save CSV…")
        self.stop_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(lambda: self.start_sweep())
        self.stop_btn.clicked.connect(self.stop_sweep)
        self.save_btn.clicked.connect(self.save_csv)

        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.readout = QLabel("")
        self.readout.setWordWrap(True)
        self.readout.setStyleSheet("font-family: Consolas, monospace;")

        left = QVBoxLayout()
        left.addWidget(box)

        # ---- loop-back calibration ----
        self.cal_label = QLabel()
        self.cal_label.setWordWrap(True)
        self.cal_measure_btn = QPushButton("Measure calibration…")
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
        left.addWidget(self.readout)
        left.addStretch()
        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setFixedWidth(290)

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

        # reference traces: 4 slots above the plots
        self.refs = RefPanel((self.gain_plot, self.vb2[self.gain_plot]),
                             (self.phase_plot, self.vb2[self.phase_plot]),
                             lambda: list(self.results))

        right = QVBoxLayout()
        right.addWidget(self.refs)
        right.addWidget(self.gain_plot, 1)
        right.addWidget(self.phase_plot, 1)
        below = QHBoxLayout()
        below.addWidget(self.cursor_label, 1)
        below.addWidget(self.fit_btn)
        right.addLayout(below)
        self.mode.currentIndexChanged.connect(self._apply_mode)
        self._apply_mode()
        self._load_calibrations()
        self.mode.currentIndexChanged.connect(self._calibration_context_changed)
        self.simulate.toggled.connect(self._calibration_context_changed)
        self.amplitude.valueChanged.connect(lambda *_: self._update_cal_label())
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
        return SimpleNamespace(
            fstart=fstart, fstop=fstop, freqs=freqs,
            amplitude=self.amplitude.value(), resolution=int(self.resolution.currentText()),
            simulate=self.simulate.isChecked(),
            mode="stereo" if self.mode.currentText() == MODE_STEREO else "transfer",
            mains=self.setup.mains_hz() if self.setup else 50.0,
            record_length=10000, periods=20, settle=0.02, settle_periods=5,
        )

    def start_sweep(self, calibrate=False):
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            cfg = self._read_settings()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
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
        self._prev_phase = {}
        for c in (self.gain_curve, self.phase_curve, self.gain2_curve, self.phase2_curve):
            c.setData([], [])
        for p in (self.gain_plot, self.phase_plot):
            p.getViewBox().enableAutoRange(y=True)
            self.vb2[p].enableAutoRange(y=True)
        for ax in (self.gain_axis, self.phase_axis):
            ax.extra = [cfg.fstart, cfg.fstop]
        self.gain_plot.setXRange(np.log10(cfg.fstart), np.log10(cfg.fstop), padding=0.02)
        self.progress.setRange(0, len(cfg.freqs))
        self.progress.setValue(0)
        self.readout.setText("")
        self.save_btn.setEnabled(False)
        for m in self.clip_marks.values():
            m.setData([], [])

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
                bode_hs3.save_csv(self.results, path)
            except OSError as e:
                QMessageBox.warning(self, "Save failed",
                                    f"Could not write {path}:\n{e}\n\n"
                                    "Is the file open in another program?")
                return
            self.status.setText(f"Saved {path}")

    # ---- worker callbacks ----
    def _on_point(self, raw):
        self.raw_results.append(raw)
        self._derive()
        self._draw_results()
        self.save_btn.setEnabled(True)
        r = self.results[-1]
        cal = "cal     applied" if r.get("calibrated") else "cal     not applied"
        clipped = [f"CH{i + 1}" for i in (0, 1) if r.get(f"clip_ch{i + 1}")]
        if clipped:
            self.status.setText(
                f"⚠ {' and '.join(clipped)} clipped at {fmt_freq(r['freq_hz'])} even on "
                f"its largest range: point not valid (orange ×). Lower the amplitude, "
                f"or use a 1:10 probe (max ±80 V without one).")
            cal += "\n⚠ clipped: " + " ".join(clipped)
        if "gain2_db" in r:
            self.readout.setText(
                f"f       {fmt_freq(r['freq_hz'])}\n"
                f"CH1     {r['gain_db']:+.3f} dB  {r['phase_deg']:+.2f}°\n"
                f"CH2     {r['gain2_db']:+.3f} dB  {r['phase2_deg']:+.2f}°\n"
                f"Vgen    {r['vin_pk']:.3f} V pk (ideal)\n"
                f"Vout    {r['vout_pk']:.4f} / {r['vout2_pk']:.4f} V pk\n"
                f"range   {r['range_ch1']:g} / {r['range_ch2']:g} V\n"
                f"captures {r['captures']}\n{cal}")
        else:
            self.readout.setText(
                f"f     {fmt_freq(r['freq_hz'])}\n"
                f"gain  {r['gain_db']:+.3f} dB\n"
                f"phase {r['phase_deg']:+.2f}°\n"
                f"Vin   {r['vin_pk']:.3f} V pk\n"
                f"Vout  {r['vout_pk']:.4f} V pk\n"
                f"range {r['range_ch1']:g} / {r['range_ch2']:g} V\n"
                + cal.replace("cal     ", "cal   "))

    def _draw_results(self):
        f = [x["freq_hz"] for x in self.results]
        self.gain_curve.setData(f, [x["gain_db"] for x in self.results])
        self.phase_curve.setData(f, [x["phase_deg"] for x in self.results])
        two = [x for x in self.results if "gain2_db" in x]
        f2 = [x["freq_hz"] for x in two]
        self.gain2_curve.setData(f2, [x["gain2_db"] for x in two])
        self.phase2_curve.setData(f2, [x["phase2_deg"] for x in two])
        for side, (gk, pk) in enumerate((("gain_db", "phase_deg"), ("gain2_db", "phase2_deg"))):
            bad = [x for x in self.results if gk in x and _clipped(x, side)]
            lf = [math.log10(x["freq_hz"]) for x in bad]
            self.clip_marks[self.gain_plot, side].setData(lf, [x[gk] for x in bad])
            self.clip_marks[self.phase_plot, side].setData(lf, [x[pk] for x in bad])

    # ---- mode: axes, labels and colours ----
    def _apply_mode(self, *_):
        stereo = self.mode.currentText() == MODE_STEREO
        axis_color = theme.current()["axis"]
        for p, what, unit, color, curve in (
                (self.gain_plot, "gain", "dB", GAIN_COLOR, self.gain_curve),
                (self.phase_plot, "phase", "°", PHASE_COLOR, self.phase_curve)):
            pi = p.getPlotItem()
            left, right = pi.getAxis("left"), pi.getAxis("right")
            if stereo:
                left.setLabel(f"CH1 {what}", units=unit)
                right.setLabel(f"CH2 {what}", units=unit)
                left._theme_text_color = CH_COLORS[0]
                right._theme_text_color = CH_COLORS[1]
                left.setTextPen(theme.map_color(CH_COLORS[0]))
                right.setTextPen(theme.map_color(CH_COLORS[1]))
                color = CH_COLORS[0]
            else:
                left.setLabel(what.capitalize(), units=unit)
                left._theme_text_color = None
                left.setTextPen(axis_color)
            pi.showAxis("right", stereo)
            self.vb2[p].setVisible(stereo)
            curve.setPen(pg.mkPen(color, width=2))
            curve.setSymbolBrush(color)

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
        if n_clip:
            self.status.setText(f"{self.status.text()}  ⚠ {n_clip} point(s) clipped "
                                "(orange ×): not valid. Lower the amplitude or use a probe.")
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
        for mode in ("transfer", "stereo"):
            path = self._cal_path(mode)
            if os.path.exists(path):
                try:
                    self.cal[mode] = bode_cal.Calibration.load(path)
                except Exception as e:                  # a broken file must not stop the app
                    self.status.setText(f"Ignored calibration file {path}: {e}")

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
        cal = bode_cal.Calibration(cfg.mode, self.raw_results, cfg.amplitude, cfg.resolution,
                                   simulated=cfg.simulate)
        self.cal[self._cal_key(cfg.mode, cfg.simulate)] = cal
        note = ""
        if not cfg.simulate:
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
        self._update_cal_label()
        if self.raw_results and not self._running:
            self._derive()
            self._draw_results()

    def _update_cal_label(self):
        cal = self.cal.get(self._cal_key())
        self.cal_clear_btn.setEnabled(cal is not None and not self._busy_sweep())
        self.apply_cal.setEnabled(cal is not None and not self._busy_sweep())
        if cal is None:
            self.cal_label.setText("None for this mode. Measure one with the generator "
                                   "connected straight to CH1 and CH2.")
            return
        text = cal.describe()
        if abs(cal.amplitude - self.amplitude.value()) > 1e-6:
            text += (f"\n⚠ made at {cal.amplitude:g} V pk; at another amplitude the "
                     "generator may use another output range.")
        self.cal_label.setText(text)

    def _busy_sweep(self):
        return self._running

    def _derive(self):
        """self.results = raw results, calibrated (if wanted) and phase-unwrapped."""
        out = []
        for raw in self.raw_results:
            # the calibration of the data's own kind (simulated or not), whatever the
            # Simulate box says now
            sim = self._cfg.simulate if self._cfg is not None else None
            cal = None if self._calibrating else self._active_calibration(
                bode_cal.result_mode(raw), sim)
            out.append(cal.correct(raw) if cal else dict(raw, calibrated=False))
        for key in ("phase_deg", "phase2_deg"):
            idx = [i for i, x in enumerate(out) if key in x]
            if idx:
                ph = bode_hs3.unwrap_deg([out[i][key] for i in idx],
                                         [out[i]["freq_hz"] for i in idx])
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

    def _on_mouse(self, plot, pos):
        vb = plot.getPlotItem().vb
        if not plot.sceneBoundingRect().contains(pos) or not self.results:
            return
        x = 10 ** vb.mapSceneToView(pos).x()
        r = min(self.results, key=lambda r: abs(np.log10(r["freq_hz"]) - np.log10(x)))
        if "gain2_db" in r:
            self.cursor_label.setText(
                f"Nearest point:  {fmt_freq(r['freq_hz'])}   "
                f"CH1 {r['gain_db']:+.3f} dB {r['phase_deg']:+.2f}°   "
                f"CH2 {r['gain2_db']:+.3f} dB {r['phase2_deg']:+.2f}°")
        else:
            self.cursor_label.setText(
                f"Nearest point:  {fmt_freq(r['freq_hz'])}   "
                f"{r['gain_db']:+.3f} dB   {r['phase_deg']:+.2f}°")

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
        lbl.setStyleSheet("color: #888; font-size: 16px;")
        QVBoxLayout(self).addWidget(lbl)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{app_info.NAME} {app_info.VERSION}")
        self.resize(1250, 800)
        tabs = QTabWidget()
        self.guard = DeviceGuard()          # only one tab may hold the HS3 at a time
        self.scope = ScopeTab(self.guard)
        self.bode = BodeTab(self.guard)
        self.thd = ThdTab(self.guard)
        self.dist = DistortionTab(self.guard)
        self.hum = HumTab(self.guard)
        self.amp = AmpTab(self.guard)
        self.power = PowerTab(self.guard)
        tabs.addTab(self.amp, "Amplifier")
        tabs.addTab(self.scope, "Oscilloscope")
        tabs.addTab(self.bode, "Bode plot")
        tabs.addTab(self.thd, "FFT")
        tabs.addTab(self.power, "THD vs power")
        tabs.addTab(self.dist, "Distortion")
        tabs.addTab(self.hum, "Hum && noise")
        tabs.setCurrentWidget(self.bode)
        # leaving a tab that streams continuously stops it and releases the device
        tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs = tabs
        # one button, always visible: stop every measurement, generator off (ramped down)
        self.stop_all_btn = QPushButton("■ Stop all · generator off  (F12)")
        self.stop_all_btn.setToolTip(
            "Stops every running measurement on every tab. Each one ramps the generator\n"
            "down, switches it off and releases the HS3. Shortcut F12, from anywhere.")
        self.stop_all_btn.setStyleSheet(
            "QPushButton { background: #b42318; color: white; font-weight: bold; "
            "border-radius: 3px; padding: 3px 10px; } QPushButton:pressed { background: #7a1810; }")
        self.stop_all_btn.clicked.connect(self.stop_all)
        tabs.setCornerWidget(self.stop_all_btn, Qt.TopRightCorner)
        QShortcut(QKeySequence("F12"), self, self.stop_all, context=Qt.ApplicationShortcut)
        # the Amplifier tab's setup is used by the others
        for t in (self.bode, self.thd, self.power, self.dist, self.hum):
            t.setup = self.amp
        self.amp.changed.connect(self._apply_setup)
        self._apply_setup()
        self.setCentralWidget(tabs)
        self._close_deadline = None         # set while closing: waiting for workers to stop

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
        return (self.amp, self.scope, self.bode, self.thd, self.power, self.dist, self.hum)

    def _busy(self):
        return any(t.is_running() for t in self._measuring_tabs())

    def stop_all(self):
        """Stop every measurement; each worker ramps the generator down, switches it off and
        releases the HS3 (see hs3_common.generator_off)."""
        running = [t for t in self._measuring_tabs() if t.is_running()]
        self.scope.stop_acquisition(wait=False)
        self.bode.request_stop()
        self.thd.stop()
        self.dist.stop_measurement()
        self.hum.stop()
        self.amp.stop()
        self.power.stop()
        self.statusBar().showMessage(
            "Stop all: stopping " + ", ".join(self.tabs.tabText(self.tabs.indexOf(t))
                                              .replace("&&", "&") for t in running) if running else
            "Stop all: nothing was running (the generator is off).", 5000)

    def _apply_setup(self):
        """Amplifier tab changed: generator limit for every tab, load/mains labels."""
        lim = self.amp.gen_limit_vpk()
        for spin in (self.bode.amplitude, self.thd.amplitude, self.dist.amp):
            spin.setMaximum(lim)
            spin.setToolTip(f"Peak amplitude, at most {lim:g} V (generator limit, Amplifier tab).")
        self.scope.set_gen_amp_limit(lim)
        self.hum.update_from_setup()
        self.power.update_from_setup()

    def _refuse_if_busy(self):
        if self._busy():
            QMessageBox.information(self, "Measurement running",
                                    "Stop the running measurement first, then try again.")
            return True
        return False

    def _remember(self, path):
        self.settings_file = path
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
            return False
        self._remember(path)
        if problems and not quiet:
            QMessageBox.information(self, "Some settings not applied",
                                    "These values could not be applied:\n" + "\n".join(problems))
        return True

    def restore_last_settings(self):
        """At start: reopen the settings file used last, if it still exists."""
        path = self.qsettings.value("settings_file", "", type=str)
        if path and os.path.isfile(path):
            self.load_settings_file(path, quiet=True)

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
        os.makedirs(settings_store.default_folder(), exist_ok=True)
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
        cancel = box.addButton(QMessageBox.Cancel)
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
        if w is not self.thd and self.thd.is_running():
            self.thd.stop()
        if w is not self.dist and self.dist.is_running():
            self.dist.stop_measurement()
        if w is not self.hum and self.hum.is_running():
            self.hum.stop()
        if w is not self.amp and self.amp.is_running():
            self.amp.stop()
        if w is not self.power and self.power.is_running():
            self.power.stop()           # drives the amplifier hard: never unattended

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

    def closeEvent(self, e):
        """Ask every running measurement to stop at once, then keep the event loop
        running ("Stopping measurements…") until all workers have finished, so each
        one switches the generator off and gives the HS3 back before the program ends."""
        if self._close_deadline is None:
            if not self._offer_save("Close " + app_info.NAME):
                e.ignore()
                return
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
        super().closeEvent(e)


def main():
    pg.setConfigOptions(antialias=True)
    app = QApplication(sys.argv)
    app.setApplicationName(app_info.NAME)
    app.setApplicationVersion(app_info.VERSION)
    themes = theme.ThemeManager(app)        # applies the saved theme (default: follow Windows)
    w = MainWindow()
    themes.add_menu(w.menuBar())
    w.add_help_menu()
    w.restore_last_settings()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
