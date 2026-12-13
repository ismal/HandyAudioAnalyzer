"""
HandyAudioAnalyzer: GUI for the TiePie Handyscope HS3.

Tabs: Oscilloscope (scope_tab.py), Bode plot (here + bode_hs3.py, reference traces in
bode_refs.py), THD (thd_tab.py), Distortion (diana/). Light/dark theme: theme.py,
View → Theme.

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
from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QKeySequence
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

import bode_hs3
from bode_refs import RefPanel
from scope_tab import DeviceGuard, ScopeTab, _TimeOnlyAreaViewBox
from thd_tab import ThdTab
from diana.distortion_tab import DistortionTab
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
        try:
            self.status.emit("Opening instrument…")
            dev = bode_hs3.Simulated() if c.simulate else bode_hs3.HS3(c.resolution)
            freqs = c.freqs
            rng_state = [dev.set_range(0, 8), dev.set_range(1, 8)]
            dev.start_generator(freqs[0], c.amplitude)
            self.status.emit("Sweeping…")
            for i, f in enumerate(freqs):
                if self._stop:
                    self.status.emit("Stopped")
                    break
                f_act = dev.set_frequency(f)
                if c.simulate:
                    time.sleep(0.03)               # just so the live update is visible
                else:
                    time.sleep(c.settle + c.settle_periods / f_act)
                r = bode_hs3.measure_point(dev, f_act, c, rng_state)
                self.point.emit(r)
                self.progress.emit(i + 1, len(freqs))
            else:
                self.status.emit("Done")
        except Exception as e:                      # report to GUI instead of dying silently
            self.failed.emit(f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()


# --------------------------------------------------------------------------- #
# Bode tab
# --------------------------------------------------------------------------- #
LAYOUT_ONE = "One plot, two axes"
LAYOUT_TWO = "Two plots"


class BodeTab(QWidget):
    OWNER = "Bode sweep"

    def __init__(self, guard=None):
        super().__init__()
        self.guard = guard if guard is not None else DeviceGuard()   # shared HS3 lock
        self._holding_guard = False
        self.results = []
        self.worker = None
        self._prev_phase = None

        # ---- settings panel ----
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
                                   "14/16 bit: lower noise, but max 3.1 MSa/s / 195 kSa/s.")

        self.simulate = QCheckBox("Simulate (10 kHz RC, no hardware)")

        self.layout_choice = QComboBox()
        self.layout_choice.addItems([LAYOUT_ONE, LAYOUT_TWO])
        self.layout_choice.setToolTip(
            "One plot: gain on the left axis, phase on the right axis.\n"
            "Two plots: gain above, phase below.")

        form = QFormLayout()
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Points / decade", self.points)
        form.addRow("Spacing", self.spacing)
        form.addRow("Total points", self.npoints)
        form.addRow("Amplitude", self.amplitude)
        form.addRow("Resolution (bit)", self.resolution)
        form.addRow(self.simulate)
        form.addRow("Plot", self.layout_choice)
        box = QGroupBox("Sweep settings")
        box.setLayout(form)

        self.start_btn = QPushButton("Start sweep")
        self.stop_btn = QPushButton("Stop")
        self.save_btn = QPushButton("Save CSV…")
        self.stop_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start_sweep)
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
        self.gain_axis, self.phase_axis = FreqAxis(), FreqAxis()
        self.gain_plot = pg.PlotWidget(axisItems={"bottom": self.gain_axis})
        self.phase_plot = pg.PlotWidget(axisItems={"bottom": self.phase_axis})
        for p, label, unit in ((self.gain_plot, "Gain", "dB"),
                               (self.phase_plot, "Phase", "°")):
            p.setLogMode(x=True, y=False)
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").enableAutoSIPrefix(False)   # always dB / °, never mdB
            p.getAxis("left").setWidth(70)                # same width -> plots line up
            p.getAxis("bottom").setStyle(hideOverlappingLabels=False)  # keep edge labels
            p.setLabel("left", label, units=unit)
        self.phase_plot.setLabel("bottom", "Frequency")
        self.phase_plot.setXLink(self.gain_plot)
        pen = dict(width=2)
        self.gain_curve = self.gain_plot.plot(pen=pg.mkPen("#1f77b4", **pen), symbol="o",
                                              symbolSize=5, symbolBrush="#1f77b4")
        self.phase_curve = self.phase_plot.plot(pen=pg.mkPen("#d62728", **pen), symbol="o",
                                                symbolSize=5, symbolBrush="#d62728")

        # ---- one plot, two axes: gain on the left, phase on the right ----
        self.combo_axis = FreqAxis()
        self.combo_plot = pg.PlotWidget(viewBox=_TimeOnlyAreaViewBox(),
                                        axisItems={"bottom": self.combo_axis})
        cp = self.combo_plot.getPlotItem()
        cp.setLogMode(x=True, y=False)
        cp.showGrid(x=True, y=True, alpha=0.3)
        cp.getAxis("bottom").setStyle(hideOverlappingLabels=False)
        cp.setLabel("bottom", "Frequency")
        self.combo_vb = cp.getViewBox()
        self.combo_vb2 = pg.ViewBox()
        self.combo_vb2.setZValue(-1)
        cp.scene().addItem(self.combo_vb2)
        cp.showAxis("right")
        cp.getAxis("right").linkToView(self.combo_vb2)
        self.combo_vb2.setXLink(self.combo_vb)
        self.combo_vb.sigResized.connect(self._sync_combo_vb2)
        for side, label, unit, color in (("left", "Gain", "dB", "#1f77b4"),
                                         ("right", "Phase", "°", "#d62728")):
            ax = cp.getAxis(side)
            ax.enableAutoSIPrefix(False)
            ax.setWidth(60)
            ax.setLabel(label, units=unit)
            ax._theme_text_color = color          # numbers in the trace colour
            ax.setTextPen(theme.map_color(color))
        legend = cp.addLegend(offset=(-10, 10))
        self.combo_gain = cp.plot(pen=pg.mkPen("#1f77b4", **pen), symbol="o", symbolSize=5,
                                  symbolBrush="#1f77b4", name="Gain")
        self.combo_phase = pg.PlotDataItem(pen=pg.mkPen("#d62728", **pen), symbol="o",
                                           symbolSize=5, symbolBrush="#d62728")
        self.combo_phase.setLogMode(True, False)
        self.combo_vb2.addItem(self.combo_phase)
        legend.addItem(self.combo_phase, "Phase")
        self.combo_fit_btn = QPushButton("Fit axes")
        self.combo_fit_btn.setToolTip(
            "Fit frequency, gain and phase to the data.\n"
            "Scroll or drag on the left / right axis to zoom or move gain / phase only;\n"
            "in the plot, the frequency axis.")
        self.combo_fit_btn.clicked.connect(self._fit_combo)

        # hover readout
        self.cursor_label = QLabel(" ")
        self.cursor_label.setStyleSheet("font-family: Consolas, monospace; color: #555;")
        for p in (self.gain_plot, self.phase_plot, self.combo_plot):
            p.scene().sigMouseMoved.connect(lambda pos, p=p: self._on_mouse(p, pos))

        # reference traces: 4 slots above the plots, drawn in both layouts
        self.refs = RefPanel([self.gain_plot, self.combo_plot],
                             [self.phase_plot, self.combo_vb2], lambda: list(self.results))

        right = QVBoxLayout()
        right.addWidget(self.refs)
        right.addWidget(self.gain_plot, 1)
        right.addWidget(self.phase_plot, 1)
        right.addWidget(self.combo_plot, 2)
        below = QHBoxLayout()
        below.addWidget(self.cursor_label, 1)
        below.addWidget(self.combo_fit_btn)
        right.addLayout(below)
        self.layout_choice.currentIndexChanged.connect(self._apply_layout)
        self._apply_layout()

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
            record_length=10000, periods=20, settle=0.02, settle_periods=5,
        )

    def start_sweep(self):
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
        self._prev_phase = None
        for c in (self.gain_curve, self.phase_curve, self.combo_gain, self.combo_phase):
            c.setData([], [])
        for ax in (self.gain_axis, self.phase_axis, self.combo_axis):
            ax.extra = [cfg.fstart, cfg.fstop]
        self.gain_plot.setXRange(np.log10(cfg.fstart), np.log10(cfg.fstop), padding=0.02)
        self.combo_plot.setXRange(np.log10(cfg.fstart), np.log10(cfg.fstop), padding=0.02)
        self.combo_vb.enableAutoRange(y=True)
        self.combo_vb2.enableAutoRange(y=True)
        self.progress.setRange(0, len(cfg.freqs))
        self.progress.setValue(0)
        self.readout.setText("")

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
            self.status.setText("Stopping after this point…")

    def save_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Bode data", "bode.csv", "CSV (*.csv)")
        if path:
            bode_hs3.save_csv(self.results, path)
            self.status.setText(f"Saved {path}")

    # ---- worker callbacks ----
    def _on_point(self, r):
        # unwrap phase on the fly so it doesn't jump at ±180°
        p = r["phase_deg"]
        if self._prev_phase is not None:
            p -= 360 * round((p - self._prev_phase) / 360)
        r["phase_deg"] = self._prev_phase = p
        self.results.append(r)
        f = [x["freq_hz"] for x in self.results]
        g = [x["gain_db"] for x in self.results]
        ph = [x["phase_deg"] for x in self.results]
        self.gain_curve.setData(f, g)
        self.phase_curve.setData(f, ph)
        self.combo_gain.setData(f, g)
        self.combo_phase.setData(f, ph)
        self.readout.setText(
            f"f     {fmt_freq(r['freq_hz'])}\n"
            f"gain  {r['gain_db']:+.3f} dB\n"
            f"phase {r['phase_deg']:+.2f}°\n"
            f"Vin   {r['vin_pk']:.3f} V pk\n"
            f"Vout  {r['vout_pk']:.4f} V pk\n"
            f"range {r['range_ch1']:g} / {r['range_ch2']:g} V")

    def _on_failed(self, msg):
        self.status.setText("Error")
        QMessageBox.critical(self, "Sweep failed", msg)

    def _on_finished(self):
        if self._holding_guard:                 # device is closed by now
            self.guard.release(self.OWNER)
            self._holding_guard = False
        self._set_running(False)
        self.save_btn.setEnabled(bool(self.results))

    # ---- layout ----
    def _apply_layout(self, *_):
        one = self.layout_choice.currentText() == LAYOUT_ONE
        self.combo_plot.setVisible(one)
        self.combo_fit_btn.setVisible(one)
        self.gain_plot.setVisible(not one)
        self.phase_plot.setVisible(not one)
        if one:                                    # same frequency span as the other view
            self.combo_plot.setXRange(*self.gain_plot.getViewBox().viewRange()[0], padding=0)

    def _sync_combo_vb2(self):
        self.combo_vb2.setGeometry(self.combo_vb.sceneBoundingRect())
        self.combo_vb2.linkedViewChanged(self.combo_vb, self.combo_vb2.XAxis)

    def _fit_combo(self):
        self.combo_vb.enableAutoRange()
        self.combo_vb2.enableAutoRange()

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.fstart, self.fstop, self.points, self.spacing, self.amplitude,
                  self.resolution, self.simulate):     # (the plot layout stays changeable)
            w.setEnabled(not running)

    def _on_mouse(self, plot, pos):
        vb = plot.getPlotItem().vb
        if not plot.sceneBoundingRect().contains(pos) or not self.results:
            return
        x = 10 ** vb.mapSceneToView(pos).x()
        r = min(self.results, key=lambda r: abs(np.log10(r["freq_hz"]) - np.log10(x)))
        self.cursor_label.setText(
            f"Nearest point:  {fmt_freq(r['freq_hz'])}   "
            f"{r['gain_db']:+.3f} dB   {r['phase_deg']:+.2f}°")

    def shutdown(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(10000)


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
        tabs.addTab(self.scope, "Oscilloscope")
        tabs.addTab(self.bode, "Bode plot")
        tabs.addTab(self.thd, "THD")
        tabs.addTab(self.dist, "Distortion")
        tabs.setCurrentWidget(self.bode)
        # leaving a tab that streams continuously stops it and releases the device
        tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs = tabs
        self.setCentralWidget(tabs)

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

    def _busy(self):
        return (self.scope.is_running() or self.thd.is_running() or self.dist.is_running()
                or (self.bode.worker is not None and self.bode.worker.isRunning()))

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
        if not self._offer_save("Close " + app_info.NAME):
            e.ignore()
            return
        self.scope.shutdown()
        self.bode.shutdown()
        self.thd.shutdown()
        self.dist.shutdown()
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
