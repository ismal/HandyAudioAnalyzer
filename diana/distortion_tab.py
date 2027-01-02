"""
DistortionTab: DiAna-style averaging harmonic distortion analyzer for the HS3.

    DistortionTab(busy=None)   busy: object with try_acquire(owner) -> bool, release(owner)
    .shutdown()                stop and release the device (call on window close)
    .stop_measurement()        stop a running measurement (e.g. on tab switch)
    .is_running()
"""

import math
import os
import re
import threading
import time
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox,
    QVBoxLayout, QWidget,
)

from . import config
from . import engine as E
from .runner import NO_CAPTURE, Aborted, AnaSettings, Runner, export_csv

try:
    from hs3_common import driver_error as _driver_error, probe_factors as _probe_factors
except ImportError:                     # diana used on its own
    def _driver_error(e):
        return None

    def _probe_factors():
        return (1.0, 1.0)
from .scope import GENERATOR_STUCK, FakeScope, HS3Scope

try:                                    # light / dark theme of the main program
    from theme import fit_column as _fit_column, saved_status as _saved_status, \
        set_role as _set_role
except ImportError:                     # diana used on its own
    def _fit_column(scroll, width=300):
        scroll.setFixedWidth(width + 20)

    def _set_role(button, role):
        pass

    def _saved_status(label, path):
        label.setText(f"Saved {path}")

try:
    from settings_store import default_folder as _default_folder
except ImportError:
    def _default_folder():
        return os.getcwd()

OWNER = "Distortion"
_SI = {"": 1, "k": 1e3, "K": 1e3, "M": 1e6}


def parse_freq(text):
    m = re.fullmatch(r"\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*([kKM]?)\s*(?:[hH][zZ])?\s*", text)
    if not m:
        raise ValueError(f"Can't read frequency '{text}'. Use e.g. 1000, 1k, 20k.")
    v = float(m.group(1)) * _SI[m.group(2)]
    if not math.isfinite(v):                 # e.g. 1e999 -> not a frequency (review AMP7-8)
        raise ValueError(f"Can't read frequency '{text}': not a finite number.")
    return v


def fmt_hz(f):
    if f is None or not math.isfinite(f):
        return "–"
    if f >= 1e6:
        return f"{f / 1e6:.6g} MHz"
    if f >= 1e3:
        return f"{f / 1e3:.7g} kHz"
    return f"{f:.6g} Hz"


# --------------------------------------------------------------------------- #
class DianaWorker(QThread):
    update = Signal(object)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, settings, simulate, sim_device=None):
        super().__init__()
        self.settings = settings
        self.simulate = simulate
        self.sim_device = sim_device
        self._lock = threading.Lock()
        self._pending = None
        self._reset = False
        self._stop = False

    def set_settings(self, s):
        with self._lock:
            self._pending = s

    def request_reset(self):
        with self._lock:
            self._reset = True

    def stop(self):
        self._stop = True

    def _take_pending(self):
        """Settings changed by the GUI while the run is in its setup (review AMP7-4)."""
        with self._lock:
            p, self._pending = self._pending, None
            return p

    def _peek_pending(self):
        """The settings still pending, left pending (review AMP10-5)."""
        with self._lock:
            return self._pending

    def _fetch_flag(self, scope):
        """The poll scope.fetch() calls while a capture is in flight: True on Stop. Settings
        still pending that lower the generator amplitude, or switch the generator off, reach
        the generator at once, not after the record (2.7 s at 5 Hz; review AMP10-5). They
        stay pending: the run applies them in full once the capture is in, and leaves that
        capture out."""
        lower = getattr(scope, "lower_drive", None)

        def flag():
            if self._stop:
                return True
            if lower is not None:
                with self._lock:
                    p = self._pending
                if p is not None:
                    lower(p.gen_amp, p.gen_on)
            return False
        return flag

    def run(self):
        scope = None
        try:
            scope = FakeScope(device=self.sim_device) if self.simulate else HS3Scope()
            self.status.emit("Opening instrument…")
            name = scope.open()
            if self._stop:                             # Stop all while opening (review AMP7-5)
                self.status.emit("Stopped")
                return
            run = Runner(scope)
            run.overlap = True                          # the next capture runs during process()
            run.stop_flag = lambda: self._stop         # Stop also interrupts auto range
            run.get_pending = self._take_pending       # limit / settings changes in setup
            fetch_flag = run.fetch_flag = self._fetch_flag(scope)   # ... during a capture
            run.peek_pending = self._peek_pending       # ... and caps the setup (AMP10-5)
            run.progress = lambda text: self.status.emit(f"{name}: {text}")
            self.status.emit(f"{name}: setting up (auto range)…")
            if self._stop:
                self.status.emit("Stopped")
                return
            run.begin(self.settings)                    # reference mode: device gain too
            if self._stop:
                self.status.emit("Stopped")
                return
            self.status.emit(f"{name}: measuring")
            scope.start()
            last = 0.0
            waiting = ""                                # status shown while nothing is used
            while not self._stop:
                fr = scope.fetch(fetch_flag)
                if fr is None:
                    break
                with self._lock:
                    pend, self._pending = self._pending, None
                    rst, self._reset = self._reset, False
                if pend is None and getattr(scope, "drive_lowered", False):
                    # the generator was lowered during a capture (AMP10-5) and not set up
                    # since: configure the run's settings again before a capture is used
                    pend = run.s
                if run.setup_pending():
                    # nothing in flight: raise the range after clipping, measure the device
                    # gain again. The capture just fetched was taken before: left out. A
                    # settings change or Reset that came in meanwhile is kept for the next turn
                    if pend is not None or rst:
                        with self._lock:
                            if self._pending is None:
                                self._pending = pend
                            self._reset = self._reset or rst
                    msg = run.pending_setup()
                    if msg:
                        self.status.emit(f"{name}: {msg}")
                    scope.start()
                    continue
                if pend is not None or rst:
                    # nothing is in flight here, so the scope can be reconfigured safely
                    if pend is not None:
                        msg = run.update_settings(pend)
                        if msg:
                            self.status.emit(f"{name}: {msg}")
                    if rst:
                        run.reset()
                    scope.start()
                    continue
                scope.start()                 # next capture in flight while we analyse
                run.process(fr)
                now = time.time()
                if now - last > 0.1 or run.done():
                    r = run.results()
                    if r is not None:
                        self.update.emit(r)
                    # every capture left out: say why, or 'measuring' stood for ever with
                    # the clip / skip hint kept inside the runner (review DPF3-4)
                    msg = run.waiting_text() if r is None else ""
                    if msg != waiting:
                        self.status.emit(f"{name}: {msg or 'measuring'}")
                        waiting = msg
                    last = now
                if run.done():
                    self.status.emit(f"{name}: done ({run.acc.n} captures)")
                    break
            else:
                self.status.emit("Stopped")
            r = run.results()
            if r is not None:
                self.update.emit(r)
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(_driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if scope is not None and scope.close() is False:
                self.status.emit(f"⚠ {GENERATOR_STUCK}")            # (review R24-10)


# --------------------------------------------------------------------------- #
class DistortionTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.setup = None           # the Amplifier tab (load, limits), set by the main window
        self.busy = busy
        self.worker = None
        self.latest = None
        self._dirty = False
        self._stale = False         # the display was cleared as a previous run (settings changed)
        self._holding = False

        # ---- source ----
        self.gen_on = QCheckBox("Use the HS3 generator")
        self.gen_on.setChecked(True)
        self.freq = QLineEdit("1k")
        self.freq.setToolTip("Test frequency: 1000, 1k, 20k …\nWith 'lock to sample clock' the "
                             "nearest frequency with a whole number of periods is used.\n"
                             "With an external source: type its frequency here, the sample rate\n"
                             "follows this box.")
        self.amp = QDoubleSpinBox()
        self.amp.setRange(0.01, 12.0)
        self.amp.setDecimals(3)
        self.amp.setValue(1.0)
        self.amp.setSuffix(" V pk")
        self.coherent = QCheckBox("Lock to sample clock (coherent)")
        self.coherent.setChecked(True)
        self.coherent.setToolTip("The HS3 generator and sampling share one clock: a frequency\n"
                                 "with exactly M periods per record is analysed with a plain FFT.")
        src = QFormLayout()
        src.addRow(self.gen_on)
        src.addRow("Frequency", self.freq)
        src.addRow("Amplitude", self.amp)
        src.addRow(self.coherent)
        src_box = QGroupBox("Signal source")
        src_box.setLayout(src)

        # ---- input ----
        self.channel = QComboBox()
        self.channel.addItems(["CH1", "CH2"])
        self.reference = QCheckBox("Reference mode (other channel = device input)")
        self.reference.setToolTip("Two-channel mode: the other channel measures the device's\n"
                                  "input, so the generator's own distortion is cancelled.")
        self.measure_gains = QCheckBox("Measure device gain at the harmonics")
        self.measure_gains.setChecked(True)
        self.measure_gains.setToolTip(
            "Reference mode: before averaging, the generator is stepped to f, 2f … Kf (at a\n"
            "quarter of the amplitude) and the device's gain and phase are measured at each\n"
            "harmonic. The input's harmonics are then removed with the device's real response.\n"
            "Off: a flat gain with a pure delay is assumed, which shows false harmonics when\n"
            "the response is not flat there (coupling capacitors, output transformers, HF\n"
            "roll-off). Takes a few seconds; the status line shows the progress.")
        self.polarity = QComboBox()
        self.polarity.addItems(["auto", "normal", "inverting"])
        self.polarity.setToolTip("Used without the measured gain (with it, the polarity is\n"
                                 "part of the measured gain).")
        self.range = QComboBox()
        self._probe_k = tuple(_probe_factors())
        self._fill_ranges()
        self.range.setToolTip("Input range in volts at the probe tip: the HS3's ranges × the probe\n"
                              "factor of the Amplifier tab (CH1 / CH2 when they differ).\n"
                              "Auto: smallest range with the peak below 60 % of full scale;\n"
                              "raised when captures clip.")
        inp = QFormLayout()
        inp.addRow("Channel", self.channel)
        inp.addRow(self.reference)
        inp.addRow(self.measure_gains)
        inp.addRow("Polarity", self.polarity)
        inp.addRow("Range", self.range)
        inp_box = QGroupBox("Input")
        inp_box.setLayout(inp)

        # ---- analysis ----
        self.K = QSpinBox()
        self.K.setRange(2, 100)
        self.K.setValue(config.DEFAULT_HARMONICS)
        self.captures = QSpinBox()
        self.captures.setRange(0, 100000)
        self.captures.setValue(0)
        self.captures.setSpecialValueText("until Stop")
        self.N = QComboBox()
        self.N.addItems([str(n) for n in config.RECORD_LENGTHS])
        self.N.setCurrentText(str(config.DEFAULT_RECORD_LENGTH))
        self.band = QLineEdit("")
        self.band.setPlaceholderText("none (e.g. 20k)")
        self.res = QComboBox()
        self.res.addItems(["Auto", "16 bit", "14 bit", "12 bit"])
        self.res.setToolTip(
            "Auto: 16 bit when its sample rate (max 195.3 kSa/s) covers all K harmonics,\n"
            "otherwise 14 bit, then 12 bit. 16 bit has the lowest noise; 12 bit the highest\n"
            "sample rate. A fixed resolution uses the slowest rate that covers the\n"
            "harmonics; harmonics above half its maximum rate are reported as unavailable.")
        self.res_used = QLabel("")
        self.res_used.setStyleSheet("color: #666666;")
        self.simulate = QCheckBox("Simulate (no hardware)")
        ana = QFormLayout()
        ana.addRow("Harmonics K", self.K)
        ana.addRow("Captures", self.captures)
        ana.addRow("Record length", self.N)
        ana.addRow("Resolution", self.res)
        ana.addRow("", self.res_used)
        ana.addRow("THD+N band", self.band)
        ana.addRow(self.simulate)
        ana_box = QGroupBox("Analysis")
        ana_box.setLayout(ana)

        self.start_btn = QPushButton("Start")
        _set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        _set_role(self.stop_btn, "stop")
        self.reset_btn = QPushButton("Reset")
        self.save_btn = QPushButton("Export CSV…")
        self.stop_btn.setEnabled(False)
        self.reset_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop_measurement)
        self.reset_btn.clicked.connect(self._reset)
        self.save_btn.clicked.connect(self.export)

        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        # result tiles across the top (as on the THD tab) and a details line below them
        self.tiles = {}
        self.tile_titles = {}
        self.tiles_row = QHBoxLayout()
        self.tiles_row.setSpacing(6)
        self.tile_frames = {}
        for key, title in (("thd", "THD"), ("thdn", "THD+N"), ("noise", "Noise"),
                           ("f0", "Fundamental"), ("largest", "Largest harmonics"),
                           ("gain", "Gain (reference mode)")):
            fr = self._make_tile(key, title)
            self.tile_frames[key] = fr
            self.tiles_row.addWidget(fr, 2 if key == "largest" else 1)
        self.tile_frames["gain"].setVisible(False)
        self.details = QLabel(" ")
        self.details.setWordWrap(True)
        self.details.setStyleSheet("color: #666666;")
        self.hints = QLabel("")
        self.hints.setWordWrap(True)
        self.hints.setStyleSheet("color: #b35900;")
        self.hints.setVisible(False)            # no empty line under the plot

        left = QVBoxLayout()
        for w in (src_box, inp_box, ana_box):
            left.addWidget(w)
        b1 = QHBoxLayout()
        for b in (self.start_btn, self.stop_btn, self.reset_btn):
            b1.addWidget(b)
        left.addLayout(b1)
        left.addWidget(self.save_btn)
        left.addWidget(self.status)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        # scrolled as on the other tabs: alone it asked for a window 773 px high, and on a
        # smaller screen its fields were squeezed until they could not be read (SH22-3)
        left_w = QScrollArea()
        left_w.setWidget(inner)
        left_w.setWidgetResizable(True)
        left_w.setFrameShape(QFrame.NoFrame)
        _fit_column(left_w)

        # ---- plots ----
        self.hplot = pg.PlotWidget()
        self.hplot.setLabel("left", "Level (dB re fundamental)")
        self.hplot.setLabel("bottom", "Harmonic")
        self.hplot.showGrid(x=False, y=True, alpha=0.3)
        self.hplot.getAxis("left").enableAutoSIPrefix(False)
        self.hplot.getAxis("left").setWidth(70)
        self.hplot.setMouseEnabled(x=False, y=True)
        leg = self.hplot.addLegend(offset=(-10, 10))
        self.bar_out = pg.BarGraphItem(x=[], height=[], width=0.8, brush=None,
                                       pen=pg.mkPen("#666", width=1.5))
        self.bar_found = pg.BarGraphItem(x=[], height=[], width=0.6, brush="#1f77b4", pen=None)
        self.bar_lim = pg.BarGraphItem(x=[], height=[], width=0.6, brush="#d5dde6",
                                       pen=pg.mkPen("#aab4c0"))
        # a ScatterPlotItem is not followed by the theme hooks: recoloured in _theme_items()
        self.noise_marks = pg.ScatterPlotItem(symbol="_", size=18, brush=None)
        self._theme_items()
        for it in (self.bar_out, self.bar_lim, self.bar_found, self.noise_marks):
            self.hplot.addItem(it)
        leg.addItem(self.bar_found, "found")
        leg.addItem(self.bar_lim, "not found (upper limit)")
        leg.addItem(self.noise_marks, "noise of the average")
        leg.addItem(self.bar_out, "output (reference mode)")

        self.rplot = pg.PlotWidget()
        self.rplot.setLabel("left", "Residual", units="V")
        self.rplot.setLabel("bottom", "Phase of the fundamental (°)")
        self.rplot.getAxis("left").enableAutoSIPrefix(False)
        self.rplot.getAxis("left").setWidth(70)
        self.rplot.showGrid(x=True, y=True, alpha=0.3)
        self.rplot.setXRange(0, 360, padding=0.01)
        self.cos_curve = self.rplot.plot(pen=pg.mkPen("#999", width=1.5, style=Qt.DashLine))
        self.res_curve = self.rplot.plot(pen=pg.mkPen("#1f77b4", width=2))

        right = QVBoxLayout()
        right.addLayout(self.tiles_row)
        right.addWidget(self.details)
        right.addWidget(self.hplot, 3)
        right.addWidget(self.rplot, 2)
        right.addWidget(self.hints)

        lay = QHBoxLayout(self)
        lay.addWidget(left_w)
        lay.addLayout(right, 1)

        # live settings changes while running
        for w in (self.freq, self.band):
            w.editingFinished.connect(self._settings_changed)
        for w in (self.amp, self.K, self.captures):
            # typing "500" must not send 5, then 50, to a running worker: 5 captures may
            # already be done and end the run (review AMP8-5); arrows and the generator
            # limit's setMaximum still apply at once
            w.setKeyboardTracking(False)
            w.valueChanged.connect(self._settings_changed)
        for w in (self.channel, self.polarity, self.range, self.N, self.res):
            w.currentIndexChanged.connect(self._settings_changed)
        for w in (self.gen_on, self.coherent, self.reference, self.measure_gains):
            w.toggled.connect(self._settings_changed)
        self.reference.toggled.connect(self._ref_toggled)
        self.measure_gains.toggled.connect(self._ref_toggled)
        self.simulate.toggled.connect(self._fill_ranges)     # the simulator has no probes
        self._ref_toggled()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._redraw)
        self.timer.start(125)

    # ---- settings ---------------------------------------------------------- #
    def read_settings(self):
        f = parse_freq(self.freq.text())
        if not 1.0 <= f <= config.GEN_FREQ_MAX:
            raise ValueError("Frequency must be between 1 Hz and 2 MHz.")
        bt = self.band.text().strip()
        if bt:
            try:
                band = parse_freq(bt)
            except ValueError as e:
                raise ValueError(f"THD+N band: {e}") from None
            if not math.isfinite(band) or band <= 0:
                raise ValueError("THD+N band must be a finite frequency above 0 Hz.")
        else:
            band = None
        rng = self.range.currentData()          # None = Auto, else the HS3 range
        return AnaSettings(
            channel=self.channel.currentIndex(), reference=self.reference.isChecked(),
            polarity=self.polarity.currentText(), K=self.K.value(),
            measure_gains=self.measure_gains.isChecked(),
            captures=self.captures.value(), band=band, auto_range=rng is None,
            range_v=2.0 if rng is None else float(rng),
            N=int(self.N.currentText()),
            res_choice=0 if self.res.currentIndex() == 0 else int(self.res.currentText().split()[0]),
            gen_on=self.gen_on.isChecked(), gen_freq=f,
            gen_amp=self.amp.value(), coherent=self.coherent.isChecked())

    def _fill_ranges(self, *_):
        """Range list in V at the tip: the HS3's ranges × the probe factors (review DPF-1);
        the item data is the HS3 range, so the choice survives a factor change."""
        sim = getattr(self, "simulate", None)           # built after the range list
        k = (1.0, 1.0) if sim is not None and sim.isChecked() else self._probe_k
        idx = max(self.range.currentIndex(), 0)
        self.range.blockSignals(True)
        self.range.clear()
        self.range.addItem("Auto", None)
        for r in config.RANGES_V:
            a, b = r * k[0], r * k[1]
            self.range.addItem(f"±{a:g} V" if abs(a / b - 1) < 1e-9 else
                               f"±{a:g} / {b:g} V", r)
        self.range.setCurrentIndex(min(idx, self.range.count() - 1))
        self.range.blockSignals(False)

    def set_probe_factors(self, k):
        """Amplifier tab: probe / divider factor per channel (CH1, CH2). Relabels the range
        list; the driver reads the factors itself when it configures the HS3."""
        k = tuple(float(x) for x in k)
        if k != self._probe_k:
            self._probe_k = k
            self._fill_ranges()

    def showEvent(self, e):
        self.set_probe_factors(_probe_factors())        # also without the main window's hook
        super().showEvent(e)

    def _ref_toggled(self, *_):
        on = self.reference.isChecked()
        self.measure_gains.setEnabled(on)
        # also with "Measure device gain": the polarity is used when the gain can't be
        # measured (generator off, or the gain step failed)
        self.polarity.setEnabled(on)

    @staticmethod
    def _display_key(s):
        """The settings that determine what the tiles and plots show: a change in any of
        them makes the result on screen stale (review XS6-4)."""
        return (s.channel, s.reference, s.polarity, s.K, s.N, s.band,
                s.auto_range, s.range_v, s.res_choice, s.gen_on, s.gen_freq, s.gen_amp,
                s.coherent, s.measure_gains)

    def update_from_setup(self):
        """Amplifier tab changed: the power readout and the power / THD limit warnings of
        the result on screen depend on load, max. output power and max. THD, so redraw
        them (review XS6-4). A display already cleared as a previous run stays cleared."""
        if self.is_running() or self.latest is None or self._stale:
            return
        self._dirty = True
        self._redraw()

    def _mark_stale(self):
        """Clear the result on screen when its settings differ from the widgets, naming
        the previous run (review SEQ4-8, XS6-4, AMP7-6). Returns True when cleared."""
        if self.latest is None:
            return False
        s = self.latest["settings"]
        try:
            changed = self._display_key(self.read_settings()) != self._display_key(s)
        except ValueError:
            changed = True                      # invalid text: don't show the old result as this
        if not changed:
            return False
        # the tiles and plots still show the previous run: clear them and say which
        # channel it was, so they are not read as these settings'
        prev = f"CH{s.channel + 1}" + (" · reference mode" if s.reference else "")
        self._stale = True
        self.save_btn.setEnabled(False)         # not of these settings (DS22-3, DS23-6)
        self._clear_display(self.reference.isChecked())
        self.details.setText(f"previous run: {prev} (settings changed)")
        return True

    def _settings_changed(self, *_):
        if self.is_running():
            try:
                s = self.read_settings()
            except ValueError as e:
                self.status.setText(str(e))
                # invalid Frequency / band text must not hold back a lowered generator limit
                # or the generator switch: send the last valid settings with the current
                # (capped) amplitude and on/off state (review AMP8-6)
                s = getattr(self, "_sent", None)
                if s is None or (s.gen_amp == self.amp.value()
                                 and s.gen_on == self.gen_on.isChecked()):
                    return
                s = replace(s, gen_amp=self.amp.value(), gen_on=self.gen_on.isChecked())
            self._sent = s
            self.worker.set_settings(s)
        elif self.latest is not None:
            self._mark_stale()

    # ---- run control ---------------------------------------------------------- #
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        try:
            s = self.read_settings()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        sim = self.simulate.isChecked()
        if not sim and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = (f"The HS3 is in use by the {getattr(self.busy, 'owner', None) or 'another tab'}. "
                       "Stop it there first.")
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.latest = None
        self._stale = False
        self._clear_display(s.reference)
        self._sent = s                          # last valid settings given to the worker
        # keep the previous worker alive: its signals still queued then carry it as sender()
        # and are dropped (review AMP9-7, as BOD8-3)
        self._old_worker = self.worker
        self.worker = DianaWorker(s, sim)
        self.worker.update.connect(self._on_update)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def stop_measurement(self):
        if self.is_running():
            self.worker.stop()
            self.status.setText("Stopping…")

    def _reset(self):
        if self.is_running():
            self.worker.request_reset()

    def shutdown(self):
        """Stop and release the HS3; False while the worker still runs (a window closed then
        would take a running thread with it; R23-13)."""
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            if not self.worker.wait(10000):
                return False        # still holds the HS3: don't hand the guard out
        self._release()
        return True

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _stale_sender(self):
        """A signal from a worker that is no longer self.worker: the previous run's
        `finished`, still queued when Start made a new worker, released the new run's HS3
        guard (review AMP9-7, the BOD8-3 pattern). A direct call (no sender) counts."""
        w = self.sender()
        return w is not None and w is not self.worker

    def _on_status(self, text):
        if self._stale_sender():
            return
        self.status.setText(text)
        # after a changed setting no capture is usable: what is shown, and exported, is still
        # of the old settings (review DS22-3)
        if NO_CAPTURE in text and self.latest is not None and not self._stale:
            self._mark_stale()

    def _on_finished(self):
        if self._stale_sender():
            return
        self._set_running(False)
        self._release()
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        # settings changed while running, then Stop before a result with them came in:
        # the result on screen is from the old settings (review AMP7-6)
        if self.latest is not None and not self._stale:
            self._mark_stale()

    def _on_failed(self, msg):
        if self._stale_sender():
            return
        self.status.setText("Error")
        QMessageBox.critical(self, "Distortion analyzer", msg)

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.reset_btn.setEnabled(running)
        self.simulate.setEnabled(not running)
        self.save_btn.setEnabled(self.latest is not None and not self._stale)

    def _on_update(self, r):
        if self._stale_sender():
            return
        self.latest = r
        self._latest_sim = bool(getattr(self.worker, "simulate", False))
        self._stale = False
        self._dirty = True
        self.save_btn.setEnabled(True)

    def export(self):
        if not self.latest:                     # nothing measured yet (button disabled too)
            self.save_btn.setEnabled(False)
            return
        folder = getattr(self, "_export_dir", None) or _default_folder()
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            folder = os.path.expanduser("~")
        path, _ = QFileDialog.getSaveFileName(self, "Export distortion analysis",
                                              os.path.join(folder, "distortion.csv"),
                                              "CSV (*.csv)")
        if not path:
            return
        self._export_dir = os.path.dirname(path)
        try:
            try:
                from dut_info import dut_rows       # part of the main program
            except ImportError:                     # diana on its own
                def dut_rows(_, simulated=False):
                    return [["# Simulated", "yes"]] if simulated else []
            export_csv(self.latest, path, dut_rows(self.setup, self._latest_sim))   # DS26-3
            _saved_status(self.status, path)
        except PermissionError:
            QMessageBox.warning(self, "Export failed",
                                f"Could not write\n{path}\n\nThe file is probably open in another "
                                "program (e.g. Excel), or the folder is read-only. Close it and "
                                "export again, or choose another name.")
        except Exception as e:
            QMessageBox.warning(self, "Export failed", f"{type(e).__name__}: {e}")

    # ---- display ------------------------------------------------------------- #
    NOISE_COLOR = "#d62728"             # light-theme colour; the dark theme maps it (review C6)

    def _theme_items(self):
        self.noise_marks.setPen(pg.mkPen(self.NOISE_COLOR, width=2))
        if hasattr(self, "hplot"):
            leg = self.hplot.plotItem.legend
            if leg is not None:
                leg.update()

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "noise_marks"):
            self._theme_items()
        super().changeEvent(e)

    def _make_tile(self, key, title):
        f = QFrame()
        f.setFrameShape(QFrame.StyledPanel)
        f.setStyleSheet("QFrame { background: #f6f8fa; border: 1px solid #d0d7de; "
                        "border-radius: 4px; } QLabel { border: none; }")
        v = QVBoxLayout(f)
        v.setContentsMargins(8, 4, 8, 4)
        v.setSpacing(0)
        t = QLabel(title)
        t.setStyleSheet("color: #555; font-size: 11px;")
        t.setWordWrap(True)
        self.tile_titles[key] = t
        val = QLabel("–")
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        val.setFont(font)
        sub = QLabel(" ")
        sub.setStyleSheet("color: #333; font-size: 11px;")
        sub.setWordWrap(True)
        for w in (t, val, sub):
            v.addWidget(w)
        v.addStretch()
        self.tiles[key] = (val, sub)
        return f

    TITLES = {False: {"thd": "THD", "thdn": "THD+N", "noise": "Noise", "f0": "Fundamental",
                      "largest": "Largest harmonics"},
              # reference mode: the THD and harmonics are the device's own (output minus gain x
              # input); THD+N and noise are those of the whole output signal, source included
              True: {"thd": "Device THD (output − gain × input)",
                     "thdn": "THD+N at the output (total)",
                     "noise": "Noise at the output (total)", "f0": "Fundamental (output)",
                     "largest": "Device harmonics"}}

    def _set_titles(self, ref):
        for key, title in self.TITLES[bool(ref)].items():
            if self.tile_titles[key].text() != title:
                self.tile_titles[key].setText(title)

    def _set_tile(self, key, value, sub=" "):
        val, s = self.tiles[key]
        val.setText(value)
        s.setText(sub)

    def _clear_display(self, ref=False):
        """Empty tiles and plots for a new run: _redraw waits for the first result, so the
        previous run's numbers stayed on screen as if measured now (review DPF3-4)."""
        self._dirty = False
        for key in self.tiles:
            self._set_tile(key, "–")
        self._set_titles(ref)
        self.tile_frames["gain"].setVisible(bool(ref))
        for item in (self.bar_found, self.bar_lim, self.bar_out):
            item.setOpts(x=[], y0=[], height=[])
        self.noise_marks.setData([], [])
        self.res_curve.setData([], [])
        self.cos_curve.setData([], [])
        self.res_used.setText("")
        self.details.setText(" ")
        self.hints.setText("")
        self.hints.setVisible(False)

    def _redraw(self):
        if not self._dirty or self.latest is None:
            return
        self._dirty = False
        r = self.latest
        ref = r["settings"].reference
        h = r["harmonics"][1:]
        ks = np.array([x["k"] for x in h], float)
        lvl = np.array([x["level_db"] for x in h])
        found = np.array([x["found"] for x in h])
        noise = np.array([x["noise_db"] for x in h])
        lim = np.array([x["limit_db"] for x in h])
        shown = np.where(found, lvl, np.where(np.isfinite(lim), lim, lvl))
        out = np.array([x["level_db"] for x in r["output"]["harmonics"][1:]]) if ref else None
        vals = [v for v in np.concatenate([shown, noise[np.isfinite(noise)]] +
                                          ([out] if ref else [])) if v > config.FLOOR_DB]
        floor = (math.floor((min(vals) if vals else -150) / 10) - 1) * 10
        floor = max(floor, -200)

        def bars(item, x, top):
            item.setOpts(x=x, y0=np.full(len(x), floor), height=np.maximum(top - floor, 0))
        bars(self.bar_found, ks[found], lvl[found])
        bars(self.bar_lim, ks[~found], shown[~found])
        if ref:
            bars(self.bar_out, ks[:len(out)], out)
        else:
            self.bar_out.setOpts(x=[], y0=[], height=[])
        ok = np.isfinite(noise)
        self.noise_marks.setData(ks[ok], noise[ok])
        self.hplot.setXRange(1.4, (ks.max() if len(ks) else 3) + 0.6, padding=0)
        self.hplot.setYRange(floor, 5, padding=0)

        single = r["output"] if ref else r
        res = single["residual"]
        FB = len(res)
        ph = (np.arange(FB) + 0.5) * 360 / FB
        good = np.isfinite(res)
        self.res_curve.setData(ph[good], res[good])
        pk = float(np.nanmax(np.abs(res))) if good.any() else 0.0
        self.cos_curve.setData(ph, pk * np.cos(np.radians(ph)))

        hw = r["hw"]
        self.res_used.setText(f"Used: {hw['res']} bit, {hw['fs'] / 1e3:.4g} kSa/s")
        self._set_titles(ref)
        tested = r["n"] >= 2
        if not tested:
            # one capture: the noise is unknown, so no harmonic can be tested (review B14)
            self._set_tile("thd", "unknown", f"1 capture: harmonics + noise ≈ "
                                             f"{E.fmt_db(r['thd_db'])}; needs ≥ 2 captures")
        else:
            thd = E.fmt_db(r["thd_db"], r["thd_is_limit"])
            thd_pct = f"{'< ' if r['thd_is_limit'] else ''}{100 * r['thd']:.4g} %"
            if ref:
                thd_pct += " · device only"
            self._set_tile("thd", thd, thd_pct)
        if single.get("thdn_band") is not None:
            band = f"in band: {E.fmt_db(E.limit_db(single['thdn_band']))}"
        elif single.get("band_ignored"):
            band = "band ignored (< H2)"
        else:
            band = "full bandwidth"
        if ref:
            band += " · incl. source"
        self._set_tile("thdn", E.fmt_db(single["thdn_db"]), band)
        self._set_tile("noise", E.fmt_db(single["noise_db"]),
                       "re fundamental" + (" · incl. source" if ref else ""))
        std = f"± {r['freq_std']:.2g} Hz" if math.isfinite(r["freq_std"]) else "± –"
        power = f" · {self.setup.power_text(single['fund_vrms'])}" if self.setup else ""
        self._set_tile("f0", fmt_hz(r["freq"]), f"{std} · {single['fund_vrms']:.5f} V rms{power}")
        top = sorted((x for x in h if x["found"]), key=lambda x: -x["level_db"])[:6]
        if not tested:
            self._set_tile("largest", "not tested", "needs ≥ 2 captures")
        elif top:
            self._set_tile("largest", f"H{top[0]['k']} {top[0]['level_db']:.1f} dB",
                           ", ".join(f"H{x['k']} {x['level_db']:.1f}" for x in top[1:]) or " ")
        else:
            self._set_tile("largest", "none found", " ")
        self.tile_frames["gain"].setVisible(bool(ref))
        if ref:
            pol = "inverting" if r["polarity"] == -1 else "normal"
            basis = "gain measured at the harmonics" if r["basis"] == "measured" else r["basis"]
            self._set_tile("gain", f"{r['gain_db']:+.3f} dB",
                           f"{r['gain']:.5f} · {r['phase_deg']:+.2f}° · {pol} ({basis})")
        self.details.setText(
            f"CH{r['settings'].channel + 1}  ·  "
            f"Captures: {r['n']} used, {r['dropped']} dropped, {r['skipped_n']} skipped, "
            f"{r['clipped_n']} clipped, {r['restarts']} restarts  ·  path {r['path']}  ·  "
            f"{hw['fs']:.6g} S/s, {hw['res']} bit  ·  record {hw['N']} samples  ·  "
            f"ranges {hw['ranges'][0]:g} / {hw['ranges'][1]:g} V")
        hints = list(r.get("hints", []))
        if self.setup is not None:
            if self.setup.power(single["fund_vrms"]) > self.setup.max_power_w():
                hints.insert(0, f"⚠ Output {self.setup.power_text(single['fund_vrms'])} is above "
                                f"the power limit ({self.setup.max_power_w():g} W, Amplifier tab).")
            if (100 * r["thd"] > self.setup.max_thd_pct() and r.get("n", 0) >= 2
                    and not r.get("thd_is_limit")):
                hints.insert(0, f"⚠ THD above the limit ({self.setup.max_thd_pct():g} %, "
                                "Amplifier tab).")
        self.hints.setText("\n".join(hints))
        self.hints.setVisible(bool(hints))
