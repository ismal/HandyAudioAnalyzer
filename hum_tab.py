"""
Hum & noise tab: residual hum (mains harmonics) and noise at an amplifier's outputs with
no signal, per channel — for tube amplifiers in particular (heater hum at 50 Hz, rectifier
ripple at 100 Hz, transformer fields at 150 Hz …).

Wiring: amplifier inputs shorted (or terminated with the source resistance), generator
disconnected, outputs on their load resistors → CH1 / CH2.

Results: hum lines at k × mains with likely causes, hum total, noise without hum
(unweighted and A-weighted), hum + noise, signal-to-noise referred to a power into the
load, spectrum, and live hum bars for adjusting a hum-balance pot or heater elevation.
Analysis in hum_analysis.py.

A second mode, "Microphonics tap test", waits for taps on the tubes (a triggered capture)
and shows each tap's waveform, spectrogram and verdict: tap_test.py, tap_analysis.py.
A third, "B+ ripple map", measures the DC and the ripple of one B+ node after another
through a 1:10 probe and judges each filter stage: bplus.py, bplus_analysis.py.
A fourth, "Crackle hunter / warm-up log", records the outputs for minutes or hours: every
click and crackle (in one channel or both), hum, noise and DC against time: crackle.py,
crackle_analysis.py.
"""

import csv
import math
import os
import time
from types import SimpleNamespace

import numpy as np
from dut_info import dut_rows
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

import hum_analysis as ha
from hs3_common import COUPLING_TIP, GENERATOR_STUCK, driver_error, generator_off, probe_factors
from si_units import fmt_freq, parse_freq
from thd_tab import (CLIP_FRACTION, CH_COLORS, HEADROOM, HS3_RANGES, NOMINAL_RATES,
                     Hs3Backend, HzAxis, fmt_volt, pick_range, range_list, theme_color)
import bplus
import crackle
import tap_test
import theme
from levels import PowerSpin

OWNER = "Hum & noise"
MODES = ["Hum & noise", "Microphonics tap test", "B+ ripple map",
         "Crackle hunter / warm-up log"]
HUM, TAP, RIPPLE, CRACKLE = 0, 1, 2, 3
CHANNEL_CHOICES = [("CH1 + CH2", [0, 1]), ("CH1", [0]), ("CH2", [1])]
# Frequency resolution: the full 16-bit record (128 k) at 195.3, 97.7 or 48.8 kSa/s. The hum
# lines must be resolved (0.6 s of signal at least), so a shorter record would not be faster.
RESOLUTIONS = [(1, "1.5 Hz (0.67 s)"), (2, "0.75 Hz (1.3 s)"), (4, "0.37 Hz (2.7 s)")]
FLOOR_RANGES = [0.2, 0.4, 0.8, 2.0, 4.0, 8.0]   # instrument floor measured on these
HIGH_DC = 50.0          # V at the probe tip, as read: a B+ node (SH26-1)
BIG_SIGNAL = 0.1        # V rms: more than hum + noise of any amplifier at rest
# Continuous with Auto range: a range raised by one switch-on thump comes back down one step
# after DOWN_RECORDS records in a row whose peak fits the next lower range with DOWN_MARGIN
# times the usual headroom (hysteresis against the clip-up rule; review HIS8-6)
DOWN_RECORDS = 3
DOWN_MARGIN = 2.0


def _db(v):
    return 20 * math.log10(v) if v > 0 else float("-inf")


def log_peak_decimate(f, y, n_out=4000):
    """Thin a spectrum for a log frequency axis: below the point where bins are denser
    than the screen, keep every bin; above, keep the maximum per log-spaced group (peak
    hold), so no hum line or spur disappears."""
    f, y = np.asarray(f), np.asarray(y)
    if len(f) <= n_out:
        return f, y
    edges = np.geomspace(f[0], f[-1] * 1.000001, n_out + 1)
    idx = np.searchsorted(f, edges)
    xs, ys = [], []
    for a, b in zip(idx[:-1], idx[1:]):
        if b > a:
            j = a + int(np.argmax(y[a:b]))
            xs.append(f[j])
            ys.append(y[j])
    return np.array(xs), np.array(ys)


def fmt_dbv(v):
    return "–" if v <= 0 else f"{_db(v):.1f} dBV"


# --------------------------------------------------------------------------- #
# Simulated amplifier output
# --------------------------------------------------------------------------- #
class SimBackend:
    """Two channels of a tube amplifier at rest: hum lines and noise, CH2 with a little
    less 50 Hz and a little more 100 Hz than CH1."""

    def __init__(self, cfg):
        self.chs = list(cfg.channels)
        self.ranges = list(HS3_RANGES)
        self.range = {0: 8.0, 1: 8.0}
        self.rng = np.random.default_rng()
        self.bits, self.fs, self.n = 16, 97656.25, 131072
        self.shorted = cfg.floor            # floor measurement: inputs shorted
        self.mains = getattr(cfg, "mains", 50.0) or 50.0   # Amplifier tab (FHI6-1)

    def rates(self):
        return dict(NOMINAL_RATES)

    def configure(self, bits, fs, n, fs_min=None):
        fmax, rlmax = NOMINAL_RATES[bits]
        k = max(0, math.floor(math.log2(fmax / max(fs, fs_min or 0)) + 1e-9))
        self.bits, self.fs, self.n = bits, fmax / 2 ** k, min(n, rlmax)
        return self.fs, self.n

    def set_range(self, v, ch):
        self.range[ch] = min(r for r in self.ranges if r >= v * 0.9999)
        return self.range[ch]

    def capture(self, should_stop=None):
        time.sleep(min(self.n / self.fs, 0.3))
        out = []
        for ch in self.chs:
            r = self.range[ch]
            q = 2 * r / 2 ** self.bits
            front_end = (8e-6 if r < 2 else 30e-6) * math.sqrt(self.fs / 2 / 50e3)
            x = self.rng.normal(0, front_end, self.n)
            if not self.shorted:
                hum = dict(ha.SIM_HUM)
                if ch == 1:
                    hum[1] *= 0.6
                    hum[2] *= 1.3
                # the hum lines follow the Mains setting (50.03 Hz for 50 Hz, as before)
                x = x + ha.synth(self.fs, self.n, mains=self.mains * 1.0006, hum=hum,
                                 noise_rms=120e-6 * (1 + 0.2 * ch), rng=self.rng)
            out.append(np.clip(np.round(x / q) * q, -r, r - q))
        return out

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class HumWorker(QThread):
    result = Signal(object)
    floor = Signal(object)
    status = Signal(str)
    info = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False

    def stop(self):
        self._stop = True

    def _stopping(self):
        return self._stop

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            if c.simulate:
                dev = SimBackend(c)
            else:
                dev = Hs3Backend(c.channels, c.coupling_ac, timeout=c.open_timeout,
                                 should_stop=self._stopping, status=self.status.emit)
                if generator_off(dev.gen) is False:       # no test signal: output off
                    raise RuntimeError(GENERATOR_STUCK)
            # 16 bit, full record; the rate sets the resolution. The HS3 has no steep
            # anti-alias filter, so the fastest rate that gives the resolution is used.
            bits = 16
            fmax, nmax = dev.rates()[bits]
            fs, n = dev.configure(bits, fmax / c.divider, nmax, fs_min=2.2 * c.f_high)
            # The Range combo and FLOOR_RANGES are HS3 hardware ranges, but set_range takes
            # volts at the probe tip: scale by the probe factor (review FHI4-4). Simulators
            # ignore the factors. The backend's own factors (read when it opened), not a
            # fresh probe_factors(): a probe change while "Opening…" gave a range 10× off
            # and a floor stored under the wrong probe (review HIS8-3).
            k = ([1.0, 1.0] if c.simulate
                 else list(getattr(dev, "k", None) or probe_factors()))
            self.info.emit(f"{bits} bit · {fs / 1e3:.4g} kSa/s · {n} pts "
                           f"({n / fs:.3g} s) · bin {fs / n:.3g} Hz")
            if c.floor:
                self._measure_floor(dev, fs, k)
                return
            chs = list(c.channels)
            if c.range is None:
                rng = [dev.set_range(0.8, ch) for ch in chs]
                self.status.emit("Auto ranging…")
                rng = self._autorange(dev, rng)
            else:
                rng = [dev.set_range(c.range * k[ch], ch) for ch in chs]
            self.status.emit("Measuring…" if not c.continuous else "Measuring continuously…")
            below = [0] * len(chs)
            while not self._stop:
                caps, clipped = self._capture_set(dev, rng)
                if caps is None:
                    break
                per = []
                for i, ch in enumerate(chs):
                    res = ha.analyze([x[i] for x in caps], fs, mains=c.mains,
                                     n_harmonics=c.n_lines, f_low=c.f_low, f_high=c.f_high)
                    per.append(dict(ch=ch, res=res, range=rng[i], clipped=clipped[i],
                                    steps=ha.few_steps([x[i] for x in caps]),
                                    dc=float(np.mean([np.mean(x[i]) for x in caps]))))
                self.result.emit(dict(chans=per, fs=fs, bits=bits, n=n, cfg=c, probe=k))
                if not c.continuous:
                    break
                if c.range is None:
                    self._range_down(dev, rng, caps, below)
        except InterruptedError:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass

    def _capture_set(self, dev, rng):
        """n_avg captures; with auto range a clipping capture raises the range and starts
        again. Returns (captures, clipped per channel), or (None, None) when stopped."""
        c, chs = self.cfg, list(self.cfg.channels)
        caps, clipped = [], [False] * len(chs)
        while len(caps) < c.n_avg:
            if self._stop:
                return None, None
            xs = dev.capture(self._stopping)
            clip = [bool(np.max(np.abs(x)) >= CLIP_FRACTION * r) for x, r in zip(xs, rng)]
            if any(clip) and c.range is None:
                changed = False
                for i, ch in enumerate(chs):
                    if clip[i]:
                        new = pick_range(range_list(dev, ch), 0, rng[i], True)
                        if new != rng[i]:
                            rng[i] = dev.set_range(new, ch)
                            changed = True
                if changed:
                    caps, clipped = [], [False] * len(chs)
                    continue
            clipped = [a or b for a, b in zip(clipped, clip)]
            caps.append(xs)
        return caps, clipped

    def _range_down(self, dev, rng, caps, below):
        """Continuous with Auto range: Auto used only ever to raise the range, so one
        switch-on thump left the rest of the session on a noisier range. A channel whose
        peak fits the next lower range with DOWN_MARGIN x the headroom in DOWN_RECORDS
        records in a row steps down one range (review HIS8-6)."""
        for i, ch in enumerate(self.cfg.channels):
            peak = max(float(np.max(np.abs(x[i]))) for x in caps)
            lower = [r for r in range_list(dev, ch) if r < rng[i] * 0.9999]
            if lower and peak * HEADROOM * DOWN_MARGIN <= lower[-1]:
                below[i] += 1
            else:
                below[i] = 0
            if below[i] >= DOWN_RECORDS:
                rng[i] = dev.set_range(lower[-1], ch)
                below[i] = 0

    def _autorange(self, dev, rng):
        chs = list(self.cfg.channels)
        for _ in range(8):
            xs = dev.capture(self._stopping)
            done = True
            for i, (x, ch) in enumerate(zip(xs, chs)):
                peak = float(np.max(np.abs(x)))
                new = pick_range(range_list(dev, ch), peak, rng[i], peak >= CLIP_FRACTION * rng[i])
                if new != rng[i]:
                    rng[i] = dev.set_range(new, ch)
                    done = False
            if done:
                break
        return rng

    def _measure_floor(self, dev, fs, k):
        c, chs = self.cfg, list(self.cfg.channels)
        out = {}
        for r in FLOOR_RANGES:              # a hardware range
            if self._stop:
                raise InterruptedError
            self.status.emit(f"Instrument floor: range ±{r:g} V…")
            rng = [dev.set_range(r * k[ch], ch) for ch in chs]
            caps = [dev.capture(self._stopping) for _ in range(max(2, c.n_avg))]
            for i, ch in enumerate(chs):
                res = ha.analyze([x[i] for x in caps], fs, mains=c.mains,
                                 n_harmonics=c.n_lines, f_low=c.f_low, f_high=c.f_high)
                # the band edges actually analysed (res.f_low is at least 9 bins, ~13 Hz,
                # for a band low of 0): the requested ones never matched a result's then,
                # so the floor silently did nothing (review HUM-R3-3)
                out[(ch, rng[i])] = dict(noise=res.noise_rms, a_noise=res.a_noise_rms,
                                         hum=res.hum_rms, f_low=res.f_low, f_high=res.f_high,
                                         fs=fs, n=res.n_samples, probe=k[ch], hw=r,
                                         # a floor from the simulator is not the HS3's
                                         # (review HIS8-2)
                                         simulate=bool(c.simulate))
        self.floor.emit(out)
        self.status.emit("Instrument floor stored")


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class HumTab(QWidget):
    OWNER = OWNER

    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.worker = None
        self._old_worker = None         # the previous run's worker (review HIS10-9)
        self.last = None
        self._holding = False
        self._stopping = False          # Stop pressed: keep the status until "Stopped"
        self.open_timeout = 15.0
        self.floor_data = {}            # (channel, range) -> instrument floor (this session)

        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Hum & noise: hum lines and noise at the outputs with no signal.\n"
            "Microphonics tap test: waits for taps on the tubes (a pencil) and shows which\n"
            "tap rings or crackles at the output: a microphonic tube, a cracked joint.\n"
            "B+ ripple map: DC and ripple of each B+ node (1:10 probe), each filter stage's\n"
            "attenuation, its capacitor's working value and the rectifier's balance.\n"
            "Crackle hunter / warm-up log: the outputs recorded for minutes or hours: every\n"
            "click and crackle, in one channel or both, and hum, noise and DC against time.")
        mode_form = QFormLayout()
        mode_form.addRow("Mode", self.mode)
        self.tap = tap_test.TapMode(self)          # its controls: tap_* attributes of the tab
        self.ripple = bplus.RippleMode(self)       # its controls: rip_* attributes
        self.crackle = crackle.CrackleMode(self)   # its controls: crk_* attributes

        # ---- input ----
        self.channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            self.channel.addItem(name, chs)
        self.range = QComboBox()
        self.range.addItem("Auto", None)
        for r in HS3_RANGES:
            self.range.addItem(f"±{r:g} V", float(r))
        self.range.setToolTip("Auto: smallest range that does not clip. For low noise the\n"
                              "±0.2 … ±0.8 V ranges are best: from ±2 V an attenuator is\n"
                              "switched in, with more noise of its own.")
        self.coupling = QComboBox()
        self.coupling.addItems(["AC", "DC"])
        self.coupling.setToolTip("AC removes a DC offset, so the small ranges can be used.\n"
                                 + COUPLING_TIP)
        in_form = QFormLayout()
        in_form.addRow("Channels", self.channel)
        in_form.addRow("Range", self.range)
        in_form.addRow("Coupling", self.coupling)
        in_box = QGroupBox("Input (amplifier outputs, no signal)")
        in_box.setLayout(in_form)

        # ---- analysis ----
        self.f_low = QLineEdit("20")
        self.f_high = QLineEdit("20k")
        for w in (self.f_low, self.f_high):
            w.setToolTip("Band for noise and hum totals. 20 Hz – 20 kHz is the usual audio band\n"
                         "(AES17); 22 Hz – 22 kHz is also common. Hz, accepts 20, 1k, 22k …")
        self.n_lines = QSpinBox()
        self.n_lines.setRange(3, 40)
        self.n_lines.setValue(10)
        self.n_lines.setToolTip("Hum lines shown (multiples of the mains frequency). The totals "
                                "include all of them up to the band edge.")
        self.resolution = QComboBox()
        for div, label in RESOLUTIONS:
            self.resolution.addItem(label, div)
        self.resolution.setToolTip(
            "Frequency resolution (bin width) and capture time. Finer: lower noise per bin,\n"
            "hum lines and their sidebands better separated, slower updates.\n"
            "Made by sampling slower (195 / 98 / 49 kSa/s): 0.37 Hz needs band high ≤ 22 kHz.")
        self.n_avg = QSpinBox()
        self.n_avg.setRange(1, 64)
        self.n_avg.setValue(4)
        self.n_avg.setToolTip("Captures averaged per result (power average): steadier noise "
                              "readings.\nUse 1 for the fastest live hum bars (about 1 per "
                              "second at 1.5 Hz resolution).")
        an_form = QFormLayout()
        an_form.addRow("Band low", self.f_low)
        an_form.addRow("Band high", self.f_high)
        an_form.addRow("Hum lines", self.n_lines)
        an_form.addRow("Resolution", self.resolution)
        an_form.addRow("Averages", self.n_avg)
        an_box = QGroupBox("Analysis")
        an_box.setLayout(an_form)

        # ---- S/N reference ----
        self.setup = None               # the Amplifier tab: load and mains (set by the window)
        self.load_info = QLabel("8 Ω")
        self.load_info.setToolTip("Set on the Amplifier tab.")
        self.ref_power = PowerSpin()
        self.ref_power.setRange(0.001, 10000)
        self.ref_power.setDecimals(3)
        self.ref_power.setValue(1.0)
        self.ref_power.setSuffix(" W")
        self.ref_power.setToolTip("S/N is referred to this output power into the load:\n"
                                  "1 W is common for comparisons, or use the rated power.")
        ref_form = QFormLayout()
        ref_form.addRow("Load (Amplifier tab)", self.load_info)
        ref_form.addRow("Reference power", self.ref_power)
        ref_box = QGroupBox("Signal-to-noise reference")
        ref_box.setLayout(ref_form)

        # ---- instrument floor ----
        self.floor_label = QLabel("Not measured.")
        self.floor_label.setWordWrap(True)
        self.floor_btn = QPushButton("Measure instrument floor…")
        theme.set_role(self.floor_btn, "start")
        self.floor_btn.setToolTip("With the HS3 inputs shorted: measures the HS3's own noise\n"
                                  "on the ranges ±0.2 … ±8 V, so results close to it are flagged\n"
                                  "and can be corrected.")
        self.floor_btn.clicked.connect(self.measure_floor)
        fl = QVBoxLayout()
        fl.addWidget(self.floor_label)
        fl.addWidget(self.floor_btn)
        fl_box = QGroupBox("Instrument floor")
        fl_box.setLayout(fl)

        self.simulate = QCheckBox("Simulate (no hardware)")

        self.measure_btn = QPushButton("Measure")
        theme.set_role(self.measure_btn, "start")
        self.cont_btn = QPushButton("Continuous")
        theme.set_role(self.cont_btn, "alt")       # blue: a second way to start
        self.cont_btn.setToolTip("Repeat until stopped: the hum bars become a live meter, e.g.\n"
                                 "for a hum-balance pot or heater elevation.")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.measure_btn.clicked.connect(lambda: self.start(False))
        self.cont_btn.clicked.connect(lambda: self.start(True))
        self.stop_btn.clicked.connect(self.stop)
        self.export_btn.clicked.connect(self.export_csv)
        row1 = QHBoxLayout()
        row1.addWidget(self.measure_btn)
        row1.addWidget(self.cont_btn)
        row2 = QHBoxLayout()
        row2.addWidget(self.stop_btn)
        row2.addWidget(self.export_btn)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.acq_label = QLabel("")
        self.acq_label.setWordWrap(True)
        self.acq_label.setStyleSheet("color: #444;")

        row1.addWidget(self.tap_arm_btn)
        row1.addWidget(self.rip_measure_btn)
        row1.addWidget(self.crk_start_btn)
        self.hum_boxes = (in_box, an_box, ref_box, fl_box)
        left = QVBoxLayout()
        left.addLayout(mode_form)
        for w in (in_box, an_box, ref_box, fl_box, self.tap.box, self.ripple.box,
                  self.crackle.box, self.simulate):
            left.addWidget(w)
        left.addLayout(row1)
        left.addLayout(row2)
        left.addWidget(self.status)
        left.addWidget(self.acq_label)
        left.addStretch()
        left_inner = QWidget()
        left_inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(left_inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)

        # ---- tiles ----
        tiles = QGridLayout()
        tiles.setSpacing(6)
        self.tiles = {}
        self.sn_title = None
        for i, (key, title) in enumerate((("hum", "Hum (all lines)"),
                                          ("noise", "Noise without hum"),
                                          ("a", "Hum + noise, A-weighted"),
                                          ("total", "Hum + noise, unweighted"),
                                          ("sn", "S/N (A-weighted)"),
                                          ("mains", "Mains"))):
            tiles.addWidget(self._make_tile(key, title), 0, i)

        # ---- spectrum ----
        self.freq_axis = HzAxis()
        self.spec_plot = pg.PlotWidget(axisItems={"bottom": self.freq_axis})
        self.spec_plot.setLogMode(x=True, y=False)
        self.spec_plot.showGrid(x=True, y=True, alpha=0.3)
        self.spec_plot.setLabel("bottom", "Frequency")
        self.spec_plot.setLabel("left", "Level", units="dBV")
        self.spec_plot.getAxis("left").enableAutoSIPrefix(False)
        self.spec_plot.addLegend(offset=(10, 10))
        self.spec_curves, self.line_marks = {}, {}
        for ch in (0, 1):
            c = self.spec_plot.plot(pen=pg.mkPen(CH_COLORS[ch], width=1), name=f"CH{ch + 1}")
            m = self.spec_plot.plot(pen=None, symbol="o", symbolSize=8,
                                    symbolBrush=CH_COLORS[ch], symbolPen="k")
            self.spec_curves[ch], self.line_marks[ch] = c, m
        self.mains_lines = []
        self.band_lines = [pg.InfiniteLine(angle=90, pen=pg.mkPen("#888", style=Qt.DotLine))
                           for _ in range(2)]
        for ln in self.band_lines:
            self.spec_plot.addItem(ln)
            ln.hide()

        # ---- hum bars ----
        self.bar_units = QComboBox()
        self.bar_units.addItems(["mV", "dBV"])
        self.bar_units.currentIndexChanged.connect(lambda *_: self._redraw())
        self.bar_plot = pg.PlotWidget()
        self.bar_plot.showGrid(y=True, alpha=0.3)
        self.bar_plot.setMouseEnabled(x=False, y=False)
        self.bar_plot.getAxis("left").enableAutoSIPrefix(False)
        self.bars = {}
        for ch in (0, 1):
            b = pg.BarGraphItem(x=[], height=[], width=0.38, brush=CH_COLORS[ch], pen=None)
            self.bar_plot.addItem(b)
            self.bars[ch] = b
        bar_head = QHBoxLayout()
        bar_head.addWidget(QLabel("Hum lines in"))
        bar_head.addWidget(self.bar_units)
        bar_head.addStretch()
        bar_w = QWidget()
        bl = QVBoxLayout(bar_w)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addLayout(bar_head)
        bl.addWidget(self.bar_plot)

        # ---- table ----
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Line", "Frequency", "CH1", "CH1 dBV", "CH2",
                                              "CH2 dBV", "Likely cause"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hh = self.table.horizontalHeader()
        for j in range(6):
            hh.setSectionResizeMode(j, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(6, QHeaderView.Stretch)

        bottom = QSplitter(Qt.Horizontal)
        bottom.addWidget(bar_w)
        bottom.addWidget(self.table)
        bottom.setSizes([420, 560])
        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(self.spec_plot)
        vsplit.addWidget(bottom)
        vsplit.setSizes([430, 300])

        hum_page = QWidget()
        right = QVBoxLayout(hum_page)
        right.setContentsMargins(0, 0, 0, 0)
        right.addLayout(tiles)
        right.addWidget(vsplit, 1)
        self.pages = QStackedWidget()
        self.pages.addWidget(hum_page)
        self.pages.addWidget(self.tap.page)
        self.pages.addWidget(self.ripple.page)
        self.pages.addWidget(self.crackle.page)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(self.pages, 1)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    def is_tap_mode(self):
        return self.mode.currentIndex() == TAP

    def is_ripple_mode(self):
        return self.mode.currentIndex() == RIPPLE

    def is_hum_mode(self):
        return self.mode.currentIndex() == HUM

    def is_crackle_mode(self):
        return self.mode.currentIndex() == CRACKLE

    def _modes(self):
        return (self.tap, self.ripple, self.crackle)

    def _others_running(self, me=None):
        """A measurement other than `me` (a mode, or None: the hum measurement) is running:
        a queued `finished` from `me` must then leave the HS3 and the controls alone."""
        return ((me is not None and self._running())
                or any(m.is_running() for m in self._modes() if m is not me))

    def _mode_changed(self, *_):
        mode = self.mode.currentIndex()
        hum, tap, rip, crk = mode == HUM, mode == TAP, mode == RIPPLE, mode == CRACKLE
        for w in self.hum_boxes:
            w.setVisible(hum)
        self.tap.box.setVisible(tap)
        self.ripple.box.setVisible(rip)
        self.crackle.box.setVisible(crk)
        self.measure_btn.setVisible(hum)
        self.cont_btn.setVisible(hum)
        self.tap_arm_btn.setVisible(tap)
        self.rip_measure_btn.setVisible(rip)
        self.crk_start_btn.setVisible(crk)
        self.pages.setCurrentIndex(mode)
        if not hum:
            self._modes()[mode - 1].update_buttons()
        else:
            self.export_btn.setEnabled(self.last is not None and not self._running())

    # ------------------------------------------------------------------ tiles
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
        val = QLabel("–")
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        val.setFont(font)
        sub = QLabel(" ")
        sub.setStyleSheet("color: #333; font-size: 11px;")
        for w in (t, val, sub):
            v.addWidget(w)
        self.tiles[key] = (val, sub, t)
        return f

    def _set_tile(self, key, lines):
        """lines: list of (channel, value, sub) — one line per channel."""
        val, sub, _ = self.tiles[key]
        f = val.font()
        f.setPointSize(16 if len(lines) == 1 else 12)
        val.setFont(f)
        if len(lines) == 1:
            val.setText(lines[0][1])
            sub.setText(lines[0][2])
            return
        col = {ch: theme_color(CH_COLORS[ch]) for ch, _, _ in lines}
        val.setText("<br>".join(f'<span style="color:{col[ch]}">{v}</span>'
                                for ch, v, _ in lines))
        sub.setText("<br>".join(f'<span style="color:{col[ch]}">{s}</span>'
                                for ch, _, s in lines))

    # ------------------------------------------------------------------ settings
    def update_from_setup(self):
        if self.setup is not None:
            self.load_info.setText(f"{self.setup.load_ohm():g} Ω, mains "
                                   f"{self.setup.mains_hz():g} Hz")
            if getattr(self, "ripple", None) is not None:
                self.ripple._recompute()        # Expected follows the mains (review HB20-7)

    def _read_settings(self, continuous, floor=False):
        f_low = parse_freq(self.f_low.text()) if self.f_low.text().strip() else 0.0
        f_high = parse_freq(self.f_high.text())
        if not 0 <= f_low < f_high:
            raise ValueError("Band: the low edge must be below the high edge.")
        if f_high > 80e3:
            raise ValueError("Band high: at most 80 kHz.")
        div = self.resolution.currentData()
        if 2.2 * f_high > NOMINAL_RATES[16][0] / div:
            raise ValueError(f"Band high {fmt_freq(f_high)} is too high for the resolution "
                             f"{self.resolution.currentText().split(' (')[0]}: choose a coarser "
                             f"resolution or a lower band edge.")
        return SimpleNamespace(
            channels=list(self.channel.currentData()), range=self.range.currentData(),
            coupling_ac=self.coupling.currentIndex() == 0,
            mains=self.setup.mains_hz() if self.setup else 50.0,
            f_low=f_low, f_high=f_high, n_lines=self.n_lines.value(),
            divider=div, n_avg=self.n_avg.value(),
            load=self.setup.load_ohm() if self.setup else 8.0, ref_power=self.ref_power.value(),
            simulate=self.simulate.isChecked(), continuous=continuous, floor=floor,
            open_timeout=self.open_timeout)

    # ------------------------------------------------------------------ actions
    def _running(self):
        return self.worker is not None and self.worker.isRunning()

    def is_running(self):
        return self._running() or any(m.is_running() for m in self._modes())

    def start(self, continuous=False, floor=False):
        if self.is_running():
            return
        self._zoomed_once = False
        self._stopping = False
        try:
            cfg = self._read_settings(continuous, floor)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        # a previous run whose `finished` is still queued (dropped as stale, below): its
        # worker is done, so its hold on the HS3 ends here (review HIS10-9, as AMP9-7)
        self._release()
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        if not floor:
            # a failed or stopped run must not leave the old result to see or export
            # (review HIS8-4; the floor measurement shows no result and keeps it)
            self._clear_results()
        # keep the previous worker alive: its signals still queued then carry it as sender()
        # and are dropped (review HIS10-9, as AMP9-7)
        self._old_worker = self.worker
        self.worker = HumWorker(cfg)
        self.worker.result.connect(self._on_worker_result)
        self.worker.floor.connect(self._on_floor)
        self.worker.status.connect(self._on_status)
        self.worker.info.connect(self._on_info)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_running(True)
        self.worker.start()

    def _clear_results(self):
        """Nothing measured on screen or exportable: tiles, table, spectrum, hum bars
        (review HIS8-4, as thd_tab's FFT4-1)."""
        self.last = None
        self.export_btn.setEnabled(False)
        for val, sub, _ in self.tiles.values():
            val.setText("–")
            sub.setText(" ")
        self.table.setRowCount(0)
        for ch in (0, 1):
            self.spec_curves[ch].setData([], [])
            self.line_marks[ch].setData([], [])
            self.bars[ch].setOpts(x=[], height=[], y0=[])
        for ln in self.mains_lines:
            self.spec_plot.removeItem(ln)
        self.mains_lines = []
        for ln in self.band_lines:
            ln.hide()

    def measure_floor(self):
        box = QMessageBox(self)
        box.setWindowTitle("Instrument floor")
        box.setIcon(QMessageBox.Information)
        box.setText("Disconnect the amplifier and short the HS3 inputs (a shorting cap or a\n"
                    "50 Ω terminator on each BNC; or short the probe tip to its ground).\n\n"
                    "The HS3's own noise is then measured on the ranges ±0.2 … ±8 V with the\n"
                    "current band and resolution. It is kept until the program closes.")
        box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        if box.exec() == QMessageBox.Ok:
            self.start(False, floor=True)

    def stop(self):
        if self._running():
            self._stopping = True
            self.worker.stop()
            self.status.setText("Stopping…")
        self.tap.stop()                 # the tap test, if armed
        self.ripple.stop()              # a B+ node, if measuring
        self.crackle.stop()             # a crackle / warm-up log

    def stop_on_leave(self):
        """Another tab shown: a continuous hum measurement and an armed tap test stop; a
        single measurement (however many averages), a B+ node and a crackle / warm-up log
        (hours) go on."""
        if self._running() and getattr(self.worker.cfg, "continuous", True):
            self._stopping = True
            self.worker.stop()
            self.status.setText("Stopping…")
        self.tap.stop()

    def shutdown(self):
        if self._running():
            self.worker.stop()
            if not self.worker.wait(15000):
                return              # still holds the HS3: don't hand the guard out
        if not all([m.shutdown() for m in self._modes()]):
            return
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _set_running(self, running):
        self.measure_btn.setEnabled(not running)
        self.cont_btn.setEnabled(not running)
        self.floor_btn.setEnabled(not running)
        self.tap_arm_btn.setEnabled(not running)
        self.rip_measure_btn.setEnabled(not running)
        self.crk_start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.channel, self.range, self.coupling, self.f_low, self.f_high,
                  self.n_lines, self.resolution, self.n_avg, self.simulate, self.mode):
            w.setEnabled(not running)

    def _stale_sender(self):
        """A signal from a worker that is no longer self.worker: the previous run's
        `finished`, still queued when Start made a new worker, released the new run's HS3
        guard and enabled its controls; its status, result or error overwrote the new run's
        (review HIS10-9, the AMP9-7 pattern). A direct call (no sender) is not stale."""
        w = self.sender()
        return w is not None and w is not self.worker

    def _on_status(self, text):
        if not self._stale_sender():
            self.status.setText(text)

    def _on_info(self, text):
        if not self._stale_sender():
            self.acq_label.setText(text)

    def _on_worker_result(self, d):
        # a slot of its own: _on_result is also called directly to recolour (changeEvent)
        if not self._stale_sender():
            self._on_result(d)

    def _on_failed(self, msg):
        if self._stale_sender():
            return
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Hum & noise measurement failed", msg)

    def _on_finished(self):
        if self._stale_sender():
            return
        if self._others_running():
            # queued from a run that ended just before the tap test was armed (or a B+ node
            # measured): the HS3 and the controls are theirs now
            self._stopping = False
            return
        self._release()
        self._set_running(False)
        self.export_btn.setEnabled(self.last is not None and self.is_hum_mode())
        st = self.status.text()
        if self._stopping and not st.startswith("Error"):
            self.status.setText("Stopped")       # Stop during analysis was overwritten (FHI6-4)
        elif st == "Stopping…":
            self.status.setText("Stopped")
        self._stopping = False

    def _on_floor(self, data):
        if self._stale_sender():                    # review HIS10-9
            return
        self.floor_data.update(data)
        chs = sorted({ch for ch, _ in data})
        parts = []
        for ch in chs:
            def _at(hw):
                return next((v for (c, _), v in data.items()
                             if c == ch and v.get("hw") == hw), None)
            lo = _at(FLOOR_RANGES[0]) or next(v for (c, _), v in data.items() if c == ch)
            hi = _at(FLOOR_RANGES[-1]) or lo
            parts.append(f"CH{ch + 1}: {fmt_volt(lo['noise'])} (±0.2 V) … "
                         f"{fmt_volt(hi['noise'])} (±8 V)")
        d0 = data[next(iter(data))]
        sim = "simulated, " if d0.get("simulate") else ""       # (review HIS8-2)
        # the resolution too: the floor applies only to measurements made with it
        # (review HUM-R3-3)
        self.floor_label.setText(f"Stored ({sim}bin {d0['fs'] / d0['n']:.3g} Hz), noise without "
                                 f"hum in {fmt_freq(d0['f_low'])}–{fmt_freq(d0['f_high'])}:\n"
                                 + "\n".join(parts))

    # ------------------------------------------------------------------ results
    def _floor_for(self, ch, rng, res, probe=None, simulate=None):
        """(floor, note): the stored instrument floor for this channel and range if it was
        measured with the same band, resolution, probe factor and Simulate setting, else
        None; note says why a stored floor does not apply ('' if there is none)."""
        fl = self.floor_data.get((ch, rng))
        if fl is None:
            return None, ""
        # a floor measured in Simulate was subtracted from real measurements (and the
        # other way round): the record holds the flag (review HIS8-2)
        if simulate is not None and "simulate" in fl and bool(fl["simulate"]) != bool(simulate):
            return None, ("HS3 floor not applied: it was measured in Simulate" if fl["simulate"]
                          else "HS3 floor not applied: it was measured on the HS3, "
                               "not in Simulate")
        # The range is in tip volts, so the same tip range can be another hardware range
        # after a probe change: the floor is tied to the probe factor it was measured with
        # (review FHI4-4).
        if probe is not None and "probe" in fl and abs(fl["probe"] - probe) > 1e-9:
            return None, "HS3 floor not applied: it was measured with another probe factor"
        # The HS3 has no steep anti-alias filter: how much wideband noise folds into the
        # band depends on the sample rate, so a floor taken at another resolution (or
        # record length) is not this measurement's floor (review HUM-R3-3).
        if abs(fl["fs"] / res.fs - 1) > 1e-6 or fl["n"] != res.n_samples:
            return None, "HS3 floor not applied: it was measured at another resolution"
        if abs(fl["f_low"] - res.f_low) > res.df * 2 + 1 \
                or abs(fl["f_high"] - res.f_high) > res.df * 2 + 1:
            return None, "HS3 floor not applied: it was measured with another band"
        return fl, ""

    def _floor_correction(self, x, d):
        """(floor, note, amp) for one channel's result x of result d: the stored floor that
        applies (or None and why not), and the noise without hum of the amplifier alone
        (None when within 3 dB of the floor)."""
        probe = d.get("probe")
        res, ch = x["res"], x["ch"]
        fl, note = self._floor_for(ch, x["range"], res,
                                   probe=(probe[ch] if probe else None),
                                   simulate=getattr(d["cfg"], "simulate", None))
        amp = None
        if fl is not None and res.noise_rms >= math.sqrt(2) * fl["noise"]:
            amp = math.sqrt(res.noise_rms ** 2 - fl["noise"] ** 2)
        return fl, note, amp

    def _on_result(self, d, rezoom=True, update_status=True):
        self.last = d
        c = d["cfg"]
        chans = d["chans"]
        vref = math.sqrt(c.ref_power * c.load)
        rngs = ", ".join(f"CH{x['ch'] + 1} ±{x['range']:g} V" for x in chans)
        if self.is_hum_mode():              # a recolour in another mode: not its labels
            self.acq_label.setText(f"{d['bits']} bit · {d['fs'] / 1e3:.4g} kSa/s · "
                                   f"{d['n']} pts · bin {d['fs'] / d['n']:.3g} Hz · "
                                   f"range {rngs}")
            self.export_btn.setEnabled(True)
        tiles = {k: [] for k in self.tiles}
        warnings = []
        notes = []          # information, not a problem with the measurement (no ⚠)
        for x in chans:
            res, ch = x["res"], x["ch"]
            warn = "⚠ " if x["clipped"] else ""
            if x.get("steps"):
                # hum, noise and S/N would be the converter's steps, not the amplifier's
                # (S/N 114 dB for 96 dB, 733 dB on a flat record; review HB19-4)
                why = ("clipped" if x["clipped"] else "no signal" if x["steps"] == "flat"
                       else "below the converter's steps")
                for k, sub in (("hum", why), ("noise", why), ("a", ""), ("total", ""),
                               ("sn", ""), ("mains", "")):
                    tiles[k].append((ch, warn + "–", sub))
                warnings.append(f"CH{ch + 1} clipped: choose a larger range" if x["clipped"]
                                else self._steps_warning(x, c))
                continue
            fl, fl_note, amp = self._floor_correction(x, d)
            noise_sub = f"{fmt_dbv(res.noise_rms)} · BW {fmt_freq(res.f_low)}–{fmt_freq(res.f_high)}"
            if fl_note:
                noise_sub += " · HS3 floor not applied"     # why: in the status line
                if fl_note not in notes:
                    notes.append(fl_note)
            if fl is not None:
                if amp is None:
                    noise_sub = f"⚠ within 3 dB of the HS3 floor ({fmt_volt(fl['noise'])})"
                else:
                    noise_sub = f"amp only ≈ {fmt_volt(amp)} (HS3 floor {fmt_volt(fl['noise'])})"
            tiles["hum"].append((ch, warn + fmt_volt(res.hum_rms),
                                 f"{fmt_dbv(res.hum_rms)} · {_db(res.hum_rms / vref):.1f} dB "
                                 f"re {c.ref_power:g} W" if res.hum_rms > 0 else "no hum line found"))
            tiles["noise"].append((ch, warn + fmt_volt(res.noise_rms), noise_sub))
            tiles["a"].append((ch, warn + fmt_volt(res.a_rms),
                               f"{fmt_dbv(res.a_rms)} · without hum {fmt_volt(res.a_noise_rms)}"))
            tiles["total"].append((ch, warn + fmt_volt(res.total_rms), fmt_dbv(res.total_rms)))
            tiles["sn"].append((ch, f"{_db(vref / res.a_rms):.1f} dB" if res.a_rms > 0 else "–",
                                f"unweighted {_db(vref / res.total_rms):.1f} dB"
                                if res.total_rms > 0 else ""))
            tiles["mains"].append((ch, f"{res.mains:.3f} Hz" if res.mains_found else "–",
                                   f"no hum found ({res.mains_nominal:g} Hz assumed)"
                                   if not res.mains_found else
                                   f"but Mains is set to {res.mains_nominal:g} Hz"
                                   if res.other_mains else "measured from the hum"))
            if res.other_mains:                                        # HB24-3
                text = (f"the hum is at {res.mains:.0f} Hz: set Mains on the Amplifier tab, it is "
                        f"{res.mains_nominal:g} Hz there")
                if text not in warnings:                               # once (SH25-4)
                    warnings.append(text)
            if x["clipped"]:
                warnings.append(f"CH{ch + 1} clipped: choose a larger range")
            if res.total_rms > BIG_SIGNAL:
                warnings.append(f"CH{ch + 1} carries {fmt_volt(res.total_rms)} rms: is the amplifier "
                                "input shorted and the generator disconnected?")
        for k, lines in tiles.items():
            self._set_tile(k, lines)
        self.tiles["sn"][2].setText(f"S/N (A) re {c.ref_power:g} W into {c.load:g} Ω")
        self._fill_table(chans)
        self._redraw(first=rezoom and not getattr(self, "_zoomed_once", False))
        if rezoom:
            self._zoomed_once = c.continuous   # live mode: keep the user's zoom
        msg = "Measuring continuously…" if c.continuous else "Done"
        msg += f": {chans[0]['res'].n_averages} average{'s' if chans[0]['res'].n_averages > 1 else ''}"
        if notes:
            msg += "  (" + "; ".join(notes) + ")"
        if warnings:
            msg += "  ⚠ " + "  ⚠ ".join(warnings)
        # Stop owns the status until "Stopped"; a palette-change redraw must not replace
        # a final "Stopped" / "Error" / floor status with the cached result text (HIS7-5)
        if update_status and not self._stopping:
            self.status.setText(msg)

    @staticmethod
    def _steps_warning(x, c):
        what = (f"CH{x['ch'] + 1} " + ("is flat" if x["steps"] == "flat" else
                                       "stays below the converter's steps")
                + f" on ±{x['range']:g} V: ")
        dc = x.get("dc", 0.0)
        if abs(dc) > HIGH_DC and not c.coupling_ac:
            # on a B+ node "use AC coupling" was the one thing not to do (review SH26-1)
            return what + (f"it carries {dc:.0f} V DC, and the hum beside it is too small to "
                           "read. Do NOT use AC coupling here: measure at the amplifier's output")
        if c.range is not None and c.range > HS3_RANGES[0]:
            return what + "choose a smaller range or Auto"
        if x["steps"] == "flat" and abs(dc) <= 1:
            return what + "no signal arrives, check the lead"
        # never a plain "use AC coupling": B+ behind a 1:10 or 1:100 probe whose factor was left
        # at 1 reads as a few volts (review HB27-2)
        return what + ("measure again" if c.coupling_ac else
                       ("the hum is too small to read"
                        + (f" beside {dc:.3g} V DC (is the probe factor on the Amplifier tab right?)"
                           if abs(dc) > 1 else "")
                        + ". Measure at the amplifier's output: only there AC coupling helps, "
                          "never use it on B+"))

    def _fill_table(self, chans):
        steps = {x["ch"] for x in chans if x.get("steps")}
        by = {x["ch"]: x["res"] for x in chans}
        ref = chans[0]["res"]
        self.table.setRowCount(len(ref.lines))
        grey = QColor(theme_color("#666666"))
        for i, ln in enumerate(ref.lines):
            cells = [str(ln.k), fmt_freq(ln.freq)]
            present = []
            for ch in (0, 1):
                r = by.get(ch)
                if r is None or i >= len(r.lines):
                    cells += ["", ""]
                    present.append(True)
                    continue
                l2 = r.lines[i]
                if ch in steps:
                    cells += ["–", "–"]
                elif l2.present:
                    cells += [fmt_volt(l2.vrms), f"{l2.dbv:.1f}"]
                else:
                    # the real upper limit: a line up to ~2.5 x the noise in its lobe can
                    # go undetected, so "< noise in lobe" understated it (review HUM-R3-1)
                    cells += [f"< {fmt_volt(l2.upper_vrms)}", "–"]
                present.append(l2.present and ch not in steps)
            cells.append(ln.cause)
            for j, text in enumerate(cells):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter if j == 6
                                    else Qt.AlignRight | Qt.AlignVCenter)
                if j in (2, 3) and not present[0] or j in (4, 5) and not present[1]:
                    it.setForeground(grey)
                    it.setToolTip("Not measured: see the status line."
                                  if (0 if j < 4 else 1) in steps else
                                  "Not above the noise: the line is smaller than this.")
                elif j in (2, 3, 4, 5):
                    it.setForeground(QColor(theme_color(CH_COLORS[0 if j < 4 else 1])))
                self.table.setItem(i, j, it)

    def _redraw(self, first=False):
        d = self.last
        if d is None:
            return
        chans = d["chans"]
        shown = {x["ch"] for x in chans}
        for ch in (0, 1):
            self.spec_curves[ch].setVisible(ch in shown)
            self.line_marks[ch].setVisible(ch in shown)
            self.bars[ch].setVisible(ch in shown)
        lo_db = 0.0
        for x in chans:
            res, ch = x["res"], x["ch"]
            f = res.freqs[1:]
            y = 20 * np.log10(np.maximum(res.spectrum_vrms[1:], 1e-12))
            self.spec_curves[ch].setData(*log_peak_decimate(f, y))
            pres = [ln for ln in res.lines if ln.present and not x.get("steps")]
            self.line_marks[ch].setData([ln.freq for ln in pres], [ln.dbv for ln in pres])
            if x.get("steps") == "flat":        # no spectrum: no scale from it
                continue
            # the band actually analysed; a band high at or below ~20 Hz left nothing
            # between 20 Hz and it, and np.percentile of nothing raised (review HUM-R3-2)
            sel = y[(f >= res.f_low) & (f <= res.f_high)]
            lo_db = min(lo_db, float(np.percentile(sel if sel.size else y, 5)))
        res0 = chans[0]["res"]
        # mains harmonics and band edges
        for ln in self.mains_lines:
            self.spec_plot.removeItem(ln)
        self.mains_lines = []
        for ln in res0.lines:
            m = pg.InfiniteLine(pos=math.log10(ln.freq), angle=90,
                                pen=pg.mkPen("#bbbbbb", style=Qt.DashLine),
                                label=f"{ln.freq:.0f}" if ln.k <= 6 else None,
                                labelOpts=dict(position=0.97, color="#666666"))
            m.setZValue(-20)
            self.spec_plot.addItem(m)
            self.mains_lines.append(m)
        for ln, f in zip(self.band_lines, (res0.f_low, res0.f_high)):
            ln.setPos(math.log10(max(f, 1e-3)))
            ln.show()
        if first:
            self.spec_plot.setXRange(math.log10(10), math.log10(max(res0.f_high * 1.5, 1e3)),
                                     padding=0)
            self.spec_plot.setYRange(lo_db - 10, max(-20.0, max(
                float(np.max(20 * np.log10(np.maximum(x["res"].spectrum_vrms[1:], 1e-12))))
                for x in chans) + 10), padding=0)
        # hum bars
        mv = self.bar_units.currentIndex() == 0
        both = len(chans) > 1
        base = None
        if not mv:
            vals = [ln.dbv for x in chans for ln in x["res"].lines
                    if ln.present and not x.get("steps")]
            base = 10 * math.floor((min(vals) if vals else -100) / 10) - 10
        for x in chans:
            res, ch = x["res"], x["ch"]
            off = (-0.2 if ch == 0 else 0.2) if both else 0.0
            ks = [ln.k + off for ln in res.lines]
            if x.get("steps"):              # not measured: no bars
                self.bars[ch].setOpts(x=ks, height=[0.0] * len(ks), y0=[base or 0.0] * len(ks),
                                      width=0.38 if both else 0.6)
            elif mv:
                h = [ln.vrms * 1e3 for ln in res.lines]
                self.bars[ch].setOpts(x=ks, height=h, y0=[0.0] * len(h),
                                      width=0.38 if both else 0.6)
            else:
                h = [(ln.dbv if ln.present else base) - base for ln in res.lines]
                self.bars[ch].setOpts(x=ks, height=h, y0=[base] * len(h),
                                      width=0.38 if both else 0.6)
        self.bar_plot.setLabel("left", "Hum line", units="mV" if mv else "dBV")
        self.bar_plot.getAxis("bottom").setTicks(
            [[(ln.k, f"{ln.freq:.0f}") for ln in res0.lines]])
        self.bar_plot.setXRange(0.4, len(res0.lines) + 0.6, padding=0)
        self.bar_plot.enableAutoRange(y=True)

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and self.last is not None:
            self._on_result(self.last, rezoom=False, update_status=False)  # recolour only
        tap = getattr(self, "tap", None)
        if e.type() == QEvent.PaletteChange and tap is not None and tap.page.taps:
            tap.page.recolour()
        rip = getattr(self, "ripple", None)
        if e.type() == QEvent.PaletteChange and rip is not None:
            rip.page.recolour()
        crk = getattr(self, "crackle", None)
        if e.type() == QEvent.PaletteChange and crk is not None:
            crk.page.redraw()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        if self.is_tap_mode():
            self.tap.export_csv()
            return
        if self.is_ripple_mode():
            self.ripple.export_csv()
            return
        if self.is_crackle_mode():
            self.crackle.export_csv()
            return
        d = self.last
        if d is None:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, "Export hum & noise result",
            os.path.join(settings_store.default_folder(), "hum_noise.csv"), "CSV (*.csv)")
        if not path:
            return
        c = d["cfg"]
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), getattr(c, "simulate", False)))
                w.writerow(["# Hum and noise", time.strftime("%Y-%m-%d %H:%M:%S")])
                w.writerow(["Simulated", "yes" if getattr(c, "simulate", False) else "no",
                            ""])                                        # HB24-4
                w.writerow(["Load", c.load, "ohm"])
                w.writerow(["Reference power", c.ref_power, "W"])
                for x in d["chans"]:
                    res = x["res"]
                    w.writerow([])
                    w.writerow([f"CH{x['ch'] + 1}", "value", "unit"])
                    w.writerow(["Range", x["range"], "V"])
                    w.writerow(["Input clipped", "yes" if x["clipped"] else "no", ""])
                    if x.get("steps"):          # no figures made of steps (review HB19-4)
                        w.writerow(["Not measured", self._steps_warning(x, c), ""])
                    for row in res.summary():
                        if not x.get("steps") or row[2] != "V rms" and row[1] != res.mains:
                            w.writerow(row)
                    if x.get("steps"):
                        continue
                    if res.mains_note():        # 0 V of hum, and 50 Hz, were not measured
                        w.writerow(["Mains", res.mains_note(), ""])
                    vref = math.sqrt(c.ref_power * c.load)
                    if res.a_rms > 0:
                        w.writerow(["S/N A-weighted", _db(vref / res.a_rms), "dB"])
                    if res.total_rms > 0:
                        w.writerow(["S/N unweighted", _db(vref / res.total_rms), "dB"])
                    # the instrument-floor correction shown on the Noise tile (review HIS8-6)
                    fl, note, amp = self._floor_correction(x, d)
                    if fl is not None:
                        w.writerow(["HS3 floor (noise without hum)", fl["noise"], "V rms"])
                        w.writerow(["Noise without hum, amp only",
                                    amp if amp is not None else "within 3 dB of the HS3 floor",
                                    "V rms" if amp is not None else ""])
                    elif note:
                        w.writerow(["HS3 floor", note, ""])
                    w.writerow([])
                    w.writerow(["Line", "Frequency (Hz)", "V rms", "dBV", "present",
                                "noise in lobe (V rms)", "likely cause",
                                "upper limit if not present (V rms)"])
                    for ln in res.lines:
                        w.writerow([ln.k, ln.freq, ln.vrms, ln.dbv if ln.present else "",
                                    "yes" if ln.present else "no", ln.floor_vrms, ln.cause,
                                    "" if ln.present else ln.upper_vrms])
        except OSError as e:
            QMessageBox.warning(self, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
