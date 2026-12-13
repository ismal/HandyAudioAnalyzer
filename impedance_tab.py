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
Zout has its phase too. Damping factor = nominal load / |Zout|.

Each sweep is stored as "Left" or "Right", so both channels can be compared.
"""

import cmath
import csv
import math
import os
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
from dut_info import dut_rows
from hs3_common import Aborted, driver_error, wait
from power_tab import LogAxis
from scope_tab import CH_COLORS
from si_units import fmt_freq, parse_freq

OWNER = "Output impedance"
CHANNELS = ["Left", "Right"]
GEN_FMIN, GEN_FMAX = 1.0, 2e6
OPEN_Y = 1e-4          # |1/Z_node − 1/R_L| below this (S): Zout above ~10 kΩ, "open"
NODE_MAX_RS = 10.0     # |Z_node| above 10 × Rs: hardly any current flows, nothing to measure
OPEN_LOAD = 20.0       # Zout above 20 × the load can't be told from no amplifier at all
REPORT_FREQS = (20.0, 1e3, 20e3)


def fmt_ohm(z):
    if z is None or not math.isfinite(z):
        return "open"
    if z >= 999.5e3:
        return f"{z / 1e6:.3g} MΩ"
    if z >= 999.5:
        return f"{z / 1e3:.3g} kΩ"
    if z >= 0.9995:
        return f"{z:.3g} Ω"
    return f"{z * 1e3:.3g} mΩ"


def fmt_df(df):
    if df is None or not math.isfinite(df):
        return "–"
    return f"{df:.3g}"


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


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class ZoutWorker(QThread):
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
        stop = lambda: self._stop                     # noqa: E731
        try:
            self.status.emit("Opening instrument…")
            dev = (SimInjection(c.rs, c.load, c.channel, c.resolution) if c.simulate
                   else bode_hs3.HS3(c.resolution))
            dev.should_stop = stop
            rng = [dev.set_range(0, 8), dev.set_range(1, 0.8)]
            dev.set_generator_trigger(False)
            dev.start_generator(c.freqs[0], c.amplitude)
            self.status.emit("Sweeping…")
            for i, f in enumerate(c.freqs):
                if self._stop:
                    break
                f_act = dev.set_frequency(f)
                wait(0.03 if c.simulate else 0.05 + 5.0 / f_act, stop)
                H, v1, v2, clip, caps = 0j, 0.0, 0.0, False, 0
                for _ in range(c.averages):
                    r = bode_hs3.measure_point(dev, f_act, c, rng)
                    H += h_from_point(r)
                    v1, v2 = v1 + r["vin_pk"], v2 + r["vout_pk"]
                    clip = clip or r["clip_ch1"] or r["clip_ch2"]
                    caps += r["captures"]
                H, v1, v2 = H / c.averages, v1 / c.averages, v2 / c.averages
                zn = node_impedance(H, c.rs)
                self.point.emit(dict(
                    ch=c.channel, run=c.run, freq=f_act, H=H, v1=v1, v2=v2, znode=zn,
                    zout=output_impedance(H, c.rs, c.load), clip=clip, captures=caps,
                    range1=rng[0], range2=rng[1]))
                self.progress.emit(i + 1, len(c.freqs))
            self.status.emit("Stopped" if self._stop else "Done")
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
        self.cfg = None

        # ---- settings ----
        self.channel = QComboBox()
        self.channel.addItems(CHANNELS)
        self.channel.setToolTip("The channel being measured; its sweep replaces the stored one.\n"
                                "Measure Left, rewire, then Right: both stay on the plot.")
        self.rs = QDoubleSpinBox()
        self.rs.setRange(1, 1000)
        self.rs.setDecimals(2)
        self.rs.setValue(22.0)
        self.rs.setSuffix(" Ω")
        self.rs.setToolTip("Series resistor between the generator and the amplifier output\n"
                           "(10–47 Ω, ≥ 1 W). Enter its value measured with a multimeter:\n"
                           "the result scales with it.")
        self.load = QDoubleSpinBox()
        self.load.setRange(0, 1000)
        self.load.setDecimals(2)
        self.load.setValue(8.0)
        self.load.setSuffix(" Ω")
        self.load.setSpecialValueText("none")
        self.load.setToolTip("The dummy load on the amplifier output during the measurement,\n"
                             "measured with a multimeter (0 = none). It is taken out of the\n"
                             "result, so Zout is the amplifier alone.")
        self.fstart = QLineEdit("20")
        self.fstop = QLineEdit("100k")
        for w in (self.fstart, self.fstop):
            w.setToolTip("Hz, e.g. 20, 1k, 100k")
        self.ppd = QSpinBox()
        self.ppd.setRange(2, 30)
        self.ppd.setValue(6)
        self.ppd.setToolTip("Points per decade (log-even)")
        self.amplitude = QDoubleSpinBox()
        self.amplitude.setRange(0.05, 12)
        self.amplitude.setDecimals(2)
        self.amplitude.setValue(2.0)
        self.amplitude.setSuffix(" V pk")
        self.amplitude.setToolTip("Generator level. 2 V pk through 22 Ω gives ~20 mA into the\n"
                                  "output: a few mV at the output, harmless for the amplifier.\n"
                                  "More gives less noise; limited on the Amplifier tab.")
        self.averages = QSpinBox()
        self.averages.setRange(1, 16)
        self.averages.setValue(2)
        self.averages.setToolTip("Measurements averaged per frequency (complex). The amplifier's\n"
                                 "own hum and noise are at the output too: average more if the\n"
                                 "curve is noisy.")
        self.resolution = QComboBox()
        self.resolution.addItems(["12", "14", "16"])
        self.resolution.setCurrentText("14")
        self.resolution.setToolTip("14 bit (max 3.125 MSa/s) suits 20 Hz – 100 kHz. 16 bit is\n"
                                   "too slow (195 kSa/s) above ~10 kHz.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Channel", self.channel)
        form.addRow("Series resistor Rs", self.rs)
        form.addRow("Dummy load", self.load)
        form.addRow("Start frequency", self.fstart)
        form.addRow("Stop frequency", self.fstop)
        form.addRow("Points / decade", self.ppd)
        form.addRow("Amplitude", self.amplitude)
        form.addRow("Averages", self.averages)
        form.addRow("Resolution (bit)", self.resolution)
        form.addRow(self.simulate)
        box = QGroupBox("Sweep")
        box.setLayout(form)

        wiring = QLabel(
            "<b>Wiring</b> (one channel at a time): amplifier on, its <b>input shorted</b>, "
            "dummy load on the output.<br>Generator → CH1, and through Rs → amplifier "
            "output → CH2.")
        wiring.setWordWrap(True)
        sketch = QLabel("<pre style='font-family: Consolas, monospace;'>"
                        "AWG ─┬──────────► CH1\n"
                        "     └─ Rs ─┬───► CH2\n"
                        "            ├─ amp output\n"
                        "            └─ load ─ ⏚</pre>")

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

        left = QVBoxLayout()
        for w in (wiring, sketch, box):
            left.addWidget(w)
        left.addLayout(row1)
        left.addLayout(row2)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(sum_box)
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
        for p in (self.zplot, self.pplot):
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
        self.cursor = QLabel(" ")
        self.cursor.setStyleSheet("font-family: Consolas, monospace;")
        for p in (self.zplot, self.pplot):
            p.scene().sigMouseMoved.connect(lambda pos, p=p: self._on_mouse(p, pos))
        right = QVBoxLayout()
        right.addWidget(self.zplot, 3)
        right.addWidget(self.pplot, 2)
        right.addWidget(self.cursor)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self.update_from_setup()

    # ------------------------------------------------------------------ setup
    def _nominal(self):
        return self.setup.load_ohm() if self.setup is not None else 8.0

    def update_from_setup(self):
        if self.setup is not None:
            lim = self.setup.gen_limit_vpk()
            self.amplitude.setMaximum(min(12.0, lim))
        self._update_summary()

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
        cfg = SimpleNamespace(
            freqs=freqs, channel=self.channel.currentIndex(), rs=self.rs.value(),
            load=self.load.value(), amplitude=self.amplitude.value(),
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
        self._redraw()
        self.progress.setRange(0, len(freqs))
        self.progress.setValue(0)
        self.worker = ZoutWorker(cfg)
        self.worker.point.connect(self._on_point)
        self.worker.progress.connect(lambda i, n: self.progress.setValue(i))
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

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.clear_btn.setEnabled(not running)
        for w in (self.channel, self.rs, self.load, self.fstart, self.fstop, self.ppd,
                  self.amplitude, self.averages, self.resolution, self.simulate):
            w.setEnabled(not running)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Output impedance sweep failed", msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        self.save_btn.setEnabled(any(self.data.values()))
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        pts = self.data[self.cfg.channel] if self.cfg else []
        if pts and all(p["zout"] is None for p in pts):
            self.status.setText(self.status.text() + "  ⚠ Zout reads open everywhere: is the "
                                "amplifier on and connected to Rs and CH2?")
        elif any(p["clip"] for p in pts):
            self.status.setText(self.status.text() + "  ⚠ some points clipped: lower the "
                                "amplitude.")

    def clear(self):
        self._runs = {}
        self.data = {0: [], 1: []}
        self._redraw()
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
        for ch in (0, 1):
            pts = [p for p in self.data[ch] if p["zout"] is not None and not p["clip"]]
            self.zcurves[ch].setData([p["freq"] for p in pts], [abs(p["zout"]) for p in pts])
            self.pcurves[ch].setData([p["freq"] for p in pts],
                                     [math.degrees(cmath.phase(p["zout"])) for p in pts])
        self._update_summary()

    def _update_summary(self):
        nom = self._nominal()
        lines = []
        for ch in (0, 1):
            pts = self.data[ch]
            if not pts:
                continue
            col = theme.map_color(CH_COLORS[ch])
            lines.append(f"<b style='color:{col}'>{CHANNELS[ch]}</b>")
            for f in REPORT_FREQS:
                z = interp_abs(pts, f)
                if z is not None:
                    lines.append(f"&nbsp;&nbsp;{fmt_freq(f)}: {fmt_ohm(z)} · DF {fmt_df(nom / z)}")
            band = [abs(p["zout"]) for p in pts if p["zout"] is not None and not p["clip"]
                    and 20 * 0.98 <= p["freq"] <= 20e3 * 1.02]
            if band:
                lines.append(f"&nbsp;&nbsp;20 Hz – 20 kHz: {fmt_ohm(min(band))} … "
                             f"{fmt_ohm(max(band))}")
        z0 = interp_abs(self.data[0], 1e3)
        z1 = interp_abs(self.data[1], 1e3)
        if z0 and z1:
            lines.append(f"Right / Left at 1 kHz: {z1 / z0:.2f}×")
        if lines:
            lines.append(f"<span style='color:gray'>DF = {nom:g} Ω (Amplifier tab) ÷ |Zout|</span>")
        self.summary.setText("<br>".join(lines))

    def _on_mouse(self, plot, pos):
        if not plot.sceneBoundingRect().contains(pos):
            return
        x = 10 ** plot.getPlotItem().vb.mapSceneToView(pos).x()
        parts = []
        for ch in (0, 1):
            pts = [p for p in self.data[ch] if p["zout"] is not None]
            if not pts:
                continue
            p = min(pts, key=lambda p: abs(math.log10(p["freq"] / x)))
            z = p["zout"]
            parts.append(f"{CHANNELS[ch]} {fmt_freq(p['freq'])}: {fmt_ohm(abs(z))} "
                         f"{math.degrees(cmath.phase(z)):+.0f}° DF {fmt_df(self._nominal() / abs(z))}")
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
                w.writerows(dut_rows(getattr(self, "setup", None)))
                w.writerow(["# Output impedance (injection)", time.strftime("%Y-%m-%d %H:%M:%S"),
                            f"Rs {self.rs.value():g} ohm", f"load {self.load.value():g} ohm",
                            f"nominal {nom:g} ohm"])
                w.writerow(["channel", "freq_hz", "zout_ohm", "zout_phase_deg", "damping_factor",
                            "znode_ohm", "h_db", "h_deg", "v1_pk", "v2_pk", "clipped"])
                for ch in (0, 1):
                    for p in self.data[ch]:
                        z, zn, H = p["zout"], p["znode"], p["H"]
                        w.writerow([CHANNELS[ch], p["freq"],
                                    abs(z) if z is not None else "open",
                                    math.degrees(cmath.phase(z)) if z is not None else "",
                                    nom / abs(z) if z else "",
                                    abs(zn) if zn is not None else "",
                                    20 * math.log10(max(abs(H), 1e-15)),
                                    math.degrees(cmath.phase(H)), p["v1"], p["v2"],
                                    "yes" if p["clip"] else "no"])
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        self.status.setText(f"Saved {path}")
