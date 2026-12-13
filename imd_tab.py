"""
IMD tab: two-tone intermodulation distortion (SMPTE, DIN, CCIF / DFD); analysis in imd_analysis.py.

The generator plays one arbitrary buffer (262 144 points at 3.125 MSa/s, so 11.92 Hz per
buffer) holding both tones; the scope captures 131 072 points at 97.66 kSa/s, 16 bit. Both come
from the HS3's one clock, so every tone and product sits exactly on a known frequency.

Wiring
  Stereo     generator to both amplifier inputs (T-piece); left output → CH1, right → CH2.
  Reference  one channel: generator to the amplifier input and to CH1; its output → CH2. The
             products already in the generator's signal are taken out (SMPTE / DIN).
"""

import array
import csv
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import bode_hs3
import imd_analysis as ia
import theme
from dut_info import dut_rows
from hs3_common import Aborted, driver_error, wait
from power_tab import LogAxis
from scope_tab import CH_COLORS
from thd_tab import HS3_RANGES
from si_units import fmt_freq

OWNER = "IMD"
FA = 3.125e6               # generator sample rate: 50 MHz / 16
N_BUF = 262144             # generator buffer (its maximum)
FS = 97656.25              # scope sample rate (16 bit): 50 MHz / 512
N_REC = 131072             # scope record: 1.34 s, 16 buffers, 0.75 Hz bins
N_PROBE = 32768            # shorter record for the gain measurement
PROBE_VPK = 0.05           # generator peak for the gain measurement
RESOLUTION = 16
SETTLE = 0.5               # seconds after a level change
CLIP_FRACTION = 0.99
MODES = ["Stereo (both outputs)", "Reference (CH1 = input)"]
METHOD_KEYS = list(ia.METHODS)


def fmt_val(v, ok):
    """'0.123 % (−58.2 dB)', with '<' for an upper limit."""
    lt = "" if ok else "< "
    p = ia.pct(v)
    ps = f"{p:.3f}" if p < 1 else f"{p:.2f}"
    return f"{lt}{ps} % ({ia.db(v):.1f} dB)"


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
class ImdHS3(bode_hs3.HS3):
    """bode_hs3.HS3 (both channels, DC, block mode) with the generator in arbitrary mode."""

    def __init__(self):
        super().__init__(RESOLUTION)
        lt = self.lt
        self.gen.signal_type = lt.ST_ARBITRARY
        self.gen.frequency_mode = lt.FM_SAMPLERATE
        self.gen.frequency = FA
        self.fa = self.gen.frequency

    def load(self, buf):
        self.gen.set_data(array.array("f", np.asarray(buf, dtype=np.float32)))

    def start(self, amplitude):
        self.gen.amplitude = amplitude
        self.gen.offset = 0
        self.gen.output_enable = True
        self.gen.start()


class SimImd:
    """Simulated: the generator with a little 2nd-order distortion of its own (≈ 0.1 % SMPTE at
    1 V pk, like the HS3), and the stereo tube amplifier of the THD vs power tab (gain ~20, soft
    clipping, H2; the right channel with more H2)."""

    GEN_H2 = 6e-4          # per volt

    def __init__(self, cfg):
        self.cfg = cfg
        self.fa = FA
        self.rng = np.random.default_rng()
        self.rng_v = [8.0, 8.0]
        self.buf = np.zeros(N_BUF)
        self.amp = 0.0
        self.should_stop = None

    def ranges(self, ch):
        return list(HS3_RANGES)

    def set_range(self, ch, r):
        self.rng_v[ch] = min(x for x in HS3_RANGES if x >= r * 0.9999)
        return self.rng_v[ch]

    def load(self, buf):
        self.buf = np.asarray(buf, dtype=float)

    def start(self, amplitude):
        self.amp = amplitude

    def set_amplitude(self, a):
        self.amp = a

    @staticmethod
    def amplifier(x, ch):
        gain, vmax, h2 = (20.0, 12.0, 0.04) if ch == 0 else (18.5, 11.0, 0.09)
        y = vmax * np.tanh(gain * x / vmax)
        return y + h2 * y * y / vmax

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        time.sleep(min(n / fs, 0.15))
        t0 = self.rng.uniform(0, N_BUF / self.fa)
        idx = ((t0 + np.arange(n) / fs) * self.fa).astype(np.int64) % N_BUF
        x = self.amp * self.buf[idx]
        x = x + self.GEN_H2 * x * x
        if self.cfg.reference:
            ys = [x, self.amplifier(x, 0)]
        else:
            ys = [self.amplifier(x, 0), self.amplifier(x, 1)]
        out = []
        tm = np.arange(n) / fs
        for ch, y in enumerate(ys):
            y = y - y.mean() + self.rng.normal(0, 0.3e-3, n)
            y = y + 0.4e-3 * np.cos(2 * np.pi * 50.0 * tm + self.rng.uniform(0, 6.3))
            r = self.rng_v[ch]
            q = 2 * r / 2 ** RESOLUTION
            out.append(np.clip(np.round(y / q) * q, -r, r - q))
        return fs, out[0], out[1]

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class ImdWorker(QThread):
    level = Signal(float, float, float)     # generator V pk, gain, equivalent-sine power
    result = Signal(object)
    progress = Signal(int, int)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False

    def stop(self):
        self._stop = True

    def _capture(self, dev, n, rng, autorange=True):
        for attempt in range(7):
            fs, x1, x2 = dev.acquire(FS, n)
            if not autorange or attempt == 6:
                break
            changed = False
            for ch, x in enumerate((x1, x2)):
                new = bode_hs3.autorange(dev, ch, float(np.max(np.abs(x))), rng[ch])
                if new is not None:
                    rng[ch] = dev.set_range(ch, new)
                    changed = True
            if not changed:
                break
        clip = [float(np.max(np.abs(x))) >= CLIP_FRACTION * rng[ch]
                for ch, x in enumerate((x1, x2))]
        return fs, (np.asarray(x1, float), np.asarray(x2, float)), clip

    def run(self):
        c = self.cfg
        dev = None
        stop = lambda: self._stop                     # noqa: E731
        try:
            self.status.emit("Opening instrument…")
            dev = SimImd(c) if c.simulate else ImdHS3()
            dev.should_stop = stop
            _, f1, f2, ratio = ia.METHODS[c.method]
            c1, c2, f1a, f2a = ia.plan(f1, f2, dev.fa, N_BUF)
            buf, a1, a2 = ia.two_tone_buffer(c1, c2, ratio, N_BUF)
            dev.load(buf)
            comps = ia.components(c.method, f1a, f2a)
            freqs = [a * f1a + b * f2a for _, a, b in comps]
            rng = [dev.set_range(0, 8), dev.set_range(1, 8)]

            # level: gain at f2 with a small signal, then the equivalent sine of the power
            self.status.emit("Measuring the gain…")
            probe = min(PROBE_VPK, c.gen_limit)
            dev.start(probe)
            wait(0.05 if c.simulate else SETTLE, stop)
            fs, xs, _ = self._capture(dev, N_PROBE, rng)
            v = [abs(ia.phasors(x, fs, [f2a])[0]) for x in xs]
            if c.reference:
                gain = v[1] / max(v[0], 1e-12)
            else:
                gain = max(v) / (probe * a2)
            if gain < 0.1 or max(v) < 1e-4:
                raise RuntimeError(
                    f"Hardly any signal at the output ({max(v) * 1e3:.2f} mV at "
                    f"{fmt_freq(f2a)} for {probe * 1e3:.0f} mV pk from the generator). "
                    "Check the wiring, and that the amplifier is on.")
            vpk_eq = math.sqrt(2 * c.power * c.load)
            amp = min(vpk_eq / gain, c.gen_limit)
            p_act = (amp * gain) ** 2 / 2 / c.load
            dev.set_amplitude(amp)
            self.level.emit(amp, gain, p_act)
            wait(0.05 if c.simulate else SETTLE, stop)
            fs, xs, clip = self._capture(dev, N_PROBE, rng)

            rnd = 0
            while not self._stop:
                rnd += 1
                self.status.emit("Measuring…" if rnd == 1 else f"Measuring (round {rnd})…")
                caps = {0: [], 1: []}
                spec = [np.zeros(N_REC // 2 + 1), np.zeros(N_REC // 2 + 1)]
                w = ia.bh4(N_REC)
                clipped = [False, False]
                for k in range(c.averages):
                    fs, xs, clip = self._capture(dev, N_REC, rng, autorange=False)
                    for ch in (0, 1):
                        caps[ch].append(ia.phasors(xs[ch], fs, freqs, w))
                        spec[ch] += np.abs(np.fft.rfft(xs[ch] * w)) ** 2
                        clipped[ch] = clipped[ch] or clip[ch]
                    self.progress.emit(k + 1, c.averages)
                chans = {}
                timing = caps[0]                       # one time base for both channels
                for ch in (0, 1):
                    m, se = ia.average(ia.align(caps[ch], comps, timing))
                    chans[ch] = dict(mean=m, se=se, raw_mean=m)
                if c.reference:
                    m, se = ia.subtract_input(comps, chans[1]["mean"], chans[1]["se"],
                                              chans[0]["mean"], chans[0]["se"])
                    chans[1] = dict(mean=m, se=se, raw_mean=chans[1]["mean"])
                for ch in (0, 1):
                    mags, ok = ia.magnitudes(chans[ch]["mean"], chans[ch]["se"])
                    chans[ch].update(mags=mags, ok=ok,
                                     res=ia.results(c.method, comps, mags, ok),
                                     spectrum=np.sqrt(spec[ch] / c.averages) * 2 / w.sum(),
                                     clip=clipped[ch], range=rng[ch])
                self.result.emit(dict(
                    run=c.run, method=c.method, comps=comps, freqs=freqs, f1=f1a, f2=f2a,
                    fs=fs, spec_f=np.fft.rfftfreq(N_REC, 1 / fs), chans=chans,
                    averages=c.averages, round=rnd))
                if not c.repeat:
                    break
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
class ImdTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None
        self.worker = None
        self._holding = False
        self._run = 0
        self.cfg = None
        self.last = None
        self.level = None

        # ---- settings ----
        self.method = QComboBox()
        for k in METHOD_KEYS:
            self.method.addItem(ia.METHODS[k][0], k)
        self.method.setToolTip(
            "SMPTE: 60 Hz + 7 kHz at 4:1, sidebands of 7 kHz (the HS3 plays 59.6 + 6997.6 Hz).\n"
            "DIN: 250 Hz + 8 kHz at 4:1. Both show output-transformer and power-supply\n"
            "modulation. CCIF / DFD: 19 + 20 kHz at equal level: high-frequency non-linearity,\n"
            "the products fall at 1 kHz and around the tones.")
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Stereo: generator to both inputs, left output → CH1, right → CH2.\n"
            "Reference: one channel; generator to its input and to CH1, its output → CH2. The\n"
            "generator's own products (≈ 0.1 % SMPTE) are subtracted: use it below ~0.3 %.\n"
            "SMPTE and DIN only.")
        self.power = QDoubleSpinBox()
        self.power.setRange(0.01, 100)
        self.power.setDecimals(2)
        self.power.setValue(1.0)
        self.power.setSuffix(" W")
        self.power.setToolTip("Level as the power of a sine with the same peak (IEC): the two\n"
                              "tones together reach the peak of that sine. Set from a gain\n"
                              "measurement first; limited on the Amplifier tab.")
        self.averages = QSpinBox()
        self.averages.setRange(1, 32)
        self.averages.setValue(4)
        self.averages.setToolTip("Captures of 1.34 s averaged as complex numbers (lined up on the\n"
                                 "tones): noise and hum fall with √averages, the products stay.\n"
                                 "With 1 there is no scatter to test against: every product then\n"
                                 "counts as measured. Use 2 or more to see the upper limits.")
        self.repeat = QCheckBox("Repeat until Stop")
        self.repeat.setToolTip("Measure again and again: watch the IMD while adjusting bias or\n"
                               "balance.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Method", self.method)
        form.addRow("Mode", self.mode)
        form.addRow("Output power", self.power)
        form.addRow("Averages", self.averages)
        form.addRow(self.repeat)
        form.addRow(self.simulate)
        box = QGroupBox("Measurement")
        box.setLayout(form)
        for w in (self.method, self.mode):
            w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            w.setMinimumContentsLength(12)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.mode.currentIndexChanged.connect(self._method_changed)

        self.wiring = QLabel()
        self.wiring.setWordWrap(True)

        self.start_btn = QPushButton("Measure")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.save_btn = QPushButton("Save CSV…")
        self.save_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.save_btn.clicked.connect(self.save_csv)
        row1 = QHBoxLayout()
        row1.addWidget(self.start_btn)
        row1.addWidget(self.stop_btn)
        self.progress = QProgressBar()
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)

        self.table = QTableWidget(0, 3)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        left = QVBoxLayout()
        left.addWidget(self.wiring)
        left.addWidget(box)
        left.addLayout(row1)
        left.addWidget(self.save_btn)
        left.addWidget(self.progress)
        left.addWidget(self.status)
        left.addWidget(self.table)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)

        # ---- plots ----
        self.zoom = pg.PlotWidget()
        self.full = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_freq)})
        self.full.setLogMode(x=True, y=False)
        for p in (self.zoom, self.full):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(55)
            p.getAxis("left").enableAutoSIPrefix(False)
            p.setLabel("left", "dB re f2")
        self.zoom.getAxis("bottom").enableAutoSIPrefix(False)
        self.zoom.setLabel("bottom", "Frequency", units="Hz")
        self.full.setLabel("bottom", "Frequency")
        self.curves, self.marks, self.fcurves = {}, {}, {}
        for ch in (0, 1):
            pen = pg.mkPen(CH_COLORS[ch], width=1)
            self.curves[ch] = self.zoom.plot(pen=pen)
            self.fcurves[ch] = self.full.plot(pen=pen)
            self.fcurves[ch].setClipToView(True)
            self.marks[ch] = pg.ScatterPlotItem(size=9, pen=pg.mkPen(CH_COLORS[ch], width=1.5),
                                                brush=None)
            self.zoom.addItem(self.marks[ch])
        self.key = QLabel(" ")
        self.key.setTextFormat(Qt.RichText)
        right = QVBoxLayout()
        right.addWidget(self.zoom, 3)
        right.addWidget(self.full, 2)
        right.addWidget(self.key)

        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self._method_changed()

    # ------------------------------------------------------------------ setup
    def _load(self):
        return self.setup.load_ohm() if self.setup is not None else 8.0

    def update_from_setup(self):
        if self.setup is not None:
            self.power.setMaximum(max(0.01, self.setup.max_power_w()))

    def _method_key(self):
        return self.method.currentData()

    def _reference(self):
        return self.mode.currentIndex() == 1

    def _method_changed(self):
        ccif = self._method_key() == "ccif"
        if ccif and self._reference():
            self.mode.setCurrentIndex(0)        # re-enters with stereo
            return
        self.mode.model().item(1).setEnabled(not ccif)
        if self._reference():
            self.wiring.setText(
                "<b>Wiring</b> (one channel): generator → the amplifier input <b>and</b> CH1; "
                "its output (on the load) → CH2.")
        else:
            self.wiring.setText(
                "<b>Wiring</b>: generator → both amplifier inputs (T-piece); left output → "
                "CH1, right output → CH2, each on its load.")
        self._update_key()

    def _update_key(self):
        names = (("Input (CH1)", "Output (CH2)") if self._reference()
                 else ("Left (CH1)", "Right (CH2)"))
        self.key.setText("&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{theme.map_color(CH_COLORS[ch])}'>—— {names[ch]}</span>"
            for ch in (0, 1)) + "&nbsp;&nbsp;&nbsp;○ products (△ in the noise: upper limit)")

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        s = self.setup
        self._run += 1
        cfg = SimpleNamespace(
            run=self._run, method=self._method_key(), reference=self._reference(),
            power=self.power.value(), load=self._load(),
            gen_limit=s.gen_limit_vpk() if s is not None else 12.0,
            averages=self.averages.value(), repeat=self.repeat.isChecked(),
            simulate=self.simulate.isChecked())
        if not cfg.simulate and self.busy is not None:
            if not self.busy.try_acquire(OWNER):
                msg = f"The HS3 is in use by the {self.busy.owner}. Stop it there first."
                self.status.setText(msg)
                QMessageBox.warning(self, "Instrument busy", msg)
                return
            self._holding = True
        self.cfg = cfg
        self.level = None
        self.last = None                  # a failed run must not leave the old result to save
        self.save_btn.setEnabled(False)
        self.progress.setRange(0, cfg.averages)
        self.progress.setValue(0)
        self.worker = ImdWorker(cfg)
        self.worker.level.connect(lambda v, g, p, r=cfg.run: self._on_level(r, v, g, p))
        self.worker.result.connect(self._on_result)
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
        for w in (self.method, self.mode, self.power, self.averages, self.repeat,
                  self.simulate):
            w.setEnabled(not running)

    def _on_failed(self, msg):
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "IMD measurement failed", msg)

    def _on_finished(self):
        self._release()
        self._set_running(False)
        self.save_btn.setEnabled(self.last is not None)
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")
        if self.last is not None and any(c["clip"] for c in self.last["chans"].values()):
            self.status.setText(self.status.text() + "  ⚠ clipped: lower the power.")

    def _on_level(self, run, vpk, gain, p):
        if run != self._run:
            return
        self.level = (vpk, gain, p)
        if p < self.power.value() * 0.98:
            self.status.setText(f"Generator limit: {p:.3g} W instead of "
                                f"{self.power.value():g} W. Measuring…")

    # ------------------------------------------------------------------ results
    def _on_result(self, r):
        if r["run"] != self._run:
            return
        self.last = r
        self.last["reference"] = self.cfg.reference
        self.last["level"] = self.level
        self._draw()
        self._fill_table()
        self.save_btn.setEnabled(True)

    def _ref_mag(self, r, ch):
        return abs(r["chans"][ch]["raw_mean"][1])            # f2

    def _draw(self):
        r = self.last
        f = r["spec_f"]
        smpte = ia.kind(r["method"]) == "smpte"
        if smpte:
            lo, hi = r["f2"] - 4.6 * r["f1"], r["f2"] + 4.6 * r["f1"]
        else:
            lo, hi = 3 * r["f1"] - 2 * r["f2"] - 800, 3 * r["f2"] - 2 * r["f1"] + 800
        sel = (f >= lo) & (f <= hi)
        for ch in (0, 1):
            c = r["chans"][ch]
            ref = max(self._ref_mag(r, ch), 1e-12)
            spec_db = 20 * np.log10(np.maximum(c["spectrum"], 1e-12) / ref)
            self.curves[ch].setData(f[sel], spec_db[sel])
            pos = f > 0
            self.fcurves[ch].setData(f[pos], spec_db[pos])
            pts = []
            for i, ((lab, a, b), fr) in enumerate(zip(r["comps"], r["freqs"])):
                if i < 2 or not lo <= fr <= hi:
                    continue
                pts.append(dict(pos=(fr, ia.db(c["mags"][i] / ref)),
                                symbol="o" if c["ok"][i] else "t1"))
            self.marks[ch].setData(pts, pen=pg.mkPen(theme.map_color(CH_COLORS[ch]), width=1.5),
                                   brush=None)
        self.zoom.setXRange(lo, hi, padding=0.02)
        self.full.setXRange(math.log10(20), math.log10(r["fs"] / 2), padding=0.01)
        self.zoom.setYRange(-130, 5, padding=0)
        self.full.setYRange(-130, 20, padding=0)        # f1 is 12 dB above f2 (4:1)
        self._update_key()

    def _fill_table(self):
        r = self.last
        ref = r["reference"]
        # reference mode: the output with the generator's products taken out, and the
        # generator's own (the input) for comparison
        heads = ["", "Output (CH2)", "Generator (CH1)"] if ref else ["", "Left (CH1)",
                                                                     "Right (CH2)"]
        chs = [1, 0] if ref else [0, 1]
        rows = []
        if ia.kind(r["method"]) == "smpte":
            rows = [("Total (rms)", "total"), ("Arithmetic sum", "arith"),
                    ("d2  f2 ± f1", "d2"), ("d3  f2 ± 2·f1", "d3"), ("d4  f2 ± 3·f1", "d4"),
                    ("d5  f2 ± 4·f1", "d5"), ("2·f1 re f1", "2f1"), ("3·f1 re f1", "3f1")]
        else:
            rows = [("DFD total", "total"), ("d2  f2 − f1 (DFD)", "d2"),
                    ("d3  2f1−f2, 2f2−f1", "d3"), ("d5  3f1−2f2, 3f2−2f1", "d5"),
                    ("d2 CCIF (re one tone)", "ccif_d2")]
        self.table.clear()
        self.table.setColumnCount(len(heads))
        self.table.setHorizontalHeaderLabels(heads)
        self.table.setRowCount(len(rows) + 2)
        bold = QFont()
        bold.setBold(True)
        for i, (lab, key) in enumerate(rows):
            it = QTableWidgetItem(lab)
            if i == 0:
                it.setFont(bold)
            self.table.setItem(i, 0, it)
            for j, ch in enumerate(chs):
                v, ok = r["chans"][ch]["res"][key]
                it = QTableWidgetItem(fmt_val(v, ok))
                if i == 0:
                    it.setFont(bold)
                self.table.setItem(i, j + 1, it)
        n = len(rows)
        self.table.setItem(n, 0, QTableWidgetItem(f"f1 = {r['f1']:.1f} Hz (V pk)"))
        self.table.setItem(n + 1, 0, QTableWidgetItem(f"f2 = {r['f2']:.1f} Hz (V pk)"))
        for j, ch in enumerate(chs):
            m = r["chans"][ch]["raw_mean"]
            self.table.setItem(n, j + 1, QTableWidgetItem(f"{abs(m[0]):.3f} V"))
            self.table.setItem(n + 1, j + 1, QTableWidgetItem(f"{abs(m[1]):.3f} V"))
        self.table.resizeRowsToContents()
        h = self.table.horizontalHeader().height() + 2 * self.table.frameWidth()
        self.table.setFixedHeight(h + sum(self.table.rowHeight(i)
                                          for i in range(self.table.rowCount())))
        lvl = r.get("level")
        if lvl:
            vpk, gain, p = lvl
            self.status.setText(self.status.text().split("  (")[0] +
                                f"  ({p:.3g} W equivalent sine, generator {vpk:.3f} V pk, "
                                f"gain {20 * math.log10(max(gain, 1e-9)):.1f} dB, "
                                f"{r['averages']} captures)")

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "key"):
            self._update_key()
            if self.last is not None:
                self._draw()
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def save_csv(self):
        r = self.last
        if r is None:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, "Save IMD", os.path.join(settings_store.default_folder(), "imd.csv"),
            "CSV (*.csv)")
        if not path:
            return
        names = ("input CH1", "output CH2") if r["reference"] else ("left CH1", "right CH2")
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None)))
                lvl = r.get("level") or (float("nan"),) * 3
                w.writerow(["# IMD", ia.METHODS[r["method"]][0], time.strftime("%Y-%m-%d %H:%M:%S"),
                            "reference" if r["reference"] else "stereo",
                            f"power {lvl[2]:.4g} W", f"generator {lvl[0]:.4g} V pk",
                            f"averages {r['averages']}"])
                w.writerow(["channel", "component", "freq_hz", "v_pk", "db_re_f2", "measured"])
                for ch in (0, 1):
                    c = r["chans"][ch]
                    ref = max(abs(c["raw_mean"][1]), 1e-12)
                    for i, ((lab, a, b), fr) in enumerate(zip(r["comps"], r["freqs"])):
                        w.writerow([names[ch], lab.replace("−", "-").replace("·", "*"), fr,
                                    c["mags"][i], ia.db(c["mags"][i] / ref),
                                    "yes" if c["ok"][i] else "upper limit"])
                w.writerow([])
                w.writerow(["channel", "result", "percent", "db", "measured"])
                for ch in (0, 1):
                    for key, (v, ok) in r["chans"][ch]["res"].items():
                        w.writerow([names[ch], key, ia.pct(v), ia.db(v),
                                    "yes" if ok else "upper limit"])
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        self.status.setText(f"Saved {path}")
