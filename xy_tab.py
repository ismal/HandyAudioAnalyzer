"""
XY transfer tab: the amplifier's transfer curve with the linear part removed (xy_analysis.py).

  Input and output   generator to the amplifier input and CH1 (T-piece), the output on its load
                     to CH2: output against the input, lined up for the amplifier's phase shift
  Both outputs       generator to both inputs, the outputs to CH1 / CH2: each output against its
                     own fundamental (the generator's distortion, about 0.03 %, is negligible here)

A sine (default 1 kHz) at the chosen output power; 14 bit, up to 3.125 MSa/s, every cycle of a
record folded into one and averaged over the captures. The lower plot is the deviation from a
straight line fitted over 20 … 60 % of the peak: a step or kink around zero is crossover
distortion (bias too cold), bending at the ends is compression or clipping, a difference between
the + and − ends is asymmetry (one side flattening first, e.g. grid current in the driver).
"""

import csv
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QVBoxLayout, QWidget,
)

import theme
from levels import PowerSpin
from dut_info import dut_rows
import xy_analysis as xa
from hs3_common import Aborted, driver_error
from power_tab import fmt_w
from si_units import fmt_freq, parse_freq
from step_tab import (
    CLIMB_LAST, RERANGE_MAX, SimStep, StepHS3, StepWorker, redraw_keeping_view,
    yes_no)
from thd_tab import CH_COLORS

OWNER = "XY transfer"
MODES = ["Input (CH1) and output (CH2)", "Both outputs (CH1, CH2)"]
N_REC = 131072
CYCLES = 20               # at least this many cycles per record
PEAK_MARGIN = 2.0         # raw sample peak: power allowed over the limit (HIS9-7)
KINK_MIN_F = 200.0        # Hz: below it a kink, and none, is said with a caution (TS19-4,
                          # SQ20-2)
REF_COLOR = "#7f7f7f"


# --------------------------------------------------------------------------- #
# Simulated amplifier
# --------------------------------------------------------------------------- #
class SimXY(SimStep):
    """Two channels of a push-pull tube amplifier: the left one biased a little cold (a
    crossover kink), the right one flattening its positive peaks first (grid current in the
    driver); both with soft clipping and a small delay."""

    XY = [dict(gain=20.0, k=0.15, w=0.4, vpos=12.0, vneg=12.0, tau=8e-6),
          dict(gain=18.5, k=0.02, w=0.4, vpos=8.5, vneg=11.0, tau=10e-6)]

    @classmethod
    def amplifier(cls, x, ch):
        p = cls.XY[ch]
        v = p["gain"] * x
        v = v - p["k"] * p["w"] * np.tanh(v / p["w"])
        return np.where(v > 0, p["vpos"] * np.tanh(v / p["vpos"]),
                        p["vneg"] * np.tanh(v / p["vneg"]))

    def _channel(self, ch, fs, n, t0):
        t = t0 + np.arange(n) / fs
        if self.kind != "Sine":
            return super()._channel(ch, fs, n, t0)
        if self.cfg.mode == 0:
            if ch == 0:
                return self.amp * np.sin(2 * np.pi * self.f * t)
            amp_ch = 0
        else:
            amp_ch = ch
        x = self.amp * np.sin(2 * np.pi * self.f * (t - self.XY[amp_ch]["tau"]))
        return self.amplifier(x, amp_ch)


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class XYWorker(StepWorker):
    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            dev = SimXY(c) if c.simulate else StepHS3()
            dev.should_stop, dev.amp_cap = self._stopping, self._cap_now
            if self._stop:
                raise Aborted
            self._p_actual = None
            self._dead = []
            self._measure(dev)
            if self._stop:
                self.status.emit("Stopped")
            else:
                notes = []
                if self._dead:
                    # "Both outputs": one output has no signal; the other is still shown,
                    # and the '⚠' marks the sequence step 'check' (review XY5-1)
                    notes.append("Hardly any signal at "
                                 + ", ".join(f"CH{ch + 1}" for ch in self._dead)
                                 + " (check the wiring)")
                if self._p_actual is not None and self._p_actual < 0.999 * c.power:
                    # the generator limit cut the level: say what was really delivered, and
                    # the '⚠' marks the sequence step 'check' (review SEQ4-5)
                    notes.append(f"generator limit: {fmt_w(self._p_actual)} instead "
                                 f"of {fmt_w(c.power)}")
                self.status.emit("Done" + (" · ⚠ " + "; ".join(notes) if notes else ""))
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()

    def _sync_after_capture(self, dev, amp, gain=None):
        amp = super()._sync_after_capture(dev, amp, gain)
        if gain is not None and amp is not None:
            self._p_actual = (gain * amp) ** 2 / (2 * self.cfg.load)
        return amp

    def _sync_xy_amp(self, dev, gain, amp, force=False):
        """Adopt changed setup values before a re-levelling / capture, compute the target
        from the current power, load and generator limit, lower the generator at once if
        it is above the new target and update _p_actual from the current load."""
        self._adopt_limit()
        c = self.cfg
        # the tab pushes power and Max. output power together; clamp anyway (HIS8-1)
        target = math.sqrt(2 * min(c.power, c.max_power) * c.load)
        new = min(self._drive_to(target, gain), c.gen_limit)
        changed = False
        if new < amp:
            amp = new
            changed = True
            self._lower_if_above(dev, amp)
        elif force and new != amp:
            amp = new
            changed = True
            self._set_amp(dev, amp)
        self._p_actual = (gain * amp) ** 2 / (2 * c.load)
        if changed:
            self.level.emit(amp, gain)
        return amp

    def _check_xy_power(self, xs, folded, dead, max_power):
        """Stop if a captured output is above Max. output power; the manual says XY warns
        above it (review HIS8-1). Judged on the output's fundamental (folded: the record
        folded into one cycle), the sine whose power is set: the raw sample peak stopped
        the run on a parasitic oscillation or noise burst riding on the peaks, which is
        what XY looks for (review HIS9-7). Clipping never raises the fundamental above the
        unclipped sine's, and a wrong gain raises it as much as the peak. A raw peak at
        more than PEAK_MARGIN times the power still stops."""
        outs = [ch for ch in self.cfg.channels if ch not in dead]
        if outs:
            self._check_output_power(max(abs(xa.fundamental(folded[ch])) for ch in outs),
                                     max_power, square=False)
            self._check_output_power(max(float(np.max(np.abs(xs[ch]))) for ch in outs),
                                     max_power, square=False, margin=PEAK_MARGIN)

    def _measure(self, dev):
        c = self.cfg
        if self._stop:
            raise Aborted
        fs_max = dev.set_resolution(14)
        fs = min(fs_max, N_REC * c.freq / CYCLES)
        rng = [dev.set_range(ch, 8) for ch in (0, 1)]
        outs = [1] if c.mode == 0 else c.channels
        self.status.emit("Measuring the gain…")
        self._adopt_limit()
        probe = self._probe()
        if self._stop:
            raise Aborted
        f = dev.standard("Sine", c.freq, probe)
        self._driven = probe
        self._settle(0.3 + 5 / f, dev)
        # the gain against the amplitude actually driven during the capture, not a
        # re-read probe level (review HIS8-1)
        (fs, xs, _), amps, probe = self._probe_capture(
            dev, 0.3 + 5 / f, lambda: self._capture(dev, fs, N_REC, rng),
            lambda out: [abs(xa.fundamental(xa.fold(x, out[0], f, xa.bins_for(out[0], f))))
                         for x in out[1]], channels=outs)
        m = xa.bins_for(fs, f)
        self.cfg.channels = outs
        gain = self._check_gain(amps, probe)
        if c.mode == 0 and amps[0] < self._quiet(probe):
            # the generator is wired straight to CH1: nothing there means it is unplugged
            raise RuntimeError(
                f"Hardly any signal at CH1 ({amps[0] * 1e3:.2f} mV pk from the generator at "
                f"{probe * 1e3:.0f} mV pk). Check the wiring.")
        # "Both outputs": a channel with hardly any signal (the same criterion as
        # _check_gain, per channel) is named and left out: its own fundamental as the
        # reference is zero and the transfer divides by zero (review XY5-1). Also one below
        # 5 % of the louder channel, as in Square & stability: pickup on an open input, or a
        # dead channel's crosstalk, was shown as a transfer curve, a copy of the other
        # channel's (review HIS10-6, as HIS9-1)
        dead = self._no_signal(amps, probe) if c.mode == 1 else []
        self._dead = dead
        live = [ch for ch in outs if ch not in dead]

        def read():
            (_, x, _), a = self._gain_capture(
                dev, 0.3 + 5 / f, lambda: self._capture(dev, fs, N_REC, rng))
            return output(x), a

        def output(x):
            return max(abs(xa.fundamental(xa.fold(x[ch], fs, f, m))) for ch in live)

        def target():
            return math.sqrt(2 * min(c.power, c.max_power) * c.load)

        def level(gain, amp):
            """The drive for the level wanted now, a raised one climbed to (SQ23-2)."""
            gain, amp = self._follow_up(dev, gain, amp, 0.3 + 5 / f, target, read)
            return gain, self._sync_xy_amp(dev, gain, amp, force=True)

        gain = self._climb(dev, gain, probe, 0.3 + 5 / f, target, read)
        self._adopt_limit()
        amp = min(target() / gain, c.gen_limit, CLIMB_LAST * self._driven)
        self._p_actual = (gain * amp) ** 2 / (2 * c.load)
        self._set_amp(dev, amp)
        self.level.emit(amp, gain)
        self._settle(0.3 + 5 / f, dev)
        gain, amp = level(gain, amp)
        mp0, load0 = c.max_power, c.load
        fs, xs, _ = self._capture(dev, fs, N_REC, rng)
        # a limit lowered during the capture must not stop the run (HIS8-1), nor a changed
        # Load: the loop below measures and checks again (review SQ20-4)
        if c.load == load0:
            self._check_xy_power(xs, [xa.fold(x, fs, f, m) for x in xs], dead,
                                 max(mp0, c.max_power))
        amp = self._sync_after_capture(dev, amp, gain)
        amp_rng = amp                     # the drive the HS3 ranges were set for (HIS10-5)
        rnd, was_other = 0, False
        while not self._stop:
            rnd += 1
            reranged = 0
            if rnd > 1 and self._off_range(dev, xs, rng):
                amp_rng = None                         # set them again (review SQ22-2)
            self.status.emit(f"14 bit · {fs / 1e6:.4g} MSa/s · measuring"
                             + (f" (round {rnd})…" if rnd > 1 else "…"))
            # All captures of one average must be at one amplitude and one setup: if the
            # limit, power or load changes during or between captures, the partial average
            # is discarded and the round restarts at the new target (HIS7-1, HIS7-2).
            while not self._stop:
                gain, amp = level(gain, amp)
                setup0 = (c.power, c.load, c.max_power, c.gen_limit)
                if amp != amp_rng:
                    # The level changed since the ranges were set: a raised limit (followed
                    # here, force=True) clipped every capture of the average on the old
                    # ranges, judged as the amplifier's clipping and by the power check.
                    # Autorange once at the new level; the average keeps one range set
                    # (review HIS10-5).
                    fs, xs, _ = self._capture(dev, fs, N_REC, rng)
                    a1 = self._sync_after_capture(dev, amp, gain)
                    self._adopt_limit()
                    if a1 != amp or (c.power, c.load, c.max_power, c.gen_limit) != setup0:
                        amp = a1                       # changed meanwhile: range again
                        continue
                    self._check_xy_power(xs, [xa.fold(x, fs, f, m) for x in xs], dead,
                                         c.max_power)                     # HIS8-1
                    amp_rng = amp
                sums = [np.zeros(m), np.zeros(m)]
                clipped = [False, False]
                amp_avg = None
                restart = False
                for k in range(c.averages):
                    amp = self._sync_xy_amp(dev, gain, amp)
                    a0 = amp
                    if (amp_avg is not None and a0 != amp_avg) \
                            or (c.power, c.load, c.max_power, c.gen_limit) != setup0:
                        restart = True
                        break
                    fs, xs, clip = self._capture(dev, fs, N_REC, rng, autorange=False)
                    amp = self._sync_after_capture(dev, amp, gain)
                    self._adopt_limit()
                    if amp != a0 or (c.power, c.load, c.max_power, c.gen_limit) != setup0:
                        restart = True                 # changed during the capture
                        break
                    if reranged < RERANGE_MAX and self._off_range(dev, xs, rng, clip):
                        reranged += 1
                        amp_rng, restart = None, True
                        break
                    folded = [xa.fold(x, fs, f, m) for x in xs]
                    self._check_xy_power(xs, folded, dead, c.max_power)    # HIS8-1
                    for ch in (0, 1):
                        ref = folded[0] if c.mode == 0 else folded[ch]
                        sums[ch] += xa.align_to(folded[ch], xa.fundamental(ref))
                        clipped[ch] = clipped[ch] or clip[ch]
                    amp_avg = a0
                    self.progress.emit(k + 1, c.averages)
                if not restart:
                    break
            if self._stop:
                break
            amp = amp_avg if amp_avg is not None else amp
            self._p_actual = (gain * amp) ** 2 / (2 * c.load)
            self._seen = amp, lambda x=xs: output(x)
            folded = [s / c.averages for s in sums]
            chans = {}
            p_out = max(abs(xa.fundamental(folded[ch])) for ch in live) ** 2 / (2 * c.load)
            for ch in outs:
                if ch in dead:
                    continue
                tr = (xa.transfer(folded[0], folded[1]) if c.mode == 0
                      else xa.transfer(None, folded[ch], self_ref=True))
                chans[ch] = dict(t=tr, m=xa.metrics(tr), clip=clipped[ch] or
                                 (c.mode == 0 and clipped[0]), range=rng[ch])
            # the volume turned while it repeats: the gain of this round (review SQ27-3)
            g_now, out = gain, math.sqrt(2 * p_out * c.load)
            other = self._other_amp(amp, out)
            if other:
                g_now = out / amp
                self._p_actual = p_out
            if other or was_other:
                self.level.emit(amp, g_now)
            was_other = other
            self.result.emit(dict(run=c.run, simulate=bool(c.simulate), f=f, fs=fs, chans=chans,
                                  amp=amp, gain=g_now, other_amp=other,
                                  round=rnd, mode=c.mode, power=c.power,
                                  power_achieved=self._p_actual,
                                  power_out=p_out, load=c.load,
                                  dead=dead, amps=[float(a) for a in amps]))
            if not c.repeat:
                break


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class XYTab(QWidget):
    def __init__(self, busy=None):
        super().__init__()
        self.busy = busy
        self.setup = None
        self.worker = None
        self._old_worker = None           # the previous run's worker (review HIS10-9)
        self._holding = False
        self._run = 0
        self.result = None
        self.reference = None
        self.open_timeout = 15.0
        self.cfg = None
        self.items = []

        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Input and output: one channel; output against the input (lined up for the\n"
            "amplifier's phase shift and polarity).\n"
            "Both outputs: each output against its own fundamental, both channels at once.")
        self.freq = QLineEdit("1k")
        self.freq.setToolTip("Test frequency (20 Hz … 5 kHz). 1 kHz: clear of the output\n"
                             "transformer's low end and of the HF roll-off. Below about\n"
                             "200 Hz a crossover kink can be missed.")
        self.power = PowerSpin()
        self.power.setRange(0.001, 100)
        self.power.setDecimals(3)
        self.power.setValue(1.0)
        self.power.setSuffix(" W")
        self.power.setToolTip("Output power (sine) of the louder output. Low (0.1–1 W) for the\n"
                              "crossover region, near the rated power for clipping.")
        self.averages = QSpinBox()
        self.averages.setRange(1, 32)
        self.averages.setValue(4)
        self.averages.setToolTip("Records averaged (every cycle of each record is averaged too).")
        self.percent = QCheckBox("Deviation in % of the peak")
        self.percent.setChecked(True)
        self.percent.toggled.connect(self._redraw)
        self.repeat = QCheckBox("Repeat until Stop")
        self.repeat.setToolTip("Measure again and again, e.g. while adjusting the bias. Stops\n"
                               "when you leave the tab.")
        self.simulate = QCheckBox("Simulate (tube amplifier, no hardware)")
        form = QFormLayout()
        form.addRow("Wiring", self.mode)
        form.addRow("Frequency", self.freq)
        form.addRow("Output power", self.power)
        form.addRow("Averages", self.averages)
        form.addRow(self.percent)
        form.addRow(self.repeat)
        form.addRow(self.simulate)
        box = QGroupBox("Measurement")
        box.setLayout(form)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.limits = QLabel()
        self.limits.setWordWrap(True)

        self.start_btn = QPushButton("Measure")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.export_btn = QPushButton("Export CSV…")
        self.export_btn.setEnabled(False)
        self.ref_btn = QPushButton("Keep as reference")
        self.ref_btn.setEnabled(False)
        self.ref_btn.setToolTip("Keep this result (grey, dashed) to compare, e.g. before and\n"
                                "after adjusting the bias.")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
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
        self.level_label = QLabel("")
        self.level_label.setWordWrap(True)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        sum_box = QGroupBox("Result")
        QVBoxLayout(sum_box).addWidget(self.summary)
        self.wiring = QLabel()
        self.wiring.setWordWrap(True)
        self.wiring.setTextFormat(Qt.RichText)

        left = QVBoxLayout()
        for w in (self.wiring, box, self.limits):
            left.addWidget(w)
        left.addLayout(r1)
        left.addLayout(r2)
        for w in (self.progress, self.status, self.level_label, sum_box):
            left.addWidget(w)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        theme.fit_column(scroll)

        self.top = pg.PlotWidget()
        self.bot = pg.PlotWidget()
        for p in (self.top, self.bot):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.getAxis("left").setWidth(70)
            p.setLabel("bottom", "Gain × input", units="V")
        self.top.setLabel("left", "Output", units="V")
        self.key = QLabel(" ")
        self.key.setTextFormat(Qt.RichText)
        self.key.setWordWrap(True)
        right = QVBoxLayout()
        right.addWidget(self.top, 3)
        right.addWidget(self.bot, 2)
        right.addWidget(self.key)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)
        self._mode_changed()
        self.update_from_setup()

    # ------------------------------------------------------------------ setup
    def _limits(self):
        s = self.setup
        if s is None:
            return 8.0, 15.0, 12.0
        return s.load_ohm(), s.max_power_w(), s.gen_limit_vpk()

    def update_from_setup(self):
        load, max_p, gen_lim = self._limits()
        self.power.setMaximum(max(0.001, max_p))
        self.limits.setText(f"<span style='color:#666666'>Amplifier tab: load {load:g} Ω · max. "
                            f"{max_p:g} W · generator ≤ {gen_lim:g} V pk</span>")
        w = self.worker
        if w is not None and getattr(w, "isRunning", lambda: False)():
            setter = getattr(w, "set_gen_limit", None)
            if callable(setter):
                setter(gen_lim)
            setup_setter = getattr(w, "set_setup", None)
            if callable(setup_setter):
                setup_setter(load=load, max_power=max_p,
                             power=min(self.power.value(), max_p))

    def _mode_changed(self, *_):
        if self.mode.currentIndex() == 0:
            self.wiring.setText("<b>Wiring</b>: generator to the amplifier input <b>and</b> CH1 "
                                "(T-piece); that channel's output on its load to CH2.")
        else:
            self.wiring.setText("<b>Wiring</b>: generator to both amplifier inputs (T-piece); "
                                "each output on its load to CH1 / CH2 — as for the gain test.")

    # ------------------------------------------------------------------ run
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def start(self):
        if self.is_running():
            return
        load, max_p, gen_lim = self._limits()
        try:
            freq = parse_freq(self.freq.text())
            if not 20 <= freq <= 5e3:
                raise ValueError("Frequency: 20 Hz … 5 kHz.")
        except ValueError as e:
            QMessageBox.warning(self, "Invalid settings", str(e))
            return
        self._run += 1
        mode = self.mode.currentIndex()
        cfg = SimpleNamespace(
            run=self._run, mode=mode, freq=freq, power=min(self.power.value(), max_p),
            averages=self.averages.value(), repeat=self.repeat.isChecked(),
            channels=[1] if mode == 0 else [0, 1], load=load, max_power=max_p,
            gen_limit=gen_lim, simulate=self.simulate.isChecked())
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
        self.cfg = cfg
        self.level_label.setText("")
        self.progress.setValue(0)
        self.result = None                # a failed run must not leave the old result to export
        self.clipped_points = 0
        self.export_btn.setEnabled(False)
        # nor on screen, unmarked, after a failed or stopped new run (review HIS8-4, as
        # FFT4-1); a kept reference is still available through its button
        self._clear()
        self.summary.setText("")
        self.key.setText(" ")
        self.ref_btn.setEnabled(self.reference is not None)
        # keep the previous worker alive: its signals still queued then carry it as sender()
        # and are dropped (review HIS10-9, as AMP9-7)
        self._old_worker = self.worker
        self.worker = XYWorker(cfg)
        self.worker.result.connect(lambda r: self._on_result(r) if r["run"] == self._run else None)
        self.worker.level.connect(lambda a, g, r=cfg.run: self._on_level(r, a, g))
        self.worker.progress.connect(self._on_progress)
        self.worker.status.connect(self._on_status)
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
            if not self.worker.wait(15000):
                return
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        for w in (self.mode, self.freq, self.power, self.averages, self.repeat, self.simulate):
            w.setEnabled(not running)

    def _stale_sender(self):
        """A signal from a worker that is no longer self.worker: the previous run's
        `finished`, still queued when Start made a new worker, released the new run's HS3
        guard and enabled its controls; its status or error overwrote the new run's
        (review HIS10-9, the AMP9-7 pattern). A direct call (no sender) is not stale."""
        w = self.sender()
        return w is not None and w is not self.worker

    def _on_status(self, text):
        if not self._stale_sender():
            self.status.setText(text)

    def _on_progress(self, i, n):
        if not self._stale_sender():
            self.progress.setRange(0, n)
            self.progress.setValue(i)

    def _on_failed(self, msg):
        if self._stale_sender():
            return
        self.status.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Measurement failed", msg)

    def _on_finished(self):
        if self._stale_sender():
            return
        self._release()
        self._set_running(False)
        self.export_btn.setEnabled(self.result is not None)
        self.ref_btn.setEnabled(self.result is not None or self.reference is not None)
        if self.status.text() == "Stopping…":
            self.status.setText("Stopped")

    def _on_level(self, run, amp, gain):
        if run != self._run:
            return
        c = self.cfg
        self.level_label.setText(f"Gain {gain:.3g} · generator {amp:.3g} V pk"
                                 + (" (generator limit)" if amp >= c.gen_limit * 0.999 else ""))

    # ------------------------------------------------------------------ results
    def _on_result(self, r):
        self.result = r
        # clipped on the largest range: the test sequence stops on it (review R25-02)
        self.clipped_points = sum(bool(d["clip"]) for d in r["chans"].values())
        self.export_btn.setEnabled(True)
        self.ref_btn.setEnabled(True)
        self._redraw()

    def _toggle_reference(self):
        if self.reference is not None:
            self.reference = None
            self.ref_btn.setText("Keep as reference")
        elif self.result is not None:
            self.reference = self.result
            self.ref_btn.setText("Clear reference")
        self._redraw()

    def _clear(self):
        for p, it in self.items:
            p.removeItem(it)
        self.items = []

    def _add(self, plot, item):
        plot.addItem(item)
        self.items.append((plot, item))

    @staticmethod
    def _closed(a):
        return np.append(a, a[0])                    # close the loop

    def _dev(self, d):
        t = d["t"]
        peak = max(t["u"].max(), -t["u"].min())
        return t["e"] / peak * 100 if self.percent.isChecked() else t["e"]

    def _redraw(self, *_):
        self._clear()
        r = self.result
        if r is None:
            return
        self.bot.setLabel("left", "Deviation", units="%" if self.percent.isChecked() else "V")
        ref = self.reference
        ref_shown = ref is not None and ref is not r and ref["mode"] == r["mode"]
        if ref_shown:
            for d in ref["chans"].values():
                pen = pg.mkPen(REF_COLOR, width=1.5, style=Qt.DashLine)
                self._add(self.top, pg.PlotDataItem(self._closed(d["t"]["u"]),
                                                    self._closed(d["t"]["y"]), pen=pen))
                self._add(self.bot, pg.PlotDataItem(self._closed(d["t"]["u"]),
                                                    self._closed(self._dev(d)), pen=pen))
        lim = 0.0
        for ch in sorted(r["chans"]):
            d = r["chans"][ch]
            col = CH_COLORS[ch]
            pen = pg.mkPen(col, width=2)
            u, y = d["t"]["u"], d["t"]["y"]
            lim = max(lim, float(np.max(np.abs(u))), float(np.max(np.abs(y))))
            self._add(self.top, pg.PlotDataItem(self._closed(u), self._closed(y), pen=pen))
            self._add(self.bot, pg.PlotDataItem(self._closed(u), self._closed(self._dev(d)),
                                                pen=pen))
        ident = pg.PlotDataItem([-lim, lim], [-lim, lim],
                                pen=pg.mkPen(REF_COLOR, width=1, style=Qt.DashLine))
        self._add(self.top, ident)
        self._add(self.bot, pg.InfiniteLine(pos=0, angle=0,
                                            pen=pg.mkPen(REF_COLOR, width=1, style=Qt.DashLine)))
        self.top.setXRange(-lim, lim, padding=0.03)
        self.top.setYRange(-lim, lim, padding=0.03)
        self.bot.setXRange(-lim, lim, padding=0.03)
        self.bot.enableAutoRange(axis="y")
        names = {0: "CH1", 1: "CH2"}
        key = [f"<span style='color:{CH_COLORS[ch]}'>■ {names[ch]}</span>"
               for ch in sorted(r["chans"])]
        key.append(f"{fmt_freq(r['f'])}, {self._power_text(r)} into {r['load']:g} Ω · "
                   + ("output against gain × input" if r["mode"] == 0 else
                      "each output against its own fundamental")
                   + " · lower plot: deviation from a straight line fitted over 20–60 % of "
                     "the peak")
        if ref is not None and ref is not r:
            key.append(f"<span style='color:{REF_COLOR}'>– – reference: "
                       f"{MODES[ref['mode']]}, {fmt_freq(ref['f'])}, "
                       f"{self._power_text(ref)}</span>"
                       + (" (other wiring: not shown)" if ref["mode"] != r["mode"] else ""))
        self.key.setText(" &nbsp;&nbsp; ".join(key))
        self._summary(r)

    @staticmethod
    def _power_text(r):
        """The power run: the requested one, or both when the generator limit cut it; and
        what the output gave where it clips or compresses (review SQ21-1)."""
        got = r.get("power_achieved")
        cut = got is not None and abs(got - r["power"]) > 0.005 * r["power"]
        text = f"{fmt_w(got)} of {fmt_w(r['power'])}" if cut else fmt_w(r["power"])
        out = r.get("power_out")
        want = got if cut else r["power"]
        if out is not None and abs(out - want) > 0.05 * want:
            text += f" ({fmt_w(out)} at the output)"
        return text

    def _summary(self, r):
        lines = []
        got = r.get("power_achieved")
        if r.get("other_amp"):
            lines.append("<span style='color:#cc0000'>⚠ the output is no longer the one the level "
                         f"was set for: {fmt_w(r['power_out'])} at the same drive (volume, load?). "
                         "Change the output power or start again to set it anew</span>")
        elif got is not None and got < 0.999 * r["power"]:
            # the generator limit cut the level: the run is not the one asked for
            # (review SEQ4-5)
            lines.append(f"<span style='color:#cc0000'>⚠ generator limit: {fmt_w(got)} "
                         f"instead of {fmt_w(r['power'])}</span>")

        def g(v):
            return "–" if v is None else f"{v * 100:.0f} %"

        for ch in r.get("dead", []):
            amp_mv = r.get("amps", [float("nan")] * 2)[ch] * 1e3
            lines.append(f"<span style='color:#cc0000'>⚠ CH{ch + 1}: hardly any signal "
                         f"({amp_mv:.2f} mV pk) — check the wiring; not measured</span>")
        for ch in sorted(r["chans"]):
            d = r["chans"][ch]
            m = d["m"]
            col = CH_COLORS[ch]
            head = f"<b style='color:{col}'>CH{ch + 1}</b> &nbsp;{m['peak_pos']:.3g} / {m['peak_neg']:.3g} V pk"
            if d["clip"]:
                head += " <b style='color:#cc0000'>input clipped</b>"
            lines.append(head)
            if r["mode"] == 0:
                lines.append(f"&nbsp;&nbsp;gain {abs(m['gain']):.3g}"
                             + (" (inverting)" if m["inverted"] else "")
                             + f", phase {m['phase']:+.1f}°")
            lines.append(f"&nbsp;&nbsp;+ peak: gain {g(m['g_pos'])} ({m['kind_pos']})")
            lines.append(f"&nbsp;&nbsp;− peak: gain {g(m['g_neg'])} ({m['kind_neg']})")
            z = f"&nbsp;&nbsp;near zero: smallest gain {g(m['g_zero'])}"
            if m["kink"]:
                z += " <b>⚠ crossover kink</b>"
            lines.append(z)
            lines.append(f"&nbsp;&nbsp;deviation at the peaks {m['dev_pos']:+.2f} / "
                         f"{m['dev_neg']:+.2f} %, rms {m['dev_rms']:.2f} %")
        lines.append("<span style='color:#666666'>gain at a point relative to the fitted gain: "
                     "100 % = linear</span>")
        if r["f"] < 0.999 * KINK_MIN_F:
            # the harmonics' other phase shift smears a kink out there (review TS19-4), and hum
            # of 1 … 2 % of the peak looked like one up to 80 Hz (review SQ20-2). Both are said
            # whatever was found: the two channels can differ
            lines.append("<span style='color:#666666'>crossover kink: uncertain below about "
                         f"{KINK_MIN_F:g} Hz. The output transformer's phase shift can hide "
                         "one; hum, noise or clipping can look like one. Check at 400 Hz or "
                         "1 kHz</span>")
        if r["round"] > 1:
            lines.append(f"<span style='color:#666666'>round {r['round']}</span>")
        self.summary.setText("<br>".join(lines))

    def changeEvent(self, e):
        if e.type() == QEvent.PaletteChange and hasattr(self, "summary") and self.result:
            redraw_keeping_view((self.top, self.bot), self._redraw)        # HIS8-5
        super().changeEvent(e)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        r = self.result
        if r is None:
            return
        import settings_store
        path, _ = QFileDialog.getSaveFileName(
            self, "Export", os.path.join(settings_store.default_folder(), "xy_transfer.csv"),
            "CSV (*.csv)")
        if not path:
            return
        chs = sorted(r["chans"])
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(self, "setup", None), r.get("simulate", False)))
                got = r.get("power_achieved")
                head = ["# XY transfer", time.strftime("%Y-%m-%d %H:%M:%S"),
                        f"{r['f']:.6g} Hz", MODES[r["mode"]],
                        f"{r['power']:g} W requested"]
                head.append(f"{got:.6g} W achieved ({fmt_w(got)})" if got is not None
                            else "achieved power not recorded")
                if r.get("power_out") is not None:
                    head.append(f"{r['power_out']:.6g} W at the output")
                head.append(f"load {r['load']:g} ohm")
                w.writerow(head)
                for ch in r.get("dead", []):
                    amps = r.get("amps", [])
                    amp = amps[ch] * 1e3 if ch < len(amps) else float("nan")
                    w.writerow([f"# CH{ch + 1}",
                                f"not measured: hardly any signal ({amp:.2f} mV pk) — "
                                "check the wiring"])
                for ch in chs:
                    m = r["chans"][ch]["m"]
                    w.writerow([f"# CH{ch + 1}"] + [f"{k}={v}" for k, v in m.items()]
                               + [f"input_clipped={yes_no(r['chans'][ch].get('clip'))}"])
                w.writerow(["phase_of_cycle"] + [f"CH{ch + 1}_{q}" for ch in chs
                                                 for q in ("gain_x_input_v", "output_v",
                                                           "deviation_v")])
                n = len(r["chans"][chs[0]]["t"]["u"])
                for i in range(n):
                    row = [f"{i / n:.5f}"]
                    for ch in chs:
                        t = r["chans"][ch]["t"]
                        row += [f"{t['u'][i]:.6g}", f"{t['y'][i]:.6g}", f"{t['e'][i]:.6g}"]
                    w.writerow(row)
        except OSError as e:
            QMessageBox.warning(self, "Save failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(self.status, path)
