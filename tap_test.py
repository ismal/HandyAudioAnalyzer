"""
Hum & noise, "Microphonics tap test": find a microphonic tube (or a cracked solder joint, a
loose socket) by tapping each tube with a pencil and seeing which tap rings at the output.

Wiring as for hum & noise: generator off, amplifier input shorted (or terminated), the
output on its load → CH1 (CH2 optional, e.g. the other channel).

Arm measures the idle noise (two records), then waits in a triggered capture on CH1: a
level trigger at ±(factor × the idle noise rms, at least 1.25 × the idle peak) with 100 ms
before the trigger. Each tap fills one record (131 072 samples at 97.7 kSa/s, 16 bit:
1.34 s), becomes a numbered event in the table and the capture re-arms after a short
hold-off, until Stop. The analysis of a tap is in tap_analysis.py.

The HS3's own trigger is used: a window trigger (signal leaves ±level) where the driver
offers one, else a rising edge at +level, with the pre-trigger set by pre_sample_ratio and
no time-out. A tap arriving before the pre-trigger samples are filled (right after
re-arming) gives a record with a shorter pre-trigger part: get_data() returns only the
valid pre-samples, so the trigger sample is len(record) − post-samples.
"""

import csv
import html
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QPushButton, QScrollArea, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

import hum_analysis as ha
import tap_analysis as ta
from dut_info import dut_rows
from hs3_common import Aborted, driver_error, halt, no_test_signal, wait
from thd_tab import (CH_COLORS, CLIP_FRACTION, HS3_RANGES, Hs3Backend, HzAxis, fmt_volt,
                     theme_color)
import theme

FS = ta.FS
N_REC = ta.N_REC
PRE_S = ta.PRE_S
MIN_LEVEL_STEPS = 4         # the trigger level is at least so many steps of the converter
IDLE_RECORDS = 2            # idle noise: two records
IDLE_RANGE = 0.8            # ... on ±0.8 V with Auto range
TAP_RANGE_X = 40.0          # Auto: a range of at least 40 x the trigger level ...
TAP_RANGE_MIN = 0.2         # ... and at least ±0.2 V
DEFAULT_FACTOR = 5.0
DEFAULT_HOLDOFF = 0.3       # s after each tap before re-arming
MAX_TAPS = 50               # taps kept (1 MB each with two channels)
BIG_IDLE = 0.1              # V rms idle: the input is not shorted, or the amplifier oscillates
CHANNEL_CHOICES = [("CH1", [0]), ("CH1 + CH2", [0, 1])]
SPEC_DB = 70.0              # spectrogram: colours over 70 dB below its maximum

# the simulated amplifier: idle noise and hum, a tap every SIM_SPACING s from SIM_FIRST s
# after arming, cycling through SIM_EVENTS (most thumps quiet, one tube rings, one crackles)
SIM_NOISE = 120e-6
SIM_HUM = ((50.03, 250e-6), (100.06, 400e-6))
SIM_FIRST = 1.0
SIM_SPACING = 2.0
SIM_WAIT_MAX = 0.4          # real seconds at most per simulated wait (tests set 0)
SIM_CH2 = 0.15              # CH2 picks up this much of each thump (the other channel)
SIM_EVENTS = (
    dict(kind="thump", amp=0.012),
    dict(kind="thump", amp=0.020),
    dict(kind="ring", amp=0.015, ring=0.060, f=2300.0, decay=0.18),
    dict(kind="thump", amp=0.016),
    dict(kind="crackle", amp=0.008, burst=0.030),
    dict(kind="thump", amp=0.010),
)
DEAD_S = 0.012              # the HS3's dead time between records


class SettingsError(Exception):
    """A setting that cannot work (shown as it is, without the exception's name)."""


# --------------------------------------------------------------------------- #
# Instruments
# --------------------------------------------------------------------------- #
class TapHS3(Hs3Backend):
    """The HS3 for the tap test: generator off, AC coupling, a channel level trigger with
    pre-trigger. Ranges and data in volts at the probe tip (probe factors)."""

    def __init__(self, channels, timeout=15.0, should_stop=None, status=None):
        super().__init__(channels, True, timeout=timeout, should_stop=should_stop,
                         status=status)
        no_test_signal(self)                    # no test signal: output off
        self.trig_kind = None
        self._post = None

    def free_capture(self, should_stop=None):
        """One record without a trigger (the idle noise)."""
        scp = self.scp
        for c in scp.channels:
            c.trigger.enabled = False
        scp.pre_sample_ratio = 0
        scp.trigger.timeout = 0
        try:
            return self.capture(should_stop)
        except InterruptedError:
            raise Aborted from None

    def arm(self, level, ch=0):
        """Trigger on channel ch when the signal leaves ±level (V at the tip), with PRE_S
        before the trigger and no time-out. Returns 'window' or 'rising edge'."""
        lt, scp = self.lt, self.scp
        n = int(scp.record_length)
        scp.pre_sample_ratio = min(0.5, PRE_S * float(scp.sample_rate) / n)
        self._post = n - int(round(float(scp.pre_sample_ratio) * n))
        for c in scp.channels:
            c.trigger.enabled = False
        c = scp.channels[ch]
        tr = c.trigger
        r = float(c.range)                      # HS3 volts
        lv = level / self.k[ch]

        def frac(v):
            return float(np.clip((v / r + 1) / 2, 0.0, 1.0))
        # hysteresis as a fraction of the full scale: half the level, 0.1 … 1 %
        hyst = float(np.clip(lv / 2 / (2 * r), 0.001, 0.01))
        self.trig_kind = None
        try:
            if int(tr.kinds) & lt.TK_OUTWINDOW:
                tr.kind = lt.TK_OUTWINDOW
                tr.levels[0] = frac(lv)
                tr.levels[1] = frac(-lv)
                tr.hystereses[0] = hyst
                tr.hystereses[1] = hyst
                self.trig_kind = "window"
        except Exception:
            self.trig_kind = None
        if self.trig_kind is None:
            tr.kind = lt.TK_RISINGEDGE
            tr.levels[0] = frac(lv)
            tr.hystereses[0] = hyst
            self.trig_kind = "rising edge"
        tr.enabled = True
        scp.trigger.timeout = lt.TO_INFINITY
        return self.trig_kind

    def triggered_capture(self, should_stop):
        """Wait for the trigger (Stop: halt, Aborted). Returns (records, trigger sample)."""
        scp = self.scp
        if scp.is_running:
            halt(scp)
        scp.start()
        while not scp.is_data_ready:
            if should_stop():
                halt(scp)
                raise Aborted
            time.sleep(0.005)
        data = scp.get_data()
        xs = [np.asarray(data[ch], dtype=float) * self.k[ch] for ch in self.chs]
        # only the valid pre-samples come back: the trigger is `post` samples before the end
        trig = max(0, len(xs[0]) - (self._post or 0))
        return xs, trig


class SimTap:
    """A tube amplifier at rest with someone tapping its tubes: noise, a little hum, and a
    tap every SIM_SPACING s (simulated time; real waits are capped at SIM_WAIT_MAX)."""

    def __init__(self, cfg):
        self.chs = list(cfg.channels)
        self.k = [1.0, 1.0]
        self.range = {0: 8.0, 1: 8.0}
        self.rng = np.random.default_rng()
        self.fs, self.n = FS, N_REC
        self.clock = 0.0            # simulated time (s)
        self.t_arm = None
        self.next_ev = 0
        self.level = None
        self.trig_kind = None

    def configure(self, bits, fs, n, fs_min=None):
        self.fs, self.n = FS, min(n, N_REC)
        return self.fs, self.n

    def range_list(self, ch):
        return list(HS3_RANGES)

    def set_range(self, v, ch):
        self.range[ch] = min((r for r in HS3_RANGES if r >= v * 0.9999), default=HS3_RANGES[-1])
        return self.range[ch]

    # ---- the signal
    def _event(self, i):
        ev = dict(SIM_EVENTS[i % len(SIM_EVENTS)])
        r = np.random.default_rng(1000 + i)
        ev["scale"] = r.uniform(0.85, 1.15)
        ev["seed"] = 1000 + i
        return ev

    def _onset(self, i):
        return self.t_arm + SIM_FIRST + i * SIM_SPACING

    def _shape(self, ev, u, ch):
        """The event's signal at times u (s from its onset, u ≥ 0) on channel ch."""
        r = np.random.default_rng(ev["seed"])
        a = ev["amp"] * ev["scale"]
        click = r.normal(0, 1, len(u))
        y = a * np.exp(-u / 0.006) * np.sin(2 * np.pi * 90 * u) \
            + 0.5 * a * np.exp(-u / 0.0015) * click
        if ch == 1:
            return SIM_CH2 * y                  # the other channel: a little of the thump
        if ev["kind"] == "ring":
            tau = ev["decay"] / math.log(10)
            y = y + ev["ring"] * ev["scale"] * (1 - np.exp(-u / 0.001)) * np.exp(-u / tau) \
                * np.sin(2 * np.pi * ev["f"] * u)
        elif ev["kind"] == "crackle":
            for k in range(7):
                t0 = k * 0.035 + r.uniform(0, 0.01)
                ln = r.uniform(0.001, 0.003)
                sel = (u >= t0) & (u < t0 + ln)
                m = int(np.count_nonzero(sel))
                if m:
                    y[sel] += ev["burst"] * r.uniform(0.4, 1.0) * r.normal(0, 1, m) \
                        * np.hanning(m)
        return y

    def _record(self, t_start):
        """Both channels from simulated time t_start, one record long, as the HS3 gives it."""
        n, fs = self.n, self.fs
        t = t_start + np.arange(n) / fs
        out = []
        for ch in self.chs:
            x = self.rng.normal(0, SIM_NOISE * (1 + 0.2 * ch), n)
            for f, v in SIM_HUM:
                x += v * math.sqrt(2) * np.sin(2 * np.pi * f * t + ch)
            if self.t_arm is not None:
                i = max(0, int((t_start - self.t_arm - SIM_FIRST) // SIM_SPACING) - 1)
                while self._onset(i) < t[-1]:
                    on = self._onset(i)
                    sel = t >= on
                    if np.any(sel):
                        x[sel] += self._shape(self._event(i), t[sel] - on, ch)
                    i += 1
            r = self.range[ch]
            q = 2 * r / 2 ** 16
            out.append(np.clip(np.round(x / q) * q, -r, r - q))
        return out

    # ---- the instrument
    def free_capture(self, should_stop=None):
        wait(min(self.n / self.fs, SIM_WAIT_MAX), should_stop)
        xs = self._record(self.clock)
        self.clock += self.n / self.fs + DEAD_S
        return xs

    def arm(self, level, ch=0):
        if self.t_arm is None:
            self.t_arm = self.clock
        self.level = level
        self.trig_kind = "window"
        return self.trig_kind

    def triggered_capture(self, should_stop):
        """The next tap that leaves ±level on CH1 (a quieter one is passed over)."""
        fs = self.fs
        tries = 0
        while True:
            i = self.next_ev
            on = self._onset(i)
            if on < self.clock:                 # passed while not armed
                self.next_ev += 1
                continue
            self.next_ev += 1
            u = np.arange(int(0.05 * fs)) / fs
            hit = np.flatnonzero(np.abs(self._shape(self._event(i), u, 0)) >= self.level)
            if len(hit):
                break
            tries += 1
            if tries >= len(SIM_EVENTS):        # nothing reaches the level: keep waiting
                tries = 0
                wait(SIM_WAIT_MAX, should_stop)
        wait(min(on - self.clock, SIM_WAIT_MAX), should_stop)
        t_trig = on + hit[0] / fs
        pre = int(round(PRE_S * fs))
        xs = self._record(t_trig - pre / fs)
        self.clock = t_trig + (self.n - pre) / fs + DEAD_S
        return xs, pre

    def close(self):
        pass


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class TapWorker(QThread):
    """cfg: channels, factor, range (None: Auto), holdoff, max_taps, simulate,
    open_timeout. Signals: armed(dict) after the idle noise, tap(dict) per tap."""
    armed = Signal(object)
    tap = Signal(object)
    status = Signal(str)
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
                dev = SimTap(c)
            else:
                dev = TapHS3(c.channels, timeout=c.open_timeout, should_stop=self._stopping,
                             status=self.status.emit)
            if self._stop:
                raise Aborted
            self._measure(dev)
        except (Aborted, InterruptedError):
            self.status.emit("Stopped")
        except SettingsError as e:
            self.failed.emit(str(e))
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass

    def _ranges(self, dev, ch):
        f = getattr(dev, "range_list", None)
        return sorted(f(ch)) if callable(f) else list(HS3_RANGES)

    def _idle(self, dev, rng, fs):
        """The idle noise per channel: (band-limited rms, peak), Auto raising a clipping
        range."""
        c, chs = self.cfg, list(self.cfg.channels)
        for _ in range(6):
            recs = []
            for _ in range(IDLE_RECORDS):
                if self._stop:
                    raise Aborted
                recs.append(dev.free_capture(self._stopping))
            clip = [max(float(np.max(np.abs(r[i]))) for r in recs) >= CLIP_FRACTION * rng[ch]
                    for i, ch in enumerate(chs)]
            if not any(clip) or c.range is not None:
                break
            raised = False
            for i, ch in enumerate(chs):
                up = [r for r in self._ranges(dev, ch) if r > rng[ch] * 1.0001]
                if clip[i] and up:
                    rng[ch] = dev.set_range(up[0], ch)
                    raised = True
            if not raised:
                break
        out = {}
        for i, ch in enumerate(chs):
            vals = [ta.idle_noise(r[i], fs) for r in recs]
            out[ch] = (math.sqrt(np.mean([v[0] ** 2 for v in vals])), max(v[1] for v in vals))
            # a coarse range (a 1:10 probe) that holds the noise within a few converter steps:
            # it read 0, the trigger level was 0 V, and the last step toggling passed for
            # crackle at CH2 (review HB23-3)
            finer = [r for r in self._ranges(dev, ch) if r < rng[ch] * 0.999]
            if c.range is not None and finer and ha.few_steps([r[i] for r in recs]):
                raise SettingsError(
                    f"The idle noise of CH{ch + 1} is too small for the ±{rng[ch]:g} V range (a "
                    "few steps of the converter): choose a smaller range or Auto.")
        return out, clip

    def _measure(self, dev):
        c = self.cfg
        chs = list(c.channels)
        fs, n = dev.configure(16, FS, N_REC)
        # Range is the HS3's own, as in the other modes of the tab: with a ×10 probe ±8 V is
        # ±80 V at the tip (review HB20-5)
        rng = {ch: dev.set_range(c.range * dev.k[ch] if c.range else IDLE_RANGE, ch)
               for ch in chs}
        self.status.emit("Measuring the idle noise (hands off the amplifier)…")
        idle, idle_clip = self._idle(dev, rng, fs)
        rms0, peak0 = idle[chs[0]]
        # never within the converter's last steps (review HB23-3)
        level = max(ta.trigger_level(rms0, peak0, c.factor),
                    MIN_LEVEL_STEPS * 2 * rng[chs[0]] / 65536)
        if c.range is None:                     # Auto: room for the taps above the level
            for ch in chs:
                want = max(TAP_RANGE_MIN, TAP_RANGE_X * level, 2 * idle[ch][1])
                rng[ch] = dev.set_range(want, ch)
        if level >= 0.8 * rng[chs[0]]:
            raise SettingsError(
                f"The trigger level ({fmt_volt(level)}) does not fit the CH1 range "
                f"(±{rng[chs[0]]:g} V): choose a larger range or a lower trigger factor"
                + (" (the input clipped while measuring the idle noise)"
                   if idle_clip[0] else "") + ".")
        kind = dev.arm(level, 0)
        self.armed.emit(dict(level=level, kind=kind, fs=fs, n=n, pre_s=PRE_S,
                             noise={ch: idle[ch][0] for ch in chs},
                             noise_peak={ch: idle[ch][1] for ch in chs},
                             range=dict(rng), simulate=bool(c.simulate),
                             big=[ch for ch in chs if idle[ch][0] > BIG_IDLE]))
        count = 0
        while not self._stop:
            self.status.emit(f"Armed: tap a tube… (trigger at ±{fmt_volt(level)} on CH1; "
                             f"{count} tap{'s' if count != 1 else ''} so far)")
            xs, trig = dev.triggered_capture(self._stopping)
            clipped = [bool(np.max(np.abs(x)) >= CLIP_FRACTION * rng[ch])
                       for x, ch in zip(xs, chs)]
            metrics = [ta.analyze(x, fs, trig, idle[ch][0]) for x, ch in zip(xs, chs)]
            self.tap.emit(dict(xs=[x.astype(np.float32) for x in xs], chs=list(chs),
                               trig=int(trig), fs=fs, metrics=metrics, clipped=clipped,
                               range=dict(rng), level=level, simulate=bool(c.simulate),
                               time=time.time()))
            count += 1
            if count >= c.max_taps:
                self.status.emit(f"Done: {count} taps; the list is full (Clear taps to "
                                 "go on)")
                return
            rearm = False
            if c.range is None and any(clipped):
                for i, ch in enumerate(chs):
                    up = [r for r in self._ranges(dev, ch) if r > rng[ch] * 1.0001]
                    if clipped[i] and up:
                        rng[ch] = dev.set_range(up[0], ch)
                        rearm = rearm or i == 0
            self.status.emit("Tap captured · re-arming…")
            wait(c.holdoff, self._stopping)
            if rearm:
                dev.arm(level, 0)
        self.status.emit("Stopped")


# --------------------------------------------------------------------------- #
# Page: waveform, spectrogram, table, result
# --------------------------------------------------------------------------- #
class _FreqAxis(HzAxis):
    """HzAxis on the left (the spectrogram's frequency axis)."""

    def __init__(self):
        pg.AxisItem.__init__(self, orientation="left")
        self.enableAutoSIPrefix(False)
        self._labelled = []


def tap_name(t):
    return t["name"].strip() or f"Tap {t['num']}"


def main_channel(t):
    """The index (into t['chs']) of the channel to judge the tap by: the worst one."""
    ms = t["metrics"]
    return max(range(len(ms)), key=lambda i: (ms[i]["score"], ms[i]["peak_db"]))


def worst_tap(taps):
    """(longest ringing tap or None, loudest tap or None)."""
    if not taps:
        return None, None
    m = [(t, t["metrics"][main_channel(t)]) for t in taps]
    bad = [x for x in m if x[1]["kind"] != "quiet"]
    worst = max(bad, key=lambda x: (x[1]["score"], x[1]["peak_v"]))[0] if bad else None
    loud = max(m, key=lambda x: x[1]["peak_v"])[0]
    return worst, loud


def match_ref(t, ref):
    """The reference tap for tap t: a named tap the reference tap of the same name
    (case ignored), an unnamed one the reference tap of the same number (tapped in the
    same order). A simulated tap is never compared with a real one, nor a real one with a
    simulated one (review HN11-2)."""
    if not ref:
        return None
    ref = [r for r in ref if same_kind(r, t)]
    name = t["name"].strip().lower()
    if name:
        return next((r for r in ref if r["name"].strip().lower() == name), None)
    return next((r for r in ref if r["num"] == t["num"]), None)


def same_kind(a, b):
    """Both taps simulated, or both real."""
    return bool(a.get("simulate")) == bool(b.get("simulate"))


def sim_kind(taps):
    """'all' when every tap is simulated, 'some' when the list mixes simulated and real taps
    (armed in Simulate, then on the HS3 without Clear taps), '' when none is (review
    HB12-3). The tag comes from the taps, not from the last arming."""
    sims = [bool(t.get("simulate")) for t in taps]
    return "all" if sims and all(sims) else "some" if any(sims) else ""


def sim_tag(t, taps_kind):
    """' (sim.)' after a simulated tap in a mixed list (review HB12-3)."""
    return " (sim.)" if taps_kind == "some" and t.get("simulate") else ""


def short_verdict(t):
    m = t["metrics"][main_channel(t)]
    return ta.verdict(m) + ("" if m["kind"] != "quiet" else f" · {fmt_volt(m['peak_v'])} pk")


CSV_HEADER = ["tap", "name", "channel", "peak_v", "peak_db_re_idle_noise", "ring_hz",
              "tonal_fraction", "decay_s", "decay_to", "still_above_at_record_end", "bursts",
              "burst_span_s", "kind", "verdict", "range_clipped", "marked", "ref_tap",
              "ref_verdict", "ref_ring_hz", "ref_decay_s", "ref_peak_v", "simulated"]


def _v(x):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def csv_rows(taps, ref=None):
    """One row per tap and channel (CSV_HEADER)."""
    worst, loud = worst_tap(taps)
    rows = []
    for t in taps:
        r = match_ref(t, ref)
        rm = r["metrics"][main_channel(r)] if r is not None else None
        marks = [w for w, x in (("longest ring", worst), ("loudest", loud)) if x is t]
        for i, ch in enumerate(t["chs"]):
            m = t["metrics"][i]
            rows.append([t["num"], tap_name(t), f"CH{ch + 1}", m["peak_v"], _v(m["peak_db"]),
                         _v(m["ring_hz"]), m["tonal"], m["decay_s"], m["decay_to"],
                         "yes" if m["decay_open"] else "no", m["bursts"], m["span_s"],
                         m["kind"], ta.verdict(m), "yes" if t["clipped"][i] else "no",
                         "; ".join(marks) if i == main_channel(t) else "",
                         tap_name(r) if r is not None else "",
                         ta.verdict(rm) if rm else "", _v(rm["ring_hz"]) if rm else "",
                         rm["decay_s"] if rm else "", rm["peak_v"] if rm else "",
                         "yes" if t.get("simulate") else "no"])
    return rows


ADVICE = {
    "ring": "a microphonic tube: swap it with a good one (or try a tube damper) and tap "
            "again.",
    "crackle": "broadband bursts: a cracked solder joint, a loose socket contact or a tube "
               "with a loose electrode. Wiggle the tube and the wiring, reflow, clean or "
               "re-tension the socket.",
    "slow": "a slow, broadband decay: a loose part near the tube (a shield, a coupling "
            "capacitor) or a tube on the edge of microphony; tap the parts around it.",
}


def summary_html(taps, armed=None, ref=None):
    parts = []
    if armed:
        noise = ", ".join(f"CH{ch + 1} {fmt_volt(v)} rms" for ch, v in armed["noise"].items())
        rng = ", ".join(f"CH{ch + 1} ±{v:g} V" for ch, v in armed["range"].items())
        parts.append(f"Idle noise {noise} · trigger ±{fmt_volt(armed['level'])} on CH1 "
                     f"({armed['kind']}) · range {rng}"
                     + (" · <i>simulated</i>" if armed.get("simulate") else ""))
        for ch in armed.get("big", []):
            parts.append(f"<span style='color:#cc0000'>⚠ CH{ch + 1} carries "
                         f"{fmt_volt(armed['noise'][ch])} rms at rest: is the input shorted "
                         "and the generator disconnected?</span>")
    if not taps:
        parts.append("No taps yet. Arm, then tap each tube with a pencil, one about every "
                     "two seconds; rename each tap after its tube (e.g. V2a).")
        return "<br>".join(parts)
    worst, loud = worst_tap(taps)
    # simulated taps are tagged by the taps, not by the last arming (review HB12-3)
    kind = sim_kind(taps)
    n_sim = sum(1 for t in taps if t.get("simulate"))

    def name(t):
        return html.escape(tap_name(t)) + sim_tag(t, kind)     # review HB21-6

    parts.append(f"<b>{len(taps)} tap{'s' if len(taps) != 1 else ''}</b>"
                 + (" · <i>simulated</i>" if kind == "all"
                    and not (armed and armed.get("simulate")) else "")
                 + (f" · <span style='color:#a85400'>⚠ {n_sim} simulated, marked (sim.): "
                    "not measurements of the amplifier</span>" if kind == "some" else ""))
    if worst is not None:
        m = worst["metrics"][main_channel(worst)]
        ch = worst["chs"][main_channel(worst)]
        col = theme_color(CH_COLORS[ch])
        parts.append(f"<b style='color:{col}'>★ {name(worst)}</b> (tap {worst['num']}, "
                     f"CH{ch + 1}) <b>{ta.verdict(m)}</b>: {ADVICE[m['kind']]}")
        others = [t for t in taps if t is not worst
                  and t["metrics"][main_channel(t)]["kind"] != "quiet"]
        if others:
            parts.append("Also: " + "; ".join(f"{name(t)} {short_verdict(t)}"
                                              for t in others[:6])
                         + (" …" if len(others) > 6 else ""))
    else:
        parts.append("All taps quiet: no microphonic tube, no crackle.")
    m = loud["metrics"][main_channel(loud)]
    parts.append(f"Loudest: {name(loud)}, {fmt_volt(m['peak_v'])} pk "
                 f"({m['peak_db']:+.0f} dB re the idle noise)")
    if any(any(t["clipped"]) for t in taps):
        parts.append("<span style='color:#cc0000'>⚠ Some taps clipped the input range "
                     "(⚠ in the table): their peak is too low and their decay too long; "
                     "choose a larger range.</span>")
    if ref:
        pairs = [(t, match_ref(t, ref)) for t in taps]
        pairs = [(t, r) for t, r in pairs if r is not None]
        # taps with no reference tap of their kind (simulated or real): review HN11-2
        other = [t for t in taps if not any(same_kind(r, t) for r in ref)]
        if pairs:
            lines = [f"{name(t)}: {short_verdict(r)} → <b>{short_verdict(t)}</b>"
                     for t, r in pairs]
            parts.append("<b>Against the reference</b> (" + str(len(ref))
                         + " taps):<br>" + "<br>".join(lines))
        elif not other:
            parts.append("Reference stored (" + str(len(ref)) + " taps): name the taps as "
                         "in the reference (or tap in the same order) to compare.")
        if other:
            sim = bool(other[0].get("simulate"))
            parts.append("<span style='color:#a85400'>⚠ The reference is from "
                         + ("real" if sim else "simulated") + " taps: "
                         + ("simulated" if sim else "real") + " taps are not compared with "
                         "it (" + str(len(other)) + " here). Clear the reference and store "
                         "one from " + ("simulated" if sim else "real") + " taps.</span>")
    parts.append("<span style='color:#666666'>Rings: the tap decays for 50 ms or more with a "
                 "clear tone; crackle: three or more separate broadband bursts. Decay: how long "
                 "the tap stays within 20 dB of its maximum. Tap each tube the same way, and the chassis "
                 "between tubes for comparison.</span>")
    return "<br>".join(parts)


class TapPage(QWidget):
    """Top: the selected tap's waveform; middle: its spectrogram; bottom: the table of taps
    and the result."""

    COLS = ["#", "Name", "Ch", "Peak", "Ring freq", "Decay (−20 dB)", "Verdict", "Reference"]
    NAME_COL = 1

    def __init__(self):
        super().__init__()
        self.taps = []
        self.ref = None
        self.armed = None
        self.log_f = True
        self._filling = False
        self._spec_key = None

        self.wave_plot = pg.PlotWidget()
        self.wave_plot.showGrid(x=True, y=True, alpha=0.3)
        self.wave_plot.setLabel("left", "Output", units="V")
        self.wave_plot.setLabel("bottom", "Time from the trigger", units="s")
        self.wave_plot.setDownsampling(auto=True, mode="peak")
        self.wave_plot.setClipToView(True)
        self.wave_plot.addLegend(offset=(10, 10))
        self.curves = {}
        for ch in (0, 1):
            self.curves[ch] = self.wave_plot.plot(pen=pg.mkPen(CH_COLORS[ch], width=1),
                                                  name=f"CH{ch + 1}")
        self.ref_curve = self.wave_plot.plot(pen=pg.mkPen("#999", width=1, style=Qt.DashLine),
                                             name="reference")
        self.level_lines = [pg.InfiniteLine(angle=0, pen=pg.mkPen("#888", style=Qt.DotLine))
                            for _ in range(2)]
        for ln in self.level_lines:
            self.wave_plot.addItem(ln)
            ln.hide()
        self.trig_line = pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#888", style=Qt.DashLine))
        self.wave_plot.addItem(self.trig_line)

        self.spec_axis = _FreqAxis()
        self.spec_plot = pg.PlotWidget(axisItems={"left": self.spec_axis})
        self.spec_plot.setLabel("bottom", "Time from the trigger", units="s")
        self.spec_plot.setLabel("left", "Frequency")
        self.spec_plot.setXLink(self.wave_plot)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.spec_plot.addItem(self.image)
        self.cmap = pg.colormap.get("inferno")
        self.image.setColorMap(self.cmap)
        self.cbar = pg.ColorBarItem(values=(-120, -50), colorMap=self.cmap, label="dBV",
                                    interactive=False, width=14)
        self.cbar.setImageItem(self.image, insert_in=self.spec_plot.getPlotItem())

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.EditKeyPressed
                                   | QTableWidget.SelectedClicked)
        self.table.setToolTip("Double-click a name to rename the tap after its tube (e.g. V2a).")
        hh = self.table.horizontalHeader()
        for j in range(len(self.COLS)):
            hh.setSectionResizeMode(j, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(6, QHeaderView.Stretch)
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._selection_changed)

        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        self.result.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.result.setMinimumWidth(240)
        res_scroll = QScrollArea()
        res_scroll.setWidget(self.result)
        res_scroll.setWidgetResizable(True)
        self.key = QLabel()
        self.key.setWordWrap(True)

        bottom = QSplitter(Qt.Horizontal)
        bottom.addWidget(self.table)
        bottom.addWidget(res_scroll)
        bottom.setSizes([700, 330])
        vs = QSplitter(Qt.Vertical)
        vs.addWidget(self.wave_plot)
        vs.addWidget(self.spec_plot)
        vs.addWidget(bottom)
        vs.setSizes([230, 280, 250])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(vs, 1)
        lay.addWidget(self.key)
        self._update_result()

    # ---- data
    def set_armed(self, info):
        self.armed = info
        self._update_result()
        self._show_selected()

    def add_tap(self, d):
        """Store a tap from the worker and show it (selected). Returns its number."""
        t = dict(d, num=len(self.taps) + 1, name="")
        self.taps.append(t)
        self._fill_table(select=len(self.taps) - 1)
        return t["num"]

    def clear_taps(self):
        self.taps = []
        self._fill_table()
        self._show_selected()

    def set_ref(self, store):
        self.ref = [dict(t) for t in self.taps] if store and self.taps else None
        self._fill_table(select=self.selected())

    def set_log(self, log):
        self.log_f = bool(log)
        self._spec_key = None
        self._show_selected()

    def selected(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        return min(rows) if rows else None

    def recolour(self):
        """The theme changed: the table's and the Result box's channel colours."""
        self._fill_table(select=self.selected())

    # ---- table
    def _editing(self):
        """The row whose name is being typed, or None."""
        t = self.table
        return t.currentRow() if t.state() == QAbstractItemView.EditingState else None

    def _fill_table(self, select=None, committed=False):
        # a tap that came in while a name was typed closed the field: its text was lost
        # (review HB21-4). That cell and the selection are left alone
        editing = None if committed else self._editing()
        if editing is not None:
            select = None
        self._filling = True
        try:
            worst, loud = worst_tap(self.taps)
            kind = sim_kind(self.taps)
            self.table.setRowCount(len(self.taps))
            bold = QFont()
            bold.setBold(True)
            for row, t in enumerate(self.taps):
                i = main_channel(t)
                m, ch = t["metrics"][i], t["chs"][i]
                clip = "⚠ " if t["clipped"][i] else ""
                r = match_ref(t, self.ref)
                tonal = m["kind"] in ("ring", "slow")
                cells = [("★ " if t is worst else "") + str(t["num"]), tap_name(t), f"CH{ch + 1}",
                         f"{clip}{fmt_volt(m['peak_v'])} ({m['peak_db']:+.0f} dB)",
                         ta.fmt_hz(m["ring_hz"]) if tonal else "–",
                         ta.fmt_ms(m["decay_s"], m["decay_open"]),
                         ta.verdict(m) + sim_tag(t, kind),
                         short_verdict(r) if r is not None else ""]
                for j, text in enumerate(cells):
                    it = QTableWidgetItem(text)
                    flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
                    if j == self.NAME_COL:
                        flags |= Qt.ItemIsEditable
                        if not t["name"].strip():
                            it.setForeground(QColor(theme_color("#666666")))
                    it.setFlags(flags)
                    if j in (0, 3, 4, 5):
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if j == 2:
                        it.setForeground(QColor(theme_color(CH_COLORS[ch])))
                    if t is worst or (j == 3 and t is loud):
                        it.setFont(bold)
                    if j == 3 and t["clipped"][i]:
                        it.setToolTip("The input range clipped: the peak is higher.")
                    if j == 6 and sim_tag(t, kind):
                        it.setToolTip("A simulated tap (armed in Simulate), not a "
                                      "measurement: Clear taps before tapping on the HS3.")
                    if j == 7 and r is not None:
                        it.setForeground(QColor(theme_color("#666666")))
                    if not (row == editing and j == self.NAME_COL):
                        self.table.setItem(row, j, it)
            if select is not None and 0 <= select < len(self.taps):
                self.table.selectRow(select)
        finally:
            self._filling = False
        self._update_result()
        self._show_selected()

    def _item_changed(self, it):
        if self._filling or it.column() != self.NAME_COL:
            return
        row = it.row()
        if not 0 <= row < len(self.taps):
            return
        t = self.taps[row]
        name = it.text().strip()
        t["name"] = "" if name == f"Tap {t['num']}" else name
        self._fill_table(select=row, committed=True)

    def rename(self, row, name):
        """Rename tap `row` (as editing its Name cell does)."""
        self.table.item(row, self.NAME_COL).setText(name)

    def _selection_changed(self):
        if not self._filling:
            self._show_selected()

    def _update_result(self):
        self.result.setText(summary_html(self.taps, self.armed, self.ref))

    # ---- plots
    def _show_selected(self):
        row = self.selected()
        t = self.taps[row] if row is not None and row < len(self.taps) else None
        for ch in (0, 1):
            self.curves[ch].setData([], [])
            self.curves[ch].setVisible(False)
        self.ref_curve.setData([], [])
        if t is None:
            self.image.clear()
            self._spec_key = None
            for ln in self.level_lines:
                ln.hide()
            self.key.setText("")
            return
        fs, trig = t["fs"], t["trig"]
        for i, ch in enumerate(t["chs"]):
            x = t["xs"][i]
            tt = (np.arange(len(x)) - trig) / fs
            self.curves[ch].setData(tt, x)
            self.curves[ch].setVisible(True)
        r = match_ref(t, self.ref)
        if r is not None:
            i = main_channel(r)
            x = r["xs"][i]
            self.ref_curve.setData((np.arange(len(x)) - r["trig"]) / r["fs"], x)
        for ln, s in zip(self.level_lines, (1, -1)):
            ln.setPos(s * t["level"])
            ln.show()
        i = main_channel(t)
        key = (id(t), self.log_f)
        if key != self._spec_key:
            sp = ta.spectrogram(t["xs"][i], fs, trig, log=self.log_f)
            img = sp["img"].T                     # rows: frequency, columns: time
            if self.log_f:
                y0, y1 = math.log10(sp["f0"]), math.log10(sp["f1"])
            else:
                y0, y1 = sp["f0"], sp["f1"]
            hi = float(np.max(img))
            self.image.setImage(img, autoLevels=False)
            self.image.setRect(pg.QtCore.QRectF(sp["t0"], y0, sp["t1"] - sp["t0"], y1 - y0))
            self.cbar.setLevels((hi - SPEC_DB, hi))
            self.spec_plot.setLogMode(x=False, y=self.log_f)
            self.spec_plot.setYRange(y0, y1, padding=0)
            self._spec_key = key
        self.wave_plot.setXRange(-PRE_S, (len(t["xs"][0]) - trig) / fs, padding=0.01)
        ch = t["chs"][i]
        m = t["metrics"][i]
        self.key.setText(
            f"<b>{html.escape(tap_name(t))}</b>{sim_tag(t, sim_kind(self.taps))} (tap {t['num']}): "
            f"{ta.verdict(m)} · spectrogram of "
            f"<span style='color:{theme_color(CH_COLORS[ch])}'>CH{ch + 1}</span>, colour = "
            "dBV per 24 Hz bin · dotted: trigger level"
            + (" · <span style='color:#666666'>- - reference " + html.escape(tap_name(r)) + "</span>"
               if r is not None else ""))


# --------------------------------------------------------------------------- #
# The mode in the Hum & noise tab: controls (attributes of the tab, so they are saved
# with the settings), worker, page, export
# --------------------------------------------------------------------------- #
class TapMode(QObject):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.worker = None
        self._old_worker = None
        self._stopping = False
        self.page = TapPage()

        tab.tap_channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            tab.tap_channel.addItem(name, chs)
        tab.tap_channel.setToolTip("CH1 is the trigger: the output of the channel whose tubes "
                                   "you tap.\nCH1 + CH2 also records the other channel.")
        tab.tap_range = QComboBox()
        tab.tap_range.addItem("Auto", None)
        for r in HS3_RANGES[:6]:
            tab.tap_range.addItem(f"±{r:g} V", float(r))
        tab.tap_range.setToolTip("Auto: the idle noise on ±0.8 V, then the smallest range with\n"
                                 "room for taps 40x the trigger level (at least ±0.2 V); a tap "
                                 "that clips\nraises it for the next taps.")
        tab.tap_factor = QDoubleSpinBox()
        tab.tap_factor.setRange(2.0, 1000.0)
        tab.tap_factor.setDecimals(1)
        tab.tap_factor.setValue(DEFAULT_FACTOR)
        tab.tap_factor.setSuffix(" × idle rms")
        tab.tap_factor.setToolTip(
            "Trigger level: this many times the idle noise rms on CH1 (measured when arming),\n"
            "but at least 1.25 x the idle peak, so hum and noise don't trigger. Higher: only\n"
            "firm taps trigger; lower: lighter taps too.")
        tab.tap_holdoff = QDoubleSpinBox()
        tab.tap_holdoff.setRange(0.0, 5.0)
        tab.tap_holdoff.setDecimals(1)
        tab.tap_holdoff.setSingleStep(0.1)
        tab.tap_holdoff.setValue(DEFAULT_HOLDOFF)
        tab.tap_holdoff.setSuffix(" s")
        tab.tap_holdoff.setToolTip("Wait this long after each tap (after its 1.34 s record) "
                                   "before re-arming,\nso a long ring does not trigger again.")
        tab.tap_faxis = QComboBox()
        tab.tap_faxis.addItems(["Log", "Linear"])
        tab.tap_faxis.setToolTip("Frequency axis of the spectrogram: log shows 20 Hz … 20 kHz "
                                 "evenly by octaves,\nlinear spreads out the kHz range where "
                                 "tubes ring.")
        tab.tap_faxis.currentIndexChanged.connect(lambda i: self.page.set_log(i == 0))
        tab.tap_arm_btn = QPushButton("Arm")
        theme.set_role(tab.tap_arm_btn, "start")
        tab.tap_arm_btn.setToolTip("Measure the idle noise, then wait for taps; re-arms after "
                                   "each tap until Stop.")
        tab.tap_arm_btn.clicked.connect(self.arm)
        tab.tap_clear_btn = QPushButton("Clear taps")
        tab.tap_clear_btn.setEnabled(False)
        tab.tap_clear_btn.clicked.connect(self.clear)
        tab.tap_ref_btn = QPushButton("Store as reference")
        tab.tap_ref_btn.setToolTip("Keep these taps to compare with, e.g. before replacing a "
                                   "tube: name\nthe new taps as these (or tap in the same "
                                   "order).")
        tab.tap_ref_btn.setEnabled(False)
        tab.tap_ref_btn.clicked.connect(lambda: self.set_ref(True))
        tab.tap_clear_ref_btn = QPushButton("Clear reference")
        tab.tap_clear_ref_btn.setEnabled(False)
        tab.tap_clear_ref_btn.clicked.connect(lambda: self.set_ref(False))

        wiring = QLabel("<b>Wiring</b>: generator off, amplifier input shorted, output on its "
                        "load → CH1 (CH2 optional). Arm, wait for “Armed”, then tap each tube "
                        "with a pencil, one about every two seconds.")
        wiring.setWordWrap(True)
        form = QFormLayout()
        form.addRow(wiring)
        form.addRow("Channels", tab.tap_channel)
        form.addRow("Range", tab.tap_range)
        form.addRow("Trigger", tab.tap_factor)
        form.addRow("Hold-off", tab.tap_holdoff)
        form.addRow("Frequency axis", tab.tap_faxis)
        r1 = QHBoxLayout()
        r1.addWidget(tab.tap_clear_btn)
        r2 = QHBoxLayout()
        r2.addWidget(tab.tap_ref_btn)
        r2.addWidget(tab.tap_clear_ref_btn)
        form.addRow(r1)
        form.addRow(r2)
        self.box = QGroupBox("Tap test")
        self.box.setLayout(form)
        self.controls = (tab.tap_channel, tab.tap_range, tab.tap_factor, tab.tap_holdoff)

    # ---- running
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def _stale(self):
        w = self.sender()
        return w is not None and w is not self.worker

    def arm(self):
        tab = self.tab
        if tab.is_running():
            return
        room = MAX_TAPS - len(self.page.taps)
        if room <= 0:
            msg = f"The list holds {MAX_TAPS} taps: export it, then Clear taps to go on."
            tab.status.setText(msg)
            QMessageBox.warning(tab, "Tap list full", msg)
            return
        cfg = SimpleNamespace(channels=list(tab.tap_channel.currentData()),
                              range=tab.tap_range.currentData(),
                              factor=tab.tap_factor.value(), holdoff=tab.tap_holdoff.value(),
                              max_taps=room, simulate=tab.simulate.isChecked(),
                              open_timeout=getattr(tab, "open_timeout", 15.0))
        tab._release()
        if not cfg.simulate and tab.busy is not None:
            if not tab.busy.try_acquire(tab.OWNER):
                msg = f"The HS3 is in use by the {tab.busy.owner}. Stop it there first."
                tab.status.setText(msg)
                QMessageBox.warning(tab, "Instrument busy", msg)
                return
            tab._holding = True
        self._stopping = False
        self._old_worker = self.worker
        self.worker = TapWorker(cfg)
        self.worker.armed.connect(self._on_armed)
        self.worker.tap.connect(self._on_tap)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        tab.acq_label.setText(f"16 bit · {FS / 1e3:.4g} kSa/s · {N_REC} pts "
                              f"({N_REC / FS:.3g} s per tap) · {PRE_S * 1e3:.0f} ms before "
                              "the trigger")
        self.set_running(True)
        self.worker.start()

    def stop(self):
        if self.is_running():
            self._stopping = True
            self.worker.stop()
            self.tab.status.setText("Stopping…")

    def shutdown(self):
        """Stop and wait (closing). False: still running after 15 s."""
        if self.is_running():
            self.worker.stop()
            if not self.worker.wait(15000):
                return False
        return True

    def set_running(self, running):
        tab = self.tab
        tab._set_running(running)
        tab.tap_arm_btn.setEnabled(not running)
        for w in self.controls:
            w.setEnabled(not running)
        self.update_buttons()

    def update_buttons(self):
        tab, have = self.tab, bool(self.page.taps)
        running = self.is_running()
        tab.tap_clear_btn.setEnabled(have and not running)
        tab.tap_ref_btn.setEnabled(have)
        tab.tap_clear_ref_btn.setEnabled(self.page.ref is not None)
        if tab.is_tap_mode():
            tab.export_btn.setEnabled(have)

    def _on_status(self, text):
        if self._stale():
            return
        if self._stopping and text != "Stopped":
            return                              # Stop owns the status until "Stopped"
        self.tab.status.setText(text)

    def _on_armed(self, info):
        if not self._stale():
            self.page.set_armed(info)

    def _on_tap(self, d):
        if self._stale():
            return
        self.page.add_tap(d)
        self.update_buttons()

    def _on_failed(self, msg):
        if self._stale():
            return
        self.tab.status.setText(f"Error: {msg}")
        QMessageBox.critical(self.tab, "Tap test failed", msg)

    def _on_finished(self):
        if self._stale():
            return
        if self.tab._others_running(self):
            # queued from a test that ended just before a hum measurement (or a B+ node)
            # started: the HS3 and the shared controls are that measurement's now
            self._stopping = False
            for w in self.controls:
                w.setEnabled(True)
            self.update_buttons()
            return
        self.tab._release()
        self.set_running(False)
        st = self.tab.status.text()
        if self._stopping and not st.startswith("Error"):
            self.tab.status.setText("Stopped")
        self._stopping = False

    # ---- taps
    def clear(self):
        if self.is_running():
            return
        self.page.clear_taps()
        self.update_buttons()

    def set_ref(self, store):
        self.page.set_ref(store)
        self.update_buttons()

    def export_csv(self):
        taps = self.page.taps
        if not taps:
            return
        import settings_store
        tab = self.tab
        path, _ = QFileDialog.getSaveFileName(
            tab, "Export microphonics tap test",
            os.path.join(settings_store.default_folder(), "tap_test.csv"), "CSV (*.csv)")
        if not path:
            return
        a = self.page.armed or {}
        # the tag from the taps, not from the last arming (review HB12-3)
        kind = sim_kind(taps)
        tag = (["simulated"] if kind == "all" else
               ["partly simulated (see the simulated column)"] if kind == "some" else [])
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerows(dut_rows(getattr(tab, "setup", None), kind == "all" or " ".join(tag)))
                w.writerow(["# Microphonics tap test", time.strftime("%Y-%m-%d %H:%M:%S"),
                            f"{len(taps)} taps", f"{FS:g} Sa/s", f"{N_REC} samples",
                            f"{PRE_S * 1e3:g} ms pre-trigger"] + tag)
                if a:
                    w.writerow(["trigger level (V)", a["level"], "kind", a["kind"]])
                    for ch, v in a["noise"].items():
                        w.writerow([f"CH{ch + 1} idle noise (V rms, 20 Hz-20 kHz)", v,
                                    "range (V)", a["range"].get(ch, "")])
                w.writerow([])
                w.writerow(CSV_HEADER)
                w.writerows(csv_rows(taps, self.page.ref))
        except OSError as e:
            QMessageBox.warning(tab, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(tab.status, path)
