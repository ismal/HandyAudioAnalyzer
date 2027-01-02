"""
"Crackle hunter / warm-up log", a mode of the Hum & noise tab (analysis in
crackle_analysis.py): the outputs recorded back to back with no signal, for minutes or hours,
DC coupled. Each record gives the DC offset, the hum and the noise of each channel, and every
click, crackle or pop with its time, peak and waveform, marked when it reaches both channels
at once. The page shows the events on a time line, hum, noise and DC against time (the
warm-up), the events in a table (a click on one shows its waveform) and the summary.

For a warm-up log start the log with the amplifier off and switch it on: the log begins with
the silence before power-on. A long log keeps running when another tab is shown; Stop (or
Stop all) ends it.
"""

import csv
import math
import os
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHeaderView, QLabel, QMessageBox, QPushButton, QScrollArea, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget)

import crackle_analysis as ca
import hum_analysis as ha
from dut_info import dut_rows
from hs3_common import driver_error, no_test_signal
from power_tab import LogAxis
from thd_tab import CH_COLORS, HS3_RANGES, Hs3Backend, theme_color
import theme

FACTOR_MIN = 6.0                    # "Event at": at 5 x the noise itself gives 3 events a minute
                                    # on a healthy amplifier, and a red line (review HB25-5)
FS, N = 97656.25, 65536             # 16 bit, 0.67 s per record
DURATIONS = [("5 min", 300.0), ("15 min", 900.0), ("30 min", 1800.0), ("1 h", 3600.0),
             ("2 h", 7200.0), ("4 h", 14400.0), ("8 h", 28800.0), ("Until Stop", None)]
DEFAULT_DURATION = 2
CHANNEL_CHOICES = [("CH1 + CH2", [0, 1]), ("CH1", [0]), ("CH2", [1])]
MAX_SNIPPETS = 400                  # events whose waveform is kept
MAX_TABLE = 2000                    # rows in the events table (the newest)
MAX_EVENTS = 20000                  # events kept one by one, so hours of them fill neither the
MAX_PULSES = 2000                   # memory nor the page (review HB19-3); pulses in step with
KEEP_EVERY_S = 10.0                 # the mains: then one this often; all are counted
REDRAW_MS = 500
SIM_TIME = 1.0                      # tests set 0: simulated time passes at once
SIM_DEAD = 0.02                     # s between simulated records (the HS3's dead time)


def fmt_v(v):
    if v is None or not math.isfinite(v):
        return "–"
    a = abs(v)
    if a >= 0.9995:                 # the unit of the rounded value: 0.9997 V is 1 V, not
        return f"{v:.3g} V"         # 1e+03 mV (review OD19-3)
    if a >= 0.9995e-3:
        return f"{v * 1e3:.3g} mV"
    return f"{v * 1e6:.3g} µV"


def kind_text(e):
    """An event's kind, for the table and the CSV."""
    return "mains pulse" if e.get("pulse") else e["kind"]


def fmt_clock(s):
    s = int(max(0, s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else \
        f"{s // 60}:{s % 60:02d}"


# --------------------------------------------------------------------------- #
# Simulated amplifier: warming up from power-on, a crackling plate resistor in CH1, a rare
# click in CH2, and pops from the mains in both. cfg.on_at (s, default 0): switched on that
# long after the log started (a warm-up log: before, only the HS3's own noise and no events);
# cfg.warm_tau: the tubes' warm-up time constant (default SIM_WARM_TAU). Review HN11-1.
# --------------------------------------------------------------------------- #
SIM_WARM_TAU = 40.0                 # s: the tubes come up
SIM_HUM_EXTRA_TAU = 90.0            # s: extra hum while the heaters settle
SIM_RATES = {"ch1": 4.0, "ch1_burst": 1.0, "ch2": 0.3, "both": 0.6}    # per minute
SIM_DC = (0.015, -0.008)            # V at power-on, drifting to a few mV


class SimCrackle:
    def __init__(self, cfg):
        self.chs = list(cfg.channels)
        self.k = [1.0, 1.0]
        self.fs, self.n = FS, N
        self.t = 0.0
        self.r = {ch: 0.8 for ch in self.chs}
        self.rng = np.random.default_rng(getattr(cfg, "seed", None))
        self.on_at = float(getattr(cfg, "on_at", 0.0) or 0.0)
        self.warm_tau = float(getattr(cfg, "warm_tau", None) or SIM_WARM_TAU)
        self.injected = []          # (t, key, amplitude): what was put in (tests)

    def configure(self, bits, fs, n, fs_min=None):
        self.fs, self.n = fs, n
        return fs, n

    def set_range(self, v, ch):
        self.r[ch] = min((r for r in HS3_RANGES if r >= v * 0.9999), default=HS3_RANGES[-1])
        return self.r[ch]

    def elapsed(self):
        return self.t

    def _events(self, dur):
        rng, out = self.rng, []
        for key, rate in SIM_RATES.items():
            for _ in range(rng.poisson(rate * dur / 60.0)):
                out.append((key, rng.uniform(0.01, dur - 0.03)))
        return out

    def capture(self, should_stop=None):
        stop = should_stop or (lambda: False)
        end = time.time() + min(self.n / self.fs, 0.1) * SIM_TIME
        while time.time() < end:
            if stop():
                raise InterruptedError
            time.sleep(0.005)
        if stop():
            raise InterruptedError
        t0, n, fs, rng = self.t, self.n, self.fs, self.rng
        ta = t0 - self.on_at        # the amplifier's time since power-on (< 0: still off)
        on = ta >= 0
        ta = max(ta, 0.0)
        tt = ta + np.arange(n) / fs
        g = 1 - math.exp(-ta / self.warm_tau)
        hum_scale = g * (1 + 1.5 * math.exp(-ta / SIM_HUM_EXTRA_TAU))
        evs = self._events(n / fs) if on else []
        amps = {}
        for key, te in evs:
            amps[te] = (0.03 * g + 0.004 if key == "both" else 0.003 if key == "ch2"
                        else rng.uniform(0.002, 0.008) if key == "ch1"
                        else rng.uniform(0.002, 0.006))
            self.injected.append((t0 + te, key, amps[te]))
        out = []
        for ch in self.chs:
            x = ha.synth(fs, n, mains=50.03, scale=0.3 + 0.7 * g, rng=rng,
                         hum={k: v * hum_scale / (0.3 + 0.7 * g) * (1.0 if ch == 0 else 0.8)
                              for k, v in ha.SIM_HUM.items()})
            x += SIM_DC[ch] * (0.15 + 0.85 * np.exp(-tt / 120.0)) * g
            for key, te in evs:
                i0 = int(te * fs)
                if (key == "both" or (key in ("ch1", "ch1_burst") and ch == 0)
                        or (key == "ch2" and ch == 1)):
                    x += ca.synth_click(n, fs, i0, amps[te],
                                        "burst" if key == "ch1_burst" else "click", rng)
            r = self.r[ch]
            q = 2 * r / 2 ** 16
            out.append(np.clip(np.round(x / q) * q, -r, r - q))
        self.t += n / fs + SIM_DEAD
        return out

    def close(self):
        pass


class CrackleHS3(Hs3Backend):
    def __init__(self, channels, timeout=15.0, should_stop=None, status=None):
        super().__init__(channels, False, timeout=timeout, should_stop=should_stop,
                         status=status)
        no_test_signal(self)
        self._t0 = time.monotonic()

    def elapsed(self):
        return time.monotonic() - self._t0


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
class CrackleWorker(QThread):
    record = Signal(object)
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
            dev = (SimCrackle(c) if c.simulate else
                   CrackleHS3(c.channels, c.open_timeout, self._stopping, self.status.emit))
            fs, n = dev.configure(16, FS, N)
            k = [1.0, 1.0] if c.simulate else list(dev.k)
            rng = {ch: dev.set_range(c.range * k[ch], ch) for ch in c.channels}
            tracker = ca.SigmaTracker()
            tails, carries, kept, near = {}, {}, [], []
            n_ev = 0
            t_end = 0.0                 # the end of the last record analysed

            def finish(t_rec, caps, ys, nxt):
                """Analyse the held record (caps, high-passed ys). A loud run at its end is
                a burst only when the next record (nxt: high-passed) starts back at the
                noise (review HB13-1): so each record is analysed, and shown, when the next
                one is in, the last when the log ends. An event going on into the next
                record comes with that one, as one event (review HB18-7). Returns the record
                and the status."""
                nonlocal n_ev, t_end
                rec = dict(run=c.run, t=t_rec, dur=n / fs, ch={}, events=[])
                for i, ch in enumerate(c.channels):
                    ref = tracker.ref(ch)
                    st, ev = ca.analyze_record(
                        caps[i], fs, c.mains, ref, c.factor, t_rec, ch, rng[ch],
                        snippets=n_ev < MAX_SNIPPETS, prev_tail=tails.get(ch, 0),
                        next_noise=None if nxt is None else nxt[i], y=ys[i],
                        carry=carries.get(ch, {}))
                    tracker.add(ch, st["sigma"], st["level"])
                    tails[ch], carries[ch] = st["tail"], st.pop("carry")
                    rec["ch"][ch] = st
                    rec["events"] += ev
                # one that a stretch in the other channel, which the next record judges, may
                # put in both comes with that record; those given out before (near), and the
                # stretch as it is now, count for the marks of the others
                wait = ([] if nxt is None else
                        [e for v in carries.values() for e in ca.waiting(v)])
                evs = ca.mark_both(kept + rec["events"], near + (
                    [v["event"] for v in carries.values() if "event" in v] if wait else []))
                rec["events"], kept[:] = ca.hold_back(evs, wait)
                near[:] = ca.still_near(near + rec["events"], kept + wait)
                n_ev += len(rec["events"])
                t_end = t_rec + n / fs
                total = "" if c.duration is None else f" / {fmt_clock(c.duration)}"
                return rec, (f"Logging {fmt_clock(t_rec + n / fs)}{total} · {n_ev} "
                             f"event{'s' if n_ev != 1 else ''}")

            # The records are analysed in a second thread while the next one is captured, so
            # the analysis (about 0.2 s a record) does not add to the HS3's dead time between
            # records (review HB14-4). This thread alone uses the instrument and emits the
            # signals; the analysis thread alone touches tracker, tails, carries, kept, near
            # and n_ev.
            todo = queue.Queue(maxsize=2)   # captured (t_rec, caps); None: the log ends
            done = queue.Queue()            # (record, status), or the analysis's error

            def analyse():
                held = None         # the last record, analysed once the next one is in
                try:
                    while (item := todo.get()) is not None:
                        t_rec, caps = item
                        ys = [ca.highpass(x, fs) for x in caps]
                        if held is not None:
                            h, held = held, None
                            done.put(finish(*h, ys))
                        held = (t_rec, caps, ys)
                    if held is not None:        # the log's last record: nothing after it
                        done.put(finish(*held, None))
                except BaseException as e:
                    if kept:            # events found before it: shown all the same
                        done.put((dict(run=c.run, t=t_end, dur=0.0, ch={}, events=kept[:]),
                                  "The analysis failed"))
                    done.put(e)

            def emit_done():
                """Emit the records analysed so far; raise the analysis's error."""
                while True:
                    try:
                        item = done.get_nowait()
                    except queue.Empty:
                        return
                    if isinstance(item, BaseException):
                        raise item
                    self.record.emit(item[0])
                    self.status.emit(item[1])

            def put(item):
                while ana.is_alive():           # (once it is not, its error is in done)
                    try:
                        todo.put(item, timeout=0.05)
                        return
                    except queue.Full:
                        emit_done()

            def polling():
                emit_done()
                return self._stop

            ana = threading.Thread(target=analyse, name="crackle-analysis", daemon=True)
            ana.start()
            t_start = dev.elapsed()
            try:
                while not self._stop:
                    t_rec = dev.elapsed() - t_start
                    if c.duration is not None and t_rec >= c.duration:
                        break
                    caps = dev.capture(polling)
                    put((t_rec, caps))
                    emit_done()
            finally:
                # the records still in the queue, and the last one with nothing after it
                try:
                    put(None)
                finally:
                    ana.join()
                emit_done()
            self.status.emit("Stopped" if self._stop else "Done")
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


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
EV_COLS = ["Time", "Ch", "Peak", "Duration", "Kind"]
SNIP_HINT = "Click an event for its waveform."


class _Span(pg.GraphicsObject):
    """Draws nothing; gives the events plot's x auto-range the whole log (0 to the elapsed
    time), so the events, hum/noise and DC plots (x-linked to it) show all of it, not just
    the span of the events (review HB12-2). No y bounds: the y auto-range is the events'."""

    def __init__(self):
        super().__init__()
        self._x = None

    def set_span(self, x1):
        x = None if x1 is None or not x1 > 0 else (0.0, float(x1))
        if x != self._x:
            self._x = x
            self.informViewBoundsChanged()

    def dataBounds(self, ax, frac=1.0, orthoRange=None):
        return self._x if ax == 0 and self._x is not None else (None, None)

    def boundingRect(self):
        return QRectF()

    def paint(self, p, *args):
        pass


class CracklePage(QWidget):
    def __init__(self):
        super().__init__()
        self.channels = [0, 1]
        self._row_cols = None           # the channel colours the table rows were given
        self.clear()
        self._pending = False
        self.ev_plot = pg.PlotWidget(axisItems={"left": LogAxis("left", fmt_v)})
        self.ev_plot.setLogMode(y=True)
        self.ev_plot.setLabel("left", "Events (peak)")
        self.hn_plot = pg.PlotWidget(axisItems={"left": LogAxis("left", fmt_v)})
        self.hn_plot.setLogMode(y=True)
        self.hn_plot.setLabel("left", "Hum, noise (V rms)")
        self.dc_plot = pg.PlotWidget()
        self.dc_plot.setLabel("left", "DC offset", units="V")
        self.dc_plot.setLabel("bottom", "Time (min)")
        for p in (self.ev_plot, self.hn_plot, self.dc_plot):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setClipToView(True)
            p.setDownsampling(auto=True, mode="peak")
        self.hn_plot.setXLink(self.ev_plot)
        self.dc_plot.setXLink(self.ev_plot)
        self.key = QLabel()
        self.key.setWordWrap(True)
        self.summary = QLabel("Start the log: the result appears here.")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        self.summary.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        f = self.summary.font()
        f.setPointSizeF(f.pointSizeF() * 1.1)
        self.summary.setFont(f)
        self.table = QTableWidget(0, len(EV_COLS))
        self.table.setHorizontalHeaderLabels(EV_COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._show_snippet)
        self.snip_plot = pg.PlotWidget()
        self.snip_plot.showGrid(x=True, y=True, alpha=0.3)
        self.snip_plot.setLabel("bottom", "Time from the event", units="s")
        self.snip_plot.setLabel("left", "Output", units="V")
        self.snip_label = QLabel(SNIP_HINT)
        self.snip_label.setTextFormat(Qt.RichText)
        plots = QVBoxLayout()
        plots.addWidget(self.ev_plot, 1)
        plots.addWidget(self.hn_plot, 1)
        plots.addWidget(self.dc_plot, 1)
        plots.addWidget(self.key)
        right = QSplitter(Qt.Vertical)
        sa = QScrollArea()
        sa.setWidget(self.summary)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.NoFrame)
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right.addWidget(sa)
        right.addWidget(self.table)
        sw = QWidget()
        sl = QVBoxLayout(sw)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(self.snip_label)
        sl.addWidget(self.snip_plot, 1)
        right.addWidget(sw)
        right.setSizes([330, 210, 220])
        left = QWidget()
        left.setLayout(plots)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([700, 380])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._refresh)

    def clear(self, channels=None, duration=None):
        if channels is not None:
            self.channels = list(channels)
        self.records = []
        self.events = []                # those kept one by one; more: the tally of the rest
        self.more = None
        self._kept, self._next = [0, 0], [0.0, 0.0]     # crackle, mains pulses (see _keep)
        self._finder = ca.PulseFinder()
        self._renamed = False
        self._reset_series()
        self.duration = duration
        self.elapsed = 0.0
        self._offset = 0
        if hasattr(self, "table"):
            self.table.setRowCount(0)
            self.snip_plot.clear()
            self.snip_label.setText(SNIP_HINT)
            # a new log: all of it, not the last log's zoom or pan (review HB13-3). The x
            # range is the events plot's: an x auto-range on a linked plot would switch the
            # events plot's off, and the trends stayed on the first record
            self.ev_plot.getViewBox().enableAutoRange()
            for p in (self.hn_plot, self.dc_plot):
                p.getViewBox().enableAutoRange(x=False, y=True)
            self.redraw()

    def _reset_series(self):
        """Per channel the trend values and the events' points, grown record by record, so
        a redraw of an 8-hour log does not walk all its records again."""
        self.series = {ch: dict(t=[], hum=[], noise=[], dc=[]) for ch in (0, 1)}
        self._ev_pts = {(ch, both): ([], []) for ch in (0, 1) for both in (False, True)}
        self._items = None

    def _keep(self, events):
        """Those of a record's events to keep one by one: the first MAX_EVENTS, and of pulses
        in step with the mains the first MAX_PULSES, then one (with what is there in the
        other channel) every KEEP_EVERY_S, so the time line goes on. The others are only
        counted (review HB19-3)."""
        keep = []
        for pulses, most in enumerate((MAX_EVENTS, MAX_PULSES)):
            part = sorted((e for e in events if bool(e["pulse"]) == bool(pulses)),
                          key=lambda e: e["t"])
            if part and self._kept[pulses] >= most:
                first, more = part[0], part
                part = []
                if first["t"] >= self._next[pulses]:
                    self._next[pulses] = first["t"] + KEEP_EVERY_S
                    part = [e for e in more if ca.touch(e, first)]
                    more = [e for e in more if not ca.touch(e, first)]
                self.more = ca.tally(more, self.more)
            self._kept[pulses] += len(part)
            keep += part
        return sorted(keep, key=lambda e: e["t"])

    def add_record(self, rec):
        # without its events: those that are only counted would stay in the memory
        self.records.append({k: v for k, v in rec.items() if k != "events"})
        self._renamed |= self._finder.add(rec["ch"], rec["events"])
        new = self._keep(rec["events"])
        self.events += new
        for ch, st in rec["ch"].items():
            ser = self.series[ch]
            ser["t"].append(rec["t"])
            for key in ("hum", "noise", "dc"):
                ser[key].append(st[key])
        for e in new:                  # "both" is set before (the worker, the finder)
            xs, ys = self._ev_pts[(e["ch"], e["both"])]
            xs.append(e["t"] / 60)
            ys.append(e["peak"])
        self.elapsed = rec["t"] + rec["dur"]
        if not self._timer.isActive():
            self._timer.start(REDRAW_MS)

    def flush(self):
        self._timer.stop()
        self.redraw()

    def redraw(self):
        """Everything anew: the plot items (in the current theme's colours), their data,
        the table and the summary."""
        for p in (self.ev_plot, self.hn_plot, self.dc_plot):
            p.clear()
        self._items = {}
        self._span = _Span()
        self.ev_plot.addItem(self._span)
        keys = []
        for ch in self.channels:
            col = CH_COLORS[ch]
            keys.append(f"<span style='color:{col}'>■ CH{ch + 1}</span>")
            for key, style in (("hum", Qt.SolidLine), ("noise", Qt.DashLine)):
                self._items[(ch, key)] = self._curve(
                    self.hn_plot, pen=pg.mkPen(col, width=1.5, style=style))
            self._items[(ch, "dc")] = self._curve(self.dc_plot, pen=pg.mkPen(col, width=1.5))
            for both, sym, size in ((False, "o", 6), (True, "star", 11)):
                self._items[(ch, both)] = self.ev_plot.plot(
                    [], [], pen=None, symbol=sym, symbolSize=size, symbolBrush=col,
                    symbolPen=col)
        keys += ["● one channel", "★ both channels at once", "— hum", "- - noise"]
        self.key.setText(" &nbsp; ".join(keys))
        self._refresh()

    @staticmethod
    def _curve(plot, pen):
        """A trend line that draws only what is in view and, over hours, one min/max pair
        per pixel instead of every record (the same picture, a fraction of the time)."""
        c = plot.plot([], [], pen=pen)
        c.setClipToView(True)
        c.setDownsampling(auto=True, method="peak")
        return c

    def _refresh(self):
        """New records in: only the data of the existing items, the table and the summary
        (the timer's redraw while logging)."""
        if self._items is None:
            self.redraw()
            return
        for ch in self.channels:
            ser = self.series[ch]
            t = np.asarray(ser["t"], float) / 60
            for key in ("hum", "noise"):
                v = np.asarray(ser[key], float)
                ok = v > 0                               # a log axis: no zeros
                self._items[(ch, key)].setData(t[ok], v[ok])
            self._items[(ch, "dc")].setData(t, np.asarray(ser["dc"], float))
            for both in (False, True):
                xs, ys = self._ev_pts[(ch, both)]
                self._items[(ch, both)].setData(xs, ys)
        self._span.set_span(self.elapsed / 60 if self.records else None)
        self._fill_table()
        self.summary.setText(summary_html(self.records, self.events, self.channels,
                                          self.duration, self.series, self.more,
                                          getattr(self, "lowest", False)))

    def _ch_cols(self):
        return [QColor(theme_color(c)) for c in CH_COLORS[:2]]

    def _selected_event(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        i = self._offset + rows[0].row()
        return self.events[i] if i < len(self.events) else None

    def recolour(self):
        """The theme changed: the Ch column in the theme's channel colours (review HN11-3)."""
        cols = self._ch_cols()
        self._row_cols = [c.name() for c in cols]
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 1)
            i = self._offset + r
            if it is not None and i < len(self.events):
                it.setForeground(cols[self.events[i]["ch"]])

    def _fill_table(self):
        """The newest MAX_TABLE events. New rows are appended; once the window slides, the
        oldest rows are removed, so a selected event keeps its row and its waveform; when its
        row goes, the waveform and its label are cleared (review HN11-4). Rows already there
        are recoloured after a theme change (review HN11-3)."""
        off = max(0, len(self.events) - MAX_TABLE)
        ev = self.events[off:]
        t = self.table
        sel = self._selected_event()
        t.blockSignals(True)
        try:
            drop, have = off - self._offset, t.rowCount()
            if drop < 0 or drop >= have or have - drop > len(ev):
                t.setRowCount(0)
            elif drop:
                t.model().removeRows(0, drop)
            self._offset = off
            cols = self._ch_cols()
            if [c.name() for c in cols] != self._row_cols:
                self.recolour()
            have = t.rowCount()
            if self._renamed:               # events before turned out to be mains pulses
                self._renamed = False
                for r in range(have):
                    t.item(r, 4).setText(self._kind(ev[r]))
            t.setRowCount(len(ev))
            for r in range(have, len(ev)):
                e = ev[r]
                vals = [fmt_clock(e["t"]) + f".{int((e['t'] % 1) * 1000):03d}",
                        "both" if e["both"] else f"CH{e['ch'] + 1}", fmt_v(e["peak"]),
                        f"{e['dur'] * 1e3:.1f} ms", self._kind(e)]
                for c, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    if c == 1:
                        it.setForeground(cols[e["ch"]])
                    t.setItem(r, c, it)
            if sel is not None and self._selected_event() is not sel:
                t.clearSelection()          # Qt moves it to a neighbour: not what was chosen
        finally:
            t.blockSignals(False)
        if sel is not None and self._selected_event() is not sel:
            self._show_snippet()

    @staticmethod
    def _kind(e):
        return kind_text(e) + (" (clipped)" if e["clipped"] else "")

    def _show_snippet(self):
        self.snip_plot.clear()
        e = self._selected_event()
        if e is None:
            self.snip_label.setText(SNIP_HINT)      # no stale label (review HN11-4)
            return
        if "snippet" not in e:
            self.snip_label.setText(f"{fmt_clock(e['t'])}: no waveform kept (only the first "
                                    f"{MAX_SNIPPETS} events keep theirs).")
            return
        y = np.asarray(e["snippet"], float)
        t = e["snip_t0"] + np.arange(len(y)) / FS
        self.snip_plot.plot(t, y, pen=pg.mkPen("#888", width=1))
        if "snippet_hp" in e:
            self.snip_plot.plot(t, np.asarray(e["snippet_hp"], float),
                                pen=pg.mkPen(CH_COLORS[e["ch"]], width=1.2))
        self.snip_label.setText(f"CH{e['ch'] + 1} at {fmt_clock(e['t'])}: {kind_text(e)}, "
                                f"peak {fmt_v(e['peak'])}, {e['dur'] * 1e3:.1f} ms"
                                + (" — also in the other channel" if e["both"] else "")
                                + "<br><span style='color:#666666'>grey: the output; colour: "
                                "above 1 kHz (what is detected)</span>")


def summary_html(records, events, channels, duration=None, series=None, more=None, lowest=False):
    if not records:
        return "Start the log: the result appears here."
    s = ca.summarize(records, events, channels, series=series, more=more)
    lines = [f"<b>Logged {ca.fmt_minutes(s['elapsed'])}</b>"
             + ("" if duration is None else f" of {ca.fmt_minutes(duration)}")
             + (f" · {100 * s['coverage']:.0f} % recorded" if s["coverage"] else "")]
    for ch in channels:
        c = s["ch"][ch]
        col = CH_COLORS[ch]
        rate = "" if c["rate"] is None else f", {c['rate']:.2f}/min"
        lines.append(f"<span style='color:{col}'><b>CH{ch + 1}</b></span>: {c['n']} events"
                     f"{rate} ({c['n_click']} clicks, {c['n_burst']} bursts"
                     + (f", {c['n_pulse']} mains pulses" if c["n_pulse"] else "")
                     # (nothing to compare with when one channel is logged: HB20-3)
                     + (f"; {c['n_only']} in this channel only)" if len(channels) > 1 else ")"))
        if c["biggest"] is not None:
            b = c["biggest"]
            lines.append(f"&nbsp;&nbsp;biggest {fmt_v(b['peak'])} at {fmt_clock(b['t'])}")
        if c["hum_first"] is not None:
            first = fmt_v(c["hum_first"]) if c["hum_first"] else "none"
            lines.append(f"&nbsp;&nbsp;hum {first} → {fmt_v(c['hum_last'])}, "
                         f"DC {fmt_v(c['dc_first'])} → {fmt_v(c['dc_last'])}")
    if len(channels) > 1:
        lines.append(f"<b>Both channels at once</b>: {s['n_both']}")
    if more is not None:
        lines.append(listed_text(events, s))
    for level, text in ca.verdict(s, channels, lowest):
        col = {"ok": "#1d7a1d", "warn": "#a85400", "bad": "#c62828"}.get(level)
        lines.append(f"<span style='color:{col}'>{text}</span>" if col else text)
    return "<br>".join(lines)


def listed_text(events, summary):
    n = sum(c["n"] for c in summary["ch"].values())
    return (f"{len(events)} of the {n} events are listed one by one, the others only counted "
            f"(from {MAX_EVENTS} events or {MAX_PULSES} mains pulses on, one every "
            f"{KEEP_EVERY_S:g} s is listed).")


# --------------------------------------------------------------------------- #
# The mode
# --------------------------------------------------------------------------- #
class CrackleMode(QObject):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.worker = None
        self._old_worker = None
        self._stopping = False
        self._run = 0
        self.cfg = None
        self.seed = None                # Simulate: a fixed seed repeats a log (tests)
        self.page = CracklePage()
        tab.crk_channel = QComboBox()
        for name, chs in CHANNEL_CHOICES:
            tab.crk_channel.addItem(name, chs)
        tab.crk_range = QComboBox()
        for r in HS3_RANGES[:6]:
            tab.crk_range.addItem(f"±{r:g} V", float(r))
        tab.crk_range.setCurrentIndex(2)
        tab.crk_range.setToolTip("DC coupled. ±0.8 V holds the noise and most crackles; a "
                                 "power-on thump may clip (marked).")
        tab.crk_duration = QComboBox()
        for name, s in DURATIONS:
            tab.crk_duration.addItem(name, s)
        tab.crk_duration.setCurrentIndex(DEFAULT_DURATION)
        tab.crk_factor = QDoubleSpinBox()
        tab.crk_factor.setRange(FACTOR_MIN, 50.0)
        tab.crk_factor.setDecimals(1)
        tab.crk_factor.setValue(ca.DEFAULT_FACTOR)
        tab.crk_factor.setSuffix(" × noise")
        tab.crk_factor.setToolTip(
            "An event: the output above 1 kHz exceeds this many times its noise (robust "
            "sigma).\nLower: smaller clicks too, and more false ones; below 6 the noise itself "
            "passes it several times a minute.")
        tab.crk_start_btn = QPushButton("Start log")
        theme.set_role(tab.crk_start_btn, "start")
        tab.crk_start_btn.setToolTip("Record until the time is up or Stop; the log keeps "
                                     "running on other tabs.")
        tab.crk_start_btn.clicked.connect(self.start)
        wiring = QLabel("<b>Wiring</b>: generator off, amplifier input shorted (or its source "
                        "connected), outputs on their loads → CH1 / CH2, 1:1. <b>Warm-up "
                        "log</b>: start with the amplifier off, then switch it on.")
        wiring.setWordWrap(True)
        form = QFormLayout()
        form.addRow(wiring)
        form.addRow("Channels", tab.crk_channel)
        form.addRow("Range", tab.crk_range)
        form.addRow("Duration", tab.crk_duration)
        form.addRow("Event at", tab.crk_factor)
        self.box = QGroupBox("Crackle hunter / warm-up log")
        self.box.setLayout(form)
        self.controls = (tab.crk_channel, tab.crk_range, tab.crk_duration, tab.crk_factor)

    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def _stale(self):
        w = self.sender()
        return w is not None and w is not self.worker

    def start(self):
        tab = self.tab
        if tab.is_running():
            return
        s = getattr(tab, "setup", None)
        self._run += 1
        cfg = SimpleNamespace(run=self._run, channels=list(tab.crk_channel.currentData()),
                              range=tab.crk_range.currentData(),
                              duration=tab.crk_duration.currentData(),
                              factor=tab.crk_factor.value(),
                              mains=s.mains_hz() if s is not None else 50.0,
                              simulate=tab.simulate.isChecked(),
                              open_timeout=getattr(tab, "open_timeout", 15.0),
                              seed=self.seed)
        tab._release()
        if not cfg.simulate and tab.busy is not None:
            if not tab.busy.try_acquire(tab.OWNER):
                msg = f"The HS3 is in use by the {tab.busy.owner}. Stop it there first."
                tab.status.setText(msg)
                QMessageBox.warning(tab, "Instrument busy", msg)
                return
            tab._holding = True
        self.cfg = cfg
        self.page.lowest = cfg.factor <= FACTOR_MIN     # a lower "Event at" is no advice then
        self.page.clear(cfg.channels, cfg.duration)
        self._stopping = False
        self._old_worker = self.worker
        self.worker = CrackleWorker(cfg)
        self.worker.record.connect(self._on_record)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        tab.acq_label.setText(f"16 bit · {FS / 1e3:.4g} kSa/s · {N} pts ({N / FS:.3g} s) per "
                              "record, DC coupled · events above 1 kHz")
        self.set_running(True)
        self.worker.start()

    def stop(self):
        if self.is_running():
            self._stopping = True
            self.worker.stop()
            self.tab.status.setText("Stopping…")

    def shutdown(self):
        if self.is_running():
            self.worker.stop()
            if not self.worker.wait(15000):
                return False
        return True

    def set_running(self, running):
        tab = self.tab
        tab._set_running(running)
        tab.crk_start_btn.setEnabled(not running)
        for w in self.controls:
            w.setEnabled(not running)
        self.update_buttons()

    def update_buttons(self):
        tab = self.tab
        if tab.is_crackle_mode():
            tab.export_btn.setEnabled(bool(self.page.records) and not self.is_running())

    def _on_status(self, text):
        if self._stale():
            return
        if self._stopping and text != "Stopped":
            return
        self.tab.status.setText(text)

    def _on_record(self, rec):
        if self._stale() or rec.get("run") != self._run:
            return
        self.page.add_record(rec)

    def _on_failed(self, msg):
        if self._stale():
            return
        self.tab.status.setText(f"Error: {msg}")
        QMessageBox.critical(self.tab, "Crackle log failed", msg)

    def _on_finished(self):
        if self._stale():
            return
        tab = self.tab
        self.page.flush()
        if tab._others_running(self):
            self._stopping = False
            for w in self.controls:
                w.setEnabled(True)
            return
        tab._release()
        self.set_running(False)
        if self._stopping and not tab.status.text().startswith("Error"):
            tab.status.setText("Stopped")
        self._stopping = False

    def export_csv(self):
        if not self.page.records:
            return
        import settings_store
        tab = self.tab
        path, _ = QFileDialog.getSaveFileName(
            tab, "Export crackle / warm-up log",
            os.path.join(settings_store.default_folder(), "crackle_log.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            write_csv(path, self.page, self.cfg, getattr(tab, "setup", None))
        except OSError as e:
            QMessageBox.warning(tab, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(tab.status, path)


EVENT_HEADER = ["time_s", "channel", "both_channels", "kind", "peak_V", "duration_ms",
                "clipped"]


def write_csv(path, page, cfg=None, setup=None):
    chs = page.channels
    s = ca.summarize(page.records, page.events, chs, more=page.more)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(dut_rows(setup, cfg is not None and bool(cfg.simulate)))
        head = ["# Crackle hunter / warm-up log", time.strftime("%Y-%m-%d %H:%M:%S"),
                "logged (s)", s["elapsed"], "recorded (s)", s["covered"]]
        if cfg is not None:
            head += ["event at (x noise)", cfg.factor] + (["simulated"] if cfg.simulate else [])
        w.writerow(head)
        for ch in chs:
            c = s["ch"][ch]
            # with one channel logged nobody knows whether the other had them (HB20-3)
            only = c["n_only"] if len(chs) > 1 else ""
            w.writerow([f"CH{ch + 1}", "events", c["n"], "only this channel", only,
                        "per minute", "" if c["rate"] is None else c["rate"],
                        "hum settled after (s)", "" if c["hum_settle"] is None
                        else c["hum_settle"], "mains pulses", c["n_pulse"]])
        w.writerow(["both channels at once", s["n_both"]])
        if page.more is not None:
            w.writerow([listed_text(page.events, s)])
        w.writerow([])
        w.writerow(["time_s"] + [f"CH{ch + 1}_{q}" for ch in chs
                                 for q in ("dc_V", "hum_Vrms", "noise_Vrms", "clipped")])
        for r in page.records:
            row = [r["t"]]
            for ch in chs:
                st = r["ch"].get(ch)
                row += (["", "", "", ""] if st is None else
                        [st["dc"], st["hum"], st["noise"], "yes" if st["clipped"] else "no"])
            w.writerow(row)
        w.writerow([])
        w.writerow(EVENT_HEADER)
        for e in sorted(page.events, key=lambda e: (e["t"], e["ch"])):
            w.writerow([e["t"], f"CH{e['ch'] + 1}", "yes" if e["both"] else "no", kind_text(e),
                        e["peak"], e["dur"] * 1e3, "yes" if e["clipped"] else "no"])
