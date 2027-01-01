"""
Test sequence tab: runs the measurements of the other tabs one after another, asks for the
wiring whenever it changes, and writes one report (HTML and PDF) with a CSV per step.

  Gain → frequency response → THD vs frequency at the test power → THD vs power → IMD (SMPTE)
  → square wave → XY transfer        (generator to both inputs, outputs to CH1 / CH2)
  → hum & noise                      (inputs shorted)
  → crosstalk L → R, R → L           (one input driven, the other shorted)
  → output impedance Left, Right     (input shorted, injection through Rs)

Every step uses the settings on its own tab; the sequence only sets what the step needs (the
mode, the test power, Simulate) and puts those back afterwards. While a step runs its tab is
shown. Stop (or F12) ends the sequence after stopping the running step; the report then holds
the steps done so far.

Power-up thump: a 10.7 s record of both outputs while the amplifier is switched on: the
largest swing of each output, when it happens, the peak power into the load and the DC left
at the end.
"""

import csv
import datetime
import errno
import html
import math
import os
import re
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QMarginsF, QSizeF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPageLayout, QPageSize, QPdfWriter, QTextDocument
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
    QTableWidget, QTextBrowser, QVBoxLayout, QWidget,
)

import settings_store
import theme
from levels import PowerSpin
from dut_info import dut_rows, info_rows, naming
from hs3_common import (GENERATOR_STUCK, STUCK_AFTER, Aborted, driver_error, generator_stuck,
                        no_test_signal, open_stuck, try_off)
from power_tab import MIN_GAIN, fmt_w
from thd_tab import CH_COLORS

OWNER = "Test sequence"

WIRING = {
    "stereo": "Generator through a T-piece to <b>both</b> amplifier inputs; each output on its "
              "dummy load to CH1 (left) and CH2 (right). Volume control fully up.",
    "shorted": "<b>Both inputs shorted</b> (shorting plugs), the generator disconnected; the "
               "outputs on their dummy loads to CH1 (left) and CH2 (right).",
    "xt_lr": "Generator to the <b>left</b> input, the right input <b>shorted</b>; dummy loads on "
             "both outputs. Left output → CH1, right output → CH2.",
    "xt_rl": "Generator to the <b>right</b> input, the left input <b>shorted</b>; dummy loads on "
             "both outputs. Right output → CH1, left output → CH2.",
    "zout_l": "<b>Left</b> channel: its input shorted, dummy load on its output. Generator → CH1, "
              "and through the series resistor Rs (Output impedance tab) to the left output (+); "
              "the left output also → CH2.",
    "zout_r": "<b>Right</b> channel: its input shorted, dummy load on its output. Generator → CH1, "
              "and through the series resistor Rs (Output impedance tab) to the right output (+); "
              "the right output also → CH2.",
}

# key, title, wiring group, tab attribute on the main window, result widgets for the report
STEPS = [
    ("gain", "Gain, balance and polarity", "stereo", "amp", ("table", "note")),
    ("bode", "Frequency response (Bode, stereo)", "stereo", "bode", ("summary",)),
    ("thd_f", "THD vs frequency at the test power", "stereo", "freq", ("summary",)),
    ("thd_p", "THD vs power", "stereo", "power", ("summary",)),
    ("imd", "IMD (SMPTE) at the test power", "stereo", "imd", ("table",)),
    ("square", "Square wave 1 kHz", "stereo", "step", ("summary",)),
    ("xy", "XY transfer at the test power", "stereo", "xy", ("summary",)),
    ("hum", "Hum and noise", "shorted", "hum", ("table",)),
    ("xt_lr", "Crosstalk left → right", "xt_lr", "xtalk", ("summary",)),
    ("xt_rl", "Crosstalk right → left", "xt_rl", "xtalk", ("summary",)),
    ("zout_l", "Output impedance, left", "zout_l", "zout", ("summary",)),
    ("zout_r", "Output impedance, right", "zout_r", "zout", ("summary",)),
]
# the steps levelled to the test power (the Bode step from the gain measured)
POWER_STEPS = ("bode", "thd_f", "imd", "xy", "xt_lr", "xt_rl")
MAX_TABLE_ROWS = 40
THUMP_FS = 195312.5 / 16          # 16 bit, 12.2 kSa/s: 131 072 points = 10.7 s
THUMP_N = 131072
THUMP_RANGES = ["8", "20", "40", "80"]


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:40] or "amplifier"


def new_folder(path):
    """Make a folder that did not exist: path, or path_2, path_3 … when another program window
    started a sequence on the same amplifier in the same second (review R26-09)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for k in range(1, 1000):
        folder = path if k == 1 else f"{path}_{k}"
        try:
            os.mkdir(folder)
            return folder
        except FileExistsError:
            continue
    raise FileExistsError(errno.EEXIST, "Too many folders of this name", path)


# dark-theme colour -> the light-theme colour written back for the white report page
# (review SEQ-4). Tabs now hand their light colours to QLabel.setText, so only text built
# with theme.map_color() (older callers, tests) needs this. Four light colours share a dark
# counterpart; the representative chosen below keeps the map injective and readable on
# white. White is a user-chosen foreground and stays white, not #202020.
_LIGHT_OF = {_dark.lower(): _light for _light, _dark in theme.DARK_MAP.items()}
_LIGHT_OF.pop("#ffffff", None)
_LIGHT_OF.update({
    "#d8dee6": "#333333",   # #000000 also maps here: body text grey rather than black
    "#6b7684": "#888888",   # #999999 also maps here
    "#4f5966": "#aaaaaa",   # #aab4c0 also maps here
    "#6fcf97": "#2ca02c",   # #1d7a1d also maps here
    "#ff9f43": "#b35900",   # #b8860b also maps here: warning brown, readable on white
})
_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}(?![0-9a-fA-F])")


_open_hs3 = open_stuck              # the driver for try_off (replaced in the tests)


def light_html(text):
    """`text` with any dark-theme colours put back to light-theme ones (the label's own
    `_themeText` is already light; older text went through theme.map_color())."""
    return _HEX_RE.sub(lambda m: _LIGHT_OF.get(m.group(0).lower(), m.group(0)), text)


def label_html(lbl):
    # in the dark theme QLabel.text() is the mapped text; the theme keeps the original as
    # '_themeText' (review SEQ-4)
    t = lbl.property("_themeText") or lbl.text()
    t = light_html(t)
    if not t.strip():
        return ""
    if lbl.textFormat() == Qt.RichText or re.search(r"<[a-zA-Z/][^>]*>", t):
        return t
    return html.escape(t).replace("\n", "<br>")


def table_html(tw):
    if tw.rowCount() == 0:
        return ""
    heads = [(tw.horizontalHeaderItem(c).text() if tw.horizontalHeaderItem(c) else "")
             for c in range(tw.columnCount())]
    out = ["<table border='1' cellspacing='0' cellpadding='3'>",
           "<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in heads) + "</tr>"]
    for r in range(min(tw.rowCount(), MAX_TABLE_ROWS)):
        cells = []
        for c in range(tw.columnCount()):
            it = tw.item(r, c)
            cells.append(f"<td>{html.escape(it.text()) if it else ''}</td>")
        out.append("<tr>" + "".join(cells) + "</tr>")
    if tw.rowCount() > MAX_TABLE_ROWS:
        out.append(f"<tr><td colspan='{tw.columnCount()}'>… {tw.rowCount() - MAX_TABLE_ROWS} "
                   "more rows in the CSV</td></tr>")
    out.append("</table>")
    return "".join(out)


def table_csv(tw, path, extra_rows=()):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(extra_rows)
        w.writerow([(tw.horizontalHeaderItem(c).text() if tw.horizontalHeaderItem(c) else "")
                    for c in range(tw.columnCount())])
        for r in range(tw.rowCount()):
            w.writerow([(tw.item(r, c).text() if tw.item(r, c) else "")
                        for c in range(tw.columnCount())])


def step_ok(status):
    """False when the tab's status shows a problem: the step is marked 'check'. "No signal
    on CHn (check the wiring)" is one, also without a '⚠' (review FFT10-1)."""
    s = status.lower()
    return not any(k in s for k in ("stop", "error", "fail", "busy", "invalid", "hardly any",
                                    "no signal", "⚠", "clip", "not measured", "not valid",
                                    "reads open", "above the"))


POWER_TOL = 1.05            # above Max. output power by more than this is too much, as the sweeps


def step_halts(status):
    """True when the step ended on an error or a safety limit: the sequence stops there
    (the tab may also show a message box) instead of driving the amplifier on. A user stop
    and a clipped input halt it too (review SEQ4-1); "above the limit" alone does not: the
    gain test's benign "Not measured at 1 W: … above the limit" keeps the valid small-signal
    gain and must not stop the sequence (review SEQ4-3). A channel with no signal (lead off,
    dead channel) halts it like "hardly any signal" (review FFT10-1, manual §6)."""
    s = status.lower()
    return any(k in s for k in ("error", "fail", "hardly any", "no signal", "above the max",
                                "stopped", "input clipped"))


def result_warning(tab, widgets):
    """True when a result widget the report keeps shows a warning. Some tabs keep their
    warnings in a summary or note ('⚠ still ringing at the next edge', opposite polarity,
    a channel difference over 1 dB, a clipped square) while the status says only 'Done';
    the sequence must mark such a step 'check', not 'done' (review SEQ4-4)."""
    for name in widgets:
        w = getattr(tab, name, None)
        if isinstance(w, QLabel):
            texts = [w.text()]
        elif isinstance(w, QTableWidget):
            texts = [w.item(r, c).text() if w.item(r, c) else ""
                     for r in range(w.rowCount()) for c in range(w.columnCount())]
        else:
            continue
        if any("⚠" in t or "clipped" in t.lower() for t in texts):
            return True
    return False


def swing_text(m):
    """The largest swing: a clipped one went further, up or down (review R25-10)."""
    sign = "" if not m["clip"] else "≤ " if m["peak"] < 0 else "≥ "
    return f"{sign}{m['peak']:+.3g} V"


def thump_power_text(m):
    return "–" if m["p_peak"] is None else ("≥ " if m["clip"] else "") + fmt_w(m["p_peak"])


def thin_out(t, x, n=20000):
    """At most n points of a long record for a plot, with the lowest and the highest sample of
    every stretch: each 6th sample alone lost a click of up to 0.4 ms (review R25-11)."""
    step = 2 * math.ceil(len(x) / n)
    m = len(x) // step * step
    if step <= 2:
        return t, x
    b = x[:m].reshape(-1, step)
    i = np.sort(np.stack([b.argmin(axis=1), b.argmax(axis=1)], axis=1), axis=1)
    i = np.concatenate([(i + step * np.arange(len(b))[:, None]).ravel(), np.arange(m, len(x))])
    return t[i], x[i]


def thump_metrics(xs, fs, load, rng):
    """Per channel: largest swing from the starting level, when, the peak power into the
    load, the DC at the end and whether the input clipped."""
    out = []
    for x, r in zip(xs, rng):
        x = np.asarray(x, float)
        n0 = max(1, int(0.2 * fs))
        base = float(np.median(x[:n0]))
        d = x - base
        i = int(np.argmax(np.abs(d)))
        peak = float(d[i])
        out.append(dict(peak=peak, t=i / fs, p_peak=peak * peak / load if load else None,
                        dc_end=float(np.mean(x[-int(0.5 * fs):])),
                        clip=bool(np.max(np.abs(x)) >= 0.99 * r)))
    return out


# --------------------------------------------------------------------------- #
# Power-up thump recorder
# --------------------------------------------------------------------------- #

def csv_html(path, max_rows=5000):
    """A CSV file as an HTML table for the report panel (comment lines as plain text)."""
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            rows = list(csv.reader(fh))
    except OSError as e:
        return f"<p>Could not read {html.escape(path)}: {html.escape(str(e))}</p>"
    out, table = [], []

    def flush():
        if table:
            out.append("<table border='1' cellspacing='0' cellpadding='3'>" + "".join(table)
                       + "</table>")
            table.clear()
    for n, row in enumerate(rows):
        if n >= max_rows:
            flush()
            out.append(f"<p>… {len(rows) - max_rows} more rows: open it in another "
                       "program.</p>")
            break
        if not row or not any(c.strip() for c in row):
            flush()
            continue
        if row[0].startswith("#"):
            flush()
            out.append("<p>" + html.escape(" · ".join(c for c in row if c)) + "</p>")
            continue
        cells = []
        for c in row:
            num = re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?|nan|inf", c.strip())
            al = " align='right'" if num else ""
            cells.append(f"<td{al}>{html.escape(c)}</td>")
        table.append("<tr>" + "".join(cells) + "</tr>")
    flush()
    return "".join(out) or "<p>(empty file)</p>"

class SimThump:
    """Simulated: each output jumps when the B+ comes up (a 1.5 Hz damped swing), then
    settles with a little hum."""

    def __init__(self):
        self.rng_v = [8.0, 8.0]
        self.should_stop = None

    def set_resolution(self, bits):
        return 195312.5

    def set_range(self, ch, r):
        self.rng_v[ch] = float(r)
        return self.rng_v[ch]

    def acquire(self, fs, n):
        if self.should_stop is not None and self.should_stop():
            raise Aborted
        time.sleep(0.3)
        t = np.arange(n) / fs
        out = []
        for ch, (a, t0) in enumerate(((3.2, 2.1), (2.4, 2.3))):
            u = np.clip(t - t0, 0, None)
            y = np.where(t > t0, a * np.exp(-u / 0.25) * np.sin(2 * np.pi * 1.5 * u), 0.0)
            y += np.where(t > t0, 2e-3 * np.sin(2 * np.pi * 100 * t), 0.0) + 5e-3 * ch
            y += np.random.default_rng(ch).normal(0, 0.5e-3, n)
            out.append(np.clip(y, -self.rng_v[ch], self.rng_v[ch]))
        return fs, out[0], out[1]

    def close(self):
        pass


class ThumpWorker(QThread):
    result = Signal(dict)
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
            if c.simulate:
                dev = SimThump()
            else:
                from step_tab import StepHS3
                dev = StepHS3()
                # before "switch the amplifier on": nothing may drive its input (R24-03)
                no_test_signal(dev)
            dev.should_stop = lambda: self._stop
            dev.set_resolution(16)
            rng = [dev.set_range(ch, c.range) for ch in (0, 1)]
            self.status.emit("Simulating a power-up thump (Simulate is ticked: no HS3)…"
                             if c.simulate else
                             "Recording 10.7 s: switch the amplifier on now…")
            fs, x1, x2 = dev.acquire(THUMP_FS, THUMP_N)
            self.result.emit(dict(run=c.run, fs=fs, x=[np.asarray(x1), np.asarray(x2)],
                                  m=thump_metrics((x1, x2), fs, c.load, rng), load=c.load,
                                  range=rng, sim=bool(c.simulate), device=c.device))
            self.status.emit("Done")
        except Aborted:
            self.status.emit("Stopped")
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                dev.close()


# --------------------------------------------------------------------------- #
# Tab
# --------------------------------------------------------------------------- #
class SequenceTab(QWidget):
    def __init__(self, main, busy=None):
        super().__init__()
        self.main = main
        self.busy = busy
        self.setup = None
        self._holding = False
        self._run = 0
        self._active = False
        self._stopping = False
        self._queue = []
        self._i = 0
        self._group = None
        self._restore = []
        self._records = []
        self._pending_next = 0           # the _next last scheduled: only that one runs
        self._worker = None              # the worker of the step running
        self._gain = None                # gain measured by this run's gain step, for Bode
        self._power0 = None              # the test power the sequence was started with
        self._step_power = None          # … and the one the running step was started with
        self._bode_gain = None           # the running Bode step's level came from this gain
        self._bode_note0 = None          # its note before a lowered limit changed the level
        self._bode_vin = None            # the level it was configured / last lowered for
        self._bode_level = None          # the level its note names; None: no Bode step runs
        self._bode_load = None           # the load while it measured (review R27-10)
        self._step_end = None            # the power a step ended at, seen before it is recorded
        self._bode_lowered = []          # the levels it was lowered to, in order
        self._t_step = 0.0
        self._ended = None               # when the running step's tab was first seen stopped
        self.folder = None
        self.report_path = None
        self.thump = None
        self.thump_worker = None

        self.steps = []
        steps_box = QGroupBox("Steps")
        sv = QVBoxLayout(steps_box)
        for key, title, *_ in STEPS:
            cb = QCheckBox(title)
            cb.setChecked(True)
            self.steps.append(cb)
            sv.addWidget(cb)
        all_row = QHBoxLayout()
        b_all, b_none = QPushButton("All"), QPushButton("None")
        b_all.clicked.connect(lambda: [c.setChecked(True) for c in self.steps])
        b_none.clicked.connect(lambda: [c.setChecked(False) for c in self.steps])
        all_row.addWidget(b_all)
        all_row.addWidget(b_none)
        sv.addLayout(all_row)

        self.power = PowerSpin()
        self.power.setRange(0.01, 100)
        self.power.setDecimals(2)
        self.power.setValue(1.0)
        self.power.setSuffix(" W")
        self.power.setToolTip("Output power for the steps at a fixed level (frequency response,\n"
                              "THD vs frequency, IMD, XY transfer, crosstalk). 1 W is the usual\n"
                              "reference. At most the Amplifier tab's max. output power.")
        self.simulate = QCheckBox("Simulate (no hardware)")
        self.simulate.setToolTip("Runs every step in its tab's Simulate mode.")
        form = QFormLayout()
        form.addRow("Test power", self.power)
        form.addRow(self.simulate)
        opt_box = QGroupBox("Settings")
        opt_box.setLayout(form)

        self.start_btn = QPushButton("Start sequence")
        theme.set_role(self.start_btn, "start")
        self.stop_btn = QPushButton("Stop")
        theme.set_role(self.stop_btn, "stop")
        self.stop_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        r1 = QHBoxLayout()
        r1.addWidget(self.start_btn)
        r1.addWidget(self.stop_btn)
        self.open_btn = QPushButton("Open report")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: self.report_path and QDesktopServices.openUrl(
            QUrl.fromLocalFile(self.report_path)))
        self.folder_btn = QPushButton("Open folder")
        self.folder_btn.setEnabled(False)
        self.folder_btn.clicked.connect(lambda: self.folder and QDesktopServices.openUrl(
            QUrl.fromLocalFile(self.folder)))
        r2 = QHBoxLayout()
        r2.addWidget(self.open_btn)
        r2.addWidget(self.folder_btn)
        self.status = QLabel("Ready")
        self.status.setWordWrap(True)
        self.dut_label = QLabel()
        self.dut_label.setWordWrap(True)

        self.thump_range = QComboBox()
        self.thump_range.addItems(THUMP_RANGES)
        self.thump_range.setCurrentText("20")
        self.thump_range.setToolTip("Input range (V) for the record. Too small clips the thump;\n"
                                    "the result then says 'at least'.")
        self.thump_btn = QPushButton("Record power-up thump…")
        theme.set_role(self.thump_btn, "alt")       # blue: a second way to start
        self.thump_btn.setToolTip(
            "Amplifier off, input shorted, dummy loads on both outputs → CH1 / CH2.\n"
            "Click, then switch the amplifier on: records 10.7 s of both outputs.")
        self.thump_btn.clicked.connect(self.record_thump)
        th_form = QFormLayout()
        th_form.addRow("Range (V)", self.thump_range)
        th_form.addRow(self.thump_btn)
        th_box = QGroupBox("Power-up thump")
        th_box.setLayout(th_form)

        left = QVBoxLayout()
        for w in (self.dut_label, steps_box, opt_box):
            left.addWidget(w)
        left.addLayout(r1)
        left.addLayout(r2)
        left.addWidget(self.status)
        left.addWidget(th_box)
        left.addStretch()
        inner = QWidget()
        inner.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidget(inner)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)

        self.log = QTextBrowser()
        self.log.setOpenLinks(False)            # followed in _open_link, with a way back
        self.log.anchorClicked.connect(self._open_link)
        self._view = None                       # what the panel shows: None = the log, or a file
        self._history = []                      # earlier views, for Back
        self._log_html = ""
        self.back_btn = QPushButton("◀ Back")
        self.back_btn.clicked.connect(self._back)
        self.home_btn = QPushButton("Back to log")
        self.home_btn.clicked.connect(self._show_log)
        self.ext_btn = QPushButton("Open in another program")
        self.ext_btn.setToolTip("Open this file in the program Windows uses for it (a web\n"
                                "browser for the report, a spreadsheet for a CSV).")
        self.ext_btn.clicked.connect(lambda: self._view is not None and
                                     QDesktopServices.openUrl(self._view))
        self.view_label = QLabel()
        nav_l = QHBoxLayout()
        nav_l.setContentsMargins(0, 0, 0, 0)
        for w in (self.back_btn, self.home_btn):
            nav_l.addWidget(w)
        nav_l.addWidget(self.view_label, 1)
        nav_l.addWidget(self.ext_btn)
        self.nav = QWidget()
        self.nav.setLayout(nav_l)
        self.nav.setVisible(False)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("bottom", "Time", units="s")
        self.plot.setLabel("left", "Output", units="V")
        self.plot.getAxis("left").setWidth(60)
        self.plot.addLegend(offset=(-10, 10))       # which colour is CH1 / CH2
        self.plot.setVisible(False)
        # what the thump plot shows (and whether it is simulated): above the plot
        self.plot_caption = QLabel()
        self.plot_caption.setWordWrap(True)
        self.plot_caption.setVisible(False)
        right = QVBoxLayout()
        right.addWidget(self.nav)
        right.addWidget(self.log, 3)
        right.addWidget(self.plot_caption)
        right.addWidget(self.plot, 2)
        layout = QHBoxLayout(self)
        layout.addWidget(scroll)
        layout.addLayout(right, 1)

        self._poll = QTimer(self)
        self._poll.setInterval(200)
        self._poll.timeout.connect(self._poll_tick)
        self._restore_tab = None                # _restore_later
        self._restore_poll = QTimer(self)
        self._restore_poll.setInterval(200)
        self._restore_poll.timeout.connect(self._poll_restore)
        self._intro()
        self.update_from_setup()

    # ------------------------------------------------------------------ setup
    def update_from_setup(self):
        s = self.setup
        if s is None:
            return
        maxp = s.max_power_w()
        self.power.setMaximum(max(0.01, maxp))
        if hasattr(self, "_test_power"):
            # a Max. output power lowered during a sequence caps its test power (the
            # fixed-level steps, the Bode step and the report; review AMP7-9). A step that has
            # ended, but is not recorded yet, did not run at it (review R27-10)
            if (self._active and self._worker is not None and self._step_power is not None
                    and self._step_end is None and self._i < len(self._queue)):
                key, _, _, attr, _ = self._queue[self._i]
                if not self._tab(attr).is_running():
                    self._step_end = self._end_power(key)
            self._test_power = min(self._test_power, maxp)
            self._lower_bode_level()
        # a name with '<' lost that part here (review SH19-7)
        name = html.escape(s.dut_name()) or "<i>no name</i>"
        self.dut_label.setText(f"<b>Device</b>: {name}<br><span style='color:#666666'>Load "
                               f"{s.load_ohm():g} Ω, rated {s.rated_w():g} W, max. "
                               f"{s.max_power_w():g} W, generator ≤ {s.gen_limit_vpk():g} V pk "
                               "(Amplifier tab)</span>")

    def _bode_power(self):
        """The power the Bode step's level gives at the gain measured: the generator limit or
        the amplitude box may have set another level than the test power's. None when no gain
        was measured: the level is that of the Bode tab, whatever power it gives. The report
        gave the test power in both cases (review R25-07)."""
        if self._bode_gain is None or self._bode_level is None:
            return None
        load = self._bode_load or self.setup.load_ohm()
        p = (self._bode_level * self._bode_gain) ** 2 / (2 * load)
        # (the box rounds the level: that is the test power still)
        return self._test_power if abs(p / self._test_power - 1) < 0.05 else p

    def _end_power(self, key):
        """The test power the step ended at: a Max. output power lowered later put its own
        value on every step of the report (review R24-13)."""
        return min(self._step_power, self._bode_power() if key == "bode" else self._test_power)

    def _bode_too_high(self, level):
        """Why the Bode step cannot run at `level` V pk, the lowest its amplitude box sets
        ('' = it can): the output would be above Max. output power (review R27-03)."""
        g, maxp = self._bode_gain, self.setup.max_power_w()
        p = 0.0 if g is None else (level * g) ** 2 / (2 * self.setup.load_ohm())
        if p <= maxp * POWER_TOL:
            return ""
        return (f"the lowest level of the Bode amplitude box, {level:.3g} V pk, gives about "
                f"{fmt_w(p)} at the gain measured ({g:.3g}): above the max. output power "
                f"{fmt_w(maxp)} (Amplifier tab). Turn the volume down, or raise Max. output "
                "power")

    def _lower_bode_level(self):
        """The running Bode step's level is the lower of the generator limit and, when it was
        levelled from the measured gain, the level for the test power. The Bode tab follows
        the limit by itself but is not power-aware, so for a lowered Max. output power (or
        load) the sequence lowers its amplitude (review AMP10-6); the Bode worker redoes the
        point at the new level. Never raised. The note says what the sweep ran at, whatever
        lowered it (review SH19-4)."""
        if self._bode_level is None or not self._active or self.setup is None:
            return
        tab = self._tab("bode")
        if not tab.is_running():
            return                      # the sweep is over: nothing more changes its level
        g, R = self._bode_gain, self.setup.load_ohm()
        self._bode_load = R
        lim = self.setup.gen_limit_vpk()
        vin = math.inf if g is None else math.sqrt(2 * self._test_power * R) / max(g, 1e-6)
        limited, vin = lim <= vin, min(vin, lim)
        # act only when the target itself fell: the box shows round(vin, 3), which can be
        # above vin, and any Amplifier-tab edit (a keystroke in the name) calls this
        if not vin < self._bode_vin * (1 - 1e-9):
            return
        self._bode_vin = vin
        if vin < tab.amplitude.value():
            # rounded down to the box's decimals: never above the new limit
            q = 10 ** tab.amplitude.decimals()
            tab.amplitude.setValue(max(math.floor(vin * q + 1e-6) / q,
                                       tab.amplitude.minimum()))
        # compared with the level the note names, not with the box as it was found: the
        # generator limit has lowered the box before this is called
        new = tab.amplitude.value()
        over = self._bode_too_high(new)
        if over:                        # no level low enough: the sweep ends (review R27-03)
            tab.stop_sweep()
            self._log(f"✗ Bode sweep stopped: {html.escape(over)}.")
        stopped = f"stopped: {over}" if over else ""
        if not new < self._bode_level:
            if over:
                base = (self._note or "").lstrip("⚠ ")
                self._note = "⚠ " + (f"{base}; " if base else "") + stopped
            return                      # e.g. already at the box's minimum
        self._bode_level = new
        if self._bode_note0 is None:
            self._bode_note0 = getattr(self, "_note", "") or ""
            self._bode_lowered = []
        base = self._bode_note0.lstrip("⚠ ")
        cause = (f"generator limit {lim:g} V pk" if limited else
                 f"max. output power {self.setup.max_power_w():g} W, load {R:g} Ω")
        self._bode_lowered.append((new, cause))
        # a level lowered by the generator limit and one by Max. output power each say so:
        # the last cause stood for all of them (review R25-07)
        kinds = {c.split(" limit ")[0].split(" power ")[0] for _, c in self._bode_lowered}
        levels = (", then ".join(f"{a:.3g}" for a, _ in self._bode_lowered)
                  + f" V pk during the sweep (Amplifier tab: {cause})" if len(kinds) == 1 else
                  ", then ".join(f"{a:.3g} V pk ({c})" for a, c in self._bode_lowered)
                  + " during the sweep (Amplifier tab)")
        # '⚠': the points before ran at the higher level, so the step reads 'check'
        self._note = "⚠ " + (f"{base}; " if base else "") + "lowered to " + levels
        if g is not None:
            self._note += f": about {fmt_w((new * g) ** 2 / (2 * R))} from then on"
        if new > vin * 1.02:
            self._note += f" (the Bode amplitude box cannot set {vin:.3g} V pk)"
        self._note += f"; {stopped}" if stopped else ""

    def _intro(self):
        self.log.setHtml(
            "<h3>Test sequence</h3><p>Runs the ticked steps one after another, each with the "
            "settings on its own tab. Before each change of wiring it shows what to connect. "
            "At the end it writes a report (HTML and PDF), a CSV per step and a summary CSV "
            "into a new folder under <code>"
            + html.escape(os.path.join(settings_store.default_folder(), "reports"))
            + "</code>.</p><p>First set the <b>Amplifier</b> tab: device name, load, rated "
            "power and the limits. Dummy loads on both outputs throughout.</p>")

    # ------------------------------------------------------------------ helpers
    def _tab(self, attr):
        return getattr(self.main, attr)

    def _set(self, w, value):
        """Set a widget for a step and remember its value to put back afterwards."""
        if isinstance(w, QCheckBox):
            self._restore.append((w, w.isChecked()))
            w.setChecked(bool(value))
        elif isinstance(w, QComboBox):
            self._restore.append((w, w.currentText()))     # by text: editable boxes too
            if isinstance(value, int):
                w.setCurrentIndex(value)
            else:
                w.setCurrentText(value)
        else:
            self._restore.append((w, w.value()))
            w.setValue(value)

    def _restore_settings(self):
        for w, v in reversed(self._restore):
            if isinstance(w, QCheckBox):
                w.setChecked(v)
            elif isinstance(w, QComboBox):
                i = w.findText(v)
                if i >= 0:
                    w.setCurrentIndex(i)
                if w.isEditable():
                    w.setCurrentText(v)
            elif isinstance(w, QLineEdit):
                w.setText(v)
            else:
                w.setValue(v)
        self._restore = []
        self._restore_tab = None
        self._restore_poll.stop()
        # the step is over: its Bode level no longer follows the Amplifier tab (AMP10-6)
        self._bode_gain = self._bode_note0 = self._bode_vin = self._bode_level = None
        self._bode_load = None

    def _configure_step(self, key, tab):
        """_configure, also remembering the widgets it changed only as a side effect (the
        Output impedance tab swaps its amplitude when the method changes): they are put
        back after the explicit ones and count as temporary for Save settings too, so a
        save during the step never pairs the user's method with the step's amplitude."""
        n0 = len(self._restore)
        before = [(w, k, settings_store._get(w, k)) for _, w, k in settings_store._widgets(tab)]
        try:
            return self._configure(key, tab)
        finally:
            done = {id(w) for w, _ in self._restore[n0:]}
            side = [(w, v) for w, k, v in before
                    if id(w) not in done and settings_store._get(w, k) != v]
            self._restore[n0:n0] = side        # restored last (the list is undone backwards)

    def temporary_values(self):
        """{id(widget): the user's own value} for the widgets a running step has set, so
        saving the settings during a sequence stores the user's values, not the step's."""
        return {id(w): v for w, v in reversed(self._restore)}

    def _ask_wiring(self, title, text):
        """'continue', 'skip' or 'stop'. Replaced in the tests."""
        box = QMessageBox(self)
        box.setWindowTitle("Wiring")
        box.setTextFormat(Qt.RichText)
        box.setText(f"<b>Next: {html.escape(title)}</b><br><br>" + (
            # nothing is measured: an amplifier on the bench stays as it is (review R24-04)
            "<b>Simulated: nothing to connect.</b> Click Continue.<br><br>"
            f"<span style='color:#666666'>For a real run: {text}</span>"
            if getattr(self, "_sim", False) else
            f"{text}<br><br>Connect this, then click Continue."))
        cont = box.addButton("Continue", QMessageBox.AcceptRole)
        skip = box.addButton("Skip these steps", QMessageBox.ActionRole)
        box.addButton("Stop sequence", QMessageBox.RejectRole)
        box.exec()
        b = box.clickedButton()
        return "continue" if b is cont else "skip" if b is skip else "stop"

    def _log(self, text):
        if self._view is not None:
            self._show_log()
        self.log.append(text)

    # ------------------------------------------------------------------ report viewer
    _IN_PANEL = (".html", ".htm", ".csv", ".txt")

    def _open_link(self, url):
        """A link in the log or in a page shown from it: the report and the CSVs are shown in
        the panel (with Back and Back to log), anything else in its own program."""
        if url.scheme() == "" and url.path() == "" and url.fragment():
            self.log.scrollToAnchor(url.fragment())
            return
        if self._view is not None and url.isRelative():
            url = self._view.resolved(url)
        path = url.toLocalFile() if url.isLocalFile() else ""
        if not path or os.path.splitext(path)[1].lower() not in self._IN_PANEL:
            QDesktopServices.openUrl(url)
            return
        if self._view is None:
            self._log_html = self.log.toHtml()
            pos = self.log.verticalScrollBar().value()
            self._log_scroll = pos
        self._history.append(self._view)
        self._show(url)

    def _show(self, url):
        self._view = url
        if url is None:
            self.log.setHtml(self._log_html)
            bar = self.log.verticalScrollBar()
            bar.setValue(getattr(self, "_log_scroll", bar.maximum()))
        else:
            path = url.toLocalFile()
            if path.lower().endswith(".csv"):
                self.log.setHtml(csv_html(path))
            else:
                self.log.setSource(url)
            self.view_label.setText(f"<b>{html.escape(os.path.basename(path))}</b>")
        self.nav.setVisible(url is not None)
        self.back_btn.setEnabled(bool(self._history))

    def _back(self):
        if self._history:
            self._show(self._history.pop())

    def _show_log(self):
        self._history.clear()
        if self._view is not None:
            self._show(None)

    # ------------------------------------------------------------------ device and limits
    _waiting = False                    # the wiring message waits for another measurement
    _sim = _stuck0 = False              # this sequence is simulated; a switch-off failed before it
    _setup0 = _setup_last = None        # _setup_now() at the start / at the last step

    def _setup_now(self):
        """The Amplifier tab's settings that the report names: {words: text}."""
        s = self.setup
        if s is None:
            return None
        return {"device": s.dut_name(), "notes": s.dut_notes(),
                "load": f"{s.load_ohm():g} Ω", "rated": f"{s.rated_w():g} W",
                "mains": f"{s.mains_hz():g} Hz", "max. output power": f"{s.max_power_w():g} W",
                "generator limit": f"{s.gen_limit_vpk():g} V pk"}

    def _setup_report(self):
        """The settings the sequence was started with: another name typed in meanwhile is
        that of the next amplifier (R23-11). Notes added under the same name count."""
        now, old = self._setup_now(), self._setup0
        if old is None or now is None:
            return now
        return {**old, "notes": now["notes"]} if now["device"] == old["device"] else old

    def _setup_changed(self):
        """What was changed on the Amplifier tab since the last step, in words."""
        old, now = self._setup_last, self._setup_now()
        self._setup_last = now
        if old is None or now is None:
            return ""
        return ", ".join(f"{k} {old[k] or '(none)'} → {now[k] or '(none)'}" for k in now
                         if now[k] != old[k] and k != "notes")

    def _rows(self):
        s = self._setup_report()
        rows = dut_rows(None) if s is None else info_rows(s["device"], s["notes"])
        # in every CSV of the folder: only the report said so (review SH23-2)
        return rows + [["# Simulated", "yes"]] if self._sim else rows

    # ------------------------------------------------------------------ sequence
    def is_running(self):
        return self._active or (self.thump_worker is not None and self.thump_worker.isRunning())

    def step_tab(self):
        """The tab whose measurement is the sequence's step now running, else None."""
        if not self._active or self._worker is None or self._i >= len(self._queue):
            return None
        tab = self._tab(self._queue[self._i][3])
        return tab if getattr(tab, "worker", None) is self._worker else None

    def _later(self, ms):
        """Go on with _next in ms. Only the last one scheduled runs: one left from the pause
        of a stopped sequence would go through the next sequence at once (two wiring
        messages, two steps started; external review, point 12)."""
        self._pending_next += 1
        k = self._pending_next
        QTimer.singleShot(ms, lambda: self._next() if k == self._pending_next else None)

    def start(self):
        if self.is_running():
            return
        queue = [s for s, cb in zip(STEPS, self.steps) if cb.isChecked()]
        if not queue:
            QMessageBox.information(self, "Test sequence", "Tick at least one step.")
            return
        others = [t for t in self.main._measuring_tabs() if t is not self and t.is_running()]
        if others:
            QMessageBox.warning(self, "Instrument busy", "Another measurement is running. Stop "
                                "it first (Stop all, F12).")
            return
        name = self.setup.dut_name() if self.setup else ""
        stamp = datetime.datetime.now()
        self.folder = os.path.join(settings_store.default_folder(), "reports",
                                   f"{stamp:%Y-%m-%d_%H%M%S}_{slug(name)}")
        try:
            self.folder = new_folder(self.folder)
        except OSError as e:
            QMessageBox.warning(self, "Test sequence", f"Cannot create {self.folder}:\n{e}")
            return
        self._restore_settings()                # still waiting for it (_restore_later)
        self._run += 1
        self._stamp = stamp
        self._queue, self._i, self._group = queue, 0, None
        self._records = []
        self._setup0 = self._setup_last = self._setup_now()
        self._gain = None
        self._waiting = False
        self._active, self._stopping = True, False
        self._sim = self.simulate.isChecked()
        # a switch-off that failed earlier: tried once more now. A simulated sequence drives
        # nothing and is not refused for it (review SH23-1)
        self._stuck0 = False
        if generator_stuck():
            self._stuck0 = self._sim
            if not self._sim:
                try_off(_open_hs3)
        self._test_power = min(self.power.value(),
                               self.setup.max_power_w() if self.setup else self.power.value())
        self._power0, self._step_power = self._test_power, None
        self.report_path = None
        self.open_btn.setEnabled(False)
        self.folder_btn.setEnabled(True)
        self._set_running(True)
        self._show_log()
        self.log.clear()
        self._log(f"<b>Test sequence</b> {stamp:%Y-%m-%d %H:%M} · {len(queue)} steps · "
                  f"{fmt_w(self._test_power)}" + (" · <b>simulated</b>" if self._sim else ""))
        self._worker = None
        self._later(0)

    def stop(self):
        if self._active:
            self._stopping = True
            self.status.setText("Stopping…")
            for t in self.main._measuring_tabs():
                if t is not self and t.is_running():
                    fn = getattr(t, "request_stop", None) or getattr(t, "stop", None)
                    if fn is not None:
                        fn()
            if not self._poll.isActive():
                self._later(0)
        if self.thump_worker is not None and self.thump_worker.isRunning():
            self.thump_worker.stop()

    request_stop = stop

    def shutdown(self):
        self.stop()
        if self.thump_worker is not None and self.thump_worker.isRunning():
            self.thump_worker.wait(15000)
            if self.thump_worker.isRunning():
                return                    # still using the HS3: keep the lock
        self._release()

    def _release(self):
        if self._holding and self.busy is not None:
            self.busy.release(OWNER)
        self._holding = False

    def _set_running(self, running):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.thump_btn.setEnabled(not running)
        for w in (*self.steps, self.power, self.simulate, self.thump_range):
            w.setEnabled(not running)

    def _is_stuck(self):
        """The generator could not be switched off, in this sequence or before a real one."""
        return generator_stuck() and not self._stuck0

    def _next(self):
        if not self._active:
            return
        if getattr(self.main, "closing", False) and not self._stopping:
            self._later(300)            # the question on closing is open (review R26-02)
            return
        while not self._stopping and self._i < len(self._queue):
            key, title, group, attr, _ = self._queue[self._i]
            if self._is_stuck():        # no rewiring under signal, nor a step (SH22-2, R23-01)
                self.main.tabs.setCurrentWidget(self)
                self._log(f"✗ <b>Sequence stopped</b>: {GENERATOR_STUCK} {STUCK_AFTER}")
                self._stopping = True
                break
            if group != self._group:
                self.main.tabs.setCurrentWidget(self)
                if any(t is not self and t.is_running() for t in self.main._measuring_tabs()):
                    # started by hand beside the sequence: it may drive the amplifier, and
                    # the message asks to change the wiring (R23-02)
                    if not self._waiting:
                        self._waiting = True
                        self._log("Waiting before the change of wiring: another measurement is "
                                  "still running. Stop it on its tab, or let it end.")
                    self.status.setText("Waiting for another measurement to end…")
                    self._later(300)
                    return
                self._waiting = False
                run = self._run
                ans = self._ask_wiring(title, WIRING[group])
                # the sequence may have been stopped (and even finished, by a _next queued
                # from stop()) while the modal box was open: start nothing (review AMP8-8)
                if not self._active or run != self._run:
                    return
                if self._stopping:
                    break
                if ans == "stop":
                    self._stopping = True
                    break
                if ans == "skip":
                    while self._i < len(self._queue) and self._queue[self._i][2] == group:
                        self._record(self._queue[self._i], "skipped", "skipped by you", 0.0)
                        self._i += 1
                    continue
                self._group = group
            tab = self._tab(attr)
            if tab.is_running():
                # started by hand in the pause before this step: not the sequence's to
                # record, nor to change the settings of
                self._record(self._queue[self._i], "failed", "not started: a measurement "
                             "started by hand is running on this tab", 0.0)
                self._stopping = True
                break
            try:
                note = self._configure_step(key, tab)
            except Exception as e:                      # a step's settings are wrong
                self._record(self._queue[self._i], "failed", str(e), 0.0)
                self._restore_settings()
                self._stopping = True                   # stop here (review XS6-2)
                break
            self.main.tabs.setCurrentWidget(tab)
            self.status.setText(f"Step {self._i + 1}/{len(self._queue)}: {title}…")
            self.main.statusBar().showMessage(
                f"Test sequence: step {self._i + 1} of {len(self._queue)}, {title}"
                " (F12 stops it)")
            self._t_step = time.monotonic()
            self._note = note
            self._step_power = None if key not in POWER_STEPS else \
                self._bode_power() if key == "bode" else self._test_power
            pre_status = tab.status.text() if hasattr(tab, "status") else ""
            try:
                if tab is self.main.bode:
                    tab.start_sweep()
                else:
                    tab.start()
            except Exception as e:                      # a step's start failed (review AMP7-7)
                self._record(self._queue[self._i], "failed",
                             str(e) or type(e).__name__, 0.0)
                self._restore_settings()
                self._stopping = True
                break
            if not tab.is_running():
                st = tab.status.text() if hasattr(tab, "status") else ""
                if st == pre_status:              # the tab didn't update it (e.g. a dialog)
                    st = ""
                self._record(self._queue[self._i], "failed",
                             st or "did not start (see the message on the tab)", 0.0)
                self._restore_settings()
                self._stopping = True                   # stop here (review XS6-2)
                break
            self._ended = None
            self._worker = getattr(tab, "worker", None)
            self._poll.start()
            return
        self._finish()

    def _configure(self, key, tab):
        """Set what the step needs on its tab; returns a note for the report."""
        sim = self._sim
        if hasattr(tab, "simulate"):
            self._set(tab.simulate, sim)
        P = self._test_power
        if key == "gain":
            self._set(tab.at_1w, True)
        elif key == "bode":
            import tiepie_gui
            self._set(tab.mode, tiepie_gui.MODE_STEREO)
            # only a gain this run measured (same device, same simulate flag): an older result,
            # perhaps simulated at x20, would overdrive a x60 amplifier by (60/20)^2 in power
            if self._gain is not None:
                g = self._gain
                if not g >= MIN_GAIN:
                    # lead off, volume at zero, standby: the gain test saw only noise, and
                    # P / g would put the sweep at the generator limit, clipping a working
                    # amplifier for the whole sweep. Refused: the step fails and the sequence
                    # stops (review AMP9-1)
                    raise RuntimeError(
                        f"Not started: hardly any signal at the output in the gain test (gain "
                        f"{g:.3g}, below {MIN_GAIN:g}), so the Bode level would be the "
                        "generator limit. Is the amplifier on (not on standby), with the "
                        "volume up? Check the wiring.")
                vin = math.sqrt(2 * P * self.setup.load_ohm()) / max(g, 1e-6)
                self._set(tab.amplitude, min(vin, tab.amplitude.maximum()))
                # a Max. output power or generator limit lowered while it runs lowers this
                # level (reviews AMP10-6, SH19-4)
                self._bode_gain = g
                self._bode_vin = min(vin, tab.amplitude.maximum())
                self._bode_level = tab.amplitude.value()
                self._bode_load = self.setup.load_ohm()
                over = self._bode_too_high(self._bode_level)
                if over and self._bode_level > tab.amplitude.minimum():
                    # rounded up by the box: one step down is the level below Max. output power
                    self._set(tab.amplitude,
                              self._bode_level - 10 ** -tab.amplitude.decimals())
                    self._bode_level = tab.amplitude.value()
                    over = self._bode_too_high(self._bode_level)
                if over:
                    raise RuntimeError(f"Not started: {over}.")
                if vin > tab.amplitude.maximum():
                    # the generator limit cut the level: say what the sweep really ran at,
                    # and the '⚠' marks the step 'check' (review SEQ-3)
                    lim = tab.amplitude.value()
                    p = (lim * g) ** 2 / (2 * self.setup.load_ohm())
                    return (f"⚠ generator {lim:.3g} V pk (generator limit): about {fmt_w(p)} "
                            f"instead of {fmt_w(P)}")
                got = tab.amplitude.value()
                if abs(got - vin) > 0.02 * vin:
                    # the spin box's minimum / decimals moved the level (e.g. 0.008 -> 0.01 V pk,
                    # 1.56x the power): say what the sweep really runs at (review AMP8-7)
                    p = (got * g) ** 2 / (2 * self.setup.load_ohm())
                    return (f"⚠ generator {got:.3g} V pk (the Bode amplitude box cannot set "
                            f"{vin:.3g} V pk): about {fmt_w(p)} instead of {fmt_w(P)}")
                return f"generator {got:.3g} V pk for {fmt_w(P)}"
            self._bode_vin = self._bode_level = tab.amplitude.value()
            return (f"generator {tab.amplitude.value():.3g} V pk as set on the Bode tab (no gain "
                    "measured in this sequence)")
        elif key == "thd_f":
            self._set(tab.mode, 0)
            self._set(tab.power, P)
        elif key == "imd":
            self._set(tab.method, 0)
            self._set(tab.mode, 0)
            self._set(tab.power, P)
            self._set(tab.repeat, False)
            self._set(tab.sweep, False)
        elif key == "square":
            self._set(tab.mode, 0)
            self._set(tab.freq, "1k")
            self._set(tab.repeat, False)
        elif key == "xy":
            self._set(tab.mode, 1)
            self._set(tab.power, P)
            self._set(tab.repeat, False)
        elif key in ("xt_lr", "xt_rl"):
            tab.clear()                               # the report holds only this step's sweep
            self._set(tab.direction, 0 if key == "xt_lr" else 1)
            self._set(tab.power, P)
        elif key == "thd_p":
            self._set(tab.mode, 0)                     # the sweep, not the burst mode
        elif key == "hum":
            self._set(tab.mode, 0)                     # hum & noise, not the tap test
        elif key in ("zout_l", "zout_r"):
            tab.clear()
            self._set(tab.method, 0)                   # injection: no load swapping
            self._set(tab.channel, 0 if key == "zout_l" else 1)
        return ""

    def _poll_tick(self):
        """Every 200 ms while a step runs. QThread.isRunning() turns False before the tab has
        handled its worker's last signals, and several tabs add their warnings (clipped, no
        signal, generator limit) only on `finished`. So the tick that first sees the tab
        stopped only notes it, and the next one records the step (review SH19-1)."""
        tab = self._tab(self._queue[self._i][3])
        if self._worker is not None and getattr(tab, "worker", None) is not self._worker:
            self._taken_over()
        elif tab.is_running():
            self._ended = None
        elif self._ended is None:
            self._ended = time.monotonic()
        else:
            self._poll_step()

    def _taken_over(self):
        """The step ended (or was stopped on its tab) and another measurement was started
        there by hand before it was recorded: what the tab shows now is not the step's, so
        nothing of it goes into the report, and the sequence ends (external review, point
        11)."""
        self._poll.stop()
        dt = time.monotonic() - self._t_step
        self._ended = self._worker = None
        title = self._queue[self._i][1]
        self._record(self._queue[self._i], "failed", "not recorded: another measurement was "
                     "started by hand on this tab", dt)
        self._log(f"✗ <b>Sequence stopped</b> after {html.escape(title)}: another measurement "
                  "was started by hand on that tab.")
        self._stopping = True
        # the settings of the step are the running measurement's: put back once it has ended
        # (review SH22-1: the Bode tab's own amplitude went into the running sweep, 25 W for 1)
        self._restore_later()
        self._i += 1
        self._later(0)

    def _restore_later(self):
        """_restore_settings, once the tab of the step no longer measures."""
        self._restore_tab = self._tab(self._queue[self._i][3])
        self._restore_poll.start()

    def _poll_restore(self):
        if self._restore_tab is None or not self._restore_tab.is_running():
            self._restore_settings()

    def _poll_step(self):
        """Record the running step once its tab has stopped, and go on."""
        key, title, group, attr, widgets = self._queue[self._i]
        tab = self._tab(attr)
        if tab.is_running():
            return
        self._poll.stop()
        self._worker = None
        ended, self._ended = self._ended, None
        dt = (time.monotonic() if ended is None else ended) - self._t_step
        st = tab.status.text() if hasattr(tab, "status") else ""
        if getattr(self, "_note", "").startswith("⚠"):
            # the step ran, but not as asked (e.g. the Bode level cut by the generator
            # limit): the tab's own 'Done' must not read as a clean pass (review SEQ-3)
            st = f"{st} · ⚠ see the note" if st else "⚠ see the note"
        if key in ("gain", "square", "xy") and result_warning(tab, widgets) and "⚠" not in st:
            # a warning kept in the summary or note, with a bare 'Done' status: the step
            # must not count as done (review SEQ4-4)
            st = f"{st} · ⚠ see the summary" if st else "⚠ see the summary"
        # the worker's own word that the run had to end for safety, whatever its status says
        safety = getattr(getattr(tab, "worker", None), "safety_stop", "")
        stuck = self._is_stuck()
        if stuck:                                # (R23-01)
            st = f"{st} · ⚠ {GENERATOR_STUCK}" if st else f"⚠ {GENERATOR_STUCK}"
        if self._stopping:
            state = "stopped"
        elif stuck:
            state = "failed"
        else:
            state = "done" if step_ok(st) and not safety else "check"
        # the measured gain is usable even when the step is marked 'check' (e.g. the benign
        # "Not measured at 1 W" note, or a polarity/balance warning, review XS6-3)
        if (key == "gain" and state not in ("failed", "stopped")
                and getattr(tab, "results", None)):
            self._gain = max(tab.results[-1]["gain"])
        try:
            self._record(self._queue[self._i], state, st, dt, tab)
        except Exception as e:                    # the report must never stall the sequence
            self._log(f"✗ {html.escape(title)}: result not stored ({html.escape(str(e))})")
        # points clipped on the largest range: a state of the tab, as its status only counts
        # them (external review, point 3)
        if not self._stopping and (stuck or safety or step_halts(st)
                                   or getattr(tab, "clipped_points", 0)):
            self._log(f"✗ <b>Sequence stopped</b> after {html.escape(title)}: "
                      + (GENERATOR_STUCK if stuck else "check the amplifier and the message on "
                         "that tab before going on."))
            self._stopping = True
        self._restore_settings()
        self._i += 1
        self._later(300)

    def _record(self, step, state, status, dt, tab=None):
        key, title, group, attr, widgets = step
        rec = dict(key=key, title=title, group=group, state=state, status=status, dt=dt,
                   note=getattr(self, "_note", "") if tab is not None else "", html="",
                   image=None, csv=None, changed=self._setup_changed(),
                   # the test power this step ran at, first and last
                   power=None if self._step_power is None else
                   (self._step_power, self._end_power(key) if self._step_end is None
                    else self._step_end))
        self._note, self._step_power, self._step_end = "", None, None
        no_result = tab is not None and (
            getattr(tab, "last", 0) is None or getattr(tab, "result", 0) is None)
        # a tab that keeps its result in `last` / `result` is judged by that alone: IMD also
        # has `points` (its sweep), empty after a single measurement (review AMP8-4)
        own = tab is not None and (hasattr(tab, "last") or hasattr(tab, "result"))
        if tab is not None and not no_result and not own:
            # result containers of the tabs: Amplifier and Bode keep `results`, THD vs
            # power and THD vs frequency `points`, Crosstalk and Output impedance `data`
            # (dict of lists); the others `last` / `result` above (review AMP7-10)
            for name in ("results", "points"):
                v = getattr(tab, name, None)
                if isinstance(v, (list, tuple)) and not v:
                    no_result = True
            data = getattr(tab, "data", None)
            if isinstance(data, dict) and not any(data.values()):
                no_result = True
        if no_result:
            tab = None                    # the run gave no result: the tab still shows an old one
        if tab is not None:
            parts = []
            for name in widgets:
                w = getattr(tab, name, None)
                if isinstance(w, QLabel):
                    parts.append(label_html(w))
                elif isinstance(w, QTableWidget):
                    parts.append(table_html(w))
            rec["html"] = "<br>".join(p for p in parts if p)
            img = f"{len(self._records) + 1:02d}_{key}.png"
            # twice: with the window minimised the first one only makes the plots rescale
            # (review SH25-3)
            tab.grab()
            if tab.grab().save(os.path.join(self.folder, img)):
                rec["image"] = img
            with naming(self._rows()):
                rec["csv"] = self._export(tab, key, f"{len(self._records) + 1:02d}_{key}.csv")
        self._records.append(rec)
        if rec["changed"]:
            self._log(f"Changed on the Amplifier tab before the end of this step: "
                      f"{html.escape(rec['changed'])}")
        mark = {"done": "✓", "check": "⚠", "failed": "✗", "skipped": "–", "stopped": "■"}[state]
        self._log(f"{mark} <b>{html.escape(title)}</b> · {state}"
                  + (f" · {dt:.0f} s" if dt else "")
                  + (f" · {html.escape(status)}"
                     if status and state != "done" else ""))

    def _export(self, tab, key, name):
        """The step's CSV: the tab's own export with the file dialog answered, or its tables."""
        path = os.path.join(self.folder, name)
        export = getattr(tab, "export_csv", None) or getattr(tab, "save_csv", None)
        if export is None:
            tables = [getattr(tab, n) for n in ("table",) if isinstance(getattr(tab, n, None),
                                                                       QTableWidget)]
            if not tables:
                return None
            try:
                table_csv(tables[0], path, dut_rows(self.setup))
            except OSError:
                return None
            return name
        orig = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (path, "CSV (*.csv)"))
        try:
            export()
        except Exception:
            return None
        finally:
            QFileDialog.getSaveFileName = orig
        return name if os.path.exists(path) else None

    def _finish(self):
        self._poll.stop()
        if self._restore_tab is None:
            self._restore_settings()
        was_stopped = self._stopping
        self._active, self._worker = False, None
        self._stopping = False
        self._set_running(False)
        self.main.tabs.setCurrentWidget(self)
        try:
            self.report_path = self._write_report()
        except Exception as e:
            self.report_path = None
            self._log(f"✗ report not written: {html.escape(str(e))}")
        n_ok = sum(r["state"] == "done" for r in self._records)
        msg = (("Stopped" if was_stopped else "Done") + f": {n_ok} of {len(self._queue)} steps "
               "done.")
        if self.report_path:
            msg += " Report written."
            self._log(f"Report: <a href='{QUrl.fromLocalFile(self.report_path).toString()}'>"
                      f"{html.escape(self.report_path)}</a>")
        self.status.setText(msg)
        self.main.statusBar().showMessage("Test sequence: " + msg, 8000)
        self.open_btn.setEnabled(self.report_path is not None)

    # ------------------------------------------------------------------ report
    def _report_html(self, for_pdf=False):
        s = self._setup_report()
        name = (s["device"] if s else "") or "(no name)"
        notes = s["notes"] if s else ""
        e = html.escape
        h = [f"<html><head><meta charset='utf-8'><title>Test report – {e(name)}</title>"
             "<style>body{font-family:'Segoe UI',Arial,sans-serif;font-size:10pt;"
             "max-width:1100px;margin:20px} th,td{text-align:left;vertical-align:top}"
             "table{border-collapse:collapse} h2{margin-top:28px}"
             "img{max-width:100%;border:1px solid #ccc}</style></head><body>",
             f"<h1>Test report: {e(name)}</h1>",
             f"<p>{self._stamp:%Y-%m-%d %H:%M}" + (" · <b>simulated</b>" if self._sim else "")
             + (f"<br>Notes: {e(notes)}" if notes else "") + "</p>"]
        if s:
            h.append(f"<p>Load {s['load']} · rated {s['rated']} · mains {s['mains']} · max. "
                     f"output power {s['max. output power']} · generator limit "
                     f"{s['generator limit']} · test power {self._power_text()}</p>")
        h.append("<table border='1' cellspacing='0' cellpadding='3'><tr><th>#</th><th>Step</th>"
                 "<th>Result</th><th>Time</th><th>CSV</th></tr>")
        for i, r in enumerate(self._records, 1):
            link = (f"<a href='{e(r['csv'])}'>{e(r['csv'])}</a>" if r["csv"] and not for_pdf
                    else e(r["csv"] or "–"))
            h.append(f"<tr><td>{i}</td><td>{e(r['title'])}</td><td>{e(r['state'])}</td>"
                     f"<td>{r['dt']:.0f} s</td><td>{link}</td></tr>")
        h.append("</table>")
        if self._thump_for_report() is not None:
            h.append(self._thump_html())
        for i, r in enumerate(self._records, 1):
            h.append(f"<h2>{i}. {e(r['title'])}</h2>")
            h.append(f"<p><i>Wiring</i>: {WIRING[r['group']]}</p>")
            h.append(f"<p><i>Status</i>: {e(r['state'])}" + (f" – {e(r['status'])}" if r["status"]
                                                               else "") + "</p>")
            if r.get("power"):
                p0, p1 = r["power"]
                h.append(f"<p><i>Test power</i>: {fmt_w(p0)}" + (
                    f", lowered to {fmt_w(p1)} during the step" if p1 < p0 else "") + "</p>")
            if r.get("changed"):
                h.append("<p>⚠ Changed on the Amplifier tab before the end of this step: "
                         f"{e(r['changed'])}</p>")
            if r["note"]:
                h.append(f"<p>{e(r['note'])}</p>")
            if r["html"]:
                h.append(f"<div>{r['html']}</div>")
            if r["image"]:
                h.append(f"<p><img src='{e(r['image'])}' width='{640 if for_pdf else 1100}'></p>")
        h.append("</body></html>")
        return "".join(h)

    def _power_text(self):
        """The test power for the report's first lines: as the sequence was started, and to
        what a lowered Max. output power brought it (each step says its own)."""
        p0 = self._test_power if self._power0 is None else self._power0
        return f"{p0:g} W" + (f", lowered to {self._test_power:g} W during the sequence"
                              if self._test_power < p0 else "")

    def _thump_for_report(self):
        """The thump recorded for the device now named on the Amplifier tab, else None."""
        th = self.thump
        s = self._setup_report()
        name = s["device"] if s else ""
        if th is None or th.get("device", "") != name:
            return None
        # a simulated thump never goes into the report of a real sequence (nor the reverse)
        return th if bool(th.get("sim")) == bool(getattr(self, "_sim", False)) else None

    def _thump_html(self):
        th = self.thump
        rows = []
        into = f" into {th['load']:g} Ω" if th.get("load") else ""    # as the log has it
        for ch, m in enumerate(th["m"]):
            rows.append(f"<tr><td>CH{ch + 1}</td><td>{swing_text(m)}"
                        f"</td><td>{m['t']:.2f} s</td><td>{thump_power_text(m)}</td>"
                        f"<td>{m['dc_end'] * 1e3:+.1f} mV</td></tr>")
        return ("<h2>Power-up thump" + (" · simulated" if th.get("sim") else "")
                + "</h2><table border='1' cellspacing='0' cellpadding='3'>"
                f"<tr><th></th><th>Largest swing</th><th>at</th><th>Peak power{into}</th>"
                "<th>DC after 10 s</th></tr>" + "".join(rows) + "</table>"
                + (f"<p><img src='{th['image']}' width='640'></p>" if th.get("image") else ""))

    def _write_report(self):
        if not self._records and self._thump_for_report() is None:
            return None
        base = os.path.join(self.folder, "report")
        if self._thump_for_report() is not None and self.plot.isVisible():
            ok = self.plot.grab().save(os.path.join(self.folder, "thump.png"))
            self.thump["image"] = "thump.png" if ok else None
        with open(base + ".html", "w", encoding="utf-8") as fh:
            fh.write(self._report_html())
        with open(os.path.join(self.folder, "summary.csv"), "w", newline="",
                  encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerows(self._rows())
            # test_power_w: as the step started; …_end_w: after a limit lowered during it
            w.writerow(["step", "title", "result", "status", "seconds", "csv", "image",
                        "test_power_w", "test_power_end_w"])
            for r in self._records:
                w.writerow([r["key"], r["title"], r["state"], r["status"], f"{r['dt']:.1f}",
                            r["csv"] or "", r["image"] or "", *(r["power"] or ("", ""))])
        doc = QTextDocument()
        for r in self._records:
            if r["image"]:
                doc.addResource(QTextDocument.ImageResource, QUrl(r["image"]),
                                QImage(os.path.join(self.folder, r["image"])))
        if self._thump_for_report() is not None and self.thump.get("image"):
            doc.addResource(QTextDocument.ImageResource, QUrl(self.thump["image"]),
                            QImage(os.path.join(self.folder, self.thump["image"])))
        doc.setHtml(self._report_html(for_pdf=True))
        writer = QPdfWriter(base + ".pdf")
        writer.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Portrait,
                                         QMarginsF(15, 15, 15, 15), QPageLayout.Millimeter))
        writer.setResolution(96)
        doc.setPageSize(QSizeF(writer.width(), writer.height()))
        doc.print_(writer)
        return base + ".html"

    # ------------------------------------------------------------------ thump
    def _claim_for_thump(self):
        """Whether the outputs may be connected for a thump record: before the message asks to
        change the wiring, nothing else measures, the HS3 is this tab's (kept until the record
        ends) and its generator is off (review R24-03)."""
        others = [t for t in self.main._measuring_tabs() if t is not self and t.is_running()]
        if others or (self.busy is not None and not self.busy.try_acquire(OWNER)):
            who = getattr(self.busy, "owner", None)
            QMessageBox.warning(self, "Instrument busy", (
                f"The HS3 is in use by the {who}." if who and who != OWNER else
                "Another measurement is running.") + " Stop it there first.")
            return False
        self._holding = True
        if generator_stuck() and not try_off(_open_hs3):
            self._release()
            QMessageBox.warning(self, "Power-up thump", f"{GENERATOR_STUCK} {STUCK_AFTER}")
            return False
        return True

    def record_thump(self):
        if self.is_running():
            return
        sim = self.simulate.isChecked()
        if not sim:
            if not self._claim_for_thump():
                return
            box = QMessageBox(self)
            box.setWindowTitle("Power-up thump")
            box.setText("Amplifier <b>off</b>, input shorted, dummy loads on both outputs, the "
                        "outputs to CH1 / CH2.<br><br>Click OK, wait for the status line to "
                        "say <b>switch the amplifier on now</b> (about a second, while the HS3 "
                        "opens), then switch it on within 2 s. The record lasts 10.7 s.")
            box.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
            if box.exec() != QMessageBox.Ok:
                self._release()
                return
        self._run += 1
        cfg = SimpleNamespace(run=self._run, simulate=sim, range=float(self.thump_range.currentText()),
                              load=self.setup.load_ohm() if self.setup else 8.0,
                              # the amplifier recorded: its name may be changed meanwhile
                              device=self.setup.dut_name() if self.setup else "")
        self.thump_worker = ThumpWorker(cfg)
        self.thump_worker.result.connect(self._on_thump)
        self.thump_worker.status.connect(self.status.setText)
        self.thump_worker.failed.connect(self._thump_failed)
        self.thump_worker.finished.connect(self._thump_finished)
        self._set_running(True)
        self.stop_btn.setEnabled(True)
        self.thump_worker.start()

    def _thump_failed(self, msg):
        # the worker's last status was "Recording 10.7 s: switch the amplifier on now…":
        # it stood after the failure (review AMP9-4). The buttons come back with `finished`
        self.status.setText(f"Thump recording failed: {msg}")
        QMessageBox.critical(self, "Thump failed", msg)

    def _thump_finished(self):
        self._release()
        self._set_running(False)

    def _on_thump(self, r):
        if r["run"] != self._run:
            return
        self.plot.setVisible(True)
        self.plot.clear()
        sim = bool(r.get("sim"))
        self.plot_caption.setText(
            ("<b>SIMULATED</b> (Simulate is ticked: no HS3, a made-up thump). " if sim else "")
            + "Power-up thump: both outputs, DC-coupled, in volts at the probe tip over the "
              "whole 10.7 s record. A normal thump is one short swing (a few hundred mV to a "
              "volt or two) that settles within a second; the rest stays near 0 V.")
        self.plot_caption.setVisible(True)
        t = np.arange(len(r["x"][0])) / r["fs"]
        for ch in (0, 1):
            # the light colour: the theme hook maps it and keeps it as the original, so a
            # later theme switch shows the right one (a mapped colour stayed yellow / cyan
            # in the light theme; review SEQ-5)
            self.plot.plot(*thin_out(t, r["x"][ch]),
                           pen=pg.mkPen(CH_COLORS[ch], width=1.5),
                           name=f"CH{ch + 1}")
        lines = []
        for ch, m in enumerate(r["m"]):
            lines.append(f"CH{ch + 1}: largest swing {swing_text(m)} at {m['t']:.2f} s, "
                         f"peak {thump_power_text(m)} into "
                         f"{r['load']:g} Ω, DC after 10 s {m['dc_end'] * 1e3:+.1f} mV"
                         + (" (clipped: use a larger range)" if m["clip"] else ""))
        self._log("<b>Power-up thump</b>" + (" · <b>simulated</b>" if sim else "") + "<br>"
                  + "<br>".join(lines))
        r["image"] = None
        r.setdefault("device", self.setup.dut_name() if self.setup else "")
        self.thump = r
