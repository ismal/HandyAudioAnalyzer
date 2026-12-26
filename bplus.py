"""
B+ supply measurements, analysis in bplus_analysis.py:

* "B+ ripple map", a mode of the Hum & noise tab (RippleMode): CH1 through a 1:10 probe on one
  B+ node after the other (reservoir, after the choke, after each RC stage). Per node the DC
  voltage (DC coupled, largest range) and the ripple (AC coupled, once the coupling has
  settled, on the smallest range that holds it), split into mains harmonics. The table of
  nodes takes each stage's components (R or L, C): the expected attenuation and the
  capacitance that actually works there follow, and the rectifier's balance at the reservoir.
* "B+ sag", a mode of the THD vs power tab (SagMode): the generator to both amplifier inputs,
  CH1 on one output (on its load), CH2 through a 1:10 probe on B+. B+ with no signal, then
  stepped continuous sine levels up to Max. output power or the THD limit, each held for the
  settling time: B+, its ripple and the output power, and the sag.

B+ is lethal: the probe is clipped on with the amplifier off and the capacitors discharged.
A run on the HS3 needs a probe factor of about 10 on the channel on B+ (Amplifier tab →
Probes and units): the HS3's input takes ±200 V at most.
"""

import csv
import html
import json
import math
import os
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

import bplus_analysis as ba
from dut_info import dut_rows
from hs3_common import GENERATOR_STUCK, driver_error, generator_off, no_test_signal, probe_factors
from power_tab import (MIN_GAIN, PROBE_VRMS, LogAxis, dead_channels, fmt_w,
                       no_signal_reason)
from si_units import fmt_freq, parse_freq
from thd_tab import CH_COLORS, HS3_RANGES, Hs3Backend
import theme

# probe factor needed on the channel on B+: a 1:10 probe entered as its measured ratio (9.96)
# was refused (review BP11-6); 9.5 still keeps 400 V well inside the HS3's ±200 V
MIN_PROBE = 9.5
MIN_DC = 1.0                # V: less is no B+ at the probe
B_LOST = 0.3                # B+ sag: a level below this × the idle B+ is a lead off (or a
                            # supply that collapsed): stop, never a "sag" of 70 % or more
CLIP = 0.98                 # of the range: clipped
SIM_TIME = 1.0              # tests set 0: simulated waits take no time
SIM_PROBE = 10.0

# ripple map
FS_RIP, N_RIP = 48828.125, 65536        # 1.34 s, bin 0.75 Hz
N_AVG_RIP = 2
SETTLE_MAX_S = 40.0                     # the AC coupling's settling (1:10 probe: τ ≈ 1 s)
DEFAULT_NODES = (("Reservoir", ba.FIRST), ("After the choke", ba.LC),
                 ("Screens / driver", ba.RC), ("Input stage", ba.RC))

# sag
FS_SAG, N_SAG = 97656.25, 65536         # 0.67 s, bin 1.5 Hz
GAIN_VIN = PROBE_VRMS * math.sqrt(2)    # V pk: the first, small level, as the THD vs power
                                        # sweep: 50 mV pk gave 3 × Max. output power on an
                                        # amplifier with a sensitive input (review HB20-9)
FIRST_LOOK = 0.1                        # … with a tenth of it first: an instrument amplifier
                                        # for 5 mV gave 18 W with Max. output power at 5 W
STEADY_TRIES = 3                        # records taken where a lead comes and goes
CLIMB = 3.0                             # the drive goes up at most × this between two readings
COMPRESSED = 0.05                       # clipping: the gain is this share or more below that
                                        # of a smaller level (hard clipping: at 5.5 % THD)
SAG_F_RANGE = (400.0, 5000.0)

# where the probe factors are set (review BP11-7: there is no Settings → Probes)
PROBE_BOX = "Amplifier tab → Probes and units"


class SettingsError(Exception):
    """A setting or connection that cannot work (shown as it is)."""


def fmt_v(v):
    if v is None or not math.isfinite(v):
        return "–"
    a = abs(v)
    if a >= 999.5:                  # the unit of the rounded value, and no 1e+03: 0.9997 V
        return f"{v:.0f} V"         # is 1 V, not 1e+03 mV (review OD19-3)
    if a >= 0.9995:
        return f"{v:.3g} V"
    if a >= 0.9995e-3:
        return f"{v * 1e3:.3g} mV"
    return f"{v * 1e6:.3g} µV"


def fmt_dc(v):
    return "–" if v is None else f"{v:.1f} V"


# component values as they are written (review HB19-2): per cell the prefixes (C in µF), what
# may follow the number, and the letters that may stand for its decimal point (4k7, 4R7, 4n7).
# Not guessed: 47 F, and mF, once written for µF
_PREFIX = {"R": {"k": 1e3, "K": 1e3, "M": 1e6, "meg": 1e6},
           "L": {"m": 1e-3, "u": 1e-6, "µ": 1e-6},
           "C": {"k": 1e3, "u": 1.0, "µ": 1.0, "n": 1e-3, "p": 1e-6}}
_AFTER = {"R": r"(meg|[kKM])?\s*(?:[Oo]hms?|OHMS?|[ΩRr])?", "L": r"([muµ])?\s*h?",
          "C": r"(?:([kuµnp])\s*f?)?"}
_POINT = {"R": r"(\d+)(meg|[kKMRr])(\d+)\s*(?:[Oo]hms?|OHMS?|Ω)?",
          "L": r"(\d+)([muµh])(\d+)\s*h?", "C": r"(\d+)([kuµnp])(\d+)\s*f?"}


def _num(text, cell=""):
    """A component's value in Ω, H or µF: '4.7k', '4,7 kΩ', '4k7', '10 H', '47', '47 µF',
    '100n', '40 MFD'. cell: "R", "L" or "C"; "": R or L. None for an empty cell and for what
    cannot be read as that (> 0)."""
    text = (text or "").strip().replace("\u2126", "Ω").replace("\u03bc", "µ")
    if not text:
        return None
    if not cell:
        return _num(text, "R") or _num(text, "L")
    text = re.sub("(?i)meg", "meg", text) if cell == "R" else text.lower()
    if cell == "C":
        text = text.replace("mfd", "µf")
    m = re.fullmatch(_POINT[cell], text)
    if m:
        num, prefix = f"{m[1]}.{m[3]}", m[2]
    else:
        m = re.fullmatch(r"([\d.,]+(?:[eE][-+]?\d+)?)\s*" + _AFTER[cell], text)
        if not m:
            return None
        num, prefix = m[1], m[2]
    try:
        v = parse_freq(num) * _PREFIX[cell].get(prefix, 1.0)
    except ValueError:
        return None
    return v if v > 0 else None


def _wait(seconds, should_stop, scale=1.0):
    end = time.time() + seconds * scale
    while time.time() < end:
        if should_stop():
            raise InterruptedError
        time.sleep(min(0.05, max(0.0, end - time.time())))


def _level_html(level, text):
    col = ba.LEVEL_COLORS.get(level)
    return f"<span style='color:{col}'>{text}</span>" if col else text


# --------------------------------------------------------------------------- #
# Ripple map: instruments
# --------------------------------------------------------------------------- #
class RippleHS3(Hs3Backend):
    """CH1 only, generator off; the coupling switches between DC and AC."""

    def __init__(self, timeout=15.0, should_stop=None, status=None):
        super().__init__([0], False, timeout=timeout, should_stop=should_stop, status=status)
        no_test_signal(self)

    def range_max(self):
        return max(self.ranges)

    def set_ac(self, ac):
        self.scp.channels[0].coupling = self.lt.CK_ACV if ac else self.lt.CK_DCV


SIM_MAINS = 50.02
# name, filter, R (Ω) or L (H), C marked (µF), C working (µF), DC (V)
SIM_CHAIN = (("Reservoir", ba.FIRST, 0.0, 47.0, 47.0, 432.0),
             ("After the choke", ba.LC, 10.0, 47.0, 47.0, 418.0),
             ("Screens / driver", ba.RC, 4700.0, 47.0, 12.0, 352.0),   # dried out
             ("Input stage", ba.RC, 22000.0, 22.0, 22.0, 268.0))
SIM_RESERVOIR = {1: 0.40, 2: 3.2, 4: 0.9, 6: 0.35}      # V rms
SIM_NOISE = 250e-6          # V rms at the tip (the HS3's noise through a 1:10 probe)
SIM_TAU = 0.25              # s: the simulated AC coupling


def sim_lines(i):
    """The ripple lines (V rms) of the simulated chain at node i."""
    lines = dict(SIM_RESERVOIR)
    for _, kind, val, _, c, _ in SIM_CHAIN[1:i + 1]:
        lines = {k: v / ba.expected_atten(kind, k * SIM_MAINS, val, c)
                 for k, v in lines.items()}
    return lines


class SimSupply:
    """The B+ chain of SIM_CHAIN at node cfg.row (beyond it: the last node), with an AC
    coupling that settles with SIM_TAU."""

    def __init__(self, cfg):
        self.node = min(cfg.row, len(SIM_CHAIN) - 1)
        self.k = [SIM_PROBE, SIM_PROBE]
        self.ranges = [r * SIM_PROBE for r in HS3_RANGES]
        self.r = self.ranges[-1]
        self.fs, self.n = FS_RIP, N_RIP
        self.ac = False
        self.offset = 0.0
        self.rng = np.random.default_rng()

    def configure(self, bits, fs, n, fs_min=None):
        self.fs, self.n = fs, n
        return fs, n

    def range_max(self):
        return self.ranges[-1]

    def set_range(self, v, ch=0):
        self.r = min((r for r in self.ranges if r >= v * 0.9999), default=self.ranges[-1])
        return self.r

    def set_ac(self, ac):
        self.ac = ac
        self.offset = SIM_CHAIN[self.node][5] if ac else 0.0

    def capture(self, should_stop=None):
        _wait(min(self.n / self.fs, 0.1), should_stop or (lambda: False), SIM_TIME)
        t = np.arange(self.n) / self.fs
        x = self.rng.normal(0.0, SIM_NOISE, self.n)
        for k, v in sim_lines(self.node).items():
            x += math.sqrt(2) * v * np.cos(2 * np.pi * k * SIM_MAINS * t + 0.7 * k)
        if self.ac:
            x += self.offset * np.exp(-t / SIM_TAU)
            self.offset *= math.exp(-(self.n / self.fs + 0.05) / SIM_TAU)
        else:
            x += SIM_CHAIN[self.node][5]
        q = 2 * self.r / 2 ** 16
        return [np.clip(np.round(x / q) * q, -self.r, self.r - q)]

    def close(self):
        pass


class RippleWorker(QThread):
    """One node: DC, then the AC coupling's settling, then the ripple."""
    result = Signal(object)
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

    def _cap(self, dev):
        if self._stop:
            raise InterruptedError
        return dev.capture(self._stopping)[0]

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            if c.simulate:
                dev = SimSupply(c)
            else:
                dev = RippleHS3(c.open_timeout, self._stopping, self.status.emit)
                if dev.k[0] < MIN_PROBE:
                    raise SettingsError(f"CH1's probe factor is {dev.k[0]:g}: B+ needs a 1:10 "
                                        f"probe ({PROBE_BOX}: CH1 probe / divider 10).")
            fs, n = dev.configure(16, FS_RIP, N_RIP)
            dev.set_ac(False)
            rng = dev.set_range(dev.range_max(), 0)
            self.status.emit("Measuring the DC voltage…")
            x = self._cap(dev)
            dc = float(np.mean(x))
            if float(np.max(np.abs(x))) >= CLIP * rng:
                raise SettingsError(f"More than ±{rng:g} V at the probe (the largest range). "
                                    f"Is the probe factor right (a 1:10 probe, {PROBE_BOX})?")
            if abs(dc) < MIN_DC:
                raise SettingsError("No DC voltage at the probe: is the amplifier on, the probe "
                                    "on the node and its ground on the chassis?")
            dev.set_ac(True)
            self.status.emit("AC coupling: waiting for it to settle…")
            rng = self._settle(dev, rng, n / fs)
            recs = []
            tries = 0
            while len(recs) < N_AVG_RIP:
                self.status.emit(f"Measuring the ripple ({len(recs) + 1}/{N_AVG_RIP})…")
                x = self._cap(dev)
                if float(np.max(np.abs(x))) >= CLIP * rng and rng < dev.range_max():
                    tries += 1
                    if tries > 4:
                        raise SettingsError("The ripple keeps clipping: is the probe moving?")
                    rng = dev.set_range(rng * 1.01, 0)
                    recs = []
                    continue
                recs.append(x)
            meas = ba.analyze_node(recs, fs, dc, c.mains)
            # Simulate kept with the node, not read from the box at export (review BP11-3)
            meas.update(range=rng, fs=fs, n=n, simulated=bool(c.simulate))
            self.result.emit(dict(run=c.run, row=c.row, meas=meas))
        except InterruptedError:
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

    def _settle(self, dev, rng, rec_s):
        """Step the range down while the AC coupling's charge decays; settled when a record's
        start and end differ by less than a tenth of the range."""
        ranges = sorted(dev.ranges)
        elapsed = 0.0
        while True:
            x = self._cap(dev)
            elapsed += rec_s
            pk = float(np.max(np.abs(x)))
            if pk >= CLIP * rng and rng < ranges[-1]:
                rng = dev.set_range(rng * 1.01, 0)
                continue
            want = min((r for r in ranges if 0.6 * r >= pk), default=ranges[-1])
            if want < rng:
                rng = dev.set_range(want, 0)
                continue
            q = len(x) // 4
            drift = abs(float(np.mean(x[-q:]) - np.mean(x[:q])))
            if drift < 0.1 * rng or elapsed > SETTLE_MAX_S:
                return rng


# --------------------------------------------------------------------------- #
# Ripple map: page
# --------------------------------------------------------------------------- #
COLS = ["Node", "Filter", "R (Ω) / L (H)", "C (µF)", "DC", "Ripple total", "At 2×mains",
        "At mains", "Atten.", "Expected", "C works as", "Verdict"]
C_NAME, C_KIND, C_VAL, C_CAP, C_DC, C_TOT, C_F2, C_F1, C_ATT, C_EXP, C_CEFF, C_VERD = range(12)
CELL_FORMS = {C_VAL: "a resistor in Ω as 4700, 4.7k or 4k7, a choke in H as 10 or 10 H.",
              C_CAP: "the capacitor in µF as 47, 47 µF, 4µ7 or 100n."}
LEVEL_WORDS = {"ok": "OK", "warn": "check", "bad": "fault"}
MAX_NODES = 100             # rows taken from a settings file at most


class RipplePage(QWidget):
    """The table of nodes, the ripple along the chain, the verdicts."""
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.meas = []
        self.rectifier = ba.FULL
        self.mains = 50.0
        self.res = []
        self._filling = False
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(C_VERD, QHeaderView.Stretch)
        tips = {C_VAL: "RC stage: the series resistor in Ω (4.7k); LC stage: the choke in H.",
                C_CAP: "The capacitor at this node, as marked, in µF.",
                C_ATT: "Ripple at the node before / here, at the ripple frequency (2 × mains "
                       "full-wave). ≥: the ripple here is below the noise.",
                C_EXP: "What the stage should give with the values entered (unloaded).",
                C_CEFF: "The capacitance that gives the measured attenuation."}
        for col, tip in tips.items():
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.itemChanged.connect(self._item_changed)
        self.plot = pg.PlotWidget(axisItems={"left": LogAxis("left", fmt_v)})
        self.plot.setLogMode(x=False, y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setLabel("left", "Ripple (V rms)")
        self.plot.setLabel("bottom", "Node")
        self.key = QLabel()
        self.key.setWordWrap(True)
        self.report = QLabel("Measure the nodes one after another, starting at the reservoir.")
        self.report.setWordWrap(True)
        self.report.setTextFormat(Qt.RichText)
        self.report.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        f = self.report.font()
        f.setPointSizeF(f.pointSizeF() * 1.1)
        self.report.setFont(f)
        self.report.setMinimumWidth(280)
        pl = QVBoxLayout()
        pl.addWidget(self.plot, 1)
        pl.addWidget(self.key)
        bottom = QWidget()
        bl = QHBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addLayout(pl, 3)
        bl.addWidget(self.report, 2)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.table)
        split.addWidget(bottom)
        split.setSizes([190, 530])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)
        for name, kind in DEFAULT_NODES:
            self.add_row(name, kind)
        self.table.selectRow(0)
        self.recompute()

    # ---- rows
    def add_row(self, name=None, kind=ba.RC, recompute=True):
        self._filling = True
        r = self.table.rowCount()
        self.table.insertRow(r)
        self.table.setItem(r, C_NAME, QTableWidgetItem(name or f"Node {r + 1}"))
        combo = QComboBox()
        combo.addItems(ba.FILTERS)
        combo.setCurrentIndex(kind)
        combo.currentIndexChanged.connect(self._kind_changed)
        self.table.setCellWidget(r, C_KIND, combo)
        for col in (C_VAL, C_CAP):
            self.table.setItem(r, col, QTableWidgetItem(""))
        for col in range(C_DC, len(COLS)):
            it = QTableWidgetItem("")
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(r, col, it)
        self.meas.append(None)
        self._filling = False
        if recompute:
            self.recompute()
        return r

    def remove_row(self):
        r = self.current_row()
        if self.table.rowCount() <= 1:
            return
        self.table.removeRow(r)
        del self.meas[r]
        self.table.selectRow(min(r, self.table.rowCount() - 1))
        self.recompute()

    def clear_values(self):
        self.meas = [None] * self.table.rowCount()
        self.table.selectRow(0)
        self.recompute()

    # ---- the rows as text, for the settings files (review BP11-8)
    def rows_text(self):
        """The nodes as entered (name, filter, R or L, C), as JSON."""
        rows = []
        for r in range(self.table.rowCount()):
            combo = self.table.cellWidget(r, C_KIND)
            it = self.table.item(r, C_NAME)
            rows.append([it.text() if it is not None else "",
                         combo.currentIndex() if combo is not None else ba.OTHER,
                         self.table.item(r, C_VAL).text(), self.table.item(r, C_CAP).text()])
        return json.dumps(rows, ensure_ascii=False)

    def set_rows_text(self, text):
        """Rebuild the table from rows_text(). Text that is not such a list is ignored (the
        table stays). A node keeps its measured values when its row keeps its name."""
        try:
            rows = json.loads(text)
            rows = [(str(nm), int(k), str(v), str(c)) for nm, k, v, c in rows]
        except (ValueError, TypeError, RecursionError):
            return False
        if not 1 <= len(rows) <= MAX_NODES or not all(0 <= k < len(ba.FILTERS)
                                                       for _, k, _, _ in rows):
            return False
        if text == self.rows_text():
            return True
        old = {r: (self.node_name(r), self.meas[r]) for r in range(self.table.rowCount())}
        sel = self.current_row()
        self._filling = True
        self.table.setRowCount(0)
        self.meas = []
        for name, kind, val, cap in rows:
            r = self.add_row(name, kind, recompute=False)
            self._filling = True
            self.table.item(r, C_VAL).setText(val)
            self.table.item(r, C_CAP).setText(cap)
            o = old.get(r)
            if o is not None and o[0] == self.node_name(r):
                self.meas[r] = o[1]
        self._filling = False
        self.table.selectRow(min(sel, self.table.rowCount() - 1))
        self.recompute()
        return True

    def current_row(self):
        r = self.table.currentRow()
        return r if 0 <= r < self.table.rowCount() else 0

    def has_meas(self):
        return any(m is not None for m in self.meas)

    def set_meas(self, row, meas):
        if 0 <= row < len(self.meas):
            self.meas[row] = meas
            self.recompute()

    def node_name(self, r):
        it = self.table.item(r, C_NAME)
        return it.text() if it is not None and it.text().strip() else f"Node {r + 1}"

    def nodes(self):
        out = []
        for r in range(self.table.rowCount()):
            combo = self.table.cellWidget(r, C_KIND)
            kind = combo.currentIndex() if combo is not None else ba.OTHER
            cell = {ba.RC: "R", ba.LC: "L"}.get(kind, "")
            val, cap = (self.table.item(r, c).text().strip() for c in (C_VAL, C_CAP))
            n = dict(name=self.node_name(r), kind=kind, value=_num(val, cell),
                     c_uf=_num(cap, "C"), meas=self.meas[r], unread={})
            if val and n["value"] is None:          # typed, but not a value (review HB19-2)
                n["unread"][cell or "R or L"] = val
            if cap and n["c_uf"] is None:
                n["unread"]["C"] = cap
            out.append(n)
        return out

    def _item_changed(self, item):
        if not self._filling and item.column() in (C_NAME, C_VAL, C_CAP):
            self.recompute()

    def _kind_changed(self, *_):
        if not self._filling:
            self.recompute()

    # ---- results
    def recompute(self):
        nodes = self.nodes()
        self.res = ba.ripple_map(nodes, self.rectifier, self.mains)
        self._filling = True
        k = ba.ripple_k(self.rectifier)
        for r, (n, res) in enumerate(zip(nodes, self.res)):
            m = n["meas"]
            vals = [""] * len(COLS)
            if m is not None:
                # a node measured in Simulate says so (review BP11-3)
                vals[C_DC] = fmt_dc(m["dc"]) + (" (sim.)" if m.get("simulated") else "")
                vals[C_TOT] = fmt_v(m["total"])
                for col, kk in ((C_F2, 2), (C_F1, 1)):
                    v, present, up = ba.line(m, kk)
                    vals[col] = fmt_v(v) if present else f"< {fmt_v(up)}"
                if res["atten_db"] is not None:
                    vals[C_ATT] = ("≥ " if res["lower"] else "") + f"{res['atten_db']:.1f} dB"
                if res["c_eff"] is not None:
                    vals[C_CEFF] = ("≥ " if res["c_lower"] else "") + ba.fmt_uf(res["c_eff"])
                vals[C_VERD] = LEVEL_WORDS.get(
                    res["level"], "–" if not res["missing"] else
                    f"can't read {' and '.join(n['unread'])}" if n["unread"] else
                    f"{res['missing']} missing")
            if res["expected_db"] is not None:
                vals[C_EXP] = f"{res['expected_db']:.1f} dB"
            for col, bad in ((C_VAL, [t for c, t in n["unread"].items() if c != "C"]),
                             (C_CAP, [t for c, t in n["unread"].items() if c == "C"])):
                it = self.table.item(r, col)
                it.setForeground(QColor(ba.LEVEL_COLORS["bad"]) if bad else
                                 self.palette().text().color())
                it.setToolTip("Can't read this value: " + CELL_FORMS[col] if bad else "")
            for col in range(C_DC, len(COLS)):
                it = self.table.item(r, col)
                it.setText(vals[col])
                if col == C_VERD:
                    col_hex = ba.LEVEL_COLORS.get(res["level"]) if m is not None else None
                    it.setForeground(QColor(col_hex) if col_hex else
                                     self.palette().text().color())
                    it.setToolTip("\n".join(res["notes"]))
        self._filling = False
        self._redraw(nodes, k)
        self._report(nodes)
        self.changed.emit()

    def _redraw(self, nodes, k):
        self.plot.clear()
        names = [n["name"] for n in nodes]
        self.plot.getAxis("bottom").setTicks([list(enumerate(names))])
        series = ((k, CH_COLORS[0], f"at {'2 × ' if k == 2 else ''}mains (ripple)"),
                  (3 - k, CH_COLORS[1], f"at {'2 × ' if k == 1 else ''}mains"))
        keys = []
        for kk, col, label in series:
            xs, ys, xu, yu = [], [], [], []
            for i, n in enumerate(nodes):
                m = n["meas"]
                if m is None:
                    continue
                v, present, up = ba.line(m, kk)
                if present and v > 0:
                    xs.append(i)
                    ys.append(v)
                elif up and math.isfinite(up) and up > 0:
                    xu.append(i)
                    yu.append(up)
            if xs:
                self.plot.plot(xs, ys, pen=pg.mkPen(col, width=1.5), symbol="o",
                               symbolBrush=col, symbolPen=col, symbolSize=8)
            if xu:
                self.plot.plot(xu, yu, pen=None, symbol="t", symbolBrush=None,
                               symbolPen=col, symbolSize=9)
            keys.append(f"<span style='color:{col}'>● {label}</span>")
        xt = [i for i, n in enumerate(nodes) if n["meas"] is not None]
        if xt:
            self.plot.plot(xt, [nodes[i]["meas"]["total"] for i in xt],
                           pen=pg.mkPen("#999", width=1, style=Qt.DashLine))
        keys.append("<span style='color:#666666'>- - total</span>")
        keys.append("▽ below the noise: at most")
        self.key.setText(" &nbsp; ".join(keys))
        self.plot.setXRange(-0.3, max(len(nodes) - 1, 1) + 0.3, padding=0)

    def _report(self, nodes):
        if not any(n["meas"] is not None for n in nodes):
            self.report.setText("Measure the nodes one after another, starting at the "
                                "reservoir: select a row, Measure node.")
            return
        k = ba.ripple_k(self.rectifier)
        lines = [f"<b>Ripple at {'2 × ' if k == 2 else ''}mains</b> "
                 f"({ba.RECTIFIERS[self.rectifier].split(' (')[0].lower()} rectifier)"]
        for n, res in zip(nodes, self.res):
            m = n["meas"]
            if m is None:
                continue
            word = LEVEL_WORDS.get(res["level"], "")
            head = f"<b>{html.escape(n['name'])}</b>: {fmt_dc(m['dc'])}"
            if m.get("simulated"):
                head += " (simulated)"                 # review BP11-3
            if word:
                head += " — " + _level_html(res["level"], word)
            lines.append(head)
            for note in res["notes"]:
                lines.append("&nbsp;&nbsp;" + (_level_html(res["level"], note)
                                               if res["level"] in ("warn", "bad") else note))
        self.report.setText("<br>".join(lines))

    def recolour(self):
        self.recompute()


# --------------------------------------------------------------------------- #
# Ripple map: the mode of the Hum & noise tab
# --------------------------------------------------------------------------- #
class RippleMode(QObject):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.worker = None
        self._old_worker = None
        self._stopping = False
        self._run = 0
        self.page = RipplePage()

        tab.rip_rectifier = QComboBox()
        tab.rip_rectifier.addItems(ba.RECTIFIERS)
        tab.rip_rectifier.setToolTip(
            "Full-wave (a rectifier tube with two anodes, two diodes on a centre-tapped "
            "winding, or a bridge):\nthe ripple is at 2 × mains. Half-wave: at mains.")
        tab.rip_rectifier.currentIndexChanged.connect(self._recompute)
        tab.rip_measure_btn = QPushButton("Measure node")
        theme.set_role(tab.rip_measure_btn, "start")
        tab.rip_measure_btn.setToolTip("Measure the selected node (DC, then the ripple, about "
                                       "10 s); the next row is selected after it.")
        tab.rip_measure_btn.clicked.connect(self.measure)
        tab.rip_add_btn = QPushButton("Add node")
        tab.rip_add_btn.clicked.connect(lambda: self._select(self.page.add_row()))
        tab.rip_remove_btn = QPushButton("Remove node")
        tab.rip_remove_btn.clicked.connect(self.page.remove_row)
        tab.rip_clear_btn = QPushButton("Clear values")
        tab.rip_clear_btn.setToolTip("Forget the measured values (the nodes and components stay).")
        tab.rip_clear_btn.clicked.connect(self.page.clear_values)
        wiring = QLabel(
            "<b>Wiring</b>: amplifier off and the capacitors discharged: <b>B+ is lethal</b>. "
            f"CH1 through a <b>1:10 probe</b> ({PROBE_BOX}: CH1 probe / divider 10), probe "
            "ground on the chassis. Switch on, no signal, input shorted, warmed up. Hold or "
            "clip the probe on one node after the other, from the reservoir onwards, and "
            "enter each stage's R (or the choke's L) and C in the table.")
        wiring.setWordWrap(True)
        form = QFormLayout()
        form.addRow(wiring)
        form.addRow("Rectifier", tab.rip_rectifier)
        r1 = QHBoxLayout()
        r1.addWidget(tab.rip_add_btn)
        r1.addWidget(tab.rip_remove_btn)
        form.addRow(r1)
        form.addRow(tab.rip_clear_btn)
        self.box = QGroupBox("B+ ripple map")
        self.box.setLayout(form)
        self.controls = (tab.rip_rectifier, tab.rip_add_btn, tab.rip_remove_btn,
                         tab.rip_clear_btn)
        # the node table in the settings files and in Reset to defaults (review BP11-8): a
        # hidden text field that settings_store saves like any other, kept equal to the
        # table; a value loaded into it rebuilds the table
        tab.rip_nodes = QLineEdit(self.box)
        tab.rip_nodes.setMaxLength(1 << 20)
        tab.rip_nodes.hide()
        tab.rip_nodes.editingFinished.connect(self._nodes_loaded)
        self.page.changed.connect(self.update_buttons)
        self.page.changed.connect(self._nodes_changed)
        self._recompute()

    def _nodes_changed(self):
        self.tab.rip_nodes.setText(self.page.rows_text())

    def _nodes_loaded(self):
        if not self.page.set_rows_text(self.tab.rip_nodes.text()):
            self._nodes_changed()                  # not a node list: the table stays

    def _select(self, r):
        self.page.table.selectRow(r)

    def _mains(self):
        s = getattr(self.tab, "setup", None)
        return s.mains_hz() if s is not None else 50.0

    def _recompute(self, *_):
        self.page.rectifier = self.tab.rip_rectifier.currentIndex()
        self.page.mains = self._mains()
        self.page.recompute()

    # ---- running
    def is_running(self):
        return self.worker is not None and self.worker.isRunning()

    def _stale(self):
        w = self.sender()
        return w is not None and w is not self.worker

    def measure(self):
        tab = self.tab
        if tab.is_running():
            return
        simulate = tab.simulate.isChecked()
        if not simulate and probe_factors()[0] < MIN_PROBE:
            msg = (f"CH1's probe factor is {probe_factors()[0]:g}. B+ needs a 1:10 probe on "
                   f"CH1 ({PROBE_BOX}: CH1 probe / divider 10): the HS3's input takes ±200 V "
                   "at most.")
            tab.status.setText(msg)
            QMessageBox.warning(tab, "1:10 probe needed", msg)
            return
        row = self.page.current_row()
        self._run += 1
        cfg = SimpleNamespace(run=self._run, row=row, mains=self._mains(), simulate=simulate,
                              open_timeout=getattr(tab, "open_timeout", 15.0))
        tab._release()
        if not simulate and tab.busy is not None:
            if not tab.busy.try_acquire(tab.OWNER):
                msg = f"The HS3 is in use by the {tab.busy.owner}. Stop it there first."
                tab.status.setText(msg)
                QMessageBox.warning(tab, "Instrument busy", msg)
                return
            tab._holding = True
        self._stopping = False
        self._old_worker = self.worker
        self.worker = RippleWorker(cfg)
        self.worker.result.connect(self._on_result)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        tab.acq_label.setText(f"16 bit · {FS_RIP / 1e3:.4g} kSa/s · {N_RIP} pts "
                              f"({N_RIP / FS_RIP:.3g} s) × {N_AVG_RIP} · CH1 DC, then AC "
                              "coupled")
        self._node = self.page.node_name(row)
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
        tab.rip_measure_btn.setEnabled(not running)
        for w in self.controls:
            w.setEnabled(not running)
        self.page.table.setEnabled(not running)
        self.update_buttons()

    def update_buttons(self):
        tab = self.tab
        if tab.is_ripple_mode():
            tab.export_btn.setEnabled(self.page.has_meas() and not self.is_running())

    def _on_status(self, text):
        if self._stale():
            return
        if self._stopping and text != "Stopped":
            return
        self.tab.status.setText(text)

    def _on_result(self, d):
        if self._stale() or d.get("run") != self._run:
            return
        row = d["row"]
        self.page.mains = self._mains()
        self.page.set_meas(row, d["meas"])
        m = d["meas"]
        k = ba.ripple_k(self.tab.rip_rectifier.currentIndex())
        v, present, up = ba.line(m, k)
        rip = fmt_v(v) if present else f"below {fmt_v(up)}"
        nxt = row + 1
        msg = f"{self.page.node_name(row)}: {fmt_dc(m['dc'])}, ripple {rip} rms"
        if nxt < self.page.table.rowCount():
            self.page.table.selectRow(nxt)
            msg += f" — next: {self.page.node_name(nxt)}"
        self.tab.status.setText(msg)

    def _on_failed(self, msg):
        if self._stale():
            return
        self.tab.status.setText(f"Error: {msg}")
        QMessageBox.critical(self.tab, "B+ ripple measurement failed", msg)

    def _on_finished(self):
        if self._stale():
            return
        tab = self.tab
        if tab._others_running(self):
            self._stopping = False
            for w in self.controls:
                w.setEnabled(True)
            self.page.table.setEnabled(True)
            return
        tab._release()
        self.set_running(False)
        if self._stopping and not tab.status.text().startswith("Error"):
            tab.status.setText("Stopped")
        self._stopping = False

    # ---- export
    def export_csv(self):
        if not self.page.has_meas():
            return
        import settings_store
        tab = self.tab
        path, _ = QFileDialog.getSaveFileName(
            tab, "Export B+ ripple map",
            os.path.join(settings_store.default_folder(), "bplus_ripple.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            write_ripple_csv(path, self.page, getattr(tab, "setup", None))
        except OSError as e:
            QMessageBox.warning(tab, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(tab.status, path)


RIPPLE_CSV_HEADER = ["node", "filter", "R_or_L", "C_uF", "dc_V", "ripple_total_Vrms",
                     "mains_Hz", "line_1x_Vrms", "line_2x_Vrms", "line_2x_present",
                     "atten_dB", "atten_lower_bound", "expected_dB", "C_works_as_uF",
                     "verdict", "notes", "simulated"]


def write_ripple_csv(path, page, setup=None):
    """The map as CSV. The 'simulated' tag comes from how the nodes were measured, not from
    the Simulate box at export, and each row says it (review BP11-3)."""
    nodes = page.nodes()
    sims = [bool(n["meas"].get("simulated")) for n in nodes if n["meas"] is not None]
    tag = (["simulated"] if sims and all(sims) else
           ["partly simulated (see the simulated column)"] if any(sims) else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(dut_rows(setup))
        w.writerow(["# B+ ripple map", time.strftime("%Y-%m-%d %H:%M:%S"),
                    "rectifier", ba.RECTIFIERS[page.rectifier]] + tag)
        w.writerow([])
        w.writerow(RIPPLE_CSV_HEADER)
        for n, res in zip(nodes, page.res):
            m = n["meas"]
            row = [n["name"], ba.FILTERS[n["kind"]], n["value"] or "", n["c_uf"] or ""]
            if m is None:
                w.writerow(row)
                continue
            row += [m["dc"], m["total"], m["mains"], m["lines"].get(1, 0.0),
                    m["lines"].get(2, 0.0), "yes" if m["present"].get(2) else "no",
                    "" if res["atten_db"] is None else res["atten_db"],
                    "yes" if res["lower"] else "no",
                    "" if res["expected_db"] is None else res["expected_db"],
                    "" if res["c_eff"] is None else res["c_eff"],
                    res["level"] or "", "; ".join(res["notes"]),
                    "yes" if m.get("simulated") else "no"]
            w.writerow(row)


# --------------------------------------------------------------------------- #
# Sag: instrument
# --------------------------------------------------------------------------- #
class SimSag:
    """A push-pull amplifier (gain 20) on a supply with a tube rectifier: B+ falls with the
    supply current, which rises with the output; the output clips at a level that falls with
    B+; the ripple at 2 × mains rises with the current."""
    B0 = 432.0
    I_IDLE = 0.12
    I_PER_VPK = 0.0085          # A of supply current per V pk at the output
    R_SUPPLY = 300.0            # Ω: rectifier, HT winding, choke
    V_CLIP0 = 14.0              # V pk at the output at B0
    GAIN = 20.0

    def __init__(self, cfg):
        self.cfg = cfg
        self.k = [1.0, SIM_PROBE]
        self.hw = list(HS3_RANGES)
        self.r = {0: 8.0, 1: 800.0}
        self.fs, self.n = FS_SAG, N_SAG
        self.f, self.amp = 1e3, 0.0
        self.gen = None
        self.rng = np.random.default_rng()

    def configure(self, bits, fs, n, fs_min=None):
        self.fs, self.n = fs, n
        return fs, n

    def range_list(self, ch):
        return [r * self.k[ch] for r in self.hw]

    def set_range(self, v, ch):
        rl = self.range_list(ch)
        self.r[ch] = min((r for r in rl if r >= v * 0.9999), default=rl[-1])
        return self.r[ch]

    def start_gen(self, kind, f, amplitude):
        self.f, self.amp = f, amplitude
        return f

    def set_amplitude(self, a):
        self.amp = a

    def stop_gen(self):
        self.amp = 0.0

    def state(self, amp):
        """(output V pk, B+) for a generator amplitude: B+ and the clipping agree."""
        b = self.B0
        vpk = 0.0
        for _ in range(6):
            vclip = self.V_CLIP0 * b / self.B0
            vpk = vclip * math.tanh(self.GAIN * amp / vclip)
            b = self.B0 - self.R_SUPPLY * self.I_PER_VPK * vpk
        return vpk, b

    def capture(self, should_stop=None):
        _wait(min(self.n / self.fs, 0.1), should_stop or (lambda: False), SIM_TIME)
        t = np.arange(self.n) / self.fs
        vpk, b = self.state(self.amp)
        vclip = self.V_CLIP0 * b / self.B0
        x = self.amp * np.sin(2 * np.pi * self.f * t)
        y = vclip * np.tanh(self.GAIN * x / vclip) + self.rng.normal(0, 0.3e-3, self.n)
        cur = self.I_IDLE + self.I_PER_VPK * vpk
        sc = cur / self.I_IDLE
        z = b + self.rng.normal(0, SIM_NOISE, self.n)
        for k, v in SIM_RESERVOIR.items():
            z += math.sqrt(2) * v * sc * np.cos(2 * np.pi * k * SIM_MAINS * t + 0.7 * k)
        # class AB: the supply current carries 2 × f
        z += 0.004 * self.R_SUPPLY * self.I_PER_VPK * vpk * np.cos(4 * np.pi * self.f * t)
        out = []
        for ch, s in ((0, y), (1, z)):
            r = self.r[ch]
            q = 2 * r / 2 ** 16
            out.append(np.clip(np.round(s / q) * q, -r, r - q))
        return out

    def close(self):
        pass


class SagWorker(QThread):
    point = Signal(object)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._stop = False
        self._lock = threading.Lock()
        self._pending = {}
        self._dev = None
        self._applied = 0.0         # V pk on the generator now
        self._gain = None           # output V pk per generator V pk, the largest read
        self._b_idle = None         # B+ at idle
        self._cut = False           # the drive was lowered to a new limit

    def stop(self):
        self._stop = True

    def _stopping(self):
        return self._stop

    def set_limits(self, gen_limit=None, max_power=None, max_thd=None, load=None):
        """The Amplifier tab's limits changed mid-run (GUI thread): taken during the hold and
        around each capture, under a lock; the load is kept too (review BP11-2)."""
        with self._lock:
            for k, v in (("gen_limit", gen_limit), ("max_power", max_power),
                         ("max_thd", max_thd), ("load", load)):
                if v is not None:
                    self._pending[k] = float(v)

    def set_gen_limit(self, lim):
        self.set_limits(gen_limit=lim)

    def _adopt(self, dev):
        """Take the pending limits into cfg. A drive above the new generator limit, or above
        the level that gives the new Max. output power at the largest gain read (the last one
        may be that of a clipping amplifier: SH21-2), comes down at once; it waited for the
        next level, through the hold and the captures (review BP11-2). A
        changed Load stops the run: the powers would be computed with the old one. Returns
        True when the drive was lowered."""
        with self._lock:
            pending, self._pending = self._pending, {}
        if not pending:
            return False
        c = self.cfg
        load = pending.pop("load", None)
        if load is not None and abs(load - c.load) > 1e-9 * max(1.0, abs(c.load), abs(load)):
            raise SettingsError(f"Load changed from {c.load:g} Ω to {load:g} Ω (Amplifier "
                                "tab): B+ sag stopped, start again.")
        for k, v in pending.items():
            setattr(c, k, v)
        top = c.gen_limit
        if self._gain:
            top = min(top, math.sqrt(2 * c.max_power * c.load) / self._gain)
        if dev is None or self._applied <= max(top, 0.0) * (1 + 1e-9):
            return False
        self._set_amp(dev, max(top, 0.0))
        self._cut = True
        return True

    def _set_amp(self, dev, a):
        dev.set_amplitude(a)
        self._applied = a

    def _poll(self):
        self._adopt(self._dev)
        return self._stop

    def _cap(self, dev):
        if self._stop:
            raise InterruptedError
        return dev.capture(self._stopping)

    def _wait(self, s):
        """Hold s seconds, following the Amplifier tab's limits meanwhile (review BP11-2)."""
        self._adopt(self._dev)
        _wait(s, self._poll, SIM_TIME if self.cfg.simulate else 1.0)

    def run(self):
        c = self.cfg
        dev = None
        try:
            self.status.emit("Opening instrument…")
            if c.simulate:
                dev = SimSag(c)
            else:
                dev = Hs3Backend([0, 1], False, timeout=c.open_timeout,
                                 should_stop=self._stopping, status=self.status.emit)
                if not generator_off(dev.gen):
                    raise RuntimeError(GENERATOR_STUCK)
                if dev.k[1] < MIN_PROBE:
                    raise SettingsError(f"CH2's probe factor is {dev.k[1]:g}: B+ needs a 1:10 "
                                        f"probe ({PROBE_BOX}: CH2 probe / divider 10).")
            self._dev = dev
            fs, n = dev.configure(16, FS_SAG, N_SAG)
            self._run(dev, fs)
        except InterruptedError:
            self.status.emit("Stopped")
        except SettingsError as e:
            self.failed.emit(str(e))
        except Exception as e:
            self.failed.emit(driver_error(e) or f"{type(e).__name__}: {e}")
        finally:
            if dev is not None:
                try:
                    if getattr(dev, "gen", None) is not None:
                        generator_off(dev.gen)
                    elif hasattr(dev, "stop_gen"):
                        dev.stop_gen()
                except Exception:
                    pass
                try:
                    dev.close()
                except Exception:
                    pass

    def _capture(self, dev, r1, r2, rl1, rl2):
        """CH1 and CH2, a range up where one clips, until none does: after the last of 4 tries
        a clipped record was returned as one of the next range (review R24-07)."""
        while True:
            x1, x2 = self._cap(dev)
            up = False
            self._over_range(x1, r1, rl1, 0)
            self._over_range(x2, r2, rl2, 1)
            if float(np.max(np.abs(x1))) >= CLIP * r1 and r1 < rl1[-1]:
                r1 = dev.set_range(r1 * 1.01, 0)
                up = True
            if float(np.max(np.abs(x2))) >= CLIP * r2 and r2 < rl2[-1]:
                r2 = dev.set_range(r2 * 1.01, 1)
                up = True
            if not up:
                return x1, x2, r1, r2

    @staticmethod
    def _over_range(x, r, ranges, ch):
        """Clipped on the largest range: power, THD and B+ of such a record are wrong, and the
        gain read from it is too low, which drove the amplifier higher (review R24-07)."""
        if r >= ranges[-1] and float(np.max(np.abs(x))) >= CLIP * r:
            raise SettingsError(f"More than ±{r:g} V at CH{ch + 1} (its largest range): use a "
                                f"1:10 probe there and set CH{ch + 1}'s probe factor. B+ sag "
                                "stopped; the levels before are kept.")

    def _steady(self, x1, x2, fs, f):
        """None, or which lead comes and goes within this record (reviews HB21-1, HB21-2)."""
        if x1 is not None and (ba.spread(x1, fs, f) > ba.STEADY or ba.breaks(x1, fs, f)):
            return ("CH1's signal comes and goes: a loose lead or connector, or an amplifier "
                    "whose output level itself changes (motorboating)")
        # B+ gone for the whole record is "No B+ at CH2", told by the level
        lost = (x2 is not None and self._b_idle is not None
                and abs(float(np.mean(x2))) < B_LOST * abs(self._b_idle)
                and float(np.max(np.abs(x2))) < B_LOST * abs(self._b_idle))
        if x2 is not None and not lost and (ba.spread(x2, fs) > ba.STEADY
                                            or ba.breaks(x2, fs)):
            return "B+ at CH2 comes and goes: a loose probe, or a supply that breaks down"
        return None

    def _unsteady(self, why, tries):
        """A record that is not steady is taken again, STEADY_TRIES times in all."""
        if tries >= STEADY_TRIES:
            raise SettingsError(f"{why}. B+ sag stopped; the levels before are kept.")
        self.status.emit(f"{why.split(':')[0]}: reading again…")

    def _seen_gain(self, gain):
        self._gain = max(self._gain or 0.0, gain)

    def _read_gain(self, dev, fs, f, r1, rl1, steady=True):
        """(gain, r1) at the drive applied; the range goes up where CH1 clips. steady False:
        not refused for a level that changes within the record. The first look at 1 mV is only
        for the size: a buzz has a line beside the tone there that beats with it, and nothing
        is loose (review HB22-3)."""
        tries = 0
        while True:
            self._wait(0.3)
            x1, _ = self._cap(dev)
            if self._adopt(dev):
                continue                     # a lower limit came in: read again
            if float(np.max(np.abs(x1))) >= CLIP * r1 and r1 < rl1[-1]:
                r1 = dev.set_range(r1 * 1.01, 0)
                continue
            self._over_range(x1, r1, rl1, 0)
            why = self._steady(x1, None, fs, f) if steady else None
            if why:
                tries += 1
                self._unsteady(why, tries)
                continue
            a = self._applied
            return (ba.sine_fit(x1, fs, f)[0] / a if a > 0 else 0.0), r1

    def _run(self, dev, fs):
        c = self.cfg
        tags = dict(run=c.run, simulated=bool(c.simulate))      # review BP11-3
        rl1, rl2 = sorted(dev.range_list(0)), sorted(dev.range_list(1))
        self.status.emit("B+ with no signal…")
        r2 = dev.set_range(rl2[-1], 1)
        r1 = dev.set_range(rl1[0], 0)
        _, x2 = self._cap(dev)
        b = float(np.mean(x2))
        if float(np.max(np.abs(x2))) >= CLIP * r2:
            raise SettingsError(f"More than ±{r2:g} V at CH2 (its largest range). Is CH2's "
                                "probe factor right (a 1:10 probe)?")
        if abs(b) < MIN_DC:
            raise SettingsError("No DC voltage at CH2: is the amplifier on and CH2's probe on "
                                "B+ (its ground on the chassis)?")
        r2 = dev.set_range(abs(b) * 1.2, 1)
        for tries in range(1, STEADY_TRIES + 1):
            _, x2 = self._cap(dev)
            while float(np.max(np.abs(x2))) >= CLIP * r2 and r2 < rl2[-1]:
                # a probe that came and went in the record before gave too small a range, and
                # B+ read as that range (review HB23-2)
                r2 = dev.set_range(r2 * 1.01, 1)
                _, x2 = self._cap(dev)
            # B+ rose past the largest range since the first look: every sag of the run was
            # told from this clipped reading (review R27-05)
            self._over_range(x2, r2, rl2, 1)
            why = self._steady(None, x2, fs, c.f)
            if not why:
                break
            self._unsteady(why, tries)
        idle = ba.supply_point(x2, fs, c.mains, c.f)
        self._b_idle = idle["b_plus"]
        idle.update(kind="idle", p_w=0.0, v_rms=0.0, vin=0.0, thdn_pct=None, clipped=False,
                    capped=False, max_power=c.max_power, **tags)
        self.point.emit(idle)

        # the gain, at one small level. With no signal at CH1 the run stops here: the drive
        # went up ×4 to the generator limit, the amplifier into hard clipping far above
        # Max. output power, before "No signal at CH1" (review BP11-1, as the THD vs power
        # sweep's MIN_GAIN)
        self._adopt(dev)
        a = min(GAIN_VIN, c.gen_limit)
        if self._stop:
            raise InterruptedError
        f = dev.start_gen("Sine", c.f, FIRST_LOOK * a)
        self._applied = FIRST_LOOK * a
        gain, r1 = self._read_gain(dev, fs, f, r1, rl1, steady=False)
        # the whole of it only when it stays below the first level: a sensitive amplifier
        # goes on from here (its output is far above CH1's noise)
        if (gain * a) ** 2 / (2 * c.load) <= c.max_power / 100:
            self._set_amp(dev, min(a, c.gen_limit))
            gain, r1 = self._read_gain(dev, fs, f, r1, rl1)
        a = self._applied
        if not gain >= MIN_GAIN:
            raise SettingsError(
                f"No signal at CH1 (gain {gain:.3g} at {fmt_v(a)} pk): is CH1 on the "
                "amplifier's output and the generator on its input? Is the amplifier on, "
                "warmed up, with the volume up?")
        self._seen_gain(gain)
        gains = [(a, gain)]                 # drive and gain of the levels so far

        for p_target in np.geomspace(c.max_power / 100, c.max_power, c.steps):
            self._adopt(dev)
            if p_target > c.max_power * 1.001:
                break
            vpk = math.sqrt(2 * p_target * c.load)
            # a gain read in the crossover notch of output tubes almost cut off at idle is far
            # too low: the first level, planned at 1 % of Max. output power, was 2.8 × it. So
            # up in small steps, with the gain read again at each
            a_want = vpk / gain
            while a_want > CLIMB * self._applied * (1 + 1e-9) and 0 < self._applied < c.gen_limit:
                self.status.emit(f"{fmt_w(p_target)}: setting the level…")
                before = self._applied
                self._set_amp(dev, min(CLIMB * before, c.gen_limit))
                g, r1 = self._read_gain(dev, fs, f, r1, rl1)
                if dead_channels(dict(v1=[g]), [0], expect=gain):
                    a_want = min(before, self._applied)     # a lead has come off: told
                    break                       # below, and the drive goes back
                gain = g
                self._seen_gain(gain)
                gains.append((self._applied, gain))
                # a Max. output power lowered meanwhile (review SH21-1: the climb went on to
                # the level planned with the old one)
                vpk = min(vpk, math.sqrt(2 * c.max_power * c.load))
                a_want = vpk / gain
            r1 = dev.set_range(min(1.3 * vpk, rl1[-1]), 0)
            self._set_amp(dev, min(a_want, c.gen_limit))
            tries = 0
            while True:
                self._cut = False
                self.status.emit(f"{fmt_w(p_target)}: holding {c.settle:g} s for B+ to "
                                 "settle…")
                self._wait(c.settle)
                x1, x2, r1, r2 = self._capture(dev, r1, r2, rl1, rl2)
                if self._adopt(dev) or self._cut:
                    # a limit came down during the hold or the capture: the drive is lowered,
                    # held and read again (review BP11-2)
                    continue
                why = self._steady(x1, x2, fs, f)
                if not why:
                    break
                tries += 1
                self._unsteady(why, tries)
            a = self._applied
            capped = a_want > c.gen_limit * (1 + 1e-9)
            amp, _, res = ba.sine_fit(x1, fs, f)
            v_rms = amp / math.sqrt(2)
            expect = gain * a / math.sqrt(2)
            ch1_dead = dead_channels(dict(v1=[v_rms]), [0], expect=expect)
            sp = ba.supply_point(x2, fs, c.mains, f)
            # B+ lead off mid-run (or the supply collapsed): CH2 reads about 0 V, which
            # would be stored as a sag of nearly 100 % and judged "check the rectifier"
            b0 = idle["b_plus"]
            b_lost = not (sp["b_plus"] * b0 > 0 and abs(sp["b_plus"]) >= B_LOST * abs(b0))
            if ch1_dead and b_lost:
                # a blown HT fuse or a failed rectifier takes the output with it: not "check
                # the CH1 wiring" (review XC12-2)
                raise SettingsError(
                    f"No output and no B+: CH1 reads {fmt_v(v_rms)} rms where the drive gives "
                    f"about {fmt_v(expect)}, and B+ reads {fmt_dc(sp['b_plus'])} where it was "
                    f"{fmt_dc(b0)}. The supply failed under load (HT fuse, rectifier), or both "
                    "leads came off: switch off and check. B+ sag stopped; the levels before "
                    "are kept.")
            # CH1 lost on the way (lead off): its noise read as THD+N 10⁶ % at 0 W, ended
            # "Done" and gave a green sag verdict (review BP11-1, as dead_channels there)
            if ch1_dead:
                raise SettingsError(
                    f"{no_signal_reason([0])}: CH1 reads {fmt_v(v_rms)} rms where the drive "
                    f"gives about {fmt_v(expect)}. B+ sag stopped; the levels before are "
                    "kept.")
            p_w = v_rms ** 2 / c.load
            thdn = 100 * res / v_rms if v_rms > 0 else float("nan")
            thd = 100 * ba.harmonic_rms(x1, fs, f) / v_rms if v_rms > 0 else float("nan")
            if b_lost:
                raise SettingsError(
                    f"No B+ at CH2: it reads {fmt_dc(sp['b_plus'])} where it was "
                    f"{fmt_dc(b0)} with no signal. Is the CH2 probe still on B+, its ground "
                    "on the chassis? If it is, the supply collapsed under load: switch off and "
                    "check the rectifier and the fuse. B+ sag stopped; the levels before are "
                    "kept.")
            # the harmonics alone, as the THD vs power sweep: with the hum in it (THD+N) a run
            # ended at its first small level, read as full power (review HB20-2)
            clipped = thd > c.max_thd
            if amp > 0 and a > 0:
                gain = amp / a
                self._seen_gain(gain)
            # less gain than at a smaller level is clipping; less than at a larger one is the
            # crossover notch (a first gain read in it sends the next level too high)
            compressed = gain <= max((g for v, g in gains if v < a), default=0) * (1 - COMPRESSED)
            gains.append((a, gain))
            sp.update(kind="step", p_w=p_w, v_rms=v_rms, vin=a, thdn_pct=thdn, thd_pct=thd,
                      clipped=clipped, compressed=compressed, capped=capped,
                      max_power=c.max_power, **tags)
            self.point.emit(sp)
            if clipped:
                self.status.emit(f"Done: THD {thd:.1f} % at {fmt_w(p_w)}, over the limit "
                                 f"({c.max_thd:g} %)")
                return
            if capped:
                self.status.emit("Done: the generator limit (Amplifier tab) is reached")
                return
            if p_w > c.max_power * 1.05:
                break
        self.status.emit("Done")


# --------------------------------------------------------------------------- #
# Sag: page
# --------------------------------------------------------------------------- #
SAG_COLS = ["Power", "Out V rms", "THD", "THD+N", "B+", "Sag", "Ripple at 2×mains",
            "At mains"]


class SagPage(QWidget):
    """Top: B+ against output power; bottom: the ripple; right: the result; the steps."""

    def __init__(self):
        super().__init__()
        self.points = []
        self.ref = None
        self.rectifier = ba.FULL
        self.b_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_w)})
        self.b_plot.setLogMode(x=True, y=False)
        self.b_plot.showGrid(x=True, y=True, alpha=0.3)
        self.b_plot.setLabel("left", "B+", units="V")
        self.r_plot = pg.PlotWidget(axisItems={"bottom": LogAxis("bottom", fmt_w),
                                               "left": LogAxis("left", fmt_v)})
        self.r_plot.setLogMode(x=True, y=True)
        self.r_plot.showGrid(x=True, y=True, alpha=0.3)
        self.r_plot.setLabel("left", "Ripple (V rms)")
        self.r_plot.setLabel("bottom", "Output power per channel")
        self.r_plot.setXLink(self.b_plot)
        self.key = QLabel()
        self.key.setWordWrap(True)
        self.result = QLabel("Start the measurement: the result appears here.")
        self.result.setWordWrap(True)
        self.result.setTextFormat(Qt.RichText)
        self.result.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        f = self.result.font()
        f.setPointSizeF(f.pointSizeF() * 1.15)
        self.result.setFont(f)
        self.result.setMinimumWidth(260)
        self.table = QTableWidget(0, len(SAG_COLS))
        self.table.setHorizontalHeaderLabels(SAG_COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        plots = QVBoxLayout()
        plots.addWidget(self.b_plot, 1)
        plots.addWidget(self.r_plot, 1)
        plots.addWidget(self.key)
        top = QWidget()
        tl = QHBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.addLayout(plots, 3)
        tl.addWidget(self.result, 1)
        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(self.table)
        split.setSizes([560, 200])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

    def clear(self):
        self.points = []
        self.redraw()

    def add_point(self, p):
        self.points.append(p)
        self.redraw()

    def set_ref(self, ref):
        self.ref = ref
        self.redraw()

    @staticmethod
    def split(points):
        idle = next((p for p in points if p["kind"] == "idle"), None)
        return idle, [p for p in points if p["kind"] == "step"]

    def redraw(self):
        self.b_plot.clear()
        self.r_plot.clear()
        k = ba.ripple_k(self.rectifier)
        for pts, col, style, width in ((self.ref, "#999", Qt.DashLine, 1.0),
                                       (self.points, CH_COLORS[0], Qt.SolidLine, 1.5)):
            if not pts:
                continue
            idle, steps = self.split(pts)
            if idle is not None:
                self.b_plot.addItem(pg.InfiniteLine(pos=idle["b_plus"], angle=0,
                                                    pen=pg.mkPen(col, style=Qt.DotLine)))
            if steps:
                ps = [p["p_w"] for p in steps]
                pen = pg.mkPen(col, width=width, style=style)
                self.b_plot.plot(ps, [p["b_plus"] for p in steps], pen=pen, symbol="o",
                                 symbolBrush=col, symbolPen=col, symbolSize=6)
                rp = [(p["p_w"], p["lines"].get(k, 0.0)) for p in steps
                      if p["lines"].get(k, 0.0) > 0]
                if rp:
                    self.r_plot.plot([q[0] for q in rp], [q[1] for q in rp], pen=pen,
                                     symbol="o", symbolBrush=col, symbolPen=col, symbolSize=6)
                if idle is not None and idle["lines"].get(k, 0.0) > 0:
                    self.r_plot.addItem(pg.InfiniteLine(
                        pos=math.log10(idle["lines"][k]), angle=0,
                        pen=pg.mkPen(col, style=Qt.DotLine)))
        keys = [f"<span style='color:{CH_COLORS[0]}'>● B+ and its ripple at "
                f"{'2 × ' if k == 2 else ''}mains</span>", "····· with no signal"]
        if self.ref:
            keys.append("<span style='color:#666666'>- - reference</span>")
        self.key.setText(" &nbsp; ".join(keys))
        self._fill_table()
        self.result.setText(sag_html(self.points, self.ref, self.rectifier))

    def _fill_table(self):
        idle, steps = self.split(self.points)
        k = ba.ripple_k(self.rectifier)
        self.table.setHorizontalHeaderLabels(
            SAG_COLS[:-2] + (["Ripple at 2×mains", "At mains"] if k == 2
                             else ["Ripple at mains", "At 2×mains"]))
        rows = ([idle] if idle else []) + steps
        self.table.setRowCount(len(rows))
        b0 = idle["b_plus"] if idle else None
        for r, p in enumerate(rows):
            sag = ba.sag_pct(b0, p["b_plus"]) if b0 else None
            vals = ["no signal" if p["kind"] == "idle" else fmt_w(p["p_w"]),
                    "" if p["kind"] == "idle" else f"{p['v_rms']:.3g} V",
                    "" if p.get("thd_pct") is None else f"{p['thd_pct']:.2f} %",
                    "" if p["thdn_pct"] is None else f"{p['thdn_pct']:.2f} %",
                    fmt_dc(p["b_plus"]), "" if sag is None else f"{sag:.1f} %",
                    fmt_v(p["lines"].get(k, 0.0)) if p["present"].get(k) else "–",
                    fmt_v(p["lines"].get(3 - k, 0.0)) if p["present"].get(3 - k) else "–"]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if col == 2 and p.get("clipped"):
                    it.setForeground(QColor(ba.LEVEL_COLORS["bad"]))
                self.table.setItem(r, col, it)


def sag_html(points, ref=None, rectifier=ba.FULL):
    idle, steps = SagPage.split(points or [])
    if idle is None:
        return "Start the measurement: the result appears here."
    s = ba.sag_summary(steps, idle, rectifier)
    lines = [f"<b>B+ with no signal</b>: {fmt_dc(s['b_idle'])}"
             + (" (simulated)" if idle.get("simulated") else "")]        # review BP11-3
    if s["ripple_idle"]:
        lines.append(f"ripple {fmt_v(s['ripple_idle'])} rms")
    if s["sag_pct"] is not None:
        lines.append(f"<b>At {fmt_w(s['p_last'])}</b>: {fmt_dc(s['b_last'])}")
        lines.append(f"<b>Sag {s['sag_v']:.1f} V = "
                     + _level_html(s["level"], f"{s['sag_pct']:.1f} %") + "</b>")
        lines.append(_level_html(s["level"], s["text"]))
        if s["ripple_last"]:
            lines.append(f"ripple {fmt_v(s['ripple_last'])} rms at {fmt_w(s['p_last'])}")
        if s["p_clip"] is not None:
            lines.append(("clipping (THD over the limit)" if steps[-1].get("compressed", True)
                          else "THD over the limit") + f" at {fmt_w(s['p_clip'])}")
    if ref:
        ri, rs = SagPage.split(ref)
        r = ba.sag_summary(rs, ri, rectifier)
        if r["sag_pct"] is not None:
            # a reference from Simulate compared with an HS3 run says so (review BP11-3)
            sim = " (simulated)" if ri is not None and ri.get("simulated") else ""
            lines.append(f"<span style='color:#666666'>reference{sim}: {fmt_dc(r['b_idle'])} → "
                         f"{fmt_dc(r['b_last'])} at {fmt_w(r['p_last'])}, sag "
                         f"{r['sag_pct']:.1f} %</span>")
    return "<br>".join(lines)


# --------------------------------------------------------------------------- #
# Sag: the mode of the THD vs power tab
# --------------------------------------------------------------------------- #
SAG_WIRING = ("<b>Wiring</b>: amplifier off and the capacitors discharged: <b>B+ is "
              "lethal</b>. Generator to both amplifier inputs (T-piece); both outputs on "
              "their loads; CH1 on one output; CH2 through a <b>1:10 probe</b> "
              f"({PROBE_BOX}: CH2 probe / divider 10) on B+ (the reservoir, or after the "
              "choke), probe ground on the chassis. Then switch on and let it warm up.")


class SagMode(QObject):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.page = SagPage()
        self.last = None
        self.ref = None
        self._run = 0
        tab.sag_freq = QLineEdit("1k")
        tab.sag_freq.setToolTip("Tone frequency (Hz), 400 Hz … 5 kHz.")
        tab.sag_steps = QSpinBox()
        tab.sag_steps.setRange(3, 30)
        tab.sag_steps.setValue(10)
        tab.sag_steps.setToolTip("Levels from a hundredth of Max. output power up to it "
                                 "(log spaced), or until the THD limit.")
        tab.sag_settle = QDoubleSpinBox()
        tab.sag_settle.setRange(0.5, 20.0)
        tab.sag_settle.setDecimals(1)
        tab.sag_settle.setValue(3.0)
        tab.sag_settle.setSuffix(" s")
        tab.sag_settle.setToolTip("Each level is held this long before B+ is read: the supply "
                                  "settles in about a second\n(longer with a large reservoir "
                                  "or a choke-input filter).")
        tab.sag_rectifier = QComboBox()
        tab.sag_rectifier.addItems(ba.RECTIFIERS)
        tab.sag_rectifier.setToolTip("The ripple is read at 2 × mains (full-wave) or at mains "
                                     "(half-wave).")
        tab.sag_rectifier.currentIndexChanged.connect(self._rectifier_changed)
        tab.sag_ref_btn = QPushButton("Store as reference")
        tab.sag_ref_btn.setToolTip("Keep this result (dashed, grey) to compare, e.g. before a "
                                   "rectifier swap.")
        tab.sag_ref_btn.setEnabled(False)
        tab.sag_ref_btn.clicked.connect(self._store_ref)
        tab.sag_clear_ref_btn = QPushButton("Clear reference")
        tab.sag_clear_ref_btn.setEnabled(False)
        tab.sag_clear_ref_btn.clicked.connect(self._clear_ref)
        form = QFormLayout()
        form.addRow("Frequency", tab.sag_freq)
        form.addRow("Levels", tab.sag_steps)
        form.addRow("Hold per level", tab.sag_settle)
        form.addRow("Rectifier", tab.sag_rectifier)
        row = QHBoxLayout()
        row.addWidget(tab.sag_ref_btn)
        row.addWidget(tab.sag_clear_ref_btn)
        form.addRow(row)
        self.box = QGroupBox("B+ sag")
        self.box.setLayout(form)
        self.controls = (tab.sag_freq, tab.sag_steps, tab.sag_settle, tab.sag_rectifier)

    def _rectifier_changed(self, *_):
        self.page.rectifier = self.tab.sag_rectifier.currentIndex()
        self.page.redraw()

    def is_worker(self, w):
        return isinstance(w, SagWorker)

    def start(self):
        tab = self.tab
        try:
            f = parse_freq(tab.sag_freq.text())
            if not SAG_F_RANGE[0] <= f <= SAG_F_RANGE[1]:
                raise ValueError("The tone must lie between 400 Hz and 5 kHz (above the ripple "
                                 "lines that are read).")
        except ValueError as e:
            QMessageBox.warning(tab, "Invalid settings", str(e))
            return
        simulate = tab.simulate.isChecked()
        if not simulate and probe_factors()[1] < MIN_PROBE:
            msg = (f"CH2's probe factor is {probe_factors()[1]:g}. B+ needs a 1:10 probe on "
                   f"CH2 ({PROBE_BOX}: CH2 probe / divider 10): the HS3's input takes ±200 V "
                   "at most.")
            tab.status.setText(msg)
            QMessageBox.warning(tab, "1:10 probe needed", msg)
            return
        load, max_p, max_thd, gen_lim = tab._limits()
        s = getattr(tab, "setup", None)
        self._run += 1
        cfg = SimpleNamespace(run=self._run, f=f, steps=tab.sag_steps.value(),
                              settle=tab.sag_settle.value(), load=load, max_power=max_p,
                              max_thd=max_thd, gen_limit=gen_lim, simulate=simulate,
                              mains=s.mains_hz() if s is not None else 50.0,
                              open_timeout=getattr(tab, "open_timeout", 15.0))
        if not simulate and tab.busy is not None:
            if not tab.busy.try_acquire(tab.OWNER):
                msg = f"The HS3 is in use by the {tab.busy.owner}. Stop it there first."
                tab.status.setText(msg)
                QMessageBox.warning(tab, "Instrument busy", msg)
                return
            tab._holding = True
        self.cfg = cfg
        self.last = None
        self.page.rectifier = tab.sag_rectifier.currentIndex()
        self.page.clear()
        tab.export_btn.setEnabled(False)
        tab.sag_ref_btn.setEnabled(False)
        tab.acq_label.setText(f"16 bit · {FS_SAG / 1e3:.4g} kSa/s · {N_SAG} pts "
                              f"({N_SAG / FS_SAG:.3g} s) · CH1 output, CH2 B+ (DC)")
        tab.worker = SagWorker(cfg)
        tab.worker.point.connect(self._on_point)
        tab.worker.status.connect(tab.status.setText)
        tab.worker.failed.connect(tab._on_failed)
        tab.worker.finished.connect(tab._on_finished)
        tab._set_running(True)
        tab.worker.start()

    def _on_point(self, p):
        if p.get("run") != self._run:
            return
        self.page.add_point(p)
        self.last = list(self.page.points)

    def set_running(self, running):
        for w in self.controls:
            w.setEnabled(not running)
        self.tab.sag_ref_btn.setEnabled(not running and bool(self.last))

    def has_result(self):
        return bool(self.last) and any(p["kind"] == "step" for p in self.last)

    def _store_ref(self):
        if self.last:
            self.ref = list(self.last)
            self.page.set_ref(self.ref)
            self.tab.sag_clear_ref_btn.setEnabled(True)

    def _clear_ref(self):
        self.ref = None
        self.page.set_ref(None)
        self.tab.sag_clear_ref_btn.setEnabled(False)

    def export_csv(self):
        if not self.last:
            return
        import settings_store
        tab = self.tab
        path, _ = QFileDialog.getSaveFileName(
            tab, "Export B+ sag",
            os.path.join(settings_store.default_folder(), "bplus_sag.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            write_sag_csv(path, self.last, getattr(self, "cfg", None),
                          getattr(tab, "setup", None), self.page.rectifier)
        except OSError as e:
            QMessageBox.warning(tab, "Export failed", f"Could not write {path}:\n{e}")
            return
        theme.saved_status(tab.status, path)


SAG_CSV_HEADER = ["kind", "power_W", "out_Vrms", "gen_Vpk", "thdn_pct", "b_plus_V", "sag_pct",
                  "ripple_fr_Vrms", "line_1x_Vrms", "line_2x_Vrms", "clipped",
                  "generator_limit", "thd_pct"]


def write_sag_csv(path, points, cfg=None, setup=None, rectifier=ba.FULL):
    idle, steps = SagPage.split(points)
    s = ba.sag_summary(steps, idle, rectifier)
    k = ba.ripple_k(rectifier)
    b0 = idle["b_plus"] if idle else None
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(dut_rows(setup))
        head = ["# B+ sag", time.strftime("%Y-%m-%d %H:%M:%S"),
                "rectifier", ba.RECTIFIERS[rectifier]]
        if cfg is not None:
            head += ["tone", fmt_freq(cfg.f), "hold (s)", cfg.settle, "load (ohm)", cfg.load]
            if cfg.simulate:
                head.append("simulated")
        w.writerow(head)
        w.writerow(["sag (V)", "" if s["sag_v"] is None else s["sag_v"], "sag (%)",
                    "" if s["sag_pct"] is None else s["sag_pct"], "verdict", s["level"] or "",
                    s["text"]])
        w.writerow([])
        w.writerow(SAG_CSV_HEADER)
        for p in ([idle] if idle else []) + steps:
            sag = ba.sag_pct(b0, p["b_plus"]) if b0 else ""
            w.writerow([p["kind"], p["p_w"], p["v_rms"], p["vin"],
                        "" if p["thdn_pct"] is None else p["thdn_pct"], p["b_plus"], sag,
                        p["lines"].get(k, 0.0), p["lines"].get(1, 0.0),
                        p["lines"].get(2, 0.0), "yes" if p.get("clipped") else "no",
                        "yes" if p.get("capped") else "no",
                        "" if p.get("thd_pct") is None else p["thd_pct"]])
