"""
Reference traces for the Bode tab: 4 slots that each hold a stored gain/phase
curve, drawn dashed in their own colour on the gain and phase plots.

Per slot: colour swatch (click to change), show/hide checkbox, Store (copy the
current measurement), and a menu with Load CSV…, Export CSV… and Clear.
"""

import csv
import os
import time

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QFileDialog, QFrame, QHBoxLayout, QMenu,
    QMessageBox, QPushButton, QToolButton, QWidget,
)

DEFAULT_COLORS = ["#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]   # green, orange, purple, brown
N_SLOTS = 4

# column names accepted when loading a CSV (first match wins, case-insensitive)
_FREQ_COLS = ("freq_hz", "frequency_hz", "frequency", "freq", "f")
_GAIN_COLS = ("gain_db", "gain", "magnitude_db", "mag_db", "db")
_PHASE_COLS = ("phase_deg", "phase", "phase_degrees", "deg")


def load_bode_csv(path):
    """Read a Bode CSV. Uses named columns (freq/gain/phase) when present,
    otherwise the first three numeric columns. Returns a list of dicts."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(fh, dialect))
    rows = [r for r in rows if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError("File is empty.")

    def is_num(s):
        try:
            float(s)
            return True
        except ValueError:
            return False

    header = None if all(is_num(c) for c in rows[0]) else [c.strip().lower() for c in rows[0]]
    data = rows[1:] if header else rows

    def pick(names, fallback):
        if header:
            for n in names:
                if n in header:
                    return header.index(n)
            for i, h in enumerate(header):           # e.g. "Frequency (Hz)"
                if any(h.startswith(n) for n in names):
                    return i
        return fallback

    fi, gi, pi = pick(_FREQ_COLS, 0), pick(_GAIN_COLS, 1), pick(_PHASE_COLS, 2)
    # a stereo measurement of this program also has CH2 columns
    g2 = header.index("gain2_db") if header and "gain2_db" in header else None
    p2 = header.index("phase2_deg") if header and "phase2_deg" in header else None
    out = []
    for r in data:
        try:
            d = {"freq_hz": float(r[fi]), "gain_db": float(r[gi]), "phase_deg": float(r[pi])}
            if g2 is not None and p2 is not None:
                d["gain2_db"], d["phase2_deg"] = float(r[g2]), float(r[p2])
            out.append(d)
        except (ValueError, IndexError):
            continue                                  # skip malformed lines
    if not out:
        raise ValueError("No numeric frequency / gain / phase rows found.")
    out.sort(key=lambda d: d["freq_hz"])
    return out


def save_bode_csv(points, path):
    keys = list(points[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(points)


class RefSlot(QFrame):
    def __init__(self, index, gain_plot, phase_plot, get_current, parent=None):
        super().__init__(parent)
        self.index = index
        self.get_current = get_current
        self.points = []
        self.name = f"Ref {index + 1}"
        self.color = QColor(DEFAULT_COLORS[index])
        self.suppressed = False                 # hidden while the plot shows another view

        # gain_plot / phase_plot: a plot, or (plot, view box of the right axis). The second
        # holds the CH2 trace of a stereo measurement (gain2_db / phase2_deg), dotted.
        self.curves = []                        # (curve, key, dotted)
        for targets, keys in ((gain_plot, ("gain_db", "gain2_db")),
                              (phase_plot, ("phase_deg", "phase2_deg"))):
            targets = targets if isinstance(targets, (list, tuple)) else [targets]
            for k, plot in enumerate(targets):
                curve = pg.PlotDataItem()
                curve.setZValue(-10 + index)    # behind the live measurement
                if isinstance(plot, pg.ViewBox):
                    curve.setLogMode(True, False)   # not log-scaled by a PlotItem
                plot.addItem(curve)
                self.curves.append((curve, keys[k], k > 0))

        self.setFrameShape(QFrame.StyledPanel)
        self.swatch = QPushButton()
        self.swatch.setFixedSize(22, 22)
        self.swatch.setToolTip("Change colour")
        self.swatch.clicked.connect(self.pick_color)

        self.show_box = QCheckBox(self.name)
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(self._apply_visibility)

        self.store_btn = QPushButton("Store")
        self.store_btn.setToolTip("Copy the current measurement into this slot")
        self.store_btn.clicked.connect(self.store_current)

        self.menu_btn = QToolButton()
        self.menu_btn.setText("⋯")
        self.menu_btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self)
        self.act_load = QAction("Load CSV…", self, triggered=self.load_csv)
        self.act_export = QAction("Export CSV…", self, triggered=self.export_csv)
        self.act_clear = QAction("Clear", self, triggered=self.clear)
        for a in (self.act_load, self.act_export, self.act_clear):
            menu.addAction(a)
        self.menu_btn.setMenu(menu)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.addWidget(self.swatch)
        lay.addWidget(self.show_box, 1)
        lay.addWidget(self.store_btn)
        lay.addWidget(self.menu_btn)
        self._refresh()

    # ---- data ----
    def set_points(self, points, name):
        self.points = [dict(p) for p in points]
        self.name = name
        self.show_box.setChecked(True)
        self._refresh()

    def store_current(self):
        cur = self.get_current()
        if not cur:
            QMessageBox.information(self, "Nothing to store",
                                    "Run a sweep first, then store it as a reference.")
            return
        if self.points and QMessageBox.question(
                self, "Overwrite reference?",
                f"Slot {self.index + 1} already holds '{self.name}'. Replace it?") \
                != QMessageBox.Yes:
            return
        self.set_points(cur, f"Ref {self.index + 1} · {time.strftime('%H:%M:%S')}")

    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, f"Load reference {self.index + 1}",
                                              "", "CSV (*.csv *.txt);;All files (*)")
        if not path:
            return
        try:
            pts = load_bode_csv(path)
        except Exception as e:
            QMessageBox.warning(self, "Can't load file", f"{os.path.basename(path)}:\n{e}")
            return
        self.set_points(pts, f"Ref {self.index + 1} · {os.path.splitext(os.path.basename(path))[0]}")
        for curve, _, _ in self.curves:
            if curve.getViewBox() is not None:
                curve.getViewBox().enableAutoRange()

    def export_csv(self):
        if not self.points:
            return
        path, _ = QFileDialog.getSaveFileName(self, f"Export reference {self.index + 1}",
                                              f"reference_{self.index + 1}.csv", "CSV (*.csv)")
        if path:
            save_bode_csv(self.points, path)

    def clear(self):
        self.points = []
        self.name = f"Ref {self.index + 1}"
        self._refresh()

    def pick_color(self):
        c = QColorDialog.getColor(self.color, self, f"Colour for reference {self.index + 1}")
        if c.isValid():
            self.color = c
            self._refresh()

    # ---- display ----
    def _refresh(self):
        has = bool(self.points)
        for curve, key, dotted in self.curves:
            pts = [p for p in self.points if p.get(key) is not None]
            pen = pg.mkPen(self.color, width=2, style=Qt.DotLine if dotted else Qt.DashLine)
            curve.setData([p["freq_hz"] for p in pts], [p[key] for p in pts], pen=pen)
        self.swatch.setStyleSheet(
            f"background-color: {self.color.name()}; border: 1px solid #555; border-radius: 3px;")
        self.show_box.setText(self.name if has else f"Ref {self.index + 1} (empty)")
        self.show_box.setEnabled(has)
        self.show_box.setToolTip(f"{len(self.points)} points" if has else "Empty slot")
        self.act_export.setEnabled(has)
        self.act_clear.setEnabled(has)
        self._apply_visibility()

    def _apply_visibility(self):
        vis = bool(self.points) and self.show_box.isChecked() and not self.suppressed
        for curve, _, _ in self.curves:
            curve.setVisible(vis)


class RefPanel(QWidget):
    """Row of N_SLOTS reference slots, meant to sit above the Bode plots."""

    def __init__(self, gain_plot, phase_plot, get_current, parent=None):
        super().__init__(parent)
        self.slots = [RefSlot(i, gain_plot, phase_plot, get_current) for i in range(N_SLOTS)]
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for s in self.slots:
            lay.addWidget(s, 1)

    def set_suppressed(self, flag):
        """Hide all reference curves (e.g. in a normalised or difference view, where
        absolute reference traces would not line up); the slots keep their state."""
        for s in self.slots:
            s.suppressed = bool(flag)
            s._apply_visibility()
