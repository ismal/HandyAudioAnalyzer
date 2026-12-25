"""Measuring cursors for the plots: pairs of lines and the difference between them.

A Y-cursor is two horizontal lines on one channel's axis, the X-cursor two vertical lines
on the horizontal axis. They are placed with click, move, click (or press, drag, release);
afterwards both lines can be dragged, and a new click starts again. A CursorSet holds the
buttons and the mouse handling for one or more plots (the Oscilloscope's one plot, the
Bode tab's gain and phase plots)."""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QLabel, QPushButton, QStylePainter

from si_units import fmt_freq, fmt_time

CH_COLORS = ("#1f77b4", "#d62728")
X_CURSOR_COLOR = "#202020"      # dark grey on the light plot, white in the dark theme (DARK_MAP)


def _themed(c):
    """Colour as the active theme shows it (for setters the theme does not hook)."""
    try:
        import theme
        return theme.map_color(c)
    except Exception:
        return c


def fmt_volt(v, signed=True):
    """1.234 V, or -12.3 mV below 1 V."""
    sign = "+" if signed else ""
    if abs(v) < 1:
        return f"{v * 1e3:{sign}.1f} mV"
    return f"{v:{sign}.3f} V"


def fmt_db(v):
    return f"{v:+.2f} dB"


def fmt_deg(v):
    return f"{v:+.1f}°"


def fmt_pct(v):
    return f"{v:+.1f} %"


def fmt_dbv(v):
    return f"{v:+.1f} dBV"


class CursorViewBox(pg.ViewBox):
    """A plain view box that lets a CursorSet take a left drag in the plot (drag_hook
    returns True); otherwise it pans and zooms as usual."""

    drag_hook = None

    def mouseDragEvent(self, ev, axis=None):
        if (axis is None and self.drag_hook is not None and ev.button() == Qt.LeftButton
                and self.drag_hook(ev)):
            ev.accept()
            return
        super().mouseDragEvent(ev, axis)


def fmt_dt(t):
    return "0 s" if t == 0 else fmt_time(t)


class YCursor:
    """Two horizontal lines on one channel's axis and the difference between them. Its
    values are in that axis' units (fmt formats them: V at the probe tip by default).

    The lines are dotted in the channel's colour; a vertical arrow joins them, with the
    difference next to it (CH1 near the left edge, CH2 near the right one, so the two never
    meet)."""

    ARROW_X = (0.14, 0.86)                 # arrow position, fraction of the horizontal axis
    ANGLE = 0                              # horizontal lines

    def __init__(self, ch, vb, on_change, fmt=fmt_volt, delta="ΔV", prefix=None, color=None):
        self.ch, self.vb, self.on_change = ch, vb, on_change
        self.fmt, self.delta_name = fmt, delta
        self.prefix = prefix or f"CH{ch + 1}"
        self.color = color or CH_COLORS[ch]
        self.state = 0                    # 0 no lines, 1 second line follows the mouse, 2 fixed
        col = self._color()
        self.lines = []
        for k in range(2):
            ln = pg.InfiniteLine(angle=self.ANGLE, movable=True,
                                 pen=pg.mkPen(col, width=1.5, style=Qt.DotLine),
                                 hoverPen=pg.mkPen(col, width=3, style=Qt.DotLine))
            ln.setZValue(20)
            ln.label = pg.InfLineLabel(ln, "", color=col, **self._label_opts())
            ln.setToolTip(f"{self._name()} (drag to move)")
            ln.sigPositionChanged.connect(self._changed)
            self.lines.append(ln)
        # the arrow: a shaft with a small triangle at each end (theme-coloured like any
        # curve), and the difference next to it
        self.arrow = pg.PlotDataItem([], [], pen=pg.mkPen(col, width=1.2), symbol=["t1", "t"],
                                     symbolSize=9, symbolPen=pg.mkPen(col), symbolBrush=col)
        self.arrow.setZValue(21)
        self.delta = pg.TextItem("", color=col, anchor=self._delta_anchor())
        self.delta.setZValue(22)
        f = self.delta.textItem.font()
        f.setBold(True)
        self.delta.setFont(f)
        self.extras = [self.arrow, self.delta]
        vb.sigRangeChanged.connect(self._place_arrow)

    # what differs between the Y- and the X-cursor
    def _color(self):
        return self.color

    def _name(self):
        return f"{self.prefix} Y-cursor"

    def _label_opts(self):
        left = self.ch == 0
        return dict(position=0.04 if left else 0.96,
                    anchors=[(0, 1), (0, 1)] if left else [(1, 1), (1, 1)])

    def _delta_anchor(self):
        return (0, 0.5) if self.ch == 0 else (1, 0.5)

    def _texts(self, a, b):
        f, p = self.fmt, self.prefix
        return f"{p} Y1 {f(a)}", f"{p} Y2 {f(b)}", f" {self.delta_name} {f(b - a)} "

    def readout(self, v=None):
        """One line for the label below the plot (rich text), '' without lines; v: other
        values than the lines' own (to see how wide the line can get)."""
        v = self.values() if v is None else v
        if v is None:
            return ""
        a, b = v
        f = self.fmt
        col = self.color          # the label maps it to the theme, also on a switch
        return (f"<b style='color:{col}'>{self.prefix}</b> Y1 {f(a)} · "
                f"Y2 {f(b)} · <b>{self.delta_name} {f(b - a)}</b>")

    def set_vb(self, vb):
        """Move the (unplaced) pair to another view box, e.g. CH2 on its own axis or not."""
        if vb is self.vb:
            return
        self.clear(quiet=True)
        self.vb.sigRangeChanged.disconnect(self._place_arrow)
        self.vb = vb
        vb.sigRangeChanged.connect(self._place_arrow)

    def _style(self):
        """Pens and colours through the theme hooks, so a pair placed after a theme switch
        (its items were not in a plot then, so nothing restyled them) has the current one."""
        col = self._color()
        for ln in self.lines:
            ln.setPen(pg.mkPen(col, width=1.5, style=Qt.DotLine))
            ln.setHoverPen(pg.mkPen(col, width=3, style=Qt.DotLine))
            ln.label.setColor(col)
        self.arrow.setPen(pg.mkPen(col, width=1.2))
        self.arrow.setSymbolPen(pg.mkPen(col))
        self.arrow.setSymbolBrush(col)
        self.delta.setColor(col)

    def values(self):
        """(first, second) line position on the axis, None without lines."""
        if self.state == 0:
            return None
        return self.lines[0].value(), self.lines[1].value()

    def begin(self, y):
        """First line at y; the second follows the mouse until fix()."""
        self._style()
        for it in self.lines + self.extras:
            if it.scene() is None:
                self.vb.addItem(it, ignoreBounds=True)
        for ln in self.lines:
            ln.setValue(y)
        self.state = 1
        self._changed()

    def follow(self, y):
        if self.state == 1:
            self.lines[1].setValue(y)

    def fix(self):
        if self.state == 1:
            self.state = 2
            self._changed()

    def clear(self, quiet=False):
        for it in self.lines + self.extras:
            if it.scene() is not None:
                self.vb.removeItem(it)
        self.state = 0
        if not quiet:
            self._changed()

    def _changed(self, *_):
        if self.state:
            t1, t2, td = self._texts(*self.values())
            self.lines[0].label.setFormat(t1)
            self.lines[1].label.setFormat(t2)
            self.delta.setText(td)
            self._place_arrow()
        self.on_change()

    def _place_arrow(self, *_):
        """Shaft from Y1 to Y2 at a fixed place on the horizontal axis (it follows a pan or
        zoom), a triangle pointing outwards at each end, the difference beside the middle."""
        if not self.state:
            return
        y1, y2 = self.values()
        (x0, x1), _ = self.vb.viewRange()
        x = x0 + self.ARROW_X[self.ch] * (x1 - x0)
        lo, hi = min(y1, y2), max(y1, y2)
        self.arrow.setData([x, x], [hi, lo], symbol=["t1", "t"])   # up at the top, down below
        self.delta.setPos(x, 0.5 * (y1 + y2))


class XCursor(YCursor):
    """Two vertical lines on the time axis: T1, T2, Δt and 1/Δt (the frequency of a period
    between them). Same use as the Y-cursors; white (dark grey in the light theme)."""

    ANGLE = 90
    ARROW_Y = 0.88                          # arrow height, fraction of the vertical axis

    def __init__(self, vb, on_change):
        super().__init__(2, vb, on_change, prefix="X", color=X_CURSOR_COLOR)

    def _name(self):
        return "X-cursor"

    def _label_opts(self):
        return dict(position=0.97, anchors=[(0, 0), (0, 0)])     # right of the line, top

    def _delta_anchor(self):
        return (0.5, 1)                                          # above the arrow

    def _texts(self, a, b):
        dt = b - a
        f = f" · 1/Δt {fmt_freq(1 / abs(dt))}" if dt else ""
        return f"T1 {fmt_dt(a)}", f"T2 {fmt_dt(b)}", f" Δt {fmt_dt(dt)}{f} "

    def readout(self, v=None):
        v = self.values() if v is None else v
        if v is None:
            return ""
        a, b = v
        dt = b - a
        f = f" · 1/Δt {fmt_freq(1 / abs(dt))}" if dt else ""
        return f"<b>X</b> T1 {fmt_dt(a)} · T2 {fmt_dt(b)} · <b>Δt {fmt_dt(dt)}</b>{f}"

    def _place_arrow(self, *_):
        if not self.state:
            return
        a, b = self.values()
        _, (y0, y1) = self.vb.viewRange()
        y = y0 + self.ARROW_Y * (y1 - y0)
        lo, hi = min(a, b), max(a, b)
        self.arrow.setData([lo, hi], [y, y], symbol=["t3", "t2"])   # left and right
        self.delta.setPos(0.5 * (a + b), y)


def fmt_ratio(r):
    """Frequency ratio f2/f1 with octaves: '×2.000 (+1.00 oct)'."""
    if not np.isfinite(r) or r <= 0:
        return "–"
    return f"×{r:.4g} ({np.log2(r):+.2f} oct)"


class FreqXCursor(XCursor):
    """The X-cursor on a log frequency axis (view x = log10 f): f1, f2 and f2/f1, also in
    octaves."""

    def _name(self):
        return "X-cursor"

    def _texts(self, a, b):
        f1, f2 = 10 ** a, 10 ** b
        return f"f1 {fmt_freq(f1)}", f"f2 {fmt_freq(f2)}", f" f2/f1 {fmt_ratio(f2 / f1)} "

    def readout(self, v=None):
        v = self.values() if v is None else v
        if v is None:
            return ""
        f1, f2 = 10 ** v[0], 10 ** v[1]
        return (f"<b>X</b> f1 {fmt_freq(f1)} · f2 {fmt_freq(f2)} · "
                f"<b>f2/f1 {fmt_ratio(f2 / f1)}</b>")


class SpectrumXCursor(XCursor):
    """The X-cursor on the FFT's frequency axis, linear or log (then view x = log10 f):
    f1, f2, Δf = f2 − f1 (e.g. the spacing of mains sidebands) and f2/f1."""

    def __init__(self, vb, on_change, log=False):
        self.log = log
        super().__init__(vb, on_change)

    def _hz(self, v):
        return 10 ** v if self.log else v

    def set_log(self, on):
        """The axis switched between linear and log: the lines keep their frequencies."""
        if on == self.log:
            return
        if not self.state:
            self.log = on
            return
        # convert both lines with their signals blocked: converting one at a time ran
        # _texts() with one log and one linear value (10 ** 1000 -> OverflowError)
        vals = [np.log10(max(ln.value(), 0.1)) if on else 10 ** ln.value()
                for ln in self.lines]
        blocked = [ln.signalsBlocked() for ln in self.lines]
        for ln in self.lines:
            ln.blockSignals(True)
        try:
            for ln, v in zip(self.lines, vals):
                ln.setValue(v)
        finally:
            for ln, was in zip(self.lines, blocked):
                ln.blockSignals(was)
        self.log = on
        self._changed()

    def _texts(self, a, b):
        f1, f2 = self._hz(a), self._hz(b)
        return f"f1 {fmt_freq(f1)}", f"f2 {fmt_freq(f2)}", f" Δf {fmt_df(f2 - f1)} "

    def readout(self):
        v = self.values()
        if v is None:
            return ""
        f1, f2 = self._hz(v[0]), self._hz(v[1])
        ratio = f" · f2/f1 {fmt_ratio(f2 / f1)}" if f1 > 0 else ""
        return (f"<b>X</b> f1 {fmt_freq(f1)} · f2 {fmt_freq(f2)} · "
                f"<b>Δf {fmt_df(f2 - f1)}</b>{ratio}")


def fmt_df(d):
    """A signed frequency difference."""
    return ("−" if d < 0 else "+") + fmt_freq(abs(d)) if d else "0 Hz"


class ElidedLabel(QLabel):
    """A one-line plain-text label that ends in "…" where it is too narrow for its text;
    text() keeps the whole of it."""

    def paintEvent(self, ev):
        r = self.contentsRect()
        full = self.text()
        shown = self.fontMetrics().elidedText(full, Qt.ElideRight, r.width())
        if shown == full:
            return super().paintEvent(ev)
        painter = QStylePainter(self)
        painter.drawItemText(r, int(self.alignment()), self.palette(), self.isEnabled(), shown,
                             self.foregroundRole())


CLICK_HINT = " <span style='color:#666666'>(click to fix)</span>"    # after a pair not yet fixed


def info_label(lines=2, size=13, cls=QLabel):
    """The readout below a plot: rich text, wrapped, and of a fixed height, so that the plot
    above does not shrink while a pair is placed (the text grows with the first click)."""
    lb = cls("&nbsp;")
    lb.setTextFormat(Qt.RichText)
    lb.setStyleSheet(f"font-family: Consolas, monospace; font-size: {size}px;")
    lb.setWordWrap(True)
    lb.setAlignment(Qt.AlignLeft | Qt.AlignTop)
    lb.setFixedHeight(lines * lb.fontMetrics().lineSpacing() + 6)
    return lb


class _Kind:
    """One cursor button: its cursors (one per plot), linked = the same lines in every plot
    (the X-cursor on plots with a shared horizontal axis), vb_for(plot) = the view box its
    pair goes in when that can change (CH2 on its own axis or on the main one)."""

    def __init__(self, button, cursors, linked, vb_for):
        self.button, self.cursors, self.linked, self.vb_for = button, cursors, linked, vb_for


class CursorSet:
    """Buttons and mouse handling for the cursors of one or more plots.

    plots: [(PlotWidget, main view box)], the main view boxes with a drag_hook (as
    scope_tab._TimeOnlyAreaViewBox). on_text(html) gets the readout of every placed pair.
    extra_lines() gives other draggable lines (e.g. trigger levels): a click on one of
    them is for dragging it and places no cursor."""

    def __init__(self, plots, on_text, extra_lines=None, sep="&nbsp;" * 4):
        self.plots = plots
        self.on_text = on_text
        self.sep = sep                    # between the pairs' readouts ("<br>": one per line)
        self.extra_lines = extra_lines or (lambda: [])
        self.kinds = []
        self._order = []                       # kinds switched on, last = armed
        self._syncing = False
        for pi, (pw, vb) in enumerate(plots):
            vb.drag_hook = lambda ev, pi=pi: self.drag(pi, ev)
            pw.scene().sigMouseClicked.connect(lambda ev, pi=pi: self.click(pi, ev))
            pw.scene().sigMouseMoved.connect(lambda pos, pi=pi: self.move(pi, pos))

    @property
    def armed(self):
        return self._order[-1] if self._order else None

    @property
    def buttons(self):
        return [k.button for k in self.kinds]

    def add(self, label, tip, cursors, linked=False, vb_for=None):
        """A checkable button for these cursors (one per plot); returns the button."""
        import theme
        b = QPushButton(label)
        b.setCheckable(True)
        theme.set_role(b, "toggle")                 # accent colour while on
        b.setToolTip(tip)
        i = len(self.kinds)
        self.kinds.append(_Kind(b, cursors, linked, vb_for))
        for c in cursors:
            c.on_change = self.refresh
        if linked:                                  # dragging a line moves it in every plot
            for c in cursors:
                for j, ln in enumerate(c.lines):
                    ln.sigPositionChanged.connect(
                        lambda ln, i=i, j=j: self._sync(i, j, ln))
        b.toggled.connect(lambda on, i=i: self.toggled(i, on))
        return b

    def all_cursors(self):
        return [c for k in self.kinds for c in k.cursors]

    # ---- buttons
    def toggled(self, i, on):
        """Cursor kind i on or off; clicks place the one switched on last."""
        self.clear(i)
        if i in self._order:
            self._order.remove(i)
        if on:
            self._order.append(i)
        shape = Qt.CrossCursor if self.armed is not None else Qt.ArrowCursor
        for pw, _ in self.plots:
            pw.viewport().setCursor(shape)

    def clear(self, i):
        for c in self.kinds[i].cursors:
            c.clear()

    def clear_all(self):
        for i in range(len(self.kinds)):
            self.clear(i)

    # ---- the cursors a click in plot pi acts on
    def _targets(self, pi):
        k = self.kinds[self.armed]
        cur = k.cursors[pi] if len(k.cursors) > 1 else k.cursors[0]
        if k.vb_for is not None and cur.state == 0:
            cur.set_vb(k.vb_for(pi))
        return cur, (k.cursors if k.linked else [cur])

    @staticmethod
    def _pos(cur, scene_pos):
        p = cur.vb.mapSceneToView(scene_pos)
        return p.x() if cur.ANGLE == 90 else p.y()

    def _on_a_line(self, pi, scene_pos, angle, px=4):
        """A click within px pixels of a shown line of this direction (0 horizontal, 90
        vertical) in plot pi: it is for that line. A line across the other way does not
        hide the place (e.g. the trigger line for the X-cursor)."""
        scene = self.plots[pi][0].scene()
        lines = [ln for ln in self.extra_lines() if ln.isVisible()]
        lines += [ln for c in self.all_cursors() if c.state for ln in c.lines]
        for ln in lines:
            vb = ln.getViewBox()
            if vb is None or ln.scene() is not scene or ln.angle != angle:
                continue
            if ln.angle == 90:
                d = vb.mapViewToScene(QPointF(ln.value(), 0)).x() - scene_pos.x()
            else:
                d = vb.mapViewToScene(QPointF(0, ln.value())).y() - scene_pos.y()
            if abs(d) <= px:
                return True
        return False

    # ---- mouse
    def click(self, pi, ev):
        if self.armed is None or ev.button() != Qt.LeftButton:   # a quick 2nd click is a "double"
            return
        if not self.plots[pi][1].sceneBoundingRect().contains(ev.scenePos()):
            return                                   # on an axis or outside the plot
        cur, group = self._targets(pi)
        v = self._pos(cur, ev.scenePos())
        if cur.state == 1:
            for c in group:
                c.follow(v)
                c.fix()
        elif not self._on_a_line(pi, ev.scenePos(), cur.ANGLE):  # it is for dragging it
            for c in group:
                c.begin(v)

    def move(self, pi, pos):
        if self.armed is None:
            return
        cur, group = self._targets(pi)
        if cur.state == 1:
            v = self._pos(cur, pos)
            for c in group:
                c.follow(v)

    def drag(self, pi, ev):
        """Press, drag, release in the plot: the same two lines. False: not ours."""
        if self.armed is None:
            return False
        cur, group = self._targets(pi)
        if ev.isStart():
            v0 = self._pos(cur, ev.buttonDownScenePos())
            for c in group:
                c.begin(v0)
        v = self._pos(cur, ev.scenePos())
        for c in group:
            c.follow(v)
            if ev.isFinish():
                c.fix()
        return True

    def _sync(self, i, j, line):
        if self._syncing:
            return
        self._syncing = True
        try:
            for c in self.kinds[i].cursors:
                if c.state and c.lines[j] is not line:
                    c.lines[j].setValue(line.value())
        finally:
            self._syncing = False

    # ---- readout
    @staticmethod
    def line(c):
        """Cursor c's readout ("" while it has no line), with a hint until it is fixed."""
        line = c.readout()
        if not line:
            return ""
        return line + ("" if c.state == 2 else CLICK_HINT)

    def refresh(self):
        parts = []
        for k in self.kinds:
            for c in (k.cursors[:1] if k.linked else k.cursors):
                line = self.line(c)
                if line:
                    parts.append(line)
        self.on_text(self.sep.join(parts) or "&nbsp;")
