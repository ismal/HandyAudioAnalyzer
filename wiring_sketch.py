"""
Wiring sketches drawn with QPainter in the theme's colours, as the Feedback loop tab's
(loop_tab.WiringSketch): the amplifier's parts in the text colour, the HS3's connections
(generator, CH1, CH2, ground) in the accent colour. They replace box-drawing <pre> text, which
needs a monospace font holding every glyph used ('⏚' is in none on Windows) and still reads
as a sketch rather than a schematic.

GainSketch: the Amplifier tab's gain test (generator to both inputs, each output on its load
to CH1 / CH2). ZoutSketch: the Output impedance tab, by injection (generator through Rs into
the output, input shorted) or with two loads (generator into the input, output on R1 / R2).
"""

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget


class Sketch(QWidget):
    """A fixed-size drawing, centred in its width; subclasses draw in draw()."""

    W, H = 248, 120
    TEXT = ""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setAccessibleName("Wiring sketch")
        self.setAccessibleDescription(self.TEXT)
        self.setToolTip(self.TEXT)

    def sizeHint(self):
        return QSize(self.W, self.H)

    def minimumSizeHint(self):
        return QSize(self.W, self.H)

    # ---- painting helpers (valid inside draw)
    def pen(self, col):
        self._p.setPen(QPen(col, 1.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        self._p.setBrush(Qt.NoBrush)

    def line(self, *pts):
        for a, b in zip(pts, pts[1:]):
            self._p.drawLine(QPointF(*a), QPointF(*b))

    def dot(self, x, y):
        p = self._p
        p.setBrush(p.pen().color())
        p.drawEllipse(QPointF(x, y), 2.6, 2.6)
        p.setBrush(Qt.NoBrush)

    def vres(self, x, y0, y1):
        """A resistor (IEC box) from y0 down to y1."""
        self._p.drawRect(QRectF(x - 5, y0, 10, y1 - y0))

    def hres(self, x0, x1, y):
        """A resistor (IEC box) from x0 to x1."""
        self._p.drawRect(QRectF(x0, y - 5, x1 - x0, 10))

    def ground(self, x, y):
        for i, half in enumerate((7, 4.5, 2)):
            self.line((x - half, y + 3 * i), (x + half, y + 3 * i))

    def arrow(self, x0, y, x1):
        """A wire from x0 to x1 with the head at x1."""
        p = self._p
        d = 1 if x1 > x0 else -1
        self.line((x0, y), (x1 - d * 6, y))
        p.setBrush(p.pen().color())
        p.drawPolygon(QPolygonF([QPointF(x1, y), QPointF(x1 - d * 7, y - 3.5),
                                 QPointF(x1 - d * 7, y + 3.5)]))
        p.setBrush(Qt.NoBrush)

    def amp(self, x0, y, size=28):
        """An amplifier triangle pointing right: input at x0, output at x0 + size."""
        h = size / 2
        self._p.drawPolygon(QPolygonF([QPointF(x0, y - h), QPointF(x0, y + h),
                                       QPointF(x0 + size, y)]))
        return x0 + size

    def text(self, x, y, s, align=Qt.AlignLeft, bold=False, col=None):
        """s with its left edge / centre / right edge (align) at x, vertical centre at y."""
        p = self._p
        f = QFont(self.font())
        f.setBold(bold)
        p.setFont(f)
        if col is not None:
            p.setPen(col)
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(s) + 2
        left = {Qt.AlignLeft: x, Qt.AlignHCenter: x - w / 2, Qt.AlignRight: x - w}[align]
        p.drawText(QRectF(left, y - fm.height() / 2, w, fm.height()),
                   int(align | Qt.AlignVCenter), s)
        p.setFont(self.font())

    def paintEvent(self, _ev):
        pal = self.palette()
        self.ink, self.hs3 = pal.color(QPalette.WindowText), pal.color(QPalette.Link)
        self._p = p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(max(0.0, (self.width() - self.W) / 2), 0.5)
        try:
            self.draw()
        finally:
            p.end()
            self._p = None

    def draw(self):
        raise NotImplementedError


class GainSketch(Sketch):
    """The gain test: the generator on both inputs, each output on its load to CH1 / CH2."""

    W, H = 330, 136
    TEXT = ("HS3 generator to the left and the right amplifier input (T-piece); the left "
            "output on its load to CH1, the right output on its load to CH2; the load's "
            "other end and the HS3 ground on the amplifier ground.")

    def draw(self):
        ink, hs3 = self.ink, self.hs3
        ys = (30, 92)                           # the left and the right channel
        ym = sum(ys) / 2
        xs, xa, xn, xc = 66, 118, 206, 276      # split, amplifier input, output node, CH tip
        self.pen(hs3)
        self.text(4, ym, "GEN", bold=True, col=hs3)
        self.line((38, ym), (xs, ym))
        self.line((xs, ys[0]), (xs, ys[1]))
        self.dot(xs, ym)
        for y, side, ch in zip(ys, ("left", "right"), ("CH1", "CH2")):
            self.pen(hs3)
            self.arrow(xs, y, xa)
            self.pen(ink)
            out = self.amp(xa, y)
            self.text((xa + out) / 2, y - 22, f"{side} channel", Qt.AlignHCenter, col=ink)
            self.line((out, y), (xn, y))
            self.dot(xn, y)
            self.line((xn, y), (xn, y + 6))
            self.vres(xn, y + 6, y + 26)
            self.line((xn, y + 26), (xn, y + 30))
            self.ground(xn, y + 30)
            self.text(xn + 9, y + 16, "load")
            self.pen(hs3)
            self.arrow(xn, y, xc)
            self.text(xc + 6, y, ch, bold=True, col=hs3)


class ZoutSketch(Sketch):
    """Output impedance: by injection (two_loads False) or with two loads (True)."""

    W, H = 248, 150
    TEXT_INJECT = ("HS3 generator to CH1, and through Rs to the amplifier output; the output "
                   "to CH2; the amplifier's input shorted, its dummy load from the output to "
                   "ground.")
    TEXT_TWO = ("HS3 generator to CH1 and to the amplifier input; the amplifier output to "
                "CH2 and on the load R1 (then R2) to ground.")

    def __init__(self, parent=None):
        self.two_loads = False
        self.TEXT = self.TEXT_INJECT
        super().__init__(parent)

    def set_two_loads(self, on):
        self.two_loads = bool(on)
        t = self.TEXT_TWO if self.two_loads else self.TEXT_INJECT
        self.setAccessibleDescription(t)
        self.setToolTip(t)
        self.H = 118 if self.two_loads else 150
        self.updateGeometry()
        self.update()

    def draw(self):
        ink, hs3 = self.ink, self.hs3
        y1, xs, xn, xc = 18, 60, 158, 206     # CH1 row, split, output node, CH tips
        self.pen(hs3)
        self.text(4, y1, "GEN", bold=True, col=hs3)
        self.line((36, y1), (xs, y1))
        self.dot(xs, y1)
        self.arrow(xs, y1, xc)
        self.text(xc + 6, y1, "CH1", bold=True, col=hs3)
        if self.two_loads:
            y2 = 64
            self.line((xs, y1), (xs, y2))
            self.arrow(xs, y2, 100)
            self.pen(ink)
            out = self.amp(100, y2)
            self.text((100 + out) / 2, y2 - 22, "amplifier", Qt.AlignHCenter, col=ink)
            self.line((out, y2), (xn, y2))
            self.dot(xn, y2)
            self.line((xn, y2), (xn, y2 + 10))
            self.vres(xn, y2 + 10, y2 + 34)
            self.line((xn, y2 + 34), (xn, y2 + 40))
            self.ground(xn, y2 + 40)
            self.text(xn + 9, y2 + 22, "R1, then R2")
        else:
            y2, ya = 56, 98
            self.line((xs, y1), (xs, y2), (84, y2))
            self.pen(ink)
            self.hres(84, 116, y2)
            self.text(100, y2 - 13, "Rs", Qt.AlignHCenter)
            self.line((116, y2), (xn, y2))
            self.dot(xn, y2)
            self.line((xn, y2), (xn, ya))
            self.dot(xn, ya)
            out = self.amp(96, ya)
            self.line((out, ya), (xn, ya))
            self.text(109, ya - 22, "amplifier", Qt.AlignHCenter)
            self.line((96, ya), (84, ya), (84, ya + 10))
            self.ground(84, ya + 10)
            self.text(78, ya, "input shorted", Qt.AlignRight)
            self.line((xn, ya), (xn, ya + 10))
            self.vres(xn, ya + 10, ya + 34)
            self.line((xn, ya + 34), (xn, ya + 40))
            self.ground(xn, ya + 40)
            self.text(xn + 9, ya + 22, "load")
            self.pen(hs3)
            self.arrow(xn, y2, xc)
            self.text(xc + 6, y2, "CH2", bold=True, col=hs3)
            return
        self.pen(hs3)
        self.arrow(xn, 64, xc)
        self.text(xc + 6, 64, "CH2", bold=True, col=hs3)
