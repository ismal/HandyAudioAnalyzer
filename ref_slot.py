"""Per-channel reference slot (colour, show/hide, Store, Clear), shared by the
Oscilloscope, FFT and Square & stability tabs; on the FFT tab with a menu to load and
export it."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QFrame, QHBoxLayout, QMenu, QPushButton,
                               QSizePolicy, QStyle, QStyleOption, QToolButton)

import theme

REF_COLORS = ("#9467bd", "#ff7f0e")       # default reference colours per channel


def compact(button, pad=22):
    """A push button that may shrink to its text (Qt keeps one at about 80 px), wider when
    there is room."""
    pol = button.sizePolicy()
    pol.setHorizontalPolicy(QSizePolicy.Preferred)
    button.setSizePolicy(pol)
    button.setMinimumWidth(button.fontMetrics().horizontalAdvance(button.text()) + pad)
    return button


class ElidedCheckBox(QCheckBox):
    """A check box whose label is shortened with "…" when there is not room for all of it,
    the whole label then in the tooltip. Its minimum width is that of `min_text`, so a long
    label (a stored reference's name) does not set the window's minimum width."""

    def __init__(self, text="", min_text="Ref 1…"):
        super().__init__()
        self._full, self._tip, self._min_text = "", "", min_text
        # Qt's own policy for a check box keeps it at its full width (Minimum)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setText(text)

    def setText(self, text):
        self._full = text
        self._elide()
        self.updateGeometry()

    def text(self):
        return self._full

    def setToolTip(self, tip):
        self._tip = tip
        self._elide()

    def _extra(self):
        opt = QStyleOption()
        opt.initFrom(self)
        st = self.style()
        return (st.pixelMetric(QStyle.PM_IndicatorWidth, opt, self)
                + st.pixelMetric(QStyle.PM_CheckBoxLabelSpacing, opt, self) + 6)

    def _elide(self):
        room = max(0, self.width() - self._extra())
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, room)
        super().setText(shown.replace("&", "&&"))   # in a file name it is no shortcut mark
        cut = shown != self._full
        tip = (self._full + ("\n" + self._tip if self._tip else "")) if cut else self._tip
        super().setToolTip(tip)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def sizeHint(self):
        h = super().sizeHint().height()
        return QSize(self._extra() + self.fontMetrics().horizontalAdvance(self._full), h)

    def minimumSizeHint(self):
        hint = self.sizeHint()
        h = min(super().minimumSizeHint().height(), hint.height())
        w = self.fontMetrics().horizontalAdvance(min(self._full, self._min_text, key=len))
        # + slack (digits differ in width), but never more than the size hint: a short or
        # empty label must not ask for a wider minimum than the widget's own width
        return QSize(min(hint.width(), self._extra() + w + 6), h)


class ChannelRefSlot(QFrame):
    """One stored reference for one channel: colour swatch, show box, Store, Clear.
    data: any dict with a 'name' (the tab decides what it holds and how to draw it).
    on_load, on_export (called with ch): a menu with Load CSV, Export CSV and Clear, as on
    the Bode tab, in place of the Clear button."""

    def __init__(self, ch, on_store, on_change, color=None, what="measurement", label=None,
                 tip=None, on_load=None, on_export=None):
        super().__init__()
        self.ch = ch
        self.label = label or f"Ref CH{ch + 1}"      # e.g. "Ref 1" for a whole result
        self.data = None
        self.color = color or REF_COLORS[ch]
        self._on_store, self._on_change = on_store, on_change
        self.setFrameShape(QFrame.StyledPanel)
        self.swatch = QPushButton()
        self.swatch.setFixedSize(22, 22)
        self.swatch.setToolTip("Change colour")
        self.swatch.clicked.connect(self.pick_color)
        self.show_box = ElidedCheckBox(min_text=f"{self.label}…")
        self.show_box.setChecked(True)
        self.show_box.toggled.connect(lambda _: self._on_change())
        self.store_btn = QPushButton("Store")
        self.store_btn.setToolTip(tip or f"Keep the current CH{ch + 1} {what} as its reference")
        self.store_btn.clicked.connect(lambda: self._on_store(self.ch))
        compact(self.store_btn)
        if on_load is None:
            last = self.clear_btn = compact(QPushButton("Clear"))
            self.clear_btn.clicked.connect(self.clear)
            self._need_data = [self.clear_btn]
        else:
            last = self.menu_btn = QToolButton()
            self.menu_btn.setText("⋯")
            self.menu_btn.setToolTip("Load, export or clear this reference")
            self.menu_btn.setPopupMode(QToolButton.InstantPopup)
            menu = QMenu(self)
            self.act_load = QAction("Load CSV…", self, triggered=lambda: on_load(self.ch))
            self.act_export = QAction("Export CSV…", self,
                                      triggered=lambda: on_export(self.ch))
            self.act_clear = QAction("Clear", self, triggered=lambda: self.clear())
            menu.addActions([self.act_load, self.act_export, self.act_clear])
            self.menu_btn.setMenu(menu)
            self._need_data = [self.act_export, self.act_clear]
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.addWidget(self.swatch)
        lay.addWidget(self.show_box, 1)
        lay.addWidget(self.store_btn)
        lay.addWidget(last)
        self._refresh()

    def set_data(self, data):
        self.data = data
        self.show_box.setChecked(True)
        self._refresh()
        self._on_change()

    def clear(self):
        self.data = None
        self._refresh()
        self._on_change()

    def pick_color(self):
        c = QColorDialog.getColor(QColor(self.color), self, f"{self.label} colour")
        if c.isValid():
            self.color = c.name()
            self._refresh()
            self._on_change()

    def visible(self):
        return self.data is not None and self.show_box.isChecked()

    def _refresh(self):
        color = theme.css_literal_color(self.color)
        self.swatch.setStyleSheet(f"QPushButton {{ background: {color}; "
                                  "border: 1px solid #888888; border-radius: 3px; }")
        name = self.data["name"] if self.data else "(empty)"
        self.show_box.setText(f"{self.label} · {name}" if self.data else f"{self.label} {name}")
        self.show_box.setEnabled(self.data is not None)
        for w in self._need_data:
            w.setEnabled(self.data is not None)
